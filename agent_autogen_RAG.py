import os
import glob
import json
import hashlib
import argparse
import datetime
import fitz  # pymupdf
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from autogen import ConversableAgent, UserProxyAgent

load_dotenv()

# ── LLM Configs (one per agent) ─────────────────────────────────

# Analyst: Claude Haiku
analyst_config = {
    "config_list": [{
        "model": "claude-haiku-4-5-20251001",
        "api_key": os.getenv("ANTHROPIC_API_KEY"),
        "api_type": "anthropic",
    }]
}

# Skeptic: DeepSeek (different model = more diverse perspectives)
skeptic_config = {
    "config_list": [{
        "model": "deepseek-chat",
        "api_key": os.getenv("DEEPSEEK_API_KEY"),
        "base_url": "https://api.deepseek.com",
        "api_type": "openai",
        "price": [0.00014, 0.00028],  # DeepSeek V3 pricing per 1k tokens (suppress warning)
    }]
}

# Moderator: Claude Haiku (claude-sonnet-4-5-20251001 not available)
moderator_config = {
    "config_list": [{
        "model": "claude-haiku-4-5-20251001",
        "api_key": os.getenv("ANTHROPIC_API_KEY"),
        "api_type": "anthropic",
    }]
}

# ── Agents ──────────────────────────────────────────────────────

analyst = ConversableAgent(
    name="Analyst",
    system_message="""You are a senior market risk regulatory analyst.
Based on the provided regulatory text, explain its core requirements and key implementation points.
Be concise and professional, no more than 200 words.
When the skeptic raises challenges, respond thoughtfully and defend your position.""",
    llm_config=analyst_config,
    human_input_mode="NEVER",
)

skeptic = ConversableAgent(
    name="Skeptic",
    system_message="""You are a regulatory rule challenger.
Based on the provided regulatory text, challenge the analyst's interpretation by identifying ambiguities, exceptions, or implementation difficulties.
Be concise and sharp, no more than 200 words.
After the analyst responds, continue pressing or concede if you are genuinely convinced.""",
    llm_config=skeptic_config,
    human_input_mode="NEVER",
)

moderator = ConversableAgent(
    name="Moderator",
    system_message="""You are an objective regulatory expert and debate moderator.
After the debate, synthesize both sides and deliver a clear, balanced final conclusion including:
1. Key consensus (points both sides agree on)
2. Main points of contention (remaining disagreements)
3. Overall judgment (your final recommendation or conclusion)
No more than 300 words.""",
    llm_config=moderator_config,
    human_input_mode="NEVER",
)

# ── RAG: File Hashing ────────────────────────────────────────────

def compute_file_hashes(file_paths):
    """Compute MD5 hash for each file. Returns dict {path: hash}."""
    hashes = {}
    for path in file_paths:
        with open(path, "rb") as f:
            hashes[path] = hashlib.md5(f.read()).hexdigest()
    return hashes


def load_stored_hashes(db_path):
    """Load previously stored file hashes from JSON."""
    hash_file = os.path.join(db_path, "file_hashes.json")
    if os.path.exists(hash_file):
        with open(hash_file, "r") as f:
            return json.load(f)
    return {}


def save_hashes(db_path, hashes):
    """Persist file hashes to JSON."""
    os.makedirs(db_path, exist_ok=True)
    hash_file = os.path.join(db_path, "file_hashes.json")
    with open(hash_file, "w") as f:
        json.dump(hashes, f, indent=2)


# ── RAG: Build Index ─────────────────────────────────────────────

def extract_and_chunk(pdf_path, chunk_size=800, overlap=150):
    """Extract text from PDF and split into overlapping chunks."""
    doc = fitz.open(pdf_path)
    full_text = ""

    for page in doc:
        blocks = page.get_text("blocks")  # Extract by text block (respects columns)
        for block in blocks:
            if block[6] == 0:  # Text block (not image)
                text = block[4].strip()
                if len(text) > 10:  # Skip tiny fragments
                    full_text += text + "\n"
            else:
                # Image block — likely a formula
                full_text += "[FORMULA - refer to original document]\n"

    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(full_text), step):
        chunk = full_text[i : i + chunk_size].strip()
        if len(chunk) > 100:
            chunks.append(chunk)
    return chunks


def build_index(file_paths, db_path="./chroma_db", force_rebuild=False):
    """Build a vector index from PDF files. Skips rebuild if files unchanged."""
    print("\nInitializing vector database...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)

    existing_collections = [c.name for c in client.list_collections()]

    # Check if we can reuse existing index
    if not force_rebuild and "regulatory_docs" in existing_collections:
        current_hashes = compute_file_hashes(file_paths)
        stored_hashes = load_stored_hashes(db_path)
        if current_hashes == stored_hashes:
            print("  [OK] Files unchanged — reusing existing index (skipping rebuild)")
            collection = client.get_collection("regulatory_docs")
            return collection, embedding_model
        else:
            print("  [INFO] File changes detected — rebuilding index...")

    # Rebuild index
    if "regulatory_docs" in existing_collections:
        client.delete_collection("regulatory_docs")
    collection = client.create_collection("regulatory_docs")

    all_chunks, all_ids, all_meta = [], [], []

    for file_path in file_paths:
        file_path = file_path.strip()
        if not os.path.exists(file_path):
            print(f"  [ERROR] File not found: {file_path}")
            continue

        fname = os.path.basename(file_path)
        print(f"  Processing: {fname}")
        chunks = extract_and_chunk(file_path)

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{fname}_{i}")
            all_meta.append({"source": fname, "chunk_idx": i})

    if not all_chunks:
        return None, None

    print(f"  Embedding {len(all_chunks)} chunks (first run may take 1-2 minutes)...")
    embeddings = embedding_model.encode(all_chunks, show_progress_bar=True).tolist()
    collection.add(documents=all_chunks, embeddings=embeddings,
                   ids=all_ids, metadatas=all_meta)
    print(f"  [OK] Index built: {len(all_chunks)} chunks indexed")

    # Save hashes for next run
    save_hashes(db_path, compute_file_hashes(file_paths))

    return collection, embedding_model


def retrieve(collection, embedding_model, query, n_results=6):
    """Retrieve the most relevant chunks for a given query."""
    query_vec = embedding_model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_vec, n_results=n_results)

    context = ""
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context += f"[Source: {meta['source']}]\n{doc}\n\n---\n\n"
    return context


# ── Save Report (PDF) ────────────────────────────────────────────

def safe_text(text):
    """Escape special XML characters for ReportLab Paragraph."""
    return (text or "").\
        replace("&", "&amp;").\
        replace("<", "&lt;").\
        replace(">", "&gt;")


def save_report(summary_text, debate_messages, analyst_opening, topic=None, output_dir="./summaries"):
    """Save a formatted PDF report: Moderator conclusion first, debate as appendix."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable, PageBreak,
                                    KeepTogether)
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{timestamp}.pdf"
    filepath = os.path.join(output_dir, filename)

    doc = SimpleDocTemplate(filepath, pagesize=A4,
                            rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('ReportTitle', parent=styles['Title'],
                                 fontSize=18, spaceAfter=10, alignment=TA_CENTER)
    heading_style = ParagraphStyle('SectionHead', parent=styles['Heading1'],
                                   fontSize=13, spaceBefore=10, spaceAfter=8,
                                   textColor=colors.darkblue)
    body_style = ParagraphStyle('Body', parent=styles['Normal'],
                                fontSize=10, leading=15, spaceAfter=6,
                                alignment=TA_JUSTIFY)
    col_style = ParagraphStyle('ColBody', parent=styles['Normal'],
                               fontSize=9, leading=13, spaceAfter=4)
    col_header_style = ParagraphStyle('ColHeader', parent=styles['Normal'],
                                      fontSize=10, fontName='Helvetica-Bold')
    meta_style = ParagraphStyle('Meta', parent=styles['Normal'],
                                fontSize=9, textColor=colors.grey)

    story = []

    # ── Cover / Title ──
    story.append(Paragraph("Regulatory Debate Report", title_style))
    story.append(Paragraph(
        f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        meta_style))
    if topic:
        story.append(Paragraph(f"<b>Topic:</b> {safe_text(topic)}", meta_style))
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.darkblue))
    story.append(Spacer(1, 0.4*cm))

    # ── Section 1: Moderator's Final Conclusion ──
    story.append(Paragraph("Moderator's Final Conclusion", heading_style))
    for para in summary_text.strip().split("\n\n"):
        para = para.strip()
        if para:
            story.append(Paragraph(safe_text(para).replace("\n", "<br/>"), body_style))
    story.append(Spacer(1, 0.5*cm))

    # ── Page Break before Appendix ──
    story.append(PageBreak())

    # ── Section 2: Debate Transcript (two-column) ──
    story.append(Paragraph("Appendix: Debate Transcript", heading_style))
    story.append(Paragraph(
        "Each row represents one exchange. Analyst's argument on the left; "
        "Skeptic's challenge on the right.", meta_style))
    story.append(Spacer(1, 0.3*cm))

    # Build ordered turns:
    # - Turn 1 Analyst = the pre-generated opening (injected manually)
    # - Remaining turns from chat_result, skipping the first msg (duplicate of opening)
    # This avoids role_map ambiguity entirely.
    ordered_turns = [("Analyst", analyst_opening)]
    role_map = {"user": "Analyst", "assistant": "Skeptic"}
    for msg in debate_messages[1:]:  # skip first msg (= analyst_opening resent to skeptic)
        name = msg.get("name") or role_map.get(msg.get("role", ""), "")
        content = msg.get("content", "").strip()
        if not content or name not in ("Analyst", "Skeptic"):
            continue
        ordered_turns.append((name, content))

    # Sequential layout: alternating Analyst / Skeptic blocks
    analyst_bg = colors.Color(0.90, 0.95, 1.0)   # light blue
    skeptic_bg = colors.Color(1.0, 0.97, 0.88)   # light amber

    def make_block(label_text, content_text, bg_color, border_color):
        """Build a styled block for one agent turn. Splits content into paragraphs."""
        rows = [[Paragraph(f"<b>{label_text}</b>", col_header_style)]]
        # Split on double newlines first, then single newlines
        paras = [p.strip() for p in content_text.split("\n") if p.strip()]
        for p in paras:
            rows.append([Paragraph(safe_text(p), col_style)])
        block = Table(rows, colWidths=[A4[0] - 4*cm])
        block.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), bg_color),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LINEABOVE', (0, 0), (-1, 0), 2, border_color),
            ('BOX', (0, 0), (-1, -1), 0.5, border_color),
            ('SPLITBYROW', (0, 0), (-1, -1), 1),
        ]))
        return block

    # Display turns in original order, counting each agent's turns independently
    analyst_count, skeptic_count = 0, 0
    for name, content in ordered_turns:
        story.append(Spacer(1, 0.2*cm))
        if name == "Analyst":
            analyst_count += 1
            story.append(make_block(
                f"Analyst — Turn {analyst_count}", content,
                analyst_bg, colors.steelblue))
        elif name == "Skeptic":
            skeptic_count += 1
            story.append(make_block(
                f"Skeptic — Turn {skeptic_count}", content,
                skeptic_bg, colors.goldenrod))

    doc.build(story)
    print(f"\n  [OK] Report saved to: {filepath}")
    return filepath


# ── Debate Flow ──────────────────────────────────────────────────

def run_debate(regulatory_text, topic=None):
    print("\n" + "=" * 60)
    print(f"Topic: {topic}" if topic else "Mode: Full text analysis")
    print("=" * 60)

    if topic:
        context_prompt = (
            f"The following content was retrieved from regulatory documents:\n\n{regulatory_text}\n\n"
            f"Please provide your initial analysis on this specific question: {topic}"
        )
    else:
        context_prompt = (
            f"Please provide your initial analysis of the following regulatory content:\n\n{regulatory_text}"
        )

    # Step 1: Analyst generates initial analysis
    print("\n[Analyst: Generating initial analysis...]\n")
    pre_proxy = UserProxyAgent(
        name="Initiator",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,
        code_execution_config=False,
    )
    pre_result = pre_proxy.initiate_chat(
        recipient=analyst,
        message=context_prompt,
        max_turns=1,
    )
    analyst_opening = ""
    for msg in reversed(pre_result.chat_history):
        content = msg.get("content", "").strip()
        if content:
            analyst_opening = content
            break

    # Step 2: Debate — Skeptic challenges Analyst's analysis
    print("\n[Debate Start]\n")
    chat_result = analyst.initiate_chat(
        recipient=skeptic,
        message=analyst_opening,
        max_turns=4,
    )

    # Compile debate transcript
    # AutoGen may store role as "user"/"assistant" without a name field;
    # map back to agent names: initiator (analyst) = "user", recipient (skeptic) = "assistant"
    role_to_name = {"user": "Analyst", "assistant": "Skeptic"}
    debate_history = ""
    for msg in chat_result.chat_history:
        name = msg.get("name") or role_to_name.get(msg.get("role", ""), "unknown")
        content = msg.get("content", "")
        debate_history += f"\n[{name}]\n{content}\n"

    # Conclusion phase
    print("\n" + "=" * 60)
    print("[Moderator Summary]\n")

    proxy = UserProxyAgent(
        name="Recorder",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,
        code_execution_config=False,
    )
    summary_result = proxy.initiate_chat(
        recipient=moderator,
        message=f"Here is the debate transcript. Please provide a final conclusion:\n\n{debate_history}",
        max_turns=1,
    )

    # Extract and save moderator's summary
    # With max_turns=1, the last message in chat_history is always the moderator's reply
    summary_text = ""
    if summary_result.chat_history:
        # Try to find moderator message explicitly, fallback to last message
        for msg in reversed(summary_result.chat_history):
            content = msg.get("content", "")
            if content and content.strip():
                summary_text = content
                break

    if summary_text:
        save_report(summary_text, chat_result.chat_history, analyst_opening, topic=topic)
    else:
        print("  [WARN] Could not extract moderator summary — check chat_history structure")

    print("\n" + "=" * 60)
    print("[Debate End]")


# ── Entry Point ──────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regulatory Debate System (RAG-powered)")
    parser.add_argument(
        "--files", "-f",
        type=str, default=None,
        help="PDF file paths or glob patterns, comma-separated. e.g. -f '*.pdf' or -f file1.pdf,file2.pdf"
    )
    parser.add_argument(
        "--topic", "-t",
        type=str, default=None,
        help="Discussion topic or specific question."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild the vector index even if files are unchanged."
    )
    args = parser.parse_args()

    if args.files:
        # Expand glob patterns
        raw_paths = args.files.split(",")
        file_paths = []
        for p in raw_paths:
            expanded = glob.glob(p.strip())
            if expanded:
                file_paths.extend(expanded)
            else:
                file_paths.append(p.strip())

        collection, embedding_model = build_index(
            file_paths, force_rebuild=args.rebuild
        )

        if collection is None:
            print("Failed to read files. Falling back to built-in example text.")
            args.files = None
        else:
            query = args.topic or "core regulatory requirements and implementation"
            print(f"\nRetrieving content relevant to: {query}")
            regulatory_text = retrieve(collection, embedding_model, query)
            print("  [OK] Retrieval complete\n")

    if not args.files:
        regulatory_text = """
Under Basel III, banks must maintain a minimum Common Equity Tier 1 (CET1)
ratio of 4.5% of risk-weighted assets at all times, plus a capital
conservation buffer of 2.5%, bringing the effective minimum to 7%.
Failure to maintain the buffer results in restrictions on distributions
and discretionary bonuses.
        """

    run_debate(regulatory_text, topic=args.topic)
