import os
import glob
import json
import hashlib
import argparse
import datetime
import pdfplumber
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
    chunks = []
    with pdfplumber.open(pdf_path) as pdf:
        full_text = ""
        for page in pdf.pages:
            text = page.extract_text() or ""
            full_text += text + "\n"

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


# ── Save Summary ─────────────────────────────────────────────────

def save_summary(summary_text, topic=None, output_dir="./summaries"):
    """Save moderator summary to a timestamped txt file."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"summary_{timestamp}.txt"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"Regulatory Debate Summary\n")
        f.write(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if topic:
            f.write(f"Topic: {topic}\n")
        f.write("=" * 60 + "\n\n")
        f.write(summary_text)

    print(f"\n  [OK] Summary saved to: {filepath}")
    return filepath


# ── Debate Flow ──────────────────────────────────────────────────

def run_debate(regulatory_text, topic=None):
    print("\n" + "=" * 60)
    print(f"Topic: {topic}" if topic else "Mode: Full text analysis")
    print("=" * 60)

    if topic:
        opening = (
            f"The following content was retrieved from regulatory documents:\n\n{regulatory_text}\n\n"
            f"Please analyse this specific question: {topic}"
        )
    else:
        opening = f"Please analyse the following regulatory content:\n\n{regulatory_text}"

    # Debate phase
    print("\n[Debate Start]\n")
    chat_result = analyst.initiate_chat(
        recipient=skeptic,
        message=opening,
        max_turns=4,
    )

    # Compile debate transcript
    debate_history = ""
    for msg in chat_result.chat_history:
        name = msg.get("name", msg.get("role", "unknown"))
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
    summary_text = ""
    for msg in summary_result.chat_history:
        if msg.get("name") == "Moderator" or msg.get("role") == "assistant":
            summary_text = msg.get("content", "")
            break

    if summary_text:
        save_summary(summary_text, topic=topic)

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
