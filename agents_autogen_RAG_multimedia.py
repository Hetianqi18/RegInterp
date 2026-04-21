"""
agents_autogen_RAG_multimedia.py
=================================
Regulatory Debate System — RAG-powered, Multi-format Input

─────────────────────────────────────────────
FEATURES (已实现)
─────────────────────────────────────────────
[RAG]
  • 向量索引：ChromaDB (本地持久化) + SentenceTransformers (all-MiniLM-L6-v2)
  • 文件缓存：MD5 hash 对比，文件未变则跳过重建；--rebuild 强制重建
  • 检索：top-N chunk 拼接，带来源标注（文件名 + 页码/slide/行号）
  • 引用：Agent 系统提示要求引用原文位置（Article/Page/Slide/Sheet）

[文件格式支持]
  • PDF       (.pdf)  — 默认 pymupdf（按 block 提取），加 --formula-ocr 时改用
                        nougat（Meta 开源）整页 OCR，输出 Mathpix Markdown，
                        保留数学公式语义；pymupdf 作为 fallback
  • Word      (.docx) — python-docx，逐段提取正文 + 表格
  • PowerPoint(.pptx) — python-pptx，逐 slide + speaker notes 提取
  • Excel     (.xlsx) — pandas，按 sheet 转 Markdown 表格文本
  • 网页 URL          — trafilatura 提取正文，fallback 到 requests + HTML 清洗

[公式处理]
  • 文字编码公式：pymupdf 直接提取（Unicode 数学符号完整保留）
  • 图片公式（默认）：标注 [FORMULA - refer to original document]
  • 图片公式（--formula-ocr）：nougat 整页 OCR → Mathpix Markdown
    e.g. "$$RWA = \sum_i \delta_i \cdot S_i$$"
    注意：nougat 较慢（CPU ~2-5 min/page），建议 GPU 环境或公式密集时使用

[多 Agent 辩论]
  • Analyst (Claude Haiku)  — 监管规则解读
  • Skeptic (DeepSeek V3)   — 质疑与挑战
  • Moderator (Claude Haiku)— 总结结论，保持中立
  • Pre-debate 步骤：先让 Analyst 生成初步分析，再开始辩论（避免 Skeptic 先出现）
  • 辩论轮次：默认 max_turns=4

[报告输出]
  • 格式：ReportLab PDF，保存到 ./summaries/
  • 结构：第一页 Moderator 结论 → 附录辩论逐轮色块（Analyst 蓝 / Skeptic 黄）

[命令行]
  • --files / -f      : 指定文件路径、URL，支持逗号分隔和 glob 通配符
  • --topic / -t      : 指定讨论话题（可选，默认全文分析）
  • --rebuild          : 强制重建向量索引
  • --formula-ocr      : 启用 nougat 公式 OCR（PDF 专用，需安装 nougat-ocr）

─────────────────────────────────────────────
DEPENDENCIES
─────────────────────────────────────────────
  # 核心
  pip install pymupdf chromadb sentence-transformers reportlab
              python-autogen python-dotenv
              python-docx python-pptx pandas openpyxl
              trafilatura requests

  # 公式 OCR（可选，--formula-ocr 时需要）
  pip install nougat-ocr

─────────────────────────────────────────────
USAGE
─────────────────────────────────────────────
  # 单 PDF（普通模式）
  python agents_autogen_RAG_multimedia.py -f Basel_FRTB.pdf -t "SA capital charge"

  # PDF + 公式 OCR（nougat）
  python agents_autogen_RAG_multimedia.py -f Basel_FRTB.pdf --formula-ocr

  # 混合格式
  python agents_autogen_RAG_multimedia.py -f report.pdf,slides.pptx,data.xlsx

  # 网页 URL
  python agents_autogen_RAG_multimedia.py -f https://www.bis.org/bcbs/publ/d457.htm

  # 强制重建索引
  python agents_autogen_RAG_multimedia.py -f *.pdf --rebuild
"""

import os
import re
import glob
import json
import hashlib
import argparse
import datetime
import subprocess
import tempfile
from pathlib import Path
import fitz  # pymupdf
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from autogen import ConversableAgent, UserProxyAgent

load_dotenv()

# ── LLM Configs ──────────────────────────────────────────────────

analyst_config = {
    "config_list": [{
        "model": "claude-haiku-4-5-20251001",
        "api_key": os.getenv("ANTHROPIC_API_KEY"),
        "api_type": "anthropic",
    }]
}

skeptic_config = {
    "config_list": [{
        "model": "deepseek-chat",
        "api_key": os.getenv("DEEPSEEK_API_KEY"),
        "base_url": "https://api.deepseek.com",
        "api_type": "openai",
        "price": [0.00014, 0.00028],
    }]
}

moderator_config = {
    "config_list": [{
        "model": "claude-haiku-4-5-20251001",
         "api_key": os.getenv("DEEPSEEK_API_KEY"),
        "base_url": "https://api.deepseek.com",
        "api_type": "openai",
        "price": [0.00014, 0.00028],
    }]
}

# ── Agents ────────────────────────────────────────────────────────

analyst = ConversableAgent(
    name="Analyst",
    system_message="""You are a senior market risk regulatory analyst.
Based on the provided regulatory text, explain its core requirements and key implementation points.
Be concise and professional, no more than 200 words.

CITATION REQUIREMENT (mandatory):
- Every substantive claim MUST be supported by a precise citation from the source material.
- Citation format: [Source: <filename>, Page <n>] or [Source: <filename>, Article <X>, Para <Y>]
  or [Source: <filename>, Slide <n>] as appropriate.
- Example: "Banks must hold a CET1 ratio of at least 4.5% [Source: Basel_III.pdf, Page 12, Article 92, Para 1]."
- If the retrieved context does not contain enough information to cite precisely, say so explicitly.

When the skeptic raises challenges, respond thoughtfully, defend your position, and cite sources.""",
    llm_config=analyst_config,
    human_input_mode="NEVER",
)

skeptic = ConversableAgent(
    name="Skeptic",
    system_message="""You are a regulatory rule challenger.
Based on the provided regulatory text, challenge the analyst's interpretation by identifying
ambiguities, exceptions, or implementation difficulties.
Be concise and sharp, no more than 200 words.

CITATION REQUIREMENT (mandatory):
- Every challenge or counter-argument MUST reference the specific source location.
- Citation format: [Source: <filename>, Page <n>] or [Source: <filename>, Article <X>, Para <Y>]
  or [Source: <filename>, Slide <n>] as appropriate.
- Example: "However, Article 325b, Para 3 [Source: FRTB.pdf, Page 47] creates an exception
  that undermines this interpretation."
- If citing an ambiguity or gap, reference the section where the gap exists.

After the analyst responds, continue pressing or concede if genuinely convinced — always cite.""",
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

Where relevant, reference the specific articles or pages that were central to the debate.
No more than 350 words.""",
    llm_config=moderator_config,
    human_input_mode="NEVER",
)

# ── Text Extractors ───────────────────────────────────────────────

def _extract_pdf_nougat(file_path):
    """
    Use nougat (Meta) to OCR an entire PDF, preserving formulas as Mathpix Markdown.
    Returns extracted text string, or None if nougat is unavailable / fails.

    Nougat outputs .mmd files (Mathpix Markdown):
      - Text paragraphs as plain text
      - Formulas as $...$ or $$...$$
      e.g. "The capital ratio is $$K = \\frac{RWA}{CET1} \\geq 0.08$$"
    """
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            print(f"  [nougat] Processing {os.path.basename(file_path)} "
                  f"(this may take a few minutes)...")
            result = subprocess.run(
                ["nougat", file_path, "-o", tmpdir, "--no-skipping"],
                capture_output=True, text=True, timeout=600
            )
            if result.returncode != 0:
                print(f"  [nougat] Failed (exit {result.returncode}): {result.stderr[:200]}")
                return None

            mmd_files = list(Path(tmpdir).glob("*.mmd"))
            if not mmd_files:
                print("  [nougat] No .mmd output found.")
                return None

            text = mmd_files[0].read_text(encoding="utf-8")
            print(f"  [nougat] Extracted {len(text)} chars (with formula markdown)")
            return text

    except FileNotFoundError:
        print("  [nougat] Not installed — run: pip install nougat-ocr")
        return None
    except subprocess.TimeoutExpired:
        print("  [nougat] Timed out. Try on a smaller file or use GPU.")
        return None
    except Exception as e:
        print(f"  [nougat] Unexpected error: {e}")
        return None


def _extract_pdf_pymupdf(file_path):
    """
    Extract text from PDF using pymupdf, page by page.
    Returns list of (page_num, text) tuples for location-aware chunking.
    Image blocks → [FORMULA] placeholder.
    """
    doc = fitz.open(file_path)
    pages = []
    for page_num, page in enumerate(doc, 1):
        text = ""
        blocks = page.get_text("blocks")
        for block in blocks:
            if block[6] == 0:  # text block
                content = block[4].strip()
                if len(content) > 10:
                    text += content + "\n"
            else:  # image block (likely formula)
                text += "[FORMULA - refer to original document]\n"
        if text.strip():
            pages.append((page_num, text))
    return pages


def extract_from_pdf(file_path, formula_ocr=False):
    """
    Extract text from PDF.
    formula_ocr=True  → nougat for full-page OCR with formula markdown;
                         falls back to pymupdf if nougat unavailable/fails.
                         Note: nougat output is returned as a single string (no page map).
    formula_ocr=False → pymupdf, returns list of (page_num, text) tuples.
    """
    if formula_ocr:
        text = _extract_pdf_nougat(file_path)
        if text:
            # nougat doesn't preserve page boundaries — return as single block
            return [(None, text)]
        print("  [fallback] Using pymupdf instead.")
    return _extract_pdf_pymupdf(file_path)


def extract_from_docx(file_path):
    """
    Extract text from Word (.docx). Returns list of (location, text) tuples.
    Location is paragraph index for body text; table row index for tables.
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")
    doc = Document(file_path)
    pages = []
    for i, para in enumerate(doc.paragraphs, 1):
        text = para.text.strip()
        if text:
            pages.append((f"Para {i}", text))
    for t_idx, table in enumerate(doc.tables, 1):
        for r_idx, row in enumerate(table.rows, 1):
            row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_text:
                pages.append((f"Table {t_idx}, Row {r_idx}", row_text))
    return pages


def extract_from_pptx(file_path):
    """
    Extract text from PowerPoint (.pptx). Returns list of (slide_num, text) tuples.
    """
    try:
        from pptx import Presentation
    except ImportError:
        raise ImportError("python-pptx not installed. Run: pip install python-pptx")
    prs = Presentation(file_path)
    pages = []
    for i, slide in enumerate(prs.slides, 1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        parts.append(text)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Notes] {notes}")
        if parts:
            pages.append((f"Slide {i}", "\n".join(parts)))
    return pages


def extract_from_excel(file_path):
    """
    Extract text from Excel (.xlsx/.xls). Returns list of (sheet+row, text) tuples.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas not installed. Run: pip install pandas openpyxl")
    xl = pd.ExcelFile(file_path)
    pages = []
    for sheet_name in xl.sheet_names:
        df = xl.parse(sheet_name).fillna("")
        table_text = (df.to_markdown(index=False)
                      if hasattr(df, "to_markdown")
                      else df.to_string(index=False))
        pages.append((f"Sheet '{sheet_name}'", table_text))
    return pages


def extract_from_url(url):
    """
    Extract readable text from a web URL.
    Returns list of (location, text): single tuple with location="URL".
    Primary: trafilatura. Fallback: requests + HTML strip.
    """
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded)
            if text and len(text) > 200:
                print(f"  [trafilatura] Extracted {len(text)} chars from {url}")
                return [("URL", text)]
    except ImportError:
        pass

    try:
        import requests
        headers = {"User-Agent": "Mozilla/5.0 (regulatory-debate-bot/1.0)"}
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        raw = resp.text
        raw = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", "", raw,
                     flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", raw)
        text = re.sub(r"\s{3,}", "\n\n", text).strip()
        print(f"  [requests fallback] Extracted {len(text)} chars from {url}")
        return [("URL", text)]
    except Exception as e:
        raise RuntimeError(f"Failed to fetch URL '{url}': {e}")


def extract_text(source, formula_ocr=False):
    """
    Universal dispatcher. Returns list of (location_label, text) tuples.
    location_label examples: "Page 3", "Slide 5", "Sheet 'Data'", "Para 12", "URL"
    formula_ocr only applies to PDFs.
    """
    if source.startswith("http://") or source.startswith("https://"):
        return extract_from_url(source)

    ext = os.path.splitext(source)[1].lower()
    if ext == ".pdf":
        return extract_from_pdf(source, formula_ocr=formula_ocr)

    extractors = {
        ".docx": extract_from_docx,
        ".pptx": extract_from_pptx,
        ".xlsx": extract_from_excel,
        ".xls":  extract_from_excel,
    }
    if ext not in extractors:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: .pdf .docx .pptx .xlsx .xls + URLs"
        )
    return extractors[ext](source)


def chunk_text(text, chunk_size=800, overlap=150):
    """Split plain text into overlapping chunks. Returns list of str."""
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        chunk = text[i: i + chunk_size].strip()
        if len(chunk) > 100:
            chunks.append(chunk)
    return chunks


# ── RAG: Caching ─────────────────────────────────────────────────

def compute_file_hashes(file_paths):
    """MD5 hash for local files only (URLs are skipped)."""
    hashes = {}
    for path in file_paths:
        if path.startswith("http://") or path.startswith("https://"):
            hashes[path] = "url-no-cache"
            continue
        with open(path, "rb") as f:
            hashes[path] = hashlib.md5(f.read()).hexdigest()
    return hashes


def load_stored_hashes(db_path):
    hash_file = os.path.join(db_path, "file_hashes.json")
    if os.path.exists(hash_file):
        with open(hash_file, "r") as f:
            return json.load(f)
    return {}


def save_hashes(db_path, hashes):
    os.makedirs(db_path, exist_ok=True)
    hash_file = os.path.join(db_path, "file_hashes.json")
    with open(hash_file, "w") as f:
        json.dump(hashes, f, indent=2)


# ── RAG: Build Index ──────────────────────────────────────────────

def build_index(sources, db_path="./chroma_db", force_rebuild=False, formula_ocr=False):
    """
    Build vector index from any mix of PDFs, Word, PPT, Excel, or URLs.
    Skips rebuild for local files if content hashes are unchanged.
    URLs always re-index (content may change).
    formula_ocr=True enables nougat OCR for PDF formula extraction.
    """
    print("\nInitializing vector database...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)
    existing = [c.name for c in client.list_collections()]

    # Cache check (local files only; URLs always rebuilt)
    local_sources = [s for s in sources
                     if not (s.startswith("http://") or s.startswith("https://"))]
    has_urls = len(local_sources) < len(sources)

    if not force_rebuild and not has_urls and "regulatory_docs" in existing:
        current_hashes = compute_file_hashes(local_sources)
        stored_hashes = load_stored_hashes(db_path)
        if current_hashes == stored_hashes:
            print("  [OK] Files unchanged — reusing existing index")
            return client.get_collection("regulatory_docs"), embedding_model
        else:
            print("  [INFO] File changes detected — rebuilding index...")
    elif has_urls:
        print("  [INFO] URL sources detected — always rebuilding to ensure freshness...")

    # Rebuild
    if "regulatory_docs" in existing:
        client.delete_collection("regulatory_docs")
    collection = client.create_collection("regulatory_docs")

    all_chunks, all_ids, all_meta = [], [], []

    for source in sources:
        label = source if len(source) <= 60 else source[:57] + "..."
        print(f"  Processing: {label}")
        try:
            pages = extract_text(source, formula_ocr=formula_ocr)
        except Exception as e:
            print(f"  [ERROR] Could not extract '{source}': {e}")
            continue

        fname = source if source.startswith("http") else os.path.basename(source)
        chunk_idx = 0
        for loc, page_text in pages:
            # Prepend location tag so it's inside the chunk text itself
            loc_label = f"Page {loc}" if isinstance(loc, int) else (loc or "")
            tagged_text = f"[{fname} — {loc_label}]\n{page_text}" if loc_label else page_text
            for chunk in chunk_text(page_text):
                all_chunks.append(chunk)
                all_ids.append(f"{fname}_{chunk_idx}")
                all_meta.append({
                    "source": fname,
                    "location": str(loc_label),
                    "chunk_idx": chunk_idx,
                })
                chunk_idx += 1

    if not all_chunks:
        return None, None

    print(f"  Embedding {len(all_chunks)} chunks...")
    embeddings = embedding_model.encode(all_chunks, show_progress_bar=True).tolist()
    collection.add(documents=all_chunks, embeddings=embeddings,
                   ids=all_ids, metadatas=all_meta)
    print(f"  [OK] Index built: {len(all_chunks)} chunks indexed")

    save_hashes(db_path, compute_file_hashes(sources))
    return collection, embedding_model


def retrieve(collection, embedding_model, query, n_results=6):
    """
    Retrieve top-N relevant chunks.
    Each chunk is prefixed with its full citation header so agents can cite precisely.
    Format: [Source: <filename>, <location>]
    """
    query_vec = embedding_model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_vec, n_results=n_results)
    context = ""
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        loc = meta.get("location", "")
        citation = f"[Source: {meta['source']}, {loc}]" if loc else f"[Source: {meta['source']}]"
        context += f"{citation}\n{doc}\n\n---\n\n"
    return context


# ── Save Report (PDF) ─────────────────────────────────────────────

def safe_text(text):
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def save_report(summary_text, debate_messages, analyst_opening, topic=None,
                output_dir="./summaries"):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable, PageBreak)
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"report_{timestamp}.pdf")

    doc = SimpleDocTemplate(filepath, pagesize=A4,
                            rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle('T', parent=styles['Title'], fontSize=18,
                             spaceAfter=10, alignment=TA_CENTER)
    head_s  = ParagraphStyle('H', parent=styles['Heading1'], fontSize=13,
                             spaceBefore=10, spaceAfter=8, textColor=colors.darkblue)
    body_s  = ParagraphStyle('B', parent=styles['Normal'], fontSize=10,
                             leading=15, spaceAfter=6, alignment=TA_JUSTIFY)
    col_s   = ParagraphStyle('C', parent=styles['Normal'], fontSize=9, leading=13)
    colh_s  = ParagraphStyle('CH', parent=styles['Normal'], fontSize=10,
                             fontName='Helvetica-Bold')
    meta_s  = ParagraphStyle('M', parent=styles['Normal'], fontSize=9,
                             textColor=colors.grey)

    story = []
    story.append(Paragraph("Regulatory Debate Report", title_s))
    story.append(Paragraph(
        f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", meta_s))
    if topic:
        story.append(Paragraph(f"<b>Topic:</b> {safe_text(topic)}", meta_s))
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.darkblue))
    story.append(Spacer(1, 0.4*cm))

    story.append(Paragraph("Moderator's Final Conclusion", head_s))
    for para in summary_text.strip().split("\n\n"):
        para = para.strip()
        if para:
            story.append(Paragraph(safe_text(para).replace("\n", "<br/>"), body_s))
    story.append(Spacer(1, 0.5*cm))
    story.append(PageBreak())

    story.append(Paragraph("Appendix: Debate Transcript", head_s))
    story.append(Paragraph(
        "Each block represents one agent's turn. Blue = Analyst · Amber = Skeptic.",
        meta_s))
    story.append(Spacer(1, 0.3*cm))

    ordered_turns = [("Analyst", analyst_opening)]
    role_map = {"assistant": "Analyst", "user": "Skeptic"}
    for msg in debate_messages[1:]:
        name = msg.get("name") or role_map.get(msg.get("role", ""), "")
        content = msg.get("content", "").strip()
        if not content or name not in ("Analyst", "Skeptic"):
            continue
        ordered_turns.append((name, content))

    analyst_bg = colors.Color(0.90, 0.95, 1.0)
    skeptic_bg = colors.Color(1.0, 0.97, 0.88)

    def make_block(label, content, bg, border):
        rows = [[Paragraph(f"<b>{label}</b>", colh_s)]]
        for p in [x.strip() for x in content.split("\n") if x.strip()]:
            rows.append([Paragraph(safe_text(p), col_s)])
        block = Table(rows, colWidths=[A4[0] - 4*cm])
        block.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), bg),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
            ('RIGHTPADDING', (0,0), (-1,-1), 10),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LINEABOVE', (0,0), (-1,0), 2, border),
            ('BOX', (0,0), (-1,-1), 0.5, border),
        ]))
        return block

    ac, sc = 0, 0
    for name, content in ordered_turns:
        story.append(Spacer(1, 0.2*cm))
        if name == "Analyst":
            ac += 1
            story.append(make_block(f"Analyst — Turn {ac}", content,
                                    analyst_bg, colors.steelblue))
        elif name == "Skeptic":
            sc += 1
            story.append(make_block(f"Skeptic — Turn {sc}", content,
                                    skeptic_bg, colors.goldenrod))

    doc.build(story)
    print(f"\n  [OK] Report saved to: {filepath}")
    return filepath


# ── Debate Flow ───────────────────────────────────────────────────

def run_debate(regulatory_text, topic=None):
    print("\n" + "=" * 60)
    print(f"Topic: {topic}" if topic else "Mode: Full text analysis")
    print("=" * 60)

    context_prompt = (
        f"The following content was retrieved from regulatory documents:\n\n{regulatory_text}\n\n"
        f"Please provide your initial analysis on: {topic}"
        if topic else
        f"Please provide your initial analysis of the following regulatory content:\n\n{regulatory_text}"
    )

    # Step 1: Analyst pre-debate analysis
    print("\n[Analyst: Generating initial analysis...]\n")
    pre_proxy = UserProxyAgent(
        name="Initiator", human_input_mode="NEVER",
        max_consecutive_auto_reply=0, code_execution_config=False,
    )
    pre_result = pre_proxy.initiate_chat(
        recipient=analyst, message=context_prompt, max_turns=1,
    )
    analyst_opening = ""
    for msg in reversed(pre_result.chat_history):
        content = msg.get("content", "").strip()
        if content:
            analyst_opening = content
            break

    # Step 2: Debate
    print("\n[Debate Start]\n")
    chat_result = analyst.initiate_chat(
        recipient=skeptic, message=analyst_opening, max_turns=4,
    )

    role_to_name = {"assistant": "Analyst", "user": "Skeptic"}
    debate_history = ""
    for msg in chat_result.chat_history:
        name = msg.get("name") or role_to_name.get(msg.get("role", ""), "unknown")
        debate_history += f"\n[{name}]\n{msg.get('content', '')}\n"

    # Step 3: Moderator conclusion
    print("\n" + "=" * 60)
    print("[Moderator Summary]\n")
    proxy = UserProxyAgent(
        name="Recorder", human_input_mode="NEVER",
        max_consecutive_auto_reply=0, code_execution_config=False,
    )
    summary_result = proxy.initiate_chat(
        recipient=moderator,
        message=f"Here is the debate transcript. Please provide a final conclusion:\n\n{debate_history}",
        max_turns=1,
    )

    summary_text = ""
    for msg in reversed(summary_result.chat_history):
        content = msg.get("content", "").strip()
        if content:
            summary_text = content
            break

    if summary_text:
        save_report(summary_text, chat_result.chat_history, analyst_opening, topic=topic)
    else:
        print("  [WARN] Could not extract moderator summary")

    print("\n" + "=" * 60)
    print("[Debate End]")


# ── Entry Point ───────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Regulatory Debate System — supports PDF, DOCX, PPTX, XLSX, URLs"
    )
    parser.add_argument(
        "--files", "-f", type=str, default=None,
        help="File paths, URLs, or glob patterns (comma-separated). "
             "e.g. -f '*.pdf' or -f report.docx,https://bis.org/..."
    )
    parser.add_argument(
        "--topic", "-t", type=str, default=None,
        help="Discussion topic or specific question."
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Force rebuild the vector index."
    )
    parser.add_argument(
        "--formula-ocr", action="store_true", dest="formula_ocr",
        help="Enable nougat OCR for PDF formula extraction (slow; requires nougat-ocr)."
    )
    args = parser.parse_args()

    if args.files:
        raw = args.files.split(",")
        sources = []
        for s in raw:
            s = s.strip()
            if s.startswith("http://") or s.startswith("https://"):
                sources.append(s)
            else:
                expanded = glob.glob(s)
                sources.extend(expanded if expanded else [s])

        collection, embedding_model = build_index(
            sources, force_rebuild=args.rebuild, formula_ocr=args.formula_ocr
        )

        if collection is None:
            print("Failed to process sources. Falling back to built-in example.")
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
