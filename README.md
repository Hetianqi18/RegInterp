# RegInterp — AI-Powered Regulatory Interpretation System

> Multi-agent debate engine for financial regulatory documents, built with AutoGen, RAG, and LLM reasoning.

---

## What It Does

RegInterp helps financial professionals interpret complex regulatory documents (Basel III, capital rules, risk frameworks) by staging an **AI debate** between specialist agents grounded in the actual source text.

Instead of asking a single LLM to summarise a regulation, RegInterp puts two agents in opposition:
- An **Analyst** that interprets the rule
- A **Skeptic** that challenges the interpretation
- A **Moderator** that synthesises a defensible conclusion

The result is a structured, cited analysis — not a hallucinated summary.

---

## Key Features

- **RAG (Retrieval-Augmented Generation)** — ChromaDB + SentenceTransformers; agents are grounded in the uploaded document, not their training data
- **Multi-format ingestion** — PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), and web URLs
- **Smart caching** — MD5 hash comparison skips unchanged files; `--rebuild` forces full reindex
- **Multi-agent debate** — 3-role AutoGen pipeline: Analyst (Claude) → Skeptic (DeepSeek) → Moderator (Claude)
- **Human-in-the-loop** — after each debate round, the user can accept the conclusion or push back to trigger another round
- **Conclusion Store** — accepted conclusions are saved to `knowledge_base.md`; future debates retrieve relevant history to avoid contradictions
- **PDF report output** — colour-coded debate transcript + Moderator conclusion, generated with ReportLab

---

## Architecture

```
uploads/                    ← user-uploaded regulatory documents
agents_autogen_RAG_mm_human.py  ← main debate engine
  ├── RAG layer             ← ChromaDB index + retrieval
  ├── Analyst (Claude)      ← interprets the regulation
  ├── Skeptic (DeepSeek)    ← challenges the interpretation
  └── Moderator (Claude)    ← synthesises the final conclusion
app.py                      ← Streamlit web interface
knowledge_base.md           ← persistent store of accepted conclusions
summaries/                  ← PDF debate reports
```

---

## Agent Design

| Agent | Model | Role | Word Limit |
|-------|-------|------|-----------|
| Analyst | Claude Haiku | Interprets regulation, cites sources | ≤150 words/turn |
| Skeptic | DeepSeek V3 | Challenges assumptions, probes edge cases | ≤150 words/turn |
| Moderator | Claude Haiku | Synthesises a balanced conclusion | ≤250 words |

Debate flow:
1. Analyst generates an initial analysis (pre-debate step, grounded in RAG chunks)
2. Analyst and Skeptic debate for up to 3 turns
3. Moderator issues a conclusion
4. User can accept or push back → loop repeats with user input injected as context

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Multi-agent framework | Microsoft AutoGen |
| LLM — Analyst / Moderator | Anthropic Claude Haiku |
| LLM — Skeptic | DeepSeek V3 |
| Vector search | ChromaDB + SentenceTransformers (all-MiniLM-L6-v2) |
| PDF parsing | PyMuPDF (pymupdf) |
| Document parsing | python-docx, python-pptx, pandas |
| Report generation | ReportLab |
| Web UI | Streamlit |

---

## Getting Started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/RegInterp.git
cd RegInterp
pip install -r requirements.txt
```

### 2. Set up API keys

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your_key_here
DEEPSEEK_API_KEY=your_key_here
```

> ⚠️ Never commit your `.env` file. It is listed in `.gitignore`.

### 3. Run the app

```bash
streamlit run app.py
```

Then upload a regulatory PDF and enter a question to start a debate.

---

## Example Use Cases

- **Basel III / CRR**: *"Does this rule require a bank to hold additional capital for CVA risk on cleared derivatives?"*
- **FRTB**: *"How does this paragraph define the boundary between the trading book and banking book?"*
- **Internal policies**: *"Is this procedure consistent with the firm's stated risk appetite?"*

---

## Project Background

Built as a practical exploration of **agentic AI applied to financial regulation** — combining 15+ years of market risk and regulatory expertise with modern LLM tooling.

The design philosophy: regulatory interpretation is inherently adversarial. A single LLM answer is not enough. Forcing agents to debate — and grounding them in the actual text — produces more defensible, auditable conclusions.

---

## Roadmap

- [ ] Per-user data isolation (multi-tenant support)
- [ ] User-configurable debate roles and models
- [ ] Incremental RAG indexing (skip unchanged files)
- [ ] BYOK (Bring Your Own Key) support for SaaS deployment
- [ ] Formula-aware OCR for math-heavy documents (nougat integration)

---

## Author

Built by a financial risk professional (FRM, RAI certified) with 15+ years in market risk management and capital regulatory implementation.
