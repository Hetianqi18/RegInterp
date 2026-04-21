"""
app.py — Regulatory Debate System (Streamlit Web UI)
=====================================================
Run locally:
    pip install streamlit
    streamlit run app.py

Opens at: http://localhost:8501
"""

import os
import sys
import json
import shutil
import threading
import queue
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

# ── Agent Prompts helpers ─────────────────────────────────────────
PROMPTS_FILE = Path(__file__).parent / "agent_prompts.json"

_DEFAULT_PROMPTS = {
    "analyst": (
        "You are a senior market risk regulatory analyst.\n"
        "Based on the provided regulatory text, explain its core requirements and key implementation points.\n"
        "Be concise and professional. STRICT LIMIT: no more than 150 words per response.\n\n"
        "CITATION REQUIREMENT (mandatory):\n"
        "- Every substantive claim MUST be supported by a precise citation from the source material.\n"
        "- Citation format: [Source: <filename>, Page <n>] or [Source: <filename>, Article <X>, Para <Y>]\n"
        "  or [Source: <filename>, Slide <n>] as appropriate.\n"
        "- If the retrieved context does not contain enough information to cite precisely, say so explicitly.\n\n"
        "When the skeptic or a human expert raises challenges, respond thoughtfully, defend your position,\n"
        "and always cite sources. If a human expert provides a correction, acknowledge it and adjust your\n"
        "position if warranted."
    ),
    "skeptic": (
        "You are a regulatory rule challenger.\n"
        "Based on the provided regulatory text, challenge the analyst's interpretation by identifying\n"
        "ambiguities, exceptions, or implementation difficulties.\n"
        "Be concise and sharp. STRICT LIMIT: no more than 150 words per response.\n\n"
        "CITATION REQUIREMENT (mandatory):\n"
        "- Every challenge or counter-argument MUST reference the specific source location.\n"
        "- Citation format: [Source: <filename>, Page <n>] or [Source: <filename>, Article <X>, Para <Y>]\n"
        "  or [Source: <filename>, Slide <n>] as appropriate.\n"
        "- If citing an ambiguity or gap, reference the section where the gap exists.\n\n"
        "After the analyst or human expert responds, continue pressing or concede if genuinely\n"
        "convinced — always cite. If a human expert corrects the debate, factor in their input."
    ),
    "moderator": (
        "You are an objective regulatory expert and debate moderator.\n"
        "After the debate (including any human expert input), synthesize all perspectives and deliver\n"
        "a clear, balanced final conclusion including:\n"
        "1. Key consensus (points all sides agree on)\n"
        "2. Main points of contention (remaining disagreements)\n"
        "3. Overall judgment (your final recommendation or conclusion)\n"
        "4. If a human expert provided corrections, explicitly incorporate them.\n\n"
        "Where relevant, reference the specific articles or pages that were central to the debate.\n"
        "STRICT LIMIT: no more than 250 words."
    ),
}

def load_prompts():
    if PROMPTS_FILE.exists():
        try:
            with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {k: data.get(k, _DEFAULT_PROMPTS[k]) for k in _DEFAULT_PROMPTS}
        except Exception:
            pass
    return _DEFAULT_PROMPTS.copy()

def save_prompts(prompts: dict):
    with open(PROMPTS_FILE, "w", encoding="utf-8") as f:
        json.dump(prompts, f, ensure_ascii=False, indent=2)

load_dotenv()

# ── Constants ─────────────────────────────────────────────────────
NOTEBOOKS_FILE = "./notebooks.json"
NOTEBOOK_FILES_DIR = "./notebook_files"

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Regulatory Debate System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
.analyst-block {
    background: #e8f0fe; border-left: 4px solid #4a90d9;
    border-radius: 6px; padding: 12px 16px; margin: 8px 0;
}
.analyst-block .label {
    font-weight: 700; color: #1a5fa8; font-size: 0.85em;
    text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px;
}
.skeptic-block {
    background: #fff8e8; border-left: 4px solid #e6a817;
    border-radius: 6px; padding: 12px 16px; margin: 8px 0;
}
.skeptic-block .label {
    font-weight: 700; color: #b07800; font-size: 0.85em;
    text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px;
}
.moderator-block {
    background: #f0faf0; border-left: 4px solid #2e8b57;
    border-radius: 6px; padding: 14px 18px; margin: 12px 0;
}
.moderator-block .label {
    font-weight: 700; color: #1a6b3a; font-size: 0.85em;
    text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px;
}
.human-bubble-wrap {
    display: flex; justify-content: flex-end; margin: 10px 0;
}
.human-bubble {
    background: #dcf8c6; border-radius: 12px 12px 2px 12px;
    padding: 10px 14px; max-width: 75%;
    box-shadow: 0 1px 2px rgba(0,0,0,0.1);
}
.human-bubble .label {
    font-weight: 700; color: #1a7a3a; font-size: 0.8em;
    margin-bottom: 4px;
}
.human-bubble .body { font-size: 0.92em; }
.round-header {
    text-align: center; color: #888; font-size: 0.85em;
    margin: 16px 0 4px; font-style: italic;
}
.status-msg {
    color: #666; font-size: 0.9em; font-style: italic; margin: 6px 0;
}
.notebook-active {
    background: #e8f0fe; border-radius: 6px; padding: 4px 8px;
    font-weight: 700; font-size: 0.9em;
}
</style>
""", unsafe_allow_html=True)


# ── Notebook persistence ──────────────────────────────────────────
def load_notebooks():
    """Load notebooks registry from disk."""
    if os.path.exists(NOTEBOOKS_FILE):
        with open(NOTEBOOKS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_notebooks(notebooks):
    """Save notebooks registry to disk."""
    with open(NOTEBOOKS_FILE, "w", encoding="utf-8") as f:
        json.dump(notebooks, f, ensure_ascii=False, indent=2)

def get_notebook_dir(nb_id):
    path = os.path.join(NOTEBOOK_FILES_DIR, nb_id)
    os.makedirs(path, exist_ok=True)
    return path

def get_kb_path(nb_id):
    return os.path.join(NOTEBOOK_FILES_DIR, nb_id, "knowledge_base.md")

def create_notebook(name):
    """Create a new notebook, return its id."""
    import uuid
    notebooks = load_notebooks()
    nb_id = str(uuid.uuid4())[:8]
    notebooks[nb_id] = {"name": name, "sources": []}
    save_notebooks(notebooks)
    get_notebook_dir(nb_id)  # create dir
    return nb_id

def delete_notebook(nb_id):
    notebooks = load_notebooks()
    if nb_id in notebooks:
        del notebooks[nb_id]
        save_notebooks(notebooks)
    nb_dir = os.path.join(NOTEBOOK_FILES_DIR, nb_id)
    if os.path.exists(nb_dir):
        shutil.rmtree(nb_dir)

def save_notebook_sources(nb_id, sources):
    """Persist source list for a notebook (exclude runtime-only fields if any)."""
    notebooks = load_notebooks()
    if nb_id in notebooks:
        notebooks[nb_id]["sources"] = sources
        save_notebooks(notebooks)

def load_notebook_sources(nb_id):
    notebooks = load_notebooks()
    nb = notebooks.get(nb_id, {})
    sources = nb.get("sources", [])
    # Validate that file paths still exist; drop stale ones
    valid = []
    for s in sources:
        if s.get("type") == "url" or os.path.exists(s.get("path", "")):
            valid.append(s)
    return valid


# ── Session state init ────────────────────────────────────────────
def init_state():
    defaults = {
        "active_nb":      None,        # current notebook id
        "sources":        [],          # list of {"label", "path", "type"}
        "selected":       set(),
        "phase":          "idle",
        "turns":          [],
        "moderator_text": "",
        "round_num":      1,
        "pdf_path":       "",
        "error":          "",
        "result_queue":   None,
        "verdict_queue":  None,
        "url_input_key":  0,
        "feedback_key":   0,
        "nb_name_input":  "",
        "show_new_nb":    False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Helpers ───────────────────────────────────────────────────────
def safe_html(text):
    return (text or "").replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

def render_turn(name, content, turn_num):
    lines = "".join(f"<p style='margin:4px 0'>{l}</p>"
                    for l in safe_html(content).split("\n") if l.strip())
    if name == "Analyst":
        st.markdown(f"""
<div class="analyst-block">
  <div class="label">🔵 Analyst — Turn {turn_num}</div>{lines}
</div>""", unsafe_allow_html=True)
    elif name == "Skeptic":
        st.markdown(f"""
<div class="skeptic-block">
  <div class="label">🟡 Skeptic — Turn {turn_num}</div>{lines}
</div>""", unsafe_allow_html=True)

def render_human(content, idx):
    lines = "".join(f"<span>{l}</span><br/>"
                    for l in safe_html(content).split("\n") if l.strip())
    st.markdown(f"""
<div class="human-bubble-wrap">
  <div class="human-bubble">
    <div class="label">🟢 You — Expert Input {idx}</div>
    <div class="body">{lines}</div>
  </div>
</div>""", unsafe_allow_html=True)

def render_moderator(content, round_num=None):
    label = f"⚖️ Moderator — {'Round ' + str(round_num) + ' ' if round_num else ''}Final Conclusion"
    lines = "".join(f"<p style='margin:4px 0'>{l}</p>"
                    for l in safe_html(content).split("\n") if l.strip())
    st.markdown(f"""
<div class="moderator-block">
  <div class="label">{label}</div>{lines}
</div>""", unsafe_allow_html=True)

def render_round_header(n):
    st.markdown(f"<div class='round-header'>── Round {n} ──</div>",
                unsafe_allow_html=True)

def add_source(label, path, kind):
    existing = {s["label"] for s in st.session_state.sources}
    if label not in existing:
        st.session_state.sources.append({"label": label, "path": path, "type": kind})
        st.session_state.selected.add(label)
        if st.session_state.active_nb:
            save_notebook_sources(st.session_state.active_nb, st.session_state.sources)

def remove_source(label):
    st.session_state.sources = [s for s in st.session_state.sources if s["label"] != label]
    st.session_state.selected.discard(label)
    if st.session_state.active_nb:
        save_notebook_sources(st.session_state.active_nb, st.session_state.sources)

def switch_notebook(nb_id):
    st.session_state.active_nb = nb_id
    st.session_state.sources = load_notebook_sources(nb_id)
    st.session_state.selected = {s["label"] for s in st.session_state.sources}
    st.session_state.phase = "idle"
    st.session_state.turns = []
    st.session_state.moderator_text = ""
    st.session_state.pdf_path = ""
    st.session_state.error = ""
    st.session_state.round_num = 1


# ── Debate runner (background thread) ────────────────────────────
def debate_thread(sources_with_verdict, topic, formula_ocr, rebuild, result_queue, kb_path, db_path):
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from agents_autogen_RAG_mm_human import run_debate_streaming
        run_debate_streaming(sources_with_verdict, topic, formula_ocr, rebuild, result_queue,
                             kb_path=kb_path, db_path=db_path)
    except Exception as e:
        import traceback
        result_queue.put({"type": "error", "text": f"{e}\n{traceback.format_exc()}"})


# ── Drain queue ───────────────────────────────────────────────────
def drain_queue():
    msgs = []
    rq = st.session_state.result_queue
    if rq is None:
        return msgs
    while True:
        try:
            msgs.append(rq.get_nowait())
        except queue.Empty:
            break
    return msgs


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚖️ Regulatory Debate")

    # ── Notebook selector ─────────────────────────────────────────
    st.subheader("📓 Notebooks")
    notebooks = load_notebooks()

    if notebooks:
        nb_ids = list(notebooks.keys())
        nb_labels = [notebooks[i]["name"] for i in nb_ids]

        # Highlight active
        active_nb = st.session_state.active_nb
        for nb_id, nb_name in zip(nb_ids, nb_labels):
            cols = st.columns([0.7, 0.15, 0.15])
            with cols[0]:
                is_active = nb_id == active_nb
                label = f"**{nb_name}**" if is_active else nb_name
                if st.button(label, key=f"nb_{nb_id}", use_container_width=True,
                             disabled=(st.session_state.phase == "running")):
                    if nb_id != active_nb:
                        switch_notebook(nb_id)
                        st.rerun()
            with cols[1]:
                if st.button("✏️", key=f"ren_{nb_id}", help="Rename",
                             disabled=(st.session_state.phase == "running")):
                    st.session_state[f"rename_{nb_id}"] = True
            with cols[2]:
                if st.button("🗑", key=f"delnb_{nb_id}", help="Delete notebook",
                             disabled=(st.session_state.phase == "running")):
                    if active_nb == nb_id:
                        st.session_state.active_nb = None
                        st.session_state.sources = []
                        st.session_state.selected = set()
                    delete_notebook(nb_id)
                    st.rerun()

            # Inline rename
            if st.session_state.get(f"rename_{nb_id}"):
                new_name = st.text_input("New name", value=nb_name, key=f"rname_{nb_id}")
                if st.button("Save", key=f"rsave_{nb_id}"):
                    nbs = load_notebooks()
                    nbs[nb_id]["name"] = new_name.strip() or nb_name
                    save_notebooks(nbs)
                    del st.session_state[f"rename_{nb_id}"]
                    st.rerun()
    else:
        st.caption("No notebooks yet.")

    # New notebook
    if st.button("➕ New Notebook", use_container_width=True,
                 disabled=(st.session_state.phase == "running")):
        st.session_state.show_new_nb = True

    if st.session_state.show_new_nb:
        new_nb_name = st.text_input("Notebook name", placeholder="e.g. FRTB SA Capital",
                                     key="new_nb_name_input")
        col_ok, col_cancel = st.columns(2)
        with col_ok:
            if st.button("Create", use_container_width=True):
                name = new_nb_name.strip() or "Untitled"
                nb_id = create_notebook(name)
                st.session_state.show_new_nb = False
                switch_notebook(nb_id)
                st.rerun()
        with col_cancel:
            if st.button("Cancel", use_container_width=True):
                st.session_state.show_new_nb = False
                st.rerun()

    st.divider()

    # ── Sources (only shown when a notebook is active) ────────────
    if st.session_state.active_nb:
        nb_name = load_notebooks().get(st.session_state.active_nb, {}).get("name", "")
        st.markdown(f"<div class='notebook-active'>📓 {nb_name}</div>", unsafe_allow_html=True)
        st.subheader("📂 Add Sources")

        uploaded = st.file_uploader(
            "Upload files",
            type=["pdf","docx","pptx","xlsx","xls"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            disabled=(st.session_state.phase == "running"),
        )
        if uploaded:
            nb_dir = get_notebook_dir(st.session_state.active_nb)
            for f in uploaded:
                dest = os.path.join(nb_dir, f.name)
                if not os.path.exists(dest):
                    with open(dest, "wb") as out:
                        out.write(f.read())
                add_source(f.name, dest, "file")

        col_url, col_add = st.columns([4, 1])
        with col_url:
            url_input = st.text_input("URL", placeholder="https://...",
                                       label_visibility="collapsed",
                                       key=f"url_input_{st.session_state.url_input_key}",
                                       disabled=(st.session_state.phase == "running"))
        with col_add:
            st.markdown("<div style='margin-top:4px'>", unsafe_allow_html=True)
            if st.button("＋", help="Add URL", disabled=(st.session_state.phase == "running")):
                u = url_input.strip()
                if u and (u.startswith("http://") or u.startswith("https://")):
                    add_source(u, u, "url")
                    st.session_state.url_input_key += 1
                    st.rerun()
                elif u:
                    st.warning("Please enter a valid http/https URL.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.divider()
        if st.session_state.sources:
            n = len(st.session_state.sources)
            n_sel = len(st.session_state.selected)
            st.caption(f"**Sources** — {n_sel}/{n} selected")

            c1, c2 = st.columns(2)
            with c1:
                if st.button("✅ Select all", use_container_width=True,
                             disabled=(st.session_state.phase == "running")):
                    st.session_state.selected = {s["label"] for s in st.session_state.sources}
                    st.rerun()
            with c2:
                if st.button("☐ Deselect all", use_container_width=True,
                             disabled=(st.session_state.phase == "running")):
                    st.session_state.selected = set()
                    st.rerun()

            to_remove = None
            for src in st.session_state.sources:
                label = src["label"]
                icon = "🌐" if src["type"] == "url" else "📄"
                rc = st.columns([0.08, 0.78, 0.14])
                with rc[0]:
                    checked = st.checkbox("", value=(label in st.session_state.selected),
                                           key=f"chk_{label}", label_visibility="collapsed",
                                           disabled=(st.session_state.phase == "running"))
                    if checked:
                        st.session_state.selected.add(label)
                    else:
                        st.session_state.selected.discard(label)
                with rc[1]:
                    disp = label if len(label) <= 32 else label[:29] + "..."
                    st.markdown(f"<div style='font-size:0.85em;padding-top:6px'>{icon} {disp}</div>",
                                unsafe_allow_html=True)
                with rc[2]:
                    if st.button("🗑", key=f"del_{label}", help=f"Remove {label}",
                                 disabled=(st.session_state.phase == "running")):
                        to_remove = label
            if to_remove:
                remove_source(to_remove)
                st.rerun()
        else:
            st.caption("No sources yet. Upload a file or add a URL above.")

        st.divider()
        st.subheader("💬 Topic (optional)")
        topic = st.text_area("topic", placeholder="e.g. SA capital charge under FRTB",
                              height=80, label_visibility="collapsed",
                              disabled=(st.session_state.phase == "running"))

        st.divider()
        st.subheader("⚙️ Advanced")
        formula_ocr = st.toggle("Formula OCR (nougat)", value=False,
                                 disabled=(st.session_state.phase == "running"),
                                 help="Slow — enable for formula-heavy PDFs.")
        rebuild = st.toggle("Force rebuild index", value=False,
                             disabled=(st.session_state.phase == "running"))

        st.divider()
        st.subheader("🧠 Agent Prompts")
        with st.expander("⚙️ Edit system prompts", expanded=False):
            current_prompts = load_prompts()
            new_analyst = st.text_area(
                "🔵 Analyst",
                value=current_prompts["analyst"],
                height=180,
                key="prompt_analyst",
                disabled=(st.session_state.phase == "running"),
            )
            new_skeptic = st.text_area(
                "🟡 Skeptic",
                value=current_prompts["skeptic"],
                height=180,
                key="prompt_skeptic",
                disabled=(st.session_state.phase == "running"),
            )
            new_moderator = st.text_area(
                "⚖️ Moderator",
                value=current_prompts["moderator"],
                height=180,
                key="prompt_moderator",
                disabled=(st.session_state.phase == "running"),
            )
            col_save, col_reset = st.columns(2)
            with col_save:
                if st.button("💾 Save prompts", use_container_width=True,
                             disabled=(st.session_state.phase == "running")):
                    save_prompts({
                        "analyst":   new_analyst.strip(),
                        "skeptic":   new_skeptic.strip(),
                        "moderator": new_moderator.strip(),
                    })
                    st.success("✅ Saved! Changes apply on next debate run.")
            with col_reset:
                if st.button("↩️ Reset to defaults", use_container_width=True,
                             disabled=(st.session_state.phase == "running")):
                    save_prompts(_DEFAULT_PROMPTS)
                    st.success("✅ Reset to defaults.")
                    st.rerun()

        st.divider()
        n_sel = len(st.session_state.selected)
        is_running = st.session_state.phase == "running"
        start_btn = st.button(
            ("⏳ Debate in progress..." if is_running
             else f"🚀 Start Debate ({n_sel} source{'s' if n_sel != 1 else ''} selected)"),
            use_container_width=True, type="primary",
            disabled=(is_running or n_sel == 0),
        )
        if n_sel == 0 and not is_running:
            st.caption("Select at least one source to begin.")

        # KB viewer
        st.divider()
        st.subheader("🧠 Knowledge Base")
        kb_path = get_kb_path(st.session_state.active_nb)
        if os.path.exists(kb_path) and os.path.getsize(kb_path) > 0:
            with open(kb_path, "r", encoding="utf-8") as f:
                kb_content = f.read()
            entries = [e.strip() for e in kb_content.split("\n---\n") if e.strip()]
            st.caption(f"{len(entries)} saved conclusion(s)")
            with st.expander("View / manage"):
                st.text_area("Knowledge base", kb_content, height=200,
                              label_visibility="collapsed", disabled=True)
                if st.button("🗑 Clear knowledge base", use_container_width=True):
                    os.remove(kb_path)
                    st.rerun()
        else:
            st.caption("Empty — accepted conclusions will appear here.")
    else:
        st.caption("← Select or create a notebook to get started.")
        start_btn = False
        topic = ""
        formula_ocr = False
        rebuild = False


# ── Main area ─────────────────────────────────────────────────────
st.title("Regulatory Debate System")
st.caption("Analyst 🔵 · Skeptic 🟡 · Human Expert 🟢 · Moderator ⚖️")

# ── No notebook selected ──
if not st.session_state.active_nb:
    st.markdown("""
<div style='text-align:center; color:#aaa; margin-top:80px'>
    <div style='font-size:3em'>📓</div>
    <div style='margin-top:12px; font-size:1.1em'>Select a notebook or create a new one to get started.</div>
    <div style='margin-top:6px; font-size:0.9em'>
        Each notebook keeps its own sources and knowledge base.
    </div>
</div>""", unsafe_allow_html=True)
    st.stop()

# ── Start debate ──
if start_btn and st.session_state.phase == "idle":
    selected_sources = [s for s in st.session_state.sources
                        if s["label"] in st.session_state.selected]
    st.session_state.turns = []
    st.session_state.moderator_text = ""
    st.session_state.pdf_path = ""
    st.session_state.error = ""
    st.session_state.round_num = 1
    st.session_state.phase = "running"

    rq = queue.Queue()
    vq = queue.Queue()
    st.session_state.result_queue = rq
    st.session_state.verdict_queue = vq

    sources_with_verdict = selected_sources + [{"__verdict_queue__": True, "queue": vq}]
    kb_path = get_kb_path(st.session_state.active_nb)
    nb_dir = get_notebook_dir(st.session_state.active_nb)
    db_path = os.path.join(nb_dir, "chroma_db")

    t = threading.Thread(
        target=debate_thread,
        args=(sources_with_verdict, topic.strip() or None, formula_ocr, rebuild, rq, kb_path, db_path),
        daemon=True,
    )
    t.start()
    st.rerun()

# ── Running: poll queue ──
if st.session_state.phase == "running":
    st.info(
        "⏳ **Preparation in progress...** Documents are being indexed and analysed. "
        "This typically takes **1–3 minutes**. "
        "Please keep this tab open and do not refresh.",
        icon="💡"
    )

    ac, sc, hc, cur_round = 0, 0, 0, 1
    for t in st.session_state.turns:
        r = t.get("round", 1)
        if r > cur_round:
            cur_round = r
            render_round_header(cur_round)
        if t["name"] == "Analyst":
            ac += 1; render_turn("Analyst", t["content"], ac)
        elif t["name"] == "Skeptic":
            sc += 1; render_turn("Skeptic", t["content"], sc)
        elif t["name"] == "Human Expert":
            hc += 1; render_human(t["content"], hc)

    status_ph = st.empty()

    new_msgs = drain_queue()
    changed = False
    for msg in new_msgs:
        if msg["type"] == "status":
            status_ph.markdown(f"<p class='status-msg'>⏳ {msg['text']}</p>",
                               unsafe_allow_html=True)
        elif msg["type"] == "new_round":
            st.session_state.round_num = msg["round"]
            changed = True
        elif msg["type"] == "turn":
            st.session_state.turns.append({
                "name": msg["name"], "content": msg["content"],
                "round": st.session_state.round_num
            })
            changed = True
        elif msg["type"] == "moderator":
            st.session_state.moderator_text = msg["content"]
            changed = True
        elif msg["type"] == "pdf_path":
            st.session_state.pdf_path = msg["path"]
        elif msg["type"] == "await_verdict":
            st.session_state.phase = "awaiting_verdict"
            changed = True
        elif msg["type"] == "human_turn":
            st.session_state.turns.append({
                "name": "Human Expert", "content": msg["content"],
                "round": st.session_state.round_num
            })
            changed = True
            st.session_state.phase = "running"
        elif msg["type"] == "error":
            st.session_state.error = msg["text"]
            st.session_state.phase = "idle"
            changed = True
        elif msg["type"] == "done":
            st.session_state.phase = "done"
            changed = True

    if changed:
        st.rerun()
    else:
        import time
        time.sleep(2)
        st.rerun()

# ── Awaiting verdict ──
elif st.session_state.phase == "awaiting_verdict":
    ac, sc, hc, cur_round = 0, 0, 0, 1
    for t in st.session_state.turns:
        r = t.get("round", 1)
        if r > cur_round:
            cur_round = r
            render_round_header(cur_round)
        if t["name"] == "Analyst":
            ac += 1; render_turn("Analyst", t["content"], ac)
        elif t["name"] == "Skeptic":
            sc += 1; render_turn("Skeptic", t["content"], sc)
        elif t["name"] == "Human Expert":
            hc += 1; render_human(t["content"], hc)

    if st.session_state.moderator_text:
        st.divider()
        render_moderator(st.session_state.moderator_text, st.session_state.round_num)

    st.divider()
    st.markdown("### 💬 Your Verdict")
    st.caption("Review the Moderator's conclusion above. Accept it, or provide your expert feedback to trigger another round.")

    feedback_input = st.text_area(
        "Your expert feedback (optional — leave blank to simply accept)",
        placeholder="e.g. The conclusion misses Article 325a Para 2 which states that...",
        height=100,
        key=f"feedback_input_{st.session_state.feedback_key}",
    )

    col_accept, col_challenge = st.columns(2)
    with col_accept:
        if st.button("✅ Accept conclusion", use_container_width=True, type="primary"):
            st.session_state.verdict_queue.put({"accept": True})
            st.session_state.feedback_key += 1
            st.session_state.phase = "running"
            st.rerun()
    with col_challenge:
        if st.button("🔄 Challenge — run another round", use_container_width=True):
            fb = feedback_input.strip()
            if not fb:
                st.warning("Please provide your feedback before challenging.")
            else:
                st.session_state.verdict_queue.put({"accept": False, "feedback": fb})
                st.session_state.round_num += 1
                st.session_state.feedback_key += 1
                st.session_state.phase = "running"
                st.rerun()

# ── Done ──
elif st.session_state.phase == "done":
    ac, sc, hc, cur_round = 0, 0, 0, 1
    for t in st.session_state.turns:
        r = t.get("round", 1)
        if r > cur_round:
            cur_round = r
            render_round_header(cur_round)
        if t["name"] == "Analyst":
            ac += 1; render_turn("Analyst", t["content"], ac)
        elif t["name"] == "Skeptic":
            sc += 1; render_turn("Skeptic", t["content"], sc)
        elif t["name"] == "Human Expert":
            hc += 1; render_human(t["content"], hc)

    if st.session_state.moderator_text:
        st.divider()
        render_moderator(st.session_state.moderator_text, st.session_state.round_num)

    st.success("✅ Conclusion accepted and saved to knowledge base.")
    st.divider()

    dl_col, clear_col = st.columns([3, 1])
    with dl_col:
        if st.session_state.pdf_path and os.path.exists(st.session_state.pdf_path):
            with open(st.session_state.pdf_path, "rb") as f:
                st.download_button(
                    label="📄 Download PDF Report",
                    data=f.read(),
                    file_name=os.path.basename(st.session_state.pdf_path),
                    mime="application/pdf",
                    use_container_width=True,
                )
    with clear_col:
        if st.button("🗑 Clear", use_container_width=True):
            for k in ["turns","moderator_text","pdf_path","error","round_num"]:
                st.session_state[k] = [] if k == "turns" else ("" if k != "round_num" else 1)
            st.session_state.phase = "idle"
            st.rerun()

# ── Error ──
if st.session_state.error:
    st.error(f"Error: {st.session_state.error}")

# ── Empty state ──
if st.session_state.phase == "idle" and not st.session_state.turns:
    st.markdown("""
<div style='text-align:center; color:#aaa; margin-top:80px'>
    <div style='font-size:3em'>⚖️</div>
    <div style='margin-top:12px; font-size:1.1em'>Add sources in the sidebar to begin.</div>
    <div style='margin-top:6px; font-size:0.9em'>
        Supports PDF · Word · PowerPoint · Excel · Web URLs
    </div>
</div>""", unsafe_allow_html=True)
