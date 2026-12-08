import json
import hashlib
import inspect
import importlib
import re
from collections import Counter
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
from uuid import uuid4

# Reload local modules dynamically to prevent stale module caching across hot-reloads
import config
import database
import pdf_processor
import rag_engine
import generator
import evaluator
import diagram_engine
import pdf_figures
import structured_output

importlib.reload(config)
importlib.reload(database)
importlib.reload(pdf_processor)
# Keep rag_engine's process-level Sentence Transformer model cache alive across
# Streamlit reruns. Restart Streamlit after changing retrieval code.
importlib.reload(generator)
importlib.reload(evaluator)
importlib.reload(diagram_engine)
importlib.reload(pdf_figures)
importlib.reload(structured_output)

from config import PROJECT_INFO, MARK_SCHEMES, UPLOADS_DIR, answer_word_budget
from database import (
    init_db, save_document_record, list_documents,
    save_generated_answer, list_recent_answers,
    save_evaluation, list_recent_evaluations
)
from pdf_processor import AcademicPDFProcessor
from rag_engine import AcademicRAGEngine, RetrievalError, SemanticRetrievalError
from generator import AcademicAnswerGenerator, NOT_ENOUGH_INFO_MSG
from evaluator import StudentAnswerEvaluator
from diagram_engine import DiagramEngine
from pdf_figures import (
    FIGURE, extract_figure_references, find_pdf_figure, find_section_figure_references,
    select_figure_reference,
)
from marking_scheme import render_scheme_upload
from evaluation_files import question_key
from student_script import render_student_script_upload
from ui_theme import PALETTES, palette_css, save_theme_choice, status_chip, theme_name

question_editor = components.declare_component(
    "question_editor", path=str(Path(__file__).resolve().parent / "question_editor")
)
QUESTION_VOCABULARY = set(
    ("advantages algorithm analysis answer application architecture briefly calculate compare "
     "components concept conclusion define definition describe diagram difference disadvantages "
     "discuss does evaluate example explain features flowchart formula function importance include "
     "label labeled labelled lifecycle mechanism memory methods network operating overview "
     "prevention process properties questions relationships requirements roles sequence "
     "significance specify steps structure summarize system technical terminology types "
     "using visualize what when where which with working").split()
)

# Initialize database
init_db()

# Streamlit Page Configuration
st.set_page_config(
    page_title="StudyGenie – AI Academic Assistant",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "studygenie_appearance" not in st.session_state:
    st.session_state.studygenie_appearance = theme_name()
if "question_editor_scope" not in st.session_state:
    st.session_state.question_editor_scope = uuid4().hex
appearance = st.session_state.studygenie_appearance

st.markdown("<style>" + palette_css(appearance) + """
    /* Global Theme & Typography */
    :root {
        --primary-blue: var(--sg-link);
        --primary-blue-hover: var(--sg-hover);
        --primary-blue-light: var(--sg-selected);
        --lavender-accent: var(--sg-accent);
        --lavender-light: var(--sg-border);
        --lavender-tint: var(--sg-accent-fill);
        --text-navy: var(--sg-text);
        --text-slate: var(--sg-text);
        --text-muted: var(--sg-muted);
        --bg-page: var(--sg-page);
        --bg-surface: var(--sg-surface);
        --border-light: var(--sg-border);
        --border-dashed: var(--sg-border);
        --radius-sm: 6px;
        --radius-md: 10px;
        --radius-lg: 14px;
        --shadow-sm: 0 1px 3px 0 rgba(15, 23, 42, 0.05);
        --shadow-md: 0 4px 6px -1px rgba(15, 23, 42, 0.05);
    }

    html, body, [data-testid="stAppViewContainer"] {
        background-color: var(--bg-page);
        color: var(--text-slate);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", "Helvetica Neue", Arial, sans-serif;
        -webkit-font-smoothing: antialiased;
    }

    [data-testid="stSidebar"] {
        background-color: var(--sg-surface);
        border-right: 1px solid var(--border-light);
        color: var(--text-slate) !important;
    }
    /* Polished Header with Logo */
    .sg-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 14px 22px;
        background: var(--bg-surface);
        border: 1px solid var(--border-light);
        border-radius: var(--radius-lg);
        margin-bottom: 20px;
        box-shadow: none;
    }
    .sg-header-left {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .sg-logo-icon {
        width: 44px;
        height: 44px;
        background: var(--sg-selected);
        color: var(--sg-link);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid var(--sg-border);
        flex-shrink: 0;
    }
    .sg-header-title {
        font-size: 22px;
        font-weight: 700;
        color: var(--text-navy);
        letter-spacing: -0.4px;
        line-height: 1.2;
    }
    .sg-header-subtitle {
        font-size: 13px;
        color: var(--text-muted);
        font-weight: 500;
        margin-top: 2px;
    }
    /* Welcome Hero Card */
    .sg-welcome-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-light);
        border-top: 3.5px solid var(--sg-link);
        border-radius: var(--radius-lg);
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: none;
    }
    .sg-welcome-tag {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: var(--lavender-tint);
        color: var(--lavender-accent);
        padding: 4px 11px;
        border-radius: 14px;
        font-size: 11.5px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 10px;
        border: 1px solid var(--lavender-light);
    }
    .sg-welcome-heading {
        font-size: 24px;
        font-weight: 700;
        color: var(--text-navy);
        margin: 0 0 8px 0;
        letter-spacing: -0.4px;
    }
    .sg-welcome-desc {
        font-size: 14.5px;
        color: var(--sg-muted);
        margin: 0 0 16px 0;
        line-height: 1.6;
        max-width: 860px;
    }
    .sg-feature-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 14px;
    }
    .sg-feature-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 12.5px;
        font-weight: 500;
        color: var(--sg-text);
        background: var(--sg-page);
        border: 1px solid var(--sg-border);
        padding: 5px 12px;
        border-radius: var(--radius-sm);
    }

    /* Modern Panel Containers */
    .sg-panel {
        background: var(--bg-surface);
        border: 1px solid var(--border-light);
        border-radius: var(--radius-lg);
        padding: 22px 26px;
        margin-bottom: 20px;
        box-shadow: none;
    }
    .sg-panel:hover {
        border-color: var(--sg-border);
    }

    /* Section Header Rows */
    .sg-section-header {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 16px;
    }
    .sg-icon-box {
        width: 36px;
        height: 36px;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .sg-icon-blue {
        background: var(--primary-blue-light);
        color: var(--primary-blue);
        border: 1px solid var(--sg-border);
    }
    .sg-icon-lavender {
        background: var(--lavender-tint);
        color: var(--lavender-accent);
        border: 1px solid var(--lavender-light);
    }
    .sg-section-title {
        font-size: 16.5px;
        font-weight: 600;
        color: var(--text-navy);
        line-height: 1.2;
    }
    .sg-section-subtitle {
        font-size: 13px;
        color: var(--text-muted);
        margin-top: 2px;
    }

    /* Upload Dropzone Container */
    .sg-upload-dropzone {
        border: 2px dashed var(--border-dashed);
        border-radius: var(--radius-md);
        background: var(--sg-input);
        padding: 16px 20px;
        margin-bottom: 14px;
    }
    .sg-upload-dropzone:hover {
        border-color: var(--sg-link);
        background: var(--sg-selected);
    }

    /* Upload Status Banners */
    .sg-status-active {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: var(--sg-success-fill);
        border: 1px solid var(--sg-success);
        border-left: 4px solid var(--sg-success);
        border-radius: var(--radius-sm);
        padding: 12px 16px;
        margin-top: 10px;
    }
    .sg-status-left {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .sg-status-title {
        font-size: 13.5px;
        font-weight: 600;
        color: var(--sg-success);
    }
    .sg-status-meta {
        font-size: 12.5px;
        color: var(--sg-success);
        margin-top: 2px;
    }
    .sg-status-badge {
        background: var(--sg-success-fill);
        color: var(--sg-success);
        border: 1px solid var(--sg-success);
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        white-space: nowrap;
    }
    .sg-status-idle {
        background: var(--sg-input);
        border: 1px dashed var(--border-dashed);
        border-radius: var(--radius-sm);
        padding: 12px 16px;
        margin-top: 10px;
        font-size: 13px;
        color: var(--text-muted);
    }

    /* Marks Info Pill */
    .sg-marks-info {
        background: var(--sg-page);
        border: 1px solid var(--sg-border);
        border-radius: var(--radius-sm);
        padding: 8px 14px;
        font-size: 13px;
        color: var(--sg-text);
        margin-top: 26px;
    }

    /* Answer Display Panel */
    .sg-answer-panel {
        background: var(--sg-surface);
        border: 1px solid var(--sg-border);
        border-radius: var(--radius-lg);
        padding: 26px 30px;
        margin-top: 22px;
        box-shadow: none;
    }
    .sg-answer-bar {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        padding-bottom: 14px;
        border-bottom: 1px solid var(--sg-border);
        margin-bottom: 18px;
    }
    .sg-answer-heading {
        font-size: 20px;
        font-weight: 700;
        color: var(--text-navy);
    }
    .sg-answer-sub {
        font-size: 13.5px;
        color: var(--text-muted);
        margin-top: 3px;
    }
    .sg-answer-tags {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .sg-tag {
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }
    .sg-tag-blue {
        background: var(--primary-blue-light);
        color: var(--primary-blue);
        border: 1px solid var(--sg-link);
    }
    .sg-tag-lavender {
        background: var(--lavender-tint);
        color: var(--lavender-accent);
        border: 1px solid var(--lavender-light);
    }

    /* Scorecard for Evaluation */
    .sg-scorecard {
        background: var(--sg-surface);
        border: 1px solid var(--sg-border);
        border-left: 5px solid var(--sg-link);
        border-radius: var(--radius-md);
        padding: 18px 22px;
        margin-bottom: 18px;
        box-shadow: none;
    }
    .sg-score-title {
        font-size: 21px;
        font-weight: 700;
        color: var(--text-navy);
        margin: 0;
    }
    .sg-score-meta {
        font-size: 14px;
        color: var(--sg-muted);
        margin-top: 4px;
    }

    /* Citations Box */
    .sg-source-item {
        background: var(--sg-page);
        border: 1px solid var(--sg-border);
        border-radius: var(--radius-sm);
        padding: 12px 14px;
        margin-bottom: 10px;
        font-size: 13px;
    }

    /* Native widgets and contents share the presentation palette. */
    :is([data-testid="stApp"], [data-testid="stMain"], [data-testid="stHeader"]) {
        background: var(--sg-page);
        color: var(--sg-text);
    }
    :is([data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
        [data-testid="stCaptionContainer"], [data-testid="stMetric"], [data-testid="stText"],
        [data-testid="stHeading"], [data-testid="stSidebarHeader"]) {
        color: var(--sg-text);
    }
    [data-testid="stCaptionContainer"] { color: var(--sg-muted); }
    [data-testid="stApp"] :is(h1, h2, h3, h4, h5, h6),
    [data-testid="stSidebar"] button[kind="headerNoPadding"] {
        color: var(--sg-text);
    }
    [data-testid="stSliderThumbValue"] { color: var(--sg-link); }
    [data-testid="stTooltipIcon"] :is(span, svg),
    [data-baseweb="select"] svg { color: var(--sg-muted); }
    [data-testid="stMarkdownContainer"] a { color: var(--sg-link); }
    [data-testid="stMarkdownContainer"] code { color: var(--sg-accent); background: var(--sg-accent-fill); }
    :is([data-testid="stTextInput"], [data-testid="stTextArea"], [data-testid="stNumberInput"])
      :is([data-baseweb="base-input"], input, textarea),
    :is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) [data-baseweb="select"] > div,
    [data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {
        background: var(--sg-surface);
        color: var(--sg-text);
        border-color: var(--sg-border);
    }
    :is([data-testid="stTextInput"], [data-testid="stTextArea"], [data-testid="stNumberInput"])
      :is(input, textarea)::placeholder { color: var(--sg-muted); }
    :is([data-testid="stTextInput"], [data-testid="stTextArea"], [data-testid="stNumberInput"])
      :is([data-baseweb="input"], [data-baseweb="textarea"]),
    :is([data-testid="stSelectbox"], [data-testid="stMultiSelect"]) [data-baseweb="select"] > div {
        border-color: var(--sg-control);
    }
    [data-testid="stFileUploaderDropzone"] { border: 1px dashed var(--sg-control); }
    [data-testid="stFileUploaderDropzone"]:hover,
    [data-testid="stExpander"] summary:hover { background: var(--sg-input); }
    [data-testid="stFileUploaderDropzone"] small { color: var(--sg-muted); }
    [data-baseweb="popover"]:has([role="listbox"]) :is(ul, li),
    [data-baseweb="tag"] {
        background: var(--sg-surface);
        color: var(--sg-text);
    }
    [data-baseweb="popover"]:has([role="listbox"]) li:is(:hover, [aria-selected="true"]),
    [data-baseweb="tag"] {
        background: var(--sg-accent-fill);
        color: var(--sg-accent);
    }
    :is([data-testid="stTable"], [data-testid="stMarkdownContainer"]) :is(td, th) {
        background: var(--sg-surface);
        color: var(--sg-text);
        border-color: var(--sg-border);
    }
    :is([data-testid="stTable"], [data-testid="stMarkdownContainer"]) th {
        background: var(--sg-input);
    }
    :is(.stButton, .stDownloadButton, [data-testid="stFileUploaderDropzone"]) button {
        color: var(--sg-text);
        background: var(--sg-surface);
        border-color: var(--sg-control);
        border-radius: 8px;
        font-weight: 600;
    }
    :is(.stButton, .stDownloadButton, [data-testid="stFileUploaderDropzone"]) button:hover:not(:disabled) {
        background: var(--sg-input);
        color: var(--sg-link);
        border-color: var(--sg-link);
    }
    .stButton button[kind="primary"]:not(:disabled) {
        background: var(--sg-primary);
        border-color: var(--sg-primary);
        color: #FFFFFF;
    }
    .stButton button[kind="primary"]:hover:not(:disabled) {
        background: var(--sg-hover);
        border-color: var(--sg-hover);
        color: #FFFFFF;
    }
    :is(.stButton, .stDownloadButton, [data-testid="stFileUploaderDropzone"]) button:disabled {
        background: var(--sg-disabled);
        color: var(--sg-disabled-text);
        border-color: var(--sg-border);
        opacity: 1;
        cursor: not-allowed;
    }
    :is(.stApp button, .stApp a, .stApp summary, .stApp input, .stApp textarea):focus-visible,
    .stApp label:has(input:focus-visible),
    .stApp [role="tab"]:focus-visible {
        outline: 2px solid var(--sg-focus);
        outline-offset: 2px;
    }

    [role="radiogroup"]:is([aria-label="Main navigation"], [aria-label="Appearance"]) {
        gap: 6px;
        flex-wrap: wrap;
    }
    [role="radiogroup"][aria-label="Main navigation"] {
        border-bottom: 1px solid var(--sg-border);
        margin: 0 0 18px;
        width: 100%;
    }
    [role="radiogroup"]:is([aria-label="Main navigation"], [aria-label="Appearance"]) label {
        color: var(--sg-text);
        padding: 8px 12px;
        margin: 0;
        border: 1px solid transparent;
        border-bottom: 3px solid transparent;
        border-radius: 8px 8px 3px 3px;
        cursor: pointer;
    }
    [role="radiogroup"]:is([aria-label="Main navigation"], [aria-label="Appearance"]) label:hover {
        background: var(--sg-input);
    }
    [role="radiogroup"]:is([aria-label="Main navigation"], [aria-label="Appearance"]) label:has(input:checked) {
        color: var(--sg-link);
        background: var(--sg-selected);
        border-bottom-color: var(--sg-link);
        font-weight: 700;
    }
    [data-testid="stTabs"] [role="tab"] { color: var(--sg-muted); }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: var(--sg-link);
        background: var(--sg-selected);
    }

    .sg-status-line { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 4px 0; }
    .sg-chip {
        display: inline-block;
        border-radius: 999px;
        padding: 3px 9px;
        font-size: 0.8rem;
        font-weight: 700;
    }
    .sg-chip-success { background: var(--sg-success-fill); color: var(--sg-success); }
    .sg-chip-warning { background: var(--sg-warning-fill); color: var(--sg-warning); }
    .sg-chip-danger { background: var(--sg-danger-fill); color: var(--sg-danger); }
    .sg-answer-bar { border-top: 3px solid var(--sg-link); padding: 12px 0; }
    .sg-citation-text { color: var(--sg-muted); overflow-wrap: anywhere; }

    @media (max-width: 768px) {
        [role="radiogroup"][aria-label="Main navigation"] label { padding: 7px 9px; }

        .sg-header {
            align-items: flex-start;
            flex-direction: column;
            gap: 12px;
            padding: 16px;
        }
        .sg-panel,
        .sg-answer-panel {
            padding: 16px;
        }
        .sg-answer-bar {
            flex-direction: column;
            gap: 12px;
        }
        .sg-status-active {
            align-items: flex-start;
            flex-direction: column;
            gap: 10px;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 8px 10px;
            font-size: 13px;
        }
    }
</style>
""", unsafe_allow_html=True)

# Session State Initialization
def _is_valid_rag_engine(engine):
    if not engine or not hasattr(engine, "search") or not hasattr(engine, "clear"):
        return False
    try:
        sig = inspect.signature(engine.search)
        return "active_doc_ids" in sig.parameters
    except Exception:
        return False


def _new_rag_engine(retrieval_method="semantic", min_score_threshold=0.25):
    """Create the selected local retrieval engine."""
    return AcademicRAGEngine(
        retrieval_method=retrieval_method,
        min_score_threshold=min_score_threshold,
    )


def render_figure_references(references):
    with st.expander("Figure References from Retrieved PDF Text"):
        if not references:
            st.text("Figure Reference: NONE")
        for reference in references:
            if reference.page is not None:
                st.caption(f"Reference found in {reference.source} · PDF page {reference.page}")
            st.text(
                f"Figure Reference: {reference.label}\n"
                f"Figure Caption: {reference.caption or 'Unavailable'}\n"
                f"Associated Text: {reference.associated_text}\n"
                f"Relevance: {reference.relevance}"
            )


def render_answer_diagram(answer):
    figure = answer.get("pdf_figure")
    if answer.get("diagram_requested"):
        st.divider()
        st.subheader(f"Original PDF figure · Figure {figure.number}" if figure and figure.number else "Diagram")
        if figure:
            st.caption(f"PDF page {figure.page} · {figure.source}")
            if figure.kind != "Other":
                st.write(figure.kind)
            caption = "Original PDF page containing the figure" if figure.full_page else "Original figure from the PDF"
            st.image(figure.image, caption=caption)
            st.write(figure.explanation)
            st.download_button(
                "Download original figure view", data=figure.image, mime="image/png",
                file_name=f"original-pdf-page-{figure.page}.png", key="download_original_figure",
            )
            return
        st.text(f"Question: {answer['question']}")
        if answer.get("diagram_lookup_failed"):
            st.warning("The app could not finish checking the PDF for an original figure. Try submitting the question again.")
            return
        reference_label = answer.get("diagram_reference")
        if reference_label:
            st.caption(f"Could not locate the original for {reference_label} in the cited PDF.")
        else:
            st.caption("Diagram found: No. No suitable original diagram was found in the active uploaded PDFs.")
        if answer.get("sources"):
            choices = {"Flowchart": "flowchart", "Block diagram": "block"}
            selected_type = st.selectbox(
                "Generated diagram type", list(choices),
                index=1 if re.search(r"\bblock diagrams?\b", answer["question"], re.I) else 0,
                key="fallback_diagram_type",
            )
            if st.button("Generate a diagram from PDF text", key="generate_fallback_diagram"):
                code, message, source = DiagramEngine.generate_fallback(
                    answer["question"], answer["sources"], choices[selected_type]
                )
                answer.update(
                    diagram_code=code, diagram_title=selected_type, diagram_needed=bool(code),
                    diagram_message=message, diagram_source=source,
                )

    code = answer.get("diagram_code")
    if code:
        st.divider()
        title = answer.get("diagram_title") or "Diagram from the uploaded PDF"
        st.subheader(f"AI-generated diagram · {title}")
        if source := answer.get("diagram_source"):
            st.text(f"Source: {source.get('source_doc', 'PDF')}\nPage number: {source.get('page', 'Unavailable')}")
        svg = DiagramEngine.render_flowchart_svg(code, title)
        if svg:
            st.image(svg, caption="Generated from retrieved PDF text")
            st.download_button(
                "Download diagram", data=svg, file_name="studygenie-diagram.svg",
                mime="image/svg+xml", key="download_answer_diagram",
            )
        else:
            st.warning("This diagram could not be displayed. Its Mermaid source is available below.")
        with st.expander("View Mermaid diagram code"):
            st.code(code, language="mermaid")
    elif answer.get("diagram_message"):
        st.caption(answer["diagram_message"])


def _sync_rag_engine(retrieval_method="semantic", min_score_threshold=0.25):
    """Rebuild the active-document index when its retrieval method changes."""
    engine = st.session_state.get("rag_engine")
    if (
        engine is None
        or getattr(engine, "retrieval_method", None) != retrieval_method
    ):
        engine = _new_rag_engine(retrieval_method, min_score_threshold)
        if st.session_state.get("all_chunks"):
            engine.build_index(st.session_state.all_chunks)
        st.session_state.rag_engine = engine
    else:
        engine.min_score_threshold = float(min_score_threshold)
    return engine

if "retrieval_method" not in st.session_state:
    st.session_state.retrieval_method = "semantic"
if "semantic_min_score" not in st.session_state:
    st.session_state.semantic_min_score = 0.25
if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []
if "doc_metadata" not in st.session_state:
    st.session_state.doc_metadata = []
if "current_answer" not in st.session_state:
    st.session_state.current_answer = None
if "current_evaluation" not in st.session_state:
    st.session_state.current_evaluation = None
if "current_paper_evaluation" not in st.session_state:
    st.session_state.current_paper_evaluation = None
if "user_question_input" not in st.session_state:
    st.session_state.user_question_input = ""
if "target_marks_input" not in st.session_state:
    st.session_state.target_marks_input = 10
if "active_doc_ids" not in st.session_state:
    st.session_state.active_doc_ids = []


def question_vocabulary():
    """Build spelling vocabulary from the currently active documents."""
    active_ids = frozenset(st.session_state.active_doc_ids)
    scope = (st.session_state.get("question_editor_revision", 0), active_ids)
    cached_scope, vocabulary = st.session_state.get("question_vocabulary_cache", (None, None))
    if scope != cached_scope:
        counts = Counter()
        for chunk in st.session_state.all_chunks:
            if chunk.get("doc_id") in active_ids or chunk.get("source_doc") in active_ids:
                counts.update(re.findall(r"\b[a-zA-Z]{4,28}\b", chunk["text"]))
        vocabulary = sorted(QUESTION_VOCABULARY | {
            word.lower() for word, _ in counts.most_common(12000)
        })
        st.session_state.question_vocabulary_cache = (scope, vocabulary)
    return vocabulary

# Document Ingestion Helper
def process_uploaded_files(files, replace=True):
    if not files:
        raise ValueError("Choose at least one PDF or text file to process.")

    processor = AcademicPDFProcessor()
    new_chunks = []
    new_metadata = []
    created_paths = []
    try:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        for uploaded_file in files:
            original_name = Path(uploaded_file.name).name
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", original_name).strip("._")
            suffix = Path(safe_name).suffix.lower()
            if suffix not in {".pdf", ".txt"}:
                raise ValueError(f"Unsupported file type for '{original_name}'. Upload a PDF or TXT file.")

            content = bytes(uploaded_file.getbuffer())
            if not content:
                raise ValueError(f"'{safe_name}' is empty.")
            if suffix == ".pdf" and b"%PDF-" not in content[:1024]:
                raise ValueError(f"'{safe_name}' is not a valid PDF file.")

            content_hash = hashlib.sha256(content).hexdigest()[:12]
            save_path = UPLOADS_DIR / f"{content_hash}_{safe_name}"
            if not save_path.exists():
                save_path.write_bytes(content)
                created_paths.append(save_path)

            info = processor.process_file(str(save_path), safe_name)
            if not info["chunks"]:
                raise ValueError(f"No readable text was found in '{safe_name}'. Try a text-based PDF or TXT file.")
            info["original_filename"] = original_name
            new_chunks.extend(info["chunks"])
            new_metadata.append(info)

        existing_chunks = [] if replace else list(st.session_state.all_chunks)
        existing_metadata = [] if replace else list(st.session_state.doc_metadata)
        candidate_chunks = existing_chunks + new_chunks
        candidate_metadata = existing_metadata + new_metadata

        # Build the replacement index before changing active session state.
        retrieval_method = st.session_state.get("retrieval_method", "semantic")
        min_score_threshold = (
            st.session_state.get("semantic_min_score", 0.25)
            if retrieval_method == "semantic" else 0.05
        )
        candidate_rag = _new_rag_engine(retrieval_method, min_score_threshold)
        candidate_rag.build_index(candidate_chunks)
        for info in new_metadata:
            info["database_id"] = save_document_record(
                filename=info["source_doc"],
                file_path=info["file_path"],
                total_pages=info["total_pages"],
                chunk_count=info["total_chunks"],
                file_size=Path(info["file_path"]).stat().st_size,
            )

        st.session_state.all_chunks = candidate_chunks
        st.session_state.doc_metadata = candidate_metadata
        st.session_state.rag_engine = candidate_rag
        st.session_state.active_doc_ids = [d.get("doc_id") for d in candidate_metadata]
        st.session_state.current_answer = None
        st.session_state.user_question_input = ""
        st.session_state.question_editor_revision = st.session_state.get("question_editor_revision", 0) + 1
    except Exception:
        for path in created_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

# Header with Book Logo & Brand
st.markdown("""
<div class="sg-header">
    <div class="sg-header-left">
        <div class="sg-logo-icon">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1-2.5-2.5Z"></path>
                <path d="M6 6h10"></path>
                <path d="M6 10h10"></path>
                <path d="M6 14h6"></path>
            </svg>
        </div>
        <div>
            <div class="sg-header-title">StudyGenie</div>
            <div class="sg-header-subtitle">AI Academic Assistant</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar Controls
with st.sidebar:
    st.markdown("### Settings & Controls")
    st.radio(
        "Appearance", ["Light", "Dark"], horizontal=True,
        key="studygenie_appearance", on_change=save_theme_choice,
    )

    if st.session_state.get("main_navigation") != "Evaluate Answer":
        st.markdown("##### Retrieval")
        retrieval_labels = {
            "Semantic Search (local Sentence Transformer)": "semantic",
            "TF-IDF Keyword Search (local)": "tfidf",
        }
        selected_retrieval_label = st.selectbox(
            "Document Retrieval Method",
            options=list(retrieval_labels),
            index=0 if st.session_state.retrieval_method == "semantic" else 1,
            help="Semantic search uses a local Sentence Transformer model. TF-IDF is an independent keyword-search option.",
        )
        selected_retrieval_method = retrieval_labels[selected_retrieval_label]
        st.session_state.retrieval_method = selected_retrieval_method
        if selected_retrieval_method == "semantic":
            semantic_threshold = st.slider(
                "Minimum cosine similarity",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.semantic_min_score),
                step=0.05,
                help="Filters semantic results by cosine similarity. This score is not a probability.",
            )
            st.session_state.semantic_min_score = semantic_threshold
        else:
            semantic_threshold = 0.05

        _sync_rag_engine(selected_retrieval_method, semantic_threshold)
        retrieval_status = st.empty()
        retrieval_status.caption(f"Retrieval mode: {st.session_state.rag_engine.retrieval_mode}")
        if st.session_state.rag_engine.retrieval_error and st.session_state.all_chunks:
            st.warning(st.session_state.rag_engine.retrieval_error)
            if selected_retrieval_method == "semantic" and st.button(
                "Retry semantic indexing", use_container_width=True, key="retry_semantic_index"
            ):
                with st.spinner("Retrying local semantic indexing..."):
                    st.session_state.rag_engine.build_index(st.session_state.all_chunks)
                st.rerun()

        st.divider()

        st.markdown("##### Active Documents")
        if st.session_state.doc_metadata:
            doc_names = [d.get("source_doc", "Document") for d in st.session_state.doc_metadata]
            if len(doc_names) > 1:
                scope_options = ["All Selected Documents"] + doc_names
                selected_scope = st.selectbox(
                    "Filter retrieval to:",
                    options=scope_options,
                    index=0
                )
                if selected_scope == "All Selected Documents":
                    st.session_state.active_doc_ids = [d.get("doc_id") for d in st.session_state.doc_metadata]
                else:
                    st.session_state.active_doc_ids = [
                        d.get("doc_id") for d in st.session_state.doc_metadata
                        if d.get("source_doc") == selected_scope
                    ]
            else:
                st.session_state.active_doc_ids = [st.session_state.doc_metadata[0].get("doc_id")]
                st.caption(f"Active file: **{doc_names[0]}**")
        else:
            st.session_state.active_doc_ids = []
            st.caption("No document loaded.")

        if st.button("Clear Documents", use_container_width=True):
            st.session_state.all_chunks = []
            st.session_state.doc_metadata = []
            st.session_state.current_answer = None
            st.session_state.user_question_input = ""
            st.session_state.active_doc_ids = []
            st.session_state.question_editor_revision = st.session_state.get("question_editor_revision", 0) + 1
            if hasattr(st.session_state.rag_engine, "clear"):
                st.session_state.rag_engine.clear()
            else:
                st.session_state.rag_engine = AcademicRAGEngine()
            st.rerun()

# Main Navigation
active_section = st.radio(
    "Main navigation",
    ["Ask Questions", "Evaluate Answer", "Document Explorer", "History"],
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation",
)

# =========================================================================
# Main Content Sections
# =========================================================================
if active_section == "Ask Questions":
    # Welcome Hero Section
    st.markdown("""
    <div class="sg-welcome-card">
        <div class="sg-welcome-tag">Intelligent Academic Assistant</div>
        <h1 class="sg-welcome-heading">Your notes. Your questions. Clear answers.</h1>
        <p class="sg-welcome-desc">
            Upload your course notes, textbooks, or syllabus. Ask exam questions to receive syllabus-grounded answers calibrated to university mark rubrics (2M, 5M, 10M, 15M), verified architectural diagrams, and structured grading schemes.
        </p>
        <div class="sg-feature-strip">
            <span class="sg-feature-item">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
                PDF-Grounded Retrieval
            </span>
            <span class="sg-feature-item">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
                Answer depth follows the marks allotted
            </span>
            <span class="sg-feature-item">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
                Mermaid Diagram Generation
            </span>
            <span class="sg-feature-item">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
                SIT / VTU University Grading
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 1. PDF Upload Section (Dashed Border with Document Icon)
    with st.container():
        st.markdown("""
        <div class="sg-panel">
            <div class="sg-section-header">
                <div class="sg-icon-box sg-icon-blue">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                        <polyline points="14 2 14 8 20 8"></polyline>
                        <line x1="12" y1="18" x2="12" y2="12"></line>
                        <line x1="9" y1="15" x2="15" y2="15"></line>
                    </svg>
                </div>
                <div>
                    <div class="sg-section-title">Upload Course Material</div>
                    <div class="sg-section-subtitle">Drop your lecture notes, question banks, or textbook chapters in PDF format</div>
                </div>
            </div>
            <div class="sg-upload-dropzone">
        """, unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Upload course notes (PDF)",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        col_up1, col_up2 = st.columns([3, 1])
        with col_up1:
            replace_existing = st.checkbox(
                "Replace previously uploaded documents",
                value=True,
                help="When checked, previous notes are cleared when uploading new files."
            )
        with col_up2:
            if uploaded_files:
                if st.button("Process Document", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Extracting text, chunking, and building the document index..."):
                            process_uploaded_files(uploaded_files, replace=replace_existing)
                        st.success(f"Indexed {len(uploaded_files)} file(s) into {len(st.session_state.all_chunks)} chunks.")
                        if st.session_state.rag_engine.retrieval_error:
                            st.warning(st.session_state.rag_engine.retrieval_error)
                        st.rerun()
                    except (ValueError, OSError) as exc:
                        st.error(str(exc))
                    except Exception:
                        st.error("Document processing failed. Your previously indexed documents are still active; check the server log and try again.")

        # Uploaded status display
        if st.session_state.doc_metadata:
            doc_names = ", ".join([d.get("source_doc", "Document") for d in st.session_state.doc_metadata])
            total_p = sum([d.get("total_pages", 1) for d in st.session_state.doc_metadata])
            total_c = len(st.session_state.all_chunks)
            st.markdown(f"""
            <div class="sg-status-active">
                <div class="sg-status-left">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#16a34a" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
                    <div>
                        <div class="sg-status-title">{doc_names}</div>
                        <div class="sg-status-meta">{total_p} page(s) • {total_c} searchable chunks indexed</div>
                    </div>
                </div>
                <div class="sg-status-badge">RAG Ready</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="sg-status-idle">
                No document currently uploaded. Upload a PDF or TXT file above to begin.
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # 2. Spacious Question Section
    with st.container():
        st.markdown("""
        <div class="sg-panel">
            <div class="sg-section-header">
                <div class="sg-icon-box sg-icon-lavender">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="12" cy="12" r="10"></circle>
                        <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path>
                        <line x1="12" y1="17" x2="12.01" y2="17"></line>
                    </svg>
                </div>
                <div>
                    <div class="sg-section-title">Ask an Academic Question</div>
                    <div class="sg-section-subtitle">Type your question or pick directly from your document's question bank</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        col_m1, col_m2 = st.columns([1, 2])
        with col_m1:
            default_marks_idx = 2
            preset_target = st.session_state.get("target_marks_input", 10)
            if preset_target in [2, 5, 10, 15]:
                default_marks_idx = [2, 5, 10, 15].index(preset_target)

            target_marks = st.selectbox(
                "Marks Allotted:",
                options=[2, 5, 10, 15],
                index=default_marks_idx,
                format_func=lambda m: f"{m} Marks ({MARK_SCHEMES[m]['label'].split('(')[1].replace(')', '')})"
            )
        with col_m2:
            st.markdown(f"""
            <div class="sg-marks-info">
                <strong>Answer length guide:</strong> {answer_word_budget(target_marks)} words.
                The number of points depends on what the PDF supports.
            </div>
            """, unsafe_allow_html=True)

        editor_revision = st.session_state.get("question_editor_revision", 0)
        editor_value = question_editor(
            initial_question=st.session_state.user_question_input,
            vocabulary=question_vocabulary(),
            colors=PALETTES[appearance],
            appearance=appearance.lower(),
            draft_scope=f"{st.session_state.question_editor_scope}:{editor_revision}",
            key=f"question_editor_{editor_revision}",
            default=None,
        )
        if editor_value:
            st.session_state.user_question_input = editor_value["question"]
        user_question = st.session_state.user_question_input
        submission = editor_value.get("submission") if editor_value else None
        if submission and submission != st.session_state.get("last_question_submission"):
            st.session_state.last_question_submission = submission
            if not user_question.strip():
                st.warning("Please enter a question.")
            elif not st.session_state.all_chunks:
                st.warning("Please upload a PDF document first.")
            else:
                try:
                    with st.spinner(f"Retrieving context from notes and generating {target_marks}-mark answer..."):
                        top_k = 3 if target_marks == 2 else (5 if target_marks == 5 else 7)
                        active_ids = st.session_state.get("active_doc_ids")
                        wants_diagram = DiagramEngine.should_include_diagram(user_question, target_marks)
                        try:
                            retrieved_chunks = st.session_state.rag_engine.search(
                                user_question,
                                top_k=top_k,
                                active_doc_ids=active_ids,
                            )
                        except RetrievalError as error:
                            if not wants_diagram:
                                raise
                            st.warning(f"Text retrieval was unavailable. Checking the PDFs for a figure. {error}")
                            retrieved_chunks = []

                        generator_inst = AcademicAnswerGenerator()
                        result = generator_inst.generate_scheme_and_answer(
                            question=user_question,
                            marks=target_marks,
                            context_chunks=retrieved_chunks,
                            generate_diagram=False,
                            document_chunks=st.session_state.all_chunks,
                        )
                        documents = st.session_state.doc_metadata
                        active_pdf_ids = {
                            document["doc_id"] for document in documents
                            if document["doc_id"] in (active_ids or [])
                            and Path(document["file_path"]).suffix.lower() == ".pdf"
                        }
                        figure_chunks = retrieved_chunks + (result.get("sources") or [])
                        references = extract_figure_references(user_question, figure_chunks, active_pdf_ids)
                        result["figure_references"] = references
                        if not DiagramEngine.excludes_diagram(user_question):
                            section_references = find_section_figure_references(
                                user_question, st.session_state.all_chunks, active_pdf_ids,
                            )
                            if section_references:
                                section_keys = {(reference.doc_id, reference.number) for reference in section_references}
                                result["figure_references"] = section_references + [
                                    reference for reference in references
                                    if (reference.doc_id, reference.number) not in section_keys
                                ]
                            selected = section_references[0] if section_references else select_figure_reference(
                                user_question, references, wants_diagram=wants_diagram,
                                answer_text=result["answer_markdown"],
                            )
                            explicit = FIGURE.search(user_question)
                            lookup_label = selected.label if selected else explicit[0] if explicit else ""
                            lookup_ids = {selected.doc_id} if selected else active_pdf_ids
                            result["diagram_reference"] = lookup_label
                            result["diagram_requested"] = wants_diagram or bool(lookup_label)
                            try:
                                if result["diagram_requested"]:
                                    result["pdf_figure"] = find_pdf_figure(
                                        user_question, documents, lookup_ids, figure_chunks,
                                        reference_label=lookup_label,
                                    )
                            except (RuntimeError, ValueError, OSError):
                                result["diagram_lookup_failed"] = True

                    st.session_state.pop("fallback_diagram_type", None)
                    st.session_state.current_answer = result
                    try:
                        primary_doc_id = (
                            st.session_state.doc_metadata[0].get("database_id")
                            if st.session_state.doc_metadata else None
                        )
                        save_generated_answer(
                            doc_id=primary_doc_id,
                            question=user_question,
                            marks=target_marks,
                            answer_text=result["answer_markdown"],
                            scheme_dict=result["scheme"],
                            diagram_code=result.get("diagram_code", ""),
                            sources=result.get("sources", [])
                        )
                    except Exception:
                        st.warning("The answer was generated, but it could not be saved to answer history.")
                except RetrievalError as exc:
                    retrieval_status.caption(f"Retrieval mode: {st.session_state.rag_engine.retrieval_mode}")
                    st.error(str(exc))
                except Exception:
                    st.error("Answer generation failed. Check that the document has been processed, then try again.")

        st.markdown('</div>', unsafe_allow_html=True)

    # 3. Generated Answer Section (Subtle Tinted Background, Well-Spaced)
    if st.session_state.current_answer:
        ans_data = st.session_state.current_answer
        st.markdown('<div class="sg-answer-panel">', unsafe_allow_html=True)
        
        if ans_data.get("answer_markdown") == NOT_ENOUGH_INFO_MSG:
            st.warning("The uploaded PDF does not contain enough relevant information to answer this question.")
            if not ans_data.get("diagram_code") and not ans_data.get("pdf_figure"):
                st.info("Check your question and the selected PDF for relevant content.")
            render_answer_diagram(ans_data)
        else:
            # Header Bar
            st.markdown(f"""
            <div class="sg-answer-bar">
                <div>
                    <div class="sg-answer-heading">Answer & Marking Scheme</div>
                    <div class="sg-answer-sub">Question: {ans_data['question']}</div>
                </div>
                <div class="sg-answer-tags">
                    <span class="sg-tag sg-tag-blue">{ans_data['marks']} Marks Standard</span>
                    <span class="sg-tag sg-tag-lavender">{ans_data.get('generated_points_count', 0)} Points Included</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if ans_data.get("pdf_figure"):
                render_answer_diagram(ans_data)

            st.markdown(ans_data["answer_markdown"])

            if not ans_data.get("pdf_figure"):
                render_answer_diagram(ans_data)

            # Marking Scheme Table
            st.divider()
            st.markdown(f"#### Evaluation Marking Scheme ({ans_data['marks']} Marks)")
            scheme_obj = ans_data.get("scheme", {})
            components_list = scheme_obj.get("components", [])
            if components_list:
                scheme_md = "| Criterion / Component | Weightage |\n| --- | ---: |\n"
                for component in components_list:
                    criterion = str(component.get("component", "Criterion")).replace("|", "/")
                    weightage = f"{component.get('marks')} Marks"
                    scheme_md += f"| {criterion} | {weightage} |\n"
                st.markdown(scheme_md)

            # Examiner Tips
            if ans_data.get("tips_for_full_marks"):
                with st.expander("Examiner Tips for Scoring Full Marks"):
                    for tip in ans_data["tips_for_full_marks"]:
                        st.markdown(f"- {tip}")

            # Verified Citations
            if ans_data.get("sources"):
                with st.expander(f"Verified Citations from PDF ({len(ans_data['sources'])} chunks)"):
                    for src in ans_data["sources"]:
                        st.markdown(f"""
                        <div class="sg-source-item">
                            <strong>{src.get('source_doc', 'Document')}</strong> — Page {src.get('page', 1)} &nbsp;|&nbsp; {('Cosine similarity' if src.get('score_kind') == 'cosine_similarity' else ('TF-IDF cosine score' if src.get('score_kind') == 'tfidf_cosine_similarity' else 'Similarity score'))}: <code>{src.get('score', 'n/a')}</code><br/>
                            <span class="sg-citation-text">"{src.get('text', '')[:220]}..."</span>
                        </div>
                        """, unsafe_allow_html=True)

            # Download Action
            figure = ans_data.get("pdf_figure")
            diagram_code = ans_data.get("diagram_code")
            diagram_report = ""
            if figure:
                figure_ref = f", Figure {figure.number}" if figure.number else ""
                diagram_report = f"\n### ORIGINAL PDF FIGURE\n{figure.source}, page {figure.page}{figure_ref}\n\n{figure.explanation}\n"
            elif diagram_code:
                source = ans_data.get("diagram_source") or {}
                source_note = f"\nSource: {source['source_doc']}, page {source['page']}\n" if source.get("source_doc") and source.get("page") else ""
                diagram_report = f"\n### AI-GENERATED DIAGRAM\n{source_note}\n```mermaid\n{diagram_code}\n```\n"
            elif ans_data.get("diagram_requested") and not ans_data.get("diagram_lookup_failed"):
                diagram_report = "\nNo suitable original figure was found in the active uploaded PDFs.\n"
            download_content = f"""# {PROJECT_INFO['title']}
## Question: {ans_data['question']} ({ans_data['marks']} Marks)

---
### EVALUATION SCHEME
{json.dumps(ans_data.get('scheme', {}), indent=2)}

---
### MODEL ANSWER
{ans_data['answer_markdown']}
{diagram_report}
"""
            st.write("")
            st.download_button(
                label="Download Answer Sheet (Markdown)",
                data=download_content,
                file_name=f"Answer_{ans_data['marks']}M.md",
                mime="text/markdown"
            )

        if "figure_references" in ans_data:
            render_figure_references(ans_data["figure_references"])

        st.markdown('</div>', unsafe_allow_html=True)


# =========================================================================
# Student Answer Evaluator
# =========================================================================
elif active_section == "Evaluate Answer":
    st.markdown('<div class="sg-panel">', unsafe_allow_html=True)
    st.markdown("""
    <div class="sg-section-header">
        <div class="sg-icon-box sg-icon-lavender">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 20h9"></path>
                <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path>
            </svg>
        </div>
        <div>
            <div class="sg-section-title">Student Answer Evaluator & Grading</div>
            <div class="sg-section-subtitle">Grade student scripts using an uploaded answer and marking scheme</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("Upload and confirm the answer scheme and student script here. Course PDFs are used for Ask Questions.")
    confirmed_scheme = render_scheme_upload()
    scheme_revision = st.session_state.get("confirmed_scheme_revision", 0)
    confirmed_answers = render_student_script_upload()
    script_revision = st.session_state.get("student_script_revision", 0)
    uploads_ready = bool(confirmed_scheme and confirmed_answers)
    if not uploads_ready:
        st.info("Confirm both the marking scheme and student answers to start grading.")

    with st.container():
        paper_data = []
        if uploads_ready:
            question_numbers = [entry["number"] for entry in confirmed_scheme]
            scheme_keys = {question_key(number) for number in question_numbers}
            matching = [number for number in question_numbers if question_key(number) in confirmed_answers]
            if matching:
                status_chip("Matched", "success", f"{len(matching)} of {len(question_numbers)} scheme questions by number.")
                if len(matching) < len(question_numbers):
                    st.caption("Selected questions without answer text are graded as unanswered.")
            else:
                st.warning("The confirmed script has no answers matching the scheme. Check the question numbers in the previews.")
            unmatched = confirmed_answers.keys() - scheme_keys
            if unmatched:
                labels = ", ".join(confirmed_answers[key]["number"] for key in sorted(unmatched))
                status_chip("Unmatched", "danger", f"No scheme question matches {labels}. Check the numbers in the preview.")

            if matching:
                selected_numbers = st.multiselect(
                    "Questions to grade", question_numbers,
                    default=question_numbers,
                    key=f"paper_scheme_questions_{scheme_revision}_{script_revision}",
                )
                for entry in confirmed_scheme:
                    if entry["number"] not in selected_numbers:
                        continue
                    uploaded_answer = confirmed_answers.get(question_key(entry["number"]), {})
                    paper_data.append({**entry, "student_answer": uploaded_answer.get("answer", "")})

        if st.button(
            "Evaluate Answer Script", type="primary", use_container_width=True,
            disabled=not paper_data,
            help="Grade the selected questions using the confirmed marking scheme and student script.",
        ):
            with st.spinner("Evaluating all questions..."):
                evaluator = StudentAnswerEvaluator()
                paper_result = evaluator.evaluate_paper(paper_data)
                st.session_state.current_paper_evaluation = paper_result

        # Display Paper Evaluation Results
        if uploads_ready and st.session_state.get("current_paper_evaluation"):
            pres = st.session_state.current_paper_evaluation
            st.divider()

            st.markdown(f"""
            <div class="sg-scorecard">
                <div class="sg-score-title">Total Score: {pres['total_marks_obtained']} / {pres['total_maximum_marks']} Marks ({pres['percentage']}%)</div>
                <div class="sg-score-meta">
                    Overall Grade: <strong>{pres['grade']}</strong> &nbsp;|&nbsp; Status: <strong>{pres['classification']}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("##### Examination Summary")
            summary_table_rows = []
            for eq in pres["question_evaluations"]:
                summary_table_rows.append({
                    "Question #": eq.get("question_label", f"Q{eq['question_number']}"),
                    "Question": eq["question"][:55] + ("..." if len(eq["question"]) > 55 else ""),
                    "Max Marks": f"{eq['target_marks']} M",
                    "Marking Criteria": len(eq.get("component_evaluations", [])),
                    "Awarded": f"{eq['marks_awarded']} M",
                    "Percentage": f"{eq['percentage']}%",
                    "Status": eq["status"]
                })
            st.table(summary_table_rows)

            with st.expander("Detailed Question-Wise Breakdown", expanded=False):
                for eq in pres["question_evaluations"]:
                    st.markdown(eq["report_markdown"])
                    st.divider()

            st.download_button(
                label="Download Examination Grade Sheet (Markdown)",
                data=pres["summary_report_markdown"],
                file_name=f"Examination_Grade_Sheet_{pres['total_marks_obtained']}_of_{pres['total_maximum_marks']}M.md",
                mime="text/markdown",
                key="dl_paper_eval_md"
            )

        if paper_data:
            with st.expander("Preview selected questions and answers"):
                for entry in paper_data:
                    st.write(f"Question {entry['number']} · {entry['target_marks']:g} marks")
                    st.text(entry["question"])
                    st.text(entry["student_answer"] or "Unanswered")

    with st.expander("Single Question Grading"):
        if uploads_ready:
            selection = st.selectbox(
                "Question from confirmed scheme",
                options=range(len(confirmed_scheme)),
                format_func=lambda index: (
                    f"{confirmed_scheme[index]['number']} — {confirmed_scheme[index]['question']}"
                ),
                key=f"single_scheme_question_{scheme_revision}",
            )
            selected_entry = confirmed_scheme[selection]
            eval_q = selected_entry["question"]
            eval_marks = selected_entry["target_marks"]
            st.caption(f"Grading with the confirmed scheme · {eval_marks:g} marks")

            uploaded_answer = confirmed_answers.get(question_key(selected_entry["number"]))
            if uploaded_answer:
                st.text_area(
                    "Confirmed student answer",
                    value=uploaded_answer["answer"],
                    disabled=True,
                    key=f"single_confirmed_answer_{scheme_revision}_{script_revision}_{selection}",
                )
            else:
                st.warning(f"The confirmed script has no answer for question {selected_entry['number']}.")

            col_run1, col_run2 = st.columns([2, 1])
            with col_run1:
                eval_button = st.button(
                    "Evaluate Answer", type="primary", use_container_width=True,
                    disabled=not uploaded_answer,
                )
            with col_run2:
                if st.button("Reset Evaluation", use_container_width=True):
                    st.session_state.current_evaluation = None
                    st.rerun()

            if eval_button and uploaded_answer:
                student_text = uploaded_answer["answer"]
                with st.spinner("Evaluating response against the confirmed marking scheme..."):
                    eval_res = StudentAnswerEvaluator().evaluate_answer(
                        question=eval_q,
                        target_marks=eval_marks,
                        student_answer=student_text,
                        scheme=selected_entry["scheme"],
                        model_answer=selected_entry["model_answer"],
                    )
                    st.session_state.current_evaluation = eval_res
                    save_evaluation(
                        answer_id=None,
                        question=eval_q,
                        target_marks=eval_marks,
                        marks_awarded=eval_res["marks_awarded"],
                        student_answer=student_text,
                        feedback=eval_res,
                    )

    # Render Evaluation Results
    if uploads_ready and (st.session_state.current_evaluation or {}).get("confirmed_scheme_used"):
        ev = st.session_state.current_evaluation
        st.divider()

        st.subheader("Single Question Result")
        st.caption("Graded with the confirmed uploaded scheme.")
        with st.expander("Confirmed model answer"):
            st.text(ev["model_answer"])

        status_text = "Pass" if ev.get("status") == "Pass" else "Re-attempt Recommended"
        st.markdown(f"""
        <div class="sg-scorecard">
            <div class="sg-score-title">Score: {ev['marks_awarded']} / {ev['target_marks']} Marks ({ev['percentage']}%)</div>
            <div class="sg-score-meta">
                University Grade: <strong>{ev['grade']}</strong> &nbsp;|&nbsp; Status: <strong>{status_text}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Marks Awarded", f"{ev['marks_awarded']} / {ev['target_marks']} M")
        col_m2.metric("Score Percentage", f"{ev['percentage']}%")
        col_m3.metric("University Grade", ev['grade'].split("(")[0].strip())
        col_m4.metric("Marking Criteria", len(ev.get("component_evaluations", [])))

        # Rubric Criteria Classification
        st.markdown("##### Criteria Classification")
        col_crit1, col_crit2 = st.columns(2)
        with col_crit1:
            st.markdown("**Criteria Satisfied:**")
            if ev.get("criteria_satisfied"):
                for s in ev["criteria_satisfied"]:
                    st.markdown(f"- {s}")
            else:
                st.caption("No criteria fully satisfied.")

            st.markdown("**Missing Criteria:**")
            if ev.get("criteria_missing"):
                for m in ev["criteria_missing"]:
                    st.markdown(f"- {m}")
            else:
                st.caption("No mandatory criteria omitted.")

        with col_crit2:
            st.markdown("**Partially Satisfied Criteria:**")
            if ev.get("criteria_partially_satisfied"):
                for p in ev["criteria_partially_satisfied"]:
                    st.markdown(f"- {p}")
            else:
                st.caption("None.")

            st.markdown("**Incorrect Statements / Misconceptions:**")
            if ev.get("incorrect_statements"):
                for inc in ev["incorrect_statements"]:
                    if "None detected" in inc:
                        st.caption(inc)
                    else:
                        st.markdown(f"<div style='background:#fef2f2;border:1px solid #fecaca;padding:6px 10px;margin-bottom:6px;border-radius:4px;color:#991b1b;font-size:13px;'>{inc}</div>", unsafe_allow_html=True)
            else:
                st.caption("None detected.")

        st.divider()

        # Rubric Breakdown Table
        st.markdown(f"##### Rubric Breakdown ({ev.get('target_marks', eval_marks)} Marks)")
        comp_evals = ev.get("component_evaluations", [])
        if comp_evals:
            breakdown_table = []
            for item in comp_evals:
                breakdown_table.append({
                    "Criterion": item.get("criterion"),
                    "Allocated": f"{item.get('allocated_marks')} M",
                    "Awarded": f"{item.get('marks_awarded')} M",
                    "Status": item.get("status"),
                    "Remarks": item.get("comments")
                })
            st.table(breakdown_table)

        # Feedback
        st.markdown("##### Examiner Feedback")
        st.info(ev.get("examiner_feedback", "Ensure core technical definitions and diagrams are included."))

        # Human Review & Score Adjustment
        with st.expander("Score Override (Examiner Review)"):
            st.caption("Adjust score with recorded rationale for university records.")
            col_ov1, col_ov2 = st.columns(2)
            with col_ov1:
                adj_score = st.number_input(
                    f"Adjusted Marks (Max: {ev['target_marks']}):",
                    min_value=0.0,
                    max_value=float(ev['target_marks']),
                    value=float(ev['marks_awarded']),
                    step=0.5,
                    key="adj_score_input"
                )
                reviewer = st.text_input("Reviewer Name:", value="Examiner", key="reviewer_name_input")
            with col_ov2:
                override_reason = st.text_area(
                    "Override Reason:",
                    placeholder="e.g., Awarded discretionary credit for valid steps.",
                    key="override_reason_input"
                )
                if st.button("Apply Score Override"):
                    if not override_reason.strip():
                        st.warning("Please enter a reason for the override.")
                    else:
                        evaluator = StudentAnswerEvaluator()
                        updated_ev = evaluator.apply_human_override(
                            ev,
                            adjusted_marks=adj_score,
                            override_reason=override_reason,
                            reviewer_name=reviewer
                        )
                        st.session_state.current_evaluation = updated_ev
                        st.success(f"Score updated to {adj_score}/{ev['target_marks']} Marks.")
                        st.rerun()

        st.write("")
        st.download_button(
            label="Download Grading Report (Markdown)",
            data=ev.get("report_markdown", ""),
            file_name=f"Grading_Report_{ev.get('target_marks')}M.md",
            mime="text/markdown",
            key="dl_single_eval_md"
        )

    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================================
# Document Explorer & Chunk Search
# =========================================================================
elif active_section == "Document Explorer":
    st.markdown('<div class="sg-panel">', unsafe_allow_html=True)
    st.markdown("""
    <div class="sg-section-header">
        <div class="sg-icon-box sg-icon-blue">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="11" cy="11" r="8"></circle>
                <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
            </svg>
        </div>
        <div>
            <div class="sg-section-title">Document Explorer & RAG Knowledge Base</div>
            <div class="sg-section-subtitle">Inspect extracted pages, raw text, and indexed passages used by the selected retrieval method</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.doc_metadata:
        st.info("No documents indexed yet.")
    else:
        for doc in st.session_state.doc_metadata:
            with st.expander(f"{doc['source_doc']} ({doc['total_pages']} Pages, {doc['total_chunks']} Chunks)", expanded=True):
                st.caption(f"Location: `{doc['file_path']}`")
                
                page_sel = st.selectbox(
                    f"Select Page ({doc['source_doc']}):",
                    options=[p["page_number"] for p in doc["pages"]],
                    key=f"page_sel_{doc['source_doc']}"
                )
                
                selected_page_text = next((p["text"] for p in doc["pages"] if p["page_number"] == page_sel), "")
                
                p_words = len(selected_page_text.split())
                p_chars = len(selected_page_text)
                
                col_p1, col_p2 = st.columns(2)
                col_p1.metric("Words", p_words)
                col_p2.metric("Characters", p_chars)
                
                st.text_area("Extracted Plain Text:", value=selected_page_text, height=140, disabled=True, key=f"raw_{doc['source_doc']}_{page_sel}")

        st.divider()
        st.markdown("##### Retrieval Tester")
        search_query = st.text_input("Enter search query to test similarity retrieval:")
        if search_query:
            try:
                results = st.session_state.rag_engine.search(
                    search_query, 
                    top_k=5,
                    active_doc_ids=st.session_state.get("active_doc_ids")
                )
            except RetrievalError as exc:
                st.error(str(exc))
            else:
                score_label = (
                    "Cosine similarity" if st.session_state.rag_engine.retrieval_method == "semantic"
                    else "TF-IDF cosine score"
                )
                if not results:
                    st.info("No passages met the selected similarity threshold in the active document.")
                for r in results:
                    st.markdown(f"""
                    <div class="sg-source-item">
                        <strong>Rank #{r['rank']}</strong> &nbsp;|&nbsp;
                        {score_label}: <code>{r['score']}</code> &nbsp;|&nbsp; Page {r['page']} ({r['source_doc']})<br/>
                        <div class="sg-citation-text" style="margin-top: 4px;">{r['text']}</div>
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================================
# History & Records
# =========================================================================
elif active_section == "History":
    st.markdown('<div class="sg-panel">', unsafe_allow_html=True)
    st.markdown("""
    <div class="sg-section-header">
        <div class="sg-icon-box sg-icon-lavender">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"></circle>
                <polyline points="12 6 12 12 16 14"></polyline>
            </svg>
        </div>
        <div>
            <div class="sg-section-title">History & Saved Records</div>
            <div class="sg-section-subtitle">Local database log of generated answers, marking schemes, and student grading sessions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        st.markdown("##### Recent Generated Answers")
        recent_ans = list_recent_answers(limit=8)
        if not recent_ans:
            st.caption("No answers generated yet.")
        else:
            for item in recent_ans:
                with st.expander(f"[{item['marks']}M] {item['question'][:45]}..."):
                    st.caption(f"Date: {item['created_at']}")
                    st.markdown(item["answer_text"][:250] + "...")
    
    with col_h2:
        st.markdown("##### Recent Student Evaluations")
        recent_evs = list_recent_evaluations(limit=8)
        if not recent_evs:
            st.caption("No student evaluations recorded yet.")
        else:
            for ev_item in recent_evs:
                with st.expander(f"Score: {ev_item['marks_awarded']}/{ev_item['target_marks']} — {ev_item['question'][:35]}..."):
                    st.caption(f"Excerpt: {ev_item['student_answer'][:100]}...")
                    feedback_obj = ev_item.get("feedback", {})
                    st.caption(f"Grade: {feedback_obj.get('grade', 'N/A')}")

    st.markdown('</div>', unsafe_allow_html=True)
