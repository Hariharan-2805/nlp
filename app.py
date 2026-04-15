"""
===================================================================
  TokenVis — Transformer Token & Embedding Visualization Tool
===================================================================
Author  : NLP Visualization Suite
Purpose : Interactive analysis of tokenization and embeddings from
          HuggingFace transformer models via a Streamlit UI.
===================================================================
"""

import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

from tokenizer_utils import tokenize_text, display_tokenization
from embedding_utils import load_model, extract_embeddings, compute_cls_embedding
from viz_utils import reduce_dimensions, build_embedding_figure, save_figure_as_image
from ui_components import (
    render_sidebar,
    render_token_table,
    render_embedding_info,
    render_similarity_matrix,
)

# ─────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TokenVis · Transformer Visualizer",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# Inject custom CSS for premium dark UI
# ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Google Font ─────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Root palette ────────────────────────────────────── */
    :root {
        --bg-primary:   #0d0f1a;
        --bg-card:      #13162a;
        --bg-glass:     rgba(255,255,255,0.04);
        --accent-1:     #7c6aff;
        --accent-2:     #4facfe;
        --accent-3:     #f77062;
        --text-primary: #e8eaf6;
        --text-muted:   #7886a8;
        --border:       rgba(124,106,255,0.18);
        --radius:       14px;
    }

    /* ── Global overrides ────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: var(--bg-primary) !important;
        color: var(--text-primary) !important;
    }

    /* Streamlit app background */
    .stApp { background: var(--bg-primary); }

    /* Main block container */
    .block-container { padding-top: 1.5rem !important; }

    /* ── Header gradient bar ─────────────────────────────── */
    .tv-header {
        background: linear-gradient(135deg, #1a1a3e 0%, #0d0f1a 100%);
        border-bottom: 1px solid var(--border);
        padding: 1.4rem 2rem 1rem;
        border-radius: var(--radius);
        margin-bottom: 1.6rem;
    }
    .tv-header h1 {
        font-size: 2rem;
        background: linear-gradient(90deg, var(--accent-1), var(--accent-2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .tv-header p { color: var(--text-muted); margin: 0.3rem 0 0; font-size: 0.9rem; }

    /* ── Glass card ──────────────────────────────────────── */
    .tv-card {
        background: var(--bg-glass);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(12px);
    }
    .tv-card-title {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: var(--accent-1);
        margin-bottom: 0.7rem;
    }

    /* ── Badge chips ─────────────────────────────────────── */
    .tv-badge {
        display: inline-block;
        background: rgba(124,106,255,0.15);
        border: 1px solid rgba(124,106,255,0.35);
        color: var(--accent-1);
        border-radius: 100px;
        padding: 2px 10px;
        font-size: 0.76rem;
        font-weight: 500;
        margin: 2px 3px;
        font-family: 'JetBrains Mono', monospace;
    }
    .tv-badge.green  { background:rgba(79,172,254,.12); border-color:rgba(79,172,254,.3); color:var(--accent-2); }
    .tv-badge.red    { background:rgba(247,112,98,.12);  border-color:rgba(247,112,98,.3);  color:var(--accent-3); }

    /* ── Stat boxes ──────────────────────────────────────── */
    .tv-stat { text-align: center; }
    .tv-stat .num {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, var(--accent-1), var(--accent-2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
    }
    .tv-stat .label { font-size:0.72rem; color:var(--text-muted); margin-top:4px; letter-spacing:1px; text-transform:uppercase; }

    /* ── Sidebar polish ──────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: #0b0d1c !important;
        border-right: 1px solid var(--border);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent-1), var(--accent-2)) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        letter-spacing: 0.4px !important;
        transition: opacity .2s ease;
    }
    .stButton > button:hover { opacity: 0.88; }

    /* Tabs */
    .stTabs [role="tab"]           { color: var(--text-muted) !important; font-size: 0.85rem; }
    .stTabs [aria-selected="true"] { color: var(--accent-1) !important; border-bottom-color: var(--accent-1) !important; }

    /* Dataframe / table */
    [data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

    /* Divider */
    hr { border-color: var(--border) !important; }

    /* Monospace spans */
    code { color: var(--accent-2) !important; background: rgba(79,172,254,.1) !important; border-radius:4px; padding:1px 5px; }

    /* Expander */
    .st-expander { background: var(--bg-glass) !important; border: 1px solid var(--border) !important; border-radius: var(--radius) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────
if "texts"        not in st.session_state: st.session_state.texts        = ["The quick brown fox", "AI is transforming the world"]
if "results"      not in st.session_state: st.session_state.results      = []
if "model_name"   not in st.session_state: st.session_state.model_name   = "bert-base-uncased"
if "model_loaded" not in st.session_state: st.session_state.model_loaded = False
if "tokenizer"    not in st.session_state: st.session_state.tokenizer    = None
if "model"        not in st.session_state: st.session_state.model        = None

# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
model_choice, dim_method = render_sidebar()

# ─────────────────────────────────────────────────────────────────
# App header
# ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="tv-header">
        <h1>🔮 TokenVis</h1>
        <p>Interactive Transformer Token &amp; Embedding Visualization · HuggingFace + PyTorch</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────
if model_choice != st.session_state.model_name or not st.session_state.model_loaded:
    with st.spinner(f"⏳ Loading **{model_choice}** — this may take a moment on first run…"):
        tokenizer, model = load_model(model_choice)
        st.session_state.tokenizer    = tokenizer
        st.session_state.model        = model
        st.session_state.model_name   = model_choice
        st.session_state.model_loaded = True
    st.success(f"✅ Model `{model_choice}` loaded successfully.")

tokenizer = st.session_state.tokenizer
model     = st.session_state.model

# ─────────────────────────────────────────────────────────────────
# Input section
# ─────────────────────────────────────────────────────────────────
st.markdown("<div class='tv-card'><div class='tv-card-title'>📝 Input Texts</div>", unsafe_allow_html=True)

num_inputs = st.number_input("Number of inputs", min_value=1, max_value=6, value=len(st.session_state.texts), step=1, key="num_inputs")

# Adjust list length
while len(st.session_state.texts) < num_inputs:
    st.session_state.texts.append("")
st.session_state.texts = st.session_state.texts[:num_inputs]

texts = []
cols = st.columns(min(int(num_inputs), 2))
for i in range(int(num_inputs)):
    col = cols[i % 2]
    with col:
        val = st.text_area(
            f"Input {i+1}",
            value=st.session_state.texts[i],
            height=90,
            key=f"text_input_{i}",
            placeholder="Enter a word, sentence, or paragraph…",
        )
        texts.append(val.strip())

st.session_state.texts = texts
st.markdown("</div>", unsafe_allow_html=True)

analyze_btn = st.button("🚀 Analyze", use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────────────────────────
if analyze_btn:
    valid_texts = [t for t in texts if t]
    if not valid_texts:
        st.error("Please enter at least one non-empty text.")
    else:
        results = []
        with st.spinner("🔄 Tokenizing and extracting embeddings…"):
            for text in valid_texts:
                tok_data   = tokenize_text(tokenizer, text)
                emb_data   = extract_embeddings(model, tok_data["encoded"])
                cls_emb    = compute_cls_embedding(emb_data["last_hidden_state"])
                results.append({
                    "text":              text,
                    "tok_data":          tok_data,
                    "emb_data":          emb_data,
                    "cls_embedding":     cls_emb,
                })
        st.session_state.results = results

# ─────────────────────────────────────────────────────────────────
# Results display
# ─────────────────────────────────────────────────────────────────
if st.session_state.results:
    results = st.session_state.results

    tab_tokens, tab_embeddings, tab_viz, tab_compare = st.tabs(
        ["🔤 Tokenization", "📊 Embeddings", "🌐 Visualization", "🔁 Comparison"]
    )

    # ── Tab 1 : Tokenization ─────────────────────────────────────
    with tab_tokens:
        for idx, r in enumerate(results):
            color_label = ["purple", "blue", "red", "green", "orange", "pink"][idx % 6]
            with st.expander(f"Input {idx+1} · \"{r['text'][:60]}{'…' if len(r['text'])>60 else ''}\"", expanded=(idx == 0)):
                render_token_table(r["tok_data"], idx)

    # ── Tab 2 : Embedding info ────────────────────────────────────
    with tab_embeddings:
        for idx, r in enumerate(results):
            with st.expander(f"Input {idx+1} · \"{r['text'][:60]}{'…' if len(r['text'])>60 else ''}\"", expanded=(idx == 0)):
                render_embedding_info(r["emb_data"], r["cls_embedding"], r["tok_data"])

    # ── Tab 3 : Visualization ─────────────────────────────────────
    with tab_viz:
        st.markdown("<div class='tv-card-title'>Dimension Reduction & Embedding Plot</div>", unsafe_allow_html=True)

        # Gather all token embeddings across all inputs
        all_token_vecs   = []
        all_token_labels = []
        all_sentence_ids = []

        for idx, r in enumerate(results):
            lhs    = r["emb_data"]["last_hidden_state"]          # (seq_len, 768)
            tokens = r["tok_data"]["tokens"]
            for t_idx, (vec, tok) in enumerate(zip(lhs, tokens)):
                all_token_vecs.append(vec)
                all_token_labels.append(tok)
                all_sentence_ids.append(idx)

        if len(all_token_vecs) >= 2:
            matrix = np.array(all_token_vecs)          # (N, hidden_size)
            coords = reduce_dimensions(matrix, method=dim_method)

            fig = build_embedding_figure(
                coords, all_token_labels, all_sentence_ids,
                title=f"{dim_method} of Token Embeddings  |  Model: {model_choice}",
                text_labels=[f"Input {i+1}" for i in range(len(results))],
            )
            st.plotly_chart(fig, use_container_width=True)

            # Save image
            c1, c2 = st.columns([1, 4])
            with c1:
                if st.button("💾 Save Plot"):
                    path = save_figure_as_image(fig)
                    st.success(f"Saved → `{path}`")
        else:
            st.info("Need at least 2 tokens across all inputs to plot.")

    # ── Tab 4 : Comparison ───────────────────────────────────────
    with tab_compare:
        st.markdown("<div class='tv-card-title'>CLS Embedding Cosine Similarity Matrix</div>", unsafe_allow_html=True)

        if len(results) >= 2:
            render_similarity_matrix(results)
        else:
            st.info("Add at least 2 inputs to see a comparison.")

        st.divider()

        # Per-token similarity between first two inputs
        if len(results) >= 2:
            st.markdown("<div class='tv-card-title'>Token-Level Similarity (Input 1 vs Input 2)</div>", unsafe_allow_html=True)
            lhs_a = np.array(results[0]["emb_data"]["last_hidden_state"])
            lhs_b = np.array(results[1]["emb_data"]["last_hidden_state"])

            # Compare CLS only (shape-agnostic)
            sim_cls = cosine_similarity(
                results[0]["cls_embedding"].reshape(1, -1),
                results[1]["cls_embedding"].reshape(1, -1)
            )[0][0]

            st.metric("CLS Token Cosine Similarity", f"{sim_cls:.4f}", help="1.0 = identical direction, 0 = orthogonal, -1 = opposite")

            # Full pairwise token sim heatmap
            sim_matrix = cosine_similarity(lhs_a, lhs_b)
            tok_a = results[0]["tok_data"]["tokens"]
            tok_b = results[1]["tok_data"]["tokens"]

            heat_fig = px.imshow(
                sim_matrix,
                x=tok_b, y=tok_a,
                color_continuous_scale="viridis",
                title="Pairwise Token Cosine Similarity (Input 1 rows × Input 2 cols)",
                labels=dict(color="Cosine Sim"),
                aspect="auto",
            )
            heat_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e8eaf6", family="Inter"),
                title_font_size=14,
            )
            st.plotly_chart(heat_fig, use_container_width=True)

else:
    st.markdown(
        """
        <div class="tv-card" style="text-align:center; padding:2.5rem 1rem;">
            <div style="font-size:3rem;">🔮</div>
            <h3 style="margin:.5rem 0 .3rem; color:#7c6aff;">Ready to Analyze</h3>
            <p style="color:#7886a8; font-size:.88rem;">
                Enter your text(s) above and click <strong>Analyze</strong> to explore
                tokenization and embeddings in real-time.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center;color:#7886a8;font-size:.78rem;'>"
    "TokenVis · Built with Streamlit · PyTorch · HuggingFace Transformers"
    "</p>",
    unsafe_allow_html=True,
)
