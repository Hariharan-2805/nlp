"""
ui_components.py
────────────────
Reusable Streamlit UI components for the TokenVis application.

Exported functions
------------------
render_sidebar()             -> (model_name, dim_method)
render_token_table(tok_data, idx)
render_embedding_info(emb_data, cls_emb, tok_data)
render_similarity_matrix(results)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from embedding_utils import SUPPORTED_MODELS


# Colour per sentence index (matches viz_utils._PALETTE)
_COLORS = ["#7c6aff", "#4facfe", "#f77062", "#43e97b", "#f9d423", "#fa8231"]


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────

def render_sidebar() -> tuple[str, str]:
    """
    Draw the sidebar with model + visualisation controls.

    Returns
    -------
    model_name : str   selected HuggingFace model identifier
    dim_method : str   'PCA' or 't-SNE'
    """
    with st.sidebar:
        # ── Logo / title ──────────────────────────────────────────
        st.markdown(
            """
            <div style="padding:.8rem 0 .4rem; border-bottom:1px solid rgba(124,106,255,.2); margin-bottom:1rem;">
                <div style="font-size:1.5rem;">🔮</div>
                <div style="font-size:1.1rem; font-weight:700; color:#7c6aff; letter-spacing:-.3px;">TokenVis</div>
                <div style="font-size:.72rem; color:#7886a8;">Transformer Explorer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Model selection ───────────────────────────────────────
        st.markdown("**🤖 Model**")
        model_display = list(SUPPORTED_MODELS.values())
        model_ids     = list(SUPPORTED_MODELS.keys())

        default_idx = model_ids.index(st.session_state.get("model_name", "bert-base-uncased"))
        selected_display = st.selectbox(
            "Pretrained model",
            model_display,
            index=default_idx,
            label_visibility="collapsed",
            help="Model weights are downloaded from HuggingFace Hub on first use.",
        )
        model_name = model_ids[model_display.index(selected_display)]

        st.caption(f"`{model_name}`")

        # ── Visualisation options ─────────────────────────────────
        st.divider()
        st.markdown("**📉 Dimension Reduction**")

        dim_method = st.radio(
            "Method",
            ["PCA", "t-SNE"],
            index=0,
            label_visibility="collapsed",
            help="PCA is fast and deterministic. t-SNE captures non-linear structure but is slower.",
        )

        if dim_method == "t-SNE":
            st.info("t-SNE can be slow on long texts. PCA is recommended for quick exploration.", icon="⚡")

        # ── About ─────────────────────────────────────────────────
        st.divider()
        with st.expander("ℹ️ About"):
            st.markdown(
                """
                **TokenVis** visualises how transformer models represent text.

                **Workflow:**
                1. Enter one or more texts
                2. Click **Analyze**
                3. Explore tabs:
                   - 🔤 Token breakdown
                   - 📊 Embedding metadata
                   - 🌐 2-D scatter plot
                   - 🔁 Cosine similarity

                All computation runs on **CPU** — no GPU required.
                """
            )

        st.markdown(
            "<p style='font-size:.7rem;color:#7886a8;margin-top:1rem;'>PyTorch · HuggingFace · Streamlit</p>",
            unsafe_allow_html=True,
        )

    return model_name, dim_method


# ─────────────────────────────────────────────────────────────────
# Token table
# ─────────────────────────────────────────────────────────────────

def render_token_table(tok_data: dict, idx: int = 0) -> None:
    """
    Render the tokenisation result with:
    - Stat cards (token count, unique ids, vocab coverage)
    - Interactive token badges
    - Full token/id/mask table
    - Word → sub-token mapping
    """
    tokens         = tok_data["tokens"]
    token_ids      = tok_data["token_ids"]
    attention_mask = tok_data["attention_mask"]
    word_ids       = tok_data["word_ids"]
    word_token_map = tok_data["word_token_map"]
    color          = _COLORS[idx % len(_COLORS)]

    n_tokens    = len(tokens)
    n_real      = sum(attention_mask)               # not padding
    n_unique    = len(set(token_ids))

    # ── Stat cards ────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    for col, num, label in zip(
        [c1, c2, c3, c4],
        [n_tokens, n_real, n_unique, len(word_token_map)],
        ["Total Tokens", "Real Tokens", "Unique IDs", "Words"],
    ):
        with col:
            st.markdown(
                f"""
                <div class="tv-card" style="border-color:{color}33;">
                    <div class="tv-stat">
                        <div class="num" style="font-size:1.6rem;">{num}</div>
                        <div class="label">{label}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Token badges ──────────────────────────────────────────────
    st.markdown("<div class='tv-card-title'>Token Sequence</div>", unsafe_allow_html=True)

    badges_html = ""
    for tok, tid, mask in zip(tokens, token_ids, attention_mask):
        badge_class = "tv-badge" if mask == 1 else "tv-badge red"
        badges_html += f"<span class='{badge_class}'>{tok}</span>"
    st.markdown(f"<div style='line-height:2.4;'>{badges_html}</div>", unsafe_allow_html=True)

    # ── Full table ────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='tv-card-title'>Token Details Table</div>", unsafe_allow_html=True)

    df = pd.DataFrame({
        "Position":      list(range(n_tokens)),
        "Token":         tokens,
        "Token ID":      token_ids,
        "Attention Mask":attention_mask,
        "Word Index":    [str(w) if w is not None else "—" for w in word_ids],
    })
    st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Word → sub-token mapping ──────────────────────────────────
    if word_token_map:
        st.markdown("<div class='tv-card-title'>Word → Sub-token Mapping</div>", unsafe_allow_html=True)
        words_src = tok_data["original_text"].split()
        rows = []
        for w_idx, sub_toks in word_token_map.items():
            original_word = words_src[w_idx] if w_idx < len(words_src) else "?"
            rows.append({
                "Word Index":    w_idx,
                "Original Word": original_word,
                "Sub-tokens":    " + ".join(sub_toks),
                "Count":         len(sub_toks),
            })
        df_map = pd.DataFrame(rows)
        st.dataframe(df_map, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────
# Embedding info panel
# ─────────────────────────────────────────────────────────────────

def render_embedding_info(emb_data: dict, cls_emb: np.ndarray, tok_data: dict) -> None:
    """
    Show embedding tensor metadata and a CLS vector minimap.
    """
    n_tokens = len(tok_data["tokens"])

    # ── Metadata stat cards ───────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    for col, num, label in zip(
        [c1, c2, c3, c4],
        [
            emb_data["dtype_str"].replace("torch.", ""),
            f"{emb_data['hidden_size']}",
            f"{n_tokens}",
            f"{emb_data['num_layers']}",
        ],
        ["Tensor dtype", "Hidden dim", "Seq length", "Layers"],
    ):
        with col:
            st.markdown(
                f"""
                <div class="tv-card">
                    <div class="tv-stat">
                        <div class="num" style="font-size:1.3rem;">{num}</div>
                        <div class="label">{label}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Shape display ─────────────────────────────────────────────
    shape = emb_data["shape"]
    st.markdown(
        f"""
        <div class="tv-card">
            <div class="tv-card-title">Tensor Shape</div>
            <code style="font-size:1.05rem; color:#4facfe;">
                [{shape[0]},&nbsp;{shape[1]},&nbsp;{shape[2]}]
            </code>
            <span style="color:#7886a8; font-size:.8rem; margin-left:10px;">
                batch × sequence_length × hidden_size
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── CLS embedding stats ───────────────────────────────────────
    st.markdown("<div class='tv-card-title'>CLS Token Embedding Stats</div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in zip(
        [c1, c2, c3, c4],
        [cls_emb.min(), cls_emb.max(), cls_emb.mean(), cls_emb.std()],
        ["Min", "Max", "Mean", "Std Dev"],
    ):
        with col:
            st.metric(label, f"{val:.4f}")

    # ── CLS vector heatmap ────────────────────────────────────────
    st.markdown("<div class='tv-card-title'>CLS Vector Heatmap (first 128 dims)</div>", unsafe_allow_html=True)
    preview = cls_emb[:128].reshape(8, 16)
    import plotly.express as px
    fig = px.imshow(
        preview,
        color_continuous_scale="RdYlBu_r",
        aspect="auto",
        labels=dict(color="Value"),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf6"),
        margin=dict(l=0, r=0, t=0, b=0),
        height=160,
        coloraxis_showscale=True,
    )
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    st.plotly_chart(fig, use_container_width=True)

    # ── Layer-by-layer norm ───────────────────────────────────────
    if emb_data["all_hidden_states"] is not None:
        st.markdown("<div class='tv-card-title'>CLS Representation Norm Across Layers</div>", unsafe_allow_html=True)
        norms = [float(np.linalg.norm(layer[0])) for layer in emb_data["all_hidden_states"]]
        fig_norms = px.line(
            x=list(range(len(norms))),
            y=norms,
            markers=True,
            labels={"x": "Layer", "y": "L2 Norm"},
            color_discrete_sequence=["#7c6aff"],
        )
        fig_norms.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,22,42,0.85)",
            font=dict(color="#e8eaf6"),
            margin=dict(l=0, r=0, t=10, b=0),
            height=220,
            xaxis=dict(gridcolor="rgba(124,106,255,0.08)"),
            yaxis=dict(gridcolor="rgba(124,106,255,0.08)"),
        )
        st.plotly_chart(fig_norms, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# Similarity matrix
# ─────────────────────────────────────────────────────────────────

def render_similarity_matrix(results: list[dict]) -> None:
    """
    Compute and display cosine similarity between all CLS embeddings.
    """
    cls_vecs = np.array([r["cls_embedding"] for r in results])   # (N, hidden)
    sim      = cosine_similarity(cls_vecs)                        # (N, N)
    n        = len(results)
    labels   = [f"Input {i+1}" for i in range(n)]

    # ── Heatmap ───────────────────────────────────────────────────
    import plotly.figure_factory as ff
    fig = ff.create_annotated_heatmap(
        z=np.round(sim, 4),
        x=labels,
        y=labels,
        colorscale="viridis",
        showscale=True,
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaf6", family="Inter"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=280 + n * 30,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Table ─────────────────────────────────────────────────────
    df_sim = pd.DataFrame(sim, index=labels, columns=labels).round(4)
    st.dataframe(df_sim, use_container_width=True)
