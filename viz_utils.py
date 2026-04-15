"""
viz_utils.py
────────────
Dimensionality reduction and Plotly figure construction for token embeddings.

Public API
----------
reduce_dimensions(matrix, method, n_components)  -> np.ndarray
build_embedding_figure(coords, labels, sentence_ids, ...)  -> go.Figure
save_figure_as_image(fig, path)  -> str
"""

from __future__ import annotations
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ─────────────────────────────────────────────────────────────────
# Colour palette for up to 6 input sequences
# ─────────────────────────────────────────────────────────────────

_PALETTE = [
    "#7c6aff",  # violet
    "#4facfe",  # sky blue
    "#f77062",  # coral
    "#43e97b",  # mint
    "#f9d423",  # gold
    "#fa8231",  # orange
]


# ─────────────────────────────────────────────────────────────────
# Dimension reduction
# ─────────────────────────────────────────────────────────────────

def reduce_dimensions(
    matrix: np.ndarray,
    method: str = "PCA",
    n_components: int = 2,
    tsne_perplexity: float | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """
    Reduce the high-dimensional embedding matrix to 2-D (or 3-D).

    Parameters
    ----------
    matrix          : np.ndarray of shape (N, hidden_size)
    method          : 'PCA' or 't-SNE'
    n_components    : Target dimensionality (2 or 3)
    tsne_perplexity : Perplexity for t-SNE; auto-set from N if None
    random_state    : Reproducibility seed

    Returns
    -------
    np.ndarray of shape (N, n_components)
    """
    n_samples = matrix.shape[0]

    if method == "t-SNE":
        # t-SNE requires perplexity < n_samples
        perp = tsne_perplexity or min(30.0, max(5.0, n_samples / 3))
        # Pre-reduce with PCA when the hidden size is large (speeds t-SNE up)
        init_dim = min(50, n_samples - 1, matrix.shape[1])
        if matrix.shape[1] > 50 and n_samples > init_dim:
            pca_pre = PCA(n_components=init_dim, random_state=random_state)
            matrix  = pca_pre.fit_transform(matrix)
        reducer = TSNE(
            n_components=n_components,
            perplexity=perp,
            random_state=random_state,
            n_iter=1000,
            init="pca",
            learning_rate="auto",
        )
    else:  # PCA (default)
        n_comp = min(n_components, n_samples, matrix.shape[1])
        reducer = PCA(n_components=n_comp, random_state=random_state)

    coords = reducer.fit_transform(matrix)

    # Pad with zeros if fewer components were computed than requested
    if coords.shape[1] < n_components:
        pad = np.zeros((coords.shape[0], n_components - coords.shape[1]))
        coords = np.hstack([coords, pad])

    return coords


# ─────────────────────────────────────────────────────────────────
# Plotly figure construction
# ─────────────────────────────────────────────────────────────────

def build_embedding_figure(
    coords: np.ndarray,
    labels: list[str],
    sentence_ids: list[int],
    title: str = "Token Embeddings",
    text_labels: list[str] | None = None,
) -> go.Figure:
    """
    Build an interactive Plotly scatter plot of token embeddings.

    Parameters
    ----------
    coords       : (N, 2) or (N, 3) coordinate array from reduce_dimensions()
    labels       : Token strings for each point (hover + annotation)
    sentence_ids : Integer index identifying which input each token belongs to
    title        : Plot title
    text_labels  : Human-readable name per sentence (e.g. ['Input 1', 'Input 2'])

    Returns
    -------
    go.Figure
    """
    is_3d    = coords.shape[1] >= 3
    fig      = go.Figure()
    n_inputs = max(sentence_ids) + 1

    for i in range(n_inputs):
        mask   = [j for j, sid in enumerate(sentence_ids) if sid == i]
        x_vals = coords[mask, 0]
        y_vals = coords[mask, 1]
        z_vals = coords[mask, 2] if is_3d else None
        toks   = [labels[j] for j in mask]
        color  = _PALETTE[i % len(_PALETTE)]
        name   = text_labels[i] if text_labels else f"Input {i+1}"

        hover = [
            f"<b>{tok}</b><br>"
            f"Sentence: {name}<br>"
            f"x: {x:.3f}, y: {y:.3f}"
            + (f", z: {z:.3f}" if is_3d else "")
            for tok, x, y, z in (
                zip(toks, x_vals, y_vals, z_vals) if is_3d
                else zip(toks, x_vals, y_vals, [None]*len(toks))
            )
        ]

        common_kwargs = dict(
            name=name,
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover,
            marker=dict(
                color=color,
                size=9 if not is_3d else 6,
                opacity=0.85,
                line=dict(width=1, color="rgba(255,255,255,0.2)"),
                symbol="circle",
            ),
            text=toks,
            textposition="top center",
            textfont=dict(size=10, color=color, family="JetBrains Mono"),
            mode="markers+text",
        )

        if is_3d:
            fig.add_trace(go.Scatter3d(x=x_vals, y=y_vals, z=z_vals, **common_kwargs))
        else:
            fig.add_trace(go.Scatter(x=x_vals, y=y_vals, **common_kwargs))

    # ── Layout ────────────────────────────────────────────────────
    axis_style = dict(
        showgrid=True,
        gridcolor="rgba(124,106,255,0.08)",
        zeroline=False,
        showticklabels=True,
        tickfont=dict(size=10, color="#7886a8"),
        linecolor="rgba(124,106,255,0.15)",
    )

    layout_kwargs = dict(
        title=dict(text=title, font=dict(size=15, color="#e8eaf6"), x=0.01),
        paper_bgcolor="rgba(13,15,26,0.95)",
        plot_bgcolor="rgba(19,22,42,0.85)",
        font=dict(color="#e8eaf6", family="Inter"),
        legend=dict(
            bgcolor="rgba(13,15,26,0.7)",
            bordercolor="rgba(124,106,255,0.25)",
            borderwidth=1,
            font=dict(size=12),
        ),
        margin=dict(l=40, r=40, t=55, b=40),
        hovermode="closest",
    )

    if is_3d:
        layout_kwargs["scene"] = dict(
            xaxis=dict(title="Component 1", **axis_style),
            yaxis=dict(title="Component 2", **axis_style),
            zaxis=dict(title="Component 3", **axis_style),
            bgcolor="rgba(13,15,26,0.95)",
        )
    else:
        layout_kwargs["xaxis"] = dict(title="Component 1", **axis_style)
        layout_kwargs["yaxis"] = dict(title="Component 2", **axis_style)

    fig.update_layout(**layout_kwargs)
    return fig


# ─────────────────────────────────────────────────────────────────
# Save to PNG
# ─────────────────────────────────────────────────────────────────

def save_figure_as_image(
    fig: go.Figure,
    output_dir: str = "exports",
    fmt: str = "png",
    width: int = 1400,
    height: int = 800,
) -> str:
    """
    Export the Plotly figure as a static image.

    Requires `kaleido`: pip install kaleido

    Parameters
    ----------
    fig        : Plotly figure
    output_dir : Directory to write the file (created if absent)
    fmt        : 'png', 'svg', or 'pdf'
    width      : Pixel width
    height     : Pixel height

    Returns
    -------
    str  absolute path of the saved file
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"embedding_plot_{timestamp}.{fmt}"
    filepath  = os.path.join(output_dir, filename)

    try:
        fig.write_image(filepath, width=width, height=height, scale=2)
    except Exception as exc:
        raise RuntimeError(
            f"Could not save image. Make sure 'kaleido' is installed:\n"
            f"  pip install kaleido\n\nOriginal error: {exc}"
        ) from exc

    return os.path.abspath(filepath)
