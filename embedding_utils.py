"""
embedding_utils.py
──────────────────
Load pre-trained transformer models and extract token embeddings.

Public API
----------
load_model(model_name)                    -> (tokenizer, model)
extract_embeddings(model, encoded)        -> dict
compute_cls_embedding(last_hidden_state)  -> np.ndarray
"""

from __future__ import annotations
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


# ─────────────────────────────────────────────────────────────────
# Supported model registry
# ─────────────────────────────────────────────────────────────────

SUPPORTED_MODELS: dict[str, str] = {
    "bert-base-uncased":       "BERT Base Uncased (110M)",
    "distilbert-base-uncased": "DistilBERT Base Uncased (66M)",
    "roberta-base":            "RoBERTa Base (125M)",
    "albert-base-v2":          "ALBERT Base v2 (12M)",
}


# ─────────────────────────────────────────────────────────────────
# Model loading (cached via Streamlit's @st.cache_resource)
# ─────────────────────────────────────────────────────────────────

def load_model(model_name: str = "bert-base-uncased"):
    """
    Download (or load from cache) the tokenizer and model.

    The model is placed in evaluation mode and pinned to CPU so the
    tool runs on any machine without a GPU.

    Parameters
    ----------
    model_name : HuggingFace model identifier (e.g. 'bert-base-uncased')

    Returns
    -------
    tokenizer : HuggingFace fast tokenizer
    model     : HuggingFace AutoModel in eval mode
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModel.from_pretrained(model_name)
    model.eval()                              # disable dropout etc.
    model.to("cpu")                           # force CPU — no GPU needed
    return tokenizer, model


# ─────────────────────────────────────────────────────────────────
# Embedding extraction
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(model, encoded) -> dict:
    """
    Run a forward pass and collect all relevant embedding tensors.

    Parameters
    ----------
    model   : HuggingFace AutoModel (eval mode, CPU)
    encoded : BatchEncoding with PyTorch tensors (input_ids, attention_mask …)

    Returns
    -------
    dict with keys:
        last_hidden_state  – np.ndarray (seq_len, hidden_size)
                             All token embeddings from the final encoder layer
        all_hidden_states  – list[np.ndarray] or None
                             One array per layer if output_hidden_states=True
        pooler_output      – np.ndarray or None
                             BERT-style pooled [CLS] output (1, hidden_size)
        dtype_str          – str  e.g. 'torch.float32'
        shape              – tuple  e.g. (1, seq_len, hidden_size)
        hidden_size        – int   e.g. 768
        num_layers         – int
    """
    # Run model — request all hidden states for layer-by-layer inspection
    outputs = model(
        **encoded,
        output_hidden_states=True,
        output_attentions=False,
    )

    # ── last hidden state ──────────────────────────────────────────
    last_hs_tensor = outputs.last_hidden_state          # (batch=1, seq, hidden)
    last_hs_np     = last_hs_tensor.squeeze(0).numpy()  # (seq, hidden)

    # ── all hidden states ──────────────────────────────────────────
    all_hs = None
    if outputs.hidden_states is not None:
        # tuple of (batch=1, seq, hidden) per layer (including embedding layer)
        all_hs = [h.squeeze(0).numpy() for h in outputs.hidden_states]

    # ── pooler output ──────────────────────────────────────────────
    pooler = None
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        pooler = outputs.pooler_output.squeeze(0).numpy()  # (hidden_size,)

    return {
        "last_hidden_state": last_hs_np,
        "all_hidden_states": all_hs,
        "pooler_output":     pooler,
        "dtype_str":         str(last_hs_tensor.dtype),
        "shape":             tuple(last_hs_tensor.shape),          # (1, seq, hidden)
        "hidden_size":       last_hs_tensor.shape[-1],
        "num_layers":        len(all_hs) if all_hs else 0,
    }


# ─────────────────────────────────────────────────────────────────
# CLS embedding
# ─────────────────────────────────────────────────────────────────

def compute_cls_embedding(last_hidden_state: np.ndarray) -> np.ndarray:
    """
    Return the CLS token vector (first token in the sequence).

    Parameters
    ----------
    last_hidden_state : np.ndarray of shape (seq_len, hidden_size)

    Returns
    -------
    np.ndarray of shape (hidden_size,)
    """
    return last_hidden_state[0]   # index 0 = [CLS]


# ─────────────────────────────────────────────────────────────────
# Pretty printer (CLI / tests)
# ─────────────────────────────────────────────────────────────────

def display_embedding_info(emb_data: dict, tok_data: dict) -> None:
    """Print a summary of embedding tensor metadata."""
    print(f"\n{'─'*60}")
    print("  EMBEDDING INFO")
    print(f"{'─'*60}")
    print(f"  Tensor dtype   : {emb_data['dtype_str']}")
    print(f"  Shape          : {emb_data['shape']}   (batch × seq_len × hidden)")
    print(f"  Num tokens     : {len(tok_data['tokens'])}")
    print(f"  Hidden size    : {emb_data['hidden_size']}")
    print(f"  Num layers     : {emb_data['num_layers']}")
    print(f"  CLS embedding  : min={emb_data['last_hidden_state'][0].min():.4f}, "
          f"max={emb_data['last_hidden_state'][0].max():.4f}, "
          f"mean={emb_data['last_hidden_state'][0].mean():.4f}")
    print(f"{'─'*60}\n")
