"""
tokenizer_utils.py
──────────────────
Utilities for text tokenisation using a HuggingFace AutoTokenizer.

Public API
----------
tokenize_text(tokenizer, text) -> dict
    Returns tokens, ids, attention_mask, word_ids, and the raw encoding.
"""

from __future__ import annotations
import torch
from transformers import PreTrainedTokenizerBase


# ─────────────────────────────────────────────────────────────────
# Core tokenization
# ─────────────────────────────────────────────────────────────────

def tokenize_text(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    max_length: int = 512,
) -> dict:
    """
    Tokenize *text* with the given HuggingFace tokenizer.

    Parameters
    ----------
    tokenizer : HuggingFace tokenizer instance
    text      : Raw input string
    max_length: Maximum sequence length (tokens beyond this are truncated)

    Returns
    -------
    dict with keys:
        tokens          – list[str]  human-readable sub-word tokens
        token_ids       – list[int]  integer IDs
        attention_mask  – list[int]  1 for real tokens, 0 for padding
        word_ids        – list[int|None]  maps each token position to its
                          original word index (None for special tokens)
        encoded         – BatchEncoding  raw tokenizer output (PyTorch tensors)
        original_text   – str  the raw input
        word_token_map  – dict[int, list[str]]  word_index → token strings
    """
    # Run the tokenizer; return_offsets_mapping gives character spans
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=tokenizer.is_fast,  # fast tokenizers support offsets
    )

    # Remove offset mapping from the encoded dict so the model doesn't choke on it
    offset_mapping = None
    if "offset_mapping" in encoded:
        offset_mapping = encoded.pop("offset_mapping").squeeze(0).tolist()

    # Decode individual token IDs to string tokens
    token_ids      = encoded["input_ids"].squeeze(0).tolist()           # list[int]
    attention_mask = encoded["attention_mask"].squeeze(0).tolist()      # list[int]
    tokens         = tokenizer.convert_ids_to_tokens(token_ids)         # list[str]

    # word_ids: available only from fast tokenizers
    word_ids: list = []
    if tokenizer.is_fast:
        word_ids = encoded.word_ids(batch_index=0)  # list[int | None]
    else:
        # Fallback: all non-special tokens get a sequential word id
        word_ids = _compute_word_ids_slow(tokens, tokenizer)

    # Build word → token mapping
    word_token_map: dict[int, list[str]] = {}
    for t_idx, w_id in enumerate(word_ids):
        if w_id is not None:
            word_token_map.setdefault(w_id, []).append(tokens[t_idx])

    return {
        "tokens":          tokens,
        "token_ids":       token_ids,
        "attention_mask":  attention_mask,
        "word_ids":        word_ids,
        "encoded":         encoded,
        "original_text":   text,
        "word_token_map":  word_token_map,
        "offset_mapping":  offset_mapping,
    }


# ─────────────────────────────────────────────────────────────────
# Fallback word-id computation for slow tokenizers
# ─────────────────────────────────────────────────────────────────

def _compute_word_ids_slow(
    tokens: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> list:
    """
    Approximate word IDs for slow (non-fast) tokenizers.
    Special tokens (e.g. [CLS], [SEP]) map to None.
    Continuation sub-words (##) belong to the same word as the previous token.
    """
    special = set(tokenizer.all_special_tokens)
    word_ids = []
    w_idx = -1
    for tok in tokens:
        if tok in special:
            word_ids.append(None)
        elif tok.startswith("##") or tok.startswith("▁") is False and w_idx >= 0 and tok.startswith("Ġ") is False and not tok.startswith("Ċ"):
            # Simple heuristic: ## prefix → continuation of current word
            if tok.startswith("##"):
                word_ids.append(w_idx)
            else:
                w_idx += 1
                word_ids.append(w_idx)
        else:
            w_idx += 1
            word_ids.append(w_idx)
    return word_ids


# ─────────────────────────────────────────────────────────────────
# Pretty printer (used in tests / CLI)
# ─────────────────────────────────────────────────────────────────

def display_tokenization(tok_data: dict) -> None:
    """Print a human-readable table of the tokenisation result."""
    print(f"\n{'─'*60}")
    print(f"  Original text : {tok_data['original_text']}")
    print(f"  Num tokens    : {len(tok_data['tokens'])}")
    print(f"{'─'*60}")
    print(f"  {'#':<5} {'Token':<20} {'ID':<8} {'Mask':<6} {'Word'}")
    print(f"  {'─'*5} {'─'*20} {'─'*8} {'─'*6} {'─'*6}")
    for i, (tok, tid, mask, wid) in enumerate(
        zip(
            tok_data["tokens"],
            tok_data["token_ids"],
            tok_data["attention_mask"],
            tok_data["word_ids"],
        )
    ):
        print(f"  {i:<5} {tok:<20} {tid:<8} {mask:<6} {str(wid)}")
    print(f"{'─'*60}\n")
    print("  Word → Token mapping:")
    for word_idx, sub_tokens in tok_data["word_token_map"].items():
        print(f"    Word {word_idx} → {sub_tokens}")
    print()
