"""
cli.py
──────
Command-line interface for TokenVis (no Streamlit required).

Usage
-----
    python cli.py "The quick brown fox" "AI transforms the world"
    python cli.py --model distilbert-base-uncased --method tsne "Hello world"
"""

import argparse
import sys
import numpy as np

from tokenizer_utils import tokenize_text, display_tokenization
from embedding_utils  import load_model, extract_embeddings, compute_cls_embedding, display_embedding_info
from viz_utils        import reduce_dimensions, build_embedding_figure, save_figure_as_image


def parse_args():
    parser = argparse.ArgumentParser(
        description="TokenVis CLI — analyze transformer tokenization & embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "texts",
        nargs="+",
        help="One or more texts to analyze (wrap in quotes)",
    )
    parser.add_argument(
        "--model", "-m",
        default="bert-base-uncased",
        choices=["bert-base-uncased", "distilbert-base-uncased", "roberta-base", "albert-base-v2"],
        help="HuggingFace model identifier (default: bert-base-uncased)",
    )
    parser.add_argument(
        "--method",
        default="pca",
        choices=["pca", "tsne"],
        help="Dimension reduction method for visualization (default: pca)",
    )
    parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Save the plot to the 'exports/' directory as a PNG",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip visualization (text output only)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "═"*62)
    print("  🔮  TokenVis — Transformer Token & Embedding Analyzer")
    print("═"*62)
    print(f"  Model  : {args.model}")
    print(f"  Method : {args.method.upper()}")
    print(f"  Inputs : {len(args.texts)}")
    print("═"*62)

    # ── Load model ────────────────────────────────────────────────
    print(f"\n📥 Loading model '{args.model}' … ", end="", flush=True)
    tokenizer, model = load_model(args.model)
    print("done.")

    all_token_vecs   = []
    all_token_labels = []
    all_sentence_ids = []
    results = []

    # ── Process each text ─────────────────────────────────────────
    for idx, text in enumerate(args.texts):
        print(f"\n{'▶'} Processing Input {idx+1}: \"{text}\"")

        tok_data = tokenize_text(tokenizer, text)
        display_tokenization(tok_data)

        emb_data  = extract_embeddings(model, tok_data["encoded"])
        cls_emb   = compute_cls_embedding(emb_data["last_hidden_state"])
        display_embedding_info(emb_data, tok_data)

        results.append({"tok_data": tok_data, "emb_data": emb_data, "cls_embedding": cls_emb})

        for tok, vec in zip(tok_data["tokens"], emb_data["last_hidden_state"]):
            all_token_vecs.append(vec)
            all_token_labels.append(tok)
            all_sentence_ids.append(idx)

    # ── Cosine similarity between CLS embeddings ──────────────────
    if len(results) >= 2:
        from sklearn.metrics.pairwise import cosine_similarity
        cls_arr = np.array([r["cls_embedding"] for r in results])
        sim_mat = cosine_similarity(cls_arr)
        print("CLS Cosine Similarity Matrix:")
        for i in range(len(results)):
            row_str = "  ".join(f"{sim_mat[i,j]:.4f}" for j in range(len(results)))
            print(f"  Input {i+1} : {row_str}")
        print()

    # ── Visualization ─────────────────────────────────────────────
    if not args.no_plot and len(all_token_vecs) >= 2:
        print(f"📊 Running {args.method.upper()} …", end=" ", flush=True)
        matrix = np.array(all_token_vecs)
        coords = reduce_dimensions(matrix, method=args.method.upper())
        print("done.")

        fig = build_embedding_figure(
            coords, all_token_labels, all_sentence_ids,
            title=f"{args.method.upper()} of Token Embeddings — {args.model}",
        )

        if args.save:
            path = save_figure_as_image(fig)
            print(f"💾 Plot saved → {path}")
        else:
            fig.show()

    print("\n✅ Analysis complete.\n")


if __name__ == "__main__":
    main()
