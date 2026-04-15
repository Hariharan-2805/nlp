# 🔮 TokenVis — Transformer Token & Embedding Visualization Tool

A Python-based interactive tool that lets you explore **tokenization** and **embeddings** produced by transformer models (BERT, DistilBERT, RoBERTa, ALBERT) through a polished **Streamlit** web interface.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Tokenization viewer** | Tokens, IDs, attention mask, word→sub-token mapping |
| **Embedding extraction** | Last hidden state, CLS embedding, all layer states |
| **Embedding metadata** | Tensor dtype, shape, hidden size, layer count |
| **Dimension reduction** | PCA & t-SNE toggleable from the sidebar |
| **Interactive 2-D plot** | Plotly scatter with hover labels, coloured by sentence |
| **Cosine similarity** | CLS matrix + per-token heatmap between inputs |
| **Layer-norm chart** | L2 norm of CLS vector across all transformer layers |
| **Multi-input comparison** | Up to 6 simultaneous texts |
| **Model switcher** | BERT / DistilBERT / RoBERTa / ALBERT |
| **Export plot** | Save as PNG via one click (requires kaleido) |
| **CLI mode** | Headless analysis without Streamlit |

---

## 📂 Project Structure

```
NLP/
├── app.py              # Streamlit application entry point
├── tokenizer_utils.py  # Tokenization logic
├── embedding_utils.py  # Model loading & embedding extraction
├── viz_utils.py        # PCA / t-SNE + Plotly figure builder
├── ui_components.py    # Reusable Streamlit UI components
├── cli.py              # Command-line interface
├── requirements.txt    # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1 — Set up the environment

```bash
# Create & activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

> **Note:** Model weights are downloaded from HuggingFace Hub on **first run** (~440 MB for BERT base). They are cached locally afterwards.

---

### 2 — Launch the Streamlit app

```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually **http://localhost:8501**).

---

### 3 — Use the CLI (no Streamlit needed)

```bash
# Basic usage
python cli.py "The quick brown fox" "AI is transforming science"

# Switch model, use t-SNE, and save the plot
python cli.py --model distilbert-base-uncased --method tsne --save \
    "Natural language processing" "Deep learning embeddings"

# Text output only (no plot window)
python cli.py --no-plot "Hello world"
```

**CLI options:**

| Flag | Default | Description |
|---|---|---|
| `--model` / `-m` | `bert-base-uncased` | Model identifier |
| `--method` | `pca` | `pca` or `tsne` |
| `--save` / `-s` | off | Export plot to `exports/` as PNG |
| `--no-plot` | off | Skip visualization |

---

## 🖥️ Streamlit UI walkthrough

| Tab | What you see |
|---|---|
| **🔤 Tokenization** | Stat cards · token badge row · detail table · word mapping |
| **📊 Embeddings** | Tensor shape · dtype · CLS stats · vector heatmap · layer-norm chart |
| **🌐 Visualization** | Interactive 2-D scatter (PCA or t-SNE) with hover + save button |
| **🔁 Comparison** | CLS similarity matrix · pairwise token cosine heatmap |

---

## 🤖 Supported Models

| Display Name | HuggingFace ID | Params |
|---|---|---|
| BERT Base Uncased | `bert-base-uncased` | 110 M |
| DistilBERT Base Uncased | `distilbert-base-uncased` | 66 M |
| RoBERTa Base | `roberta-base` | 125 M |
| ALBERT Base v2 | `albert-base-v2` | 12 M |

All models run on **CPU** — no GPU required.

---

## 🛠️ Tech Stack

- **Python** 3.9+
- **PyTorch** 2.x (CPU)
- **HuggingFace Transformers** — `AutoTokenizer`, `AutoModel`
- **Scikit-learn** — `PCA`, `TSNE`, `cosine_similarity`
- **Plotly** — interactive 2-D/3-D scatter, heatmaps
- **Streamlit** — web interface
- **NumPy / Pandas** — numerical + tabular data
- **kaleido** *(optional)* — static image export

---

## 💡 Tips

- Start with **PCA** (fast, deterministic). Switch to **t-SNE** to see non-linear clustering—but expect it to be slower on long texts.
- Compare **similar sentences** vs **unrelated ones** to see how cosine similarity correlates with semantic relatedness.
- The **CLS token** (index 0) is often used as a sentence-level representation.
- **ALBERT** is the fastest because it uses parameter sharing across layers.

---

## 🤝 Contributing

Open an issue or PR — contributions are welcome!
