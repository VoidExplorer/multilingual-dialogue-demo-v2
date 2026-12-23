# Multilingual Neural Dialogue Generation v2 (EN & AR)

Interactive Streamlit demo, cleaned student-style notebook, project report, and study guide for **Option 2: Multilingual Neural Dialogue Generation** (completely separate from the v1 demo repo).

## Included Files
- **`nlp_final_project_v2.ipynb`** — Cleaned student-style notebook (one-line markdown headers/comments, 0 `assert`s, real executed outputs & embedded plots).
- **`PROJECT_REPORT_v2.pdf`** / **`PROJECT_REPORT_v2.md`** — Final report (Introduction, Dataset, Preprocessing, Model Architectures w/ diagrams, Training, Evaluation, Comparison, Conclusion, Interactive App).
- **`STUDY_GUIDE_v2.pdf`** — Concept & code walkthrough plus presentation/viva Q&A.
- **`app.py`**, **`models.py`**, **`requirements.txt`** — Streamlit Community Cloud app (single message, multi-turn chat w/ last 3 turns `<sep>`, `.txt` batch upload, Beam/Greedy/Top-p decoding, feedback buttons, benchmark table & plots).
- **`blind_coherence_eval.csv`** & **`blind_coherence_key.csv`** — 180-row blinded sheet for manual 1–3 coherence rating + separate answer key.
- **`loss_curves_v2.png`** & **`gru_attention.png`** — Saved evaluation figures.
- **`upload_v2_to_hf.py`** — One-command helper to upload trained v2 weights to a **separate** Hugging Face repo (`Elixir1/multilingual-dialogue-models-v2`).

## Results Summary (500 Shared Test Examples, Beam k=4)
| Model | Total (M) | Trainable (M) | BLEU | EN | AR | chrF | EN | AR | Distinct-1 | Distinct-2 | PPL (8k BPE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model 1: GRU + Attn | 12.16 | 12.16 | 0.98 | 1.26 | 0.43 | 7.76 | 7.79 | 7.73 | 0.2225 | 0.4193 | 56.96 |
| Model 2: Scratch Transformer | 8.79 | 8.79 | 1.07 | 1.48 | 0.18 | 9.03 | 9.81 | 7.94 | 0.2221 | 0.4213 | 41.40 |
| Model 3: `mBART-large-50` (LoRA) | 613.24 | 2.36 | 1.13 | 1.52 | 0.37 | 10.93 | 11.45 | 10.19 | 0.3222 | 0.5792 | N/A (mBART tok) |

## Deploy Free on Streamlit Community Cloud
1. Run `python upload_v2_to_hf.py` once to push the trained v2 weights from `kaggle_v2_final/dialogue_project_v2/` to `Elixir1/multilingual-dialogue-models-v2`.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → pick `VoidExplorer/multilingual-dialogue-demo-v2` → branch `main` → `app.py` → **Deploy**.
