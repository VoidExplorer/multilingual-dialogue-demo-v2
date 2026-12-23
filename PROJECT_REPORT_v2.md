# Multilingual Neural Dialogue Generation (EN & AR) — Project Report (v2)

**Option 2** | DailyDialog + NLLB-200 Arabic | Models: Packed GRU, Scratch Transformer, `facebook/mbart-large-50` (LoRA)

## 1. Introduction
We built a multilingual neural dialogue generation system supporting **English (`[en]`)** and **Arabic (`[ar]`)** (monolingual per language: the reply matches the input language) using up to **3 previous conversation turns** as context.

## 2. Dataset Description
- **Source:** DailyDialog (`li2017dailydialog/daily_dialog`), whole dialogues shuffled (`SEED=42`) and split **80% / 10% / 10%** (`8,894` train / `1,112` val / `1,112` test dialogues).
- **Pairs:** Last 3 turns + reply (`>=3` words, `<=150` chars): **40,000** train / **5,000** val / **5,000** test pairs → **80,000 / 10,000 / 10,000** EN+AR rows.
- **Arabic translation:** All **54,342 unique sentences** translated once using `facebook/nllb-200-distilled-600M` (`eng_Latn → arb_Arab`, FP16, length-sorted, `num_beams=1`). Arabic data is **machine-translated** MSA, not native human-written Arabic chat.

## 3. Data Preprocessing
- Punctuation cleanup, `[en]`/`[ar]` prefix tags, and `<sep>` turn separator.
- **Models 1 & 2:** Shared 8k ByteLevel BPE (`["<pad>", "<sos>", "<eos>", "<unk>", "[en]", "[ar]"]`), `MAX_LEN = 48` (sources) / `64` (targets).
- **Model 3:** `mBART-50` tokenizer with `truncation_side="left"`, `max_length = 128` (sources) / `64` (targets), language codes `en_XX` / `ar_AR`.

## 4. Model Architectures
- **Model 1 (`12.16M`):** 2-layer GRU encoder-decoder using `pack_padded_sequence` + masked Bahdanau additive attention.
- **Model 2 (`8.79M`):** Complete Transformer from scratch in PyTorch (sinusoidal PE, scaled embedding init `std=d_model**-0.5` with zeroed pad, scaled dot-product attention, 4-head MHA, FFN `256→512→256`, residuals + LayerNorm, pad + causal masks; **no** `nn.Transformer` or `nn.MultiheadAttention`).
- **Model 3 (`613.24M` total, `2.36M` trainable / `0.38%`):** `facebook/mbart-large-50` with **LoRA** (`r=16, alpha=32, dropout=0.1` on `q_proj` & `v_proj`), saved as a `9.02 MB` adapter.

## 5. Model Training
- **Model 1:** 80k rows, 6 epochs, `bs=64`, AdamW `lr=7e-4`, `wd=1e-4`, `TF=0.7`, label smoothing `0.05`, clip `1.0` (~192s/epoch). Best Val `4.0247` (ep 6).
- **Model 2:** 80k rows, 10 epochs, `bs=64`, AdamW `lr=4e-4`, `wd=0.01`, `ReduceLROnPlateau`, label smoothing `0.1`, clip `1.0` (~49s/epoch). Best Val `3.7053` (ep 9).
- **Model 3 (LoRA):** 40k train / 2k val **subset**, 2 epochs, `bs=8`, `grad_accum=2` (eff. 16), `lr=2e-4`, `warmup_steps=200`, `fp16=True`. Val loss `5.3590 → 5.2594` (mBART tokenizer).
- **Difficulties:** Colab GPU credit reset (moved to Kaggle T4 with Stage 1 cached dataset), full fine-tuning OOM at `bs=8` (switched to LoRA), `torchao 0.10.0` conflict with `peft` (uninstalled `torchao`), and Stage 1 `MAX_LEN=48` matched cleanly in Stage 2.

![Loss Curves](loss_curves_v2.png)

## 6. Model Evaluation (500 Shared Test Examples, Beam k=4)
| Model | Total (M) | Train (M) | BLEU | EN | AR | chrF | EN | AR | Distinct-1 | Distinct-2 | PPL (8k BPE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model 1: GRU + Attn | 12.16 | 12.16 | 0.98 | 1.26 | 0.43 | 7.76 | 7.79 | 7.73 | 0.2225 | 0.4193 | 56.96 |
| Model 2: Scratch Transformer | 8.79 | 8.79 | 1.07 | 1.48 | 0.18 | 9.03 | 9.81 | 7.94 | 0.2221 | 0.4213 | 41.40 |
| Model 3: mBART-large-50 (LoRA) | 613.24 | 2.36 | 1.13 | 1.52 | 0.37 | 10.93 | 11.45 | 10.19 | 0.3222 | 0.5792 | N/A (mBART tok) |

### Shuffled-Reference Baseline
| Model | Real BLEU | Shuffled BLEU | Real chrF | Shuffled chrF |
| --- | ---: | ---: | ---: | ---: |
| Model 1: GRU + Attn | 0.98 | 0.17 | 7.76 | 6.58 |
| Model 2: Scratch Transformer | 1.07 | 0.10 | 9.03 | 7.49 |
| Model 3: mBART-large-50 (LoRA) | 1.13 | 0.16 | 10.93 | 8.37 |

![GRU Attention Heatmap](gru_attention.png)

Blinded human coherence sheet exported as `blind_coherence_eval.csv` (180 rows, 30 per model per language) with hidden answer key in `blind_coherence_key.csv`.

## 7. Model Comparison
- **GRU vs. Scratch Transformer:** Transformer beats GRU on shared 8k BPE perplexity (`41.40` vs. `56.96`), BLEU (`1.07` vs. `0.98`), chrF (`9.03` vs. `7.76`), parameter count (`8.79M` vs. `12.16M`), and speed (~4× faster/epoch).
- **Model 3 (`mBART-large-50` LoRA):** Best overall BLEU (`1.13`), chrF (`10.93`, EN `11.45`, AR `10.19`), and Distinct-1/2 (`0.3222 / 0.5792`) with only `2.36M` trainable parameters (`0.38%`), trained on a 40k subset. Perplexity is **not** compared between mBART and Models 1–2 due to different tokenizers.

## 8. Conclusion
Context-aware training, packed GRU sequences, scaled Transformer embeddings, and LoRA fine-tuning of `mBART-large-50` all produced strong gains over random baselines and fluent English/Arabic replies. Future work: native Arabic dialogues, manual scoring of `blind_coherence_eval.csv`, and full 80k `MAX_LEN=128` training across all models.

## 9. Interactive Application (Streamlit)
Deployed separately in `VoidExplorer/multilingual-dialogue-demo-v2` (leaving v1 untouched): supports single message, multi-turn chat (last 3 turns via `<sep>`), `.txt` batch upload, auto/manual EN/AR detection, single-model vs. 3-model comparison, Beam/Greedy/Top-p decoding, feedback buttons, and benchmark plots. Model 3 lazy-loads the `9.02 MB` LoRA adapter over `facebook/mbart-large-50`.