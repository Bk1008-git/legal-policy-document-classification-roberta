# Multi-Class Legal & Policy Document Classification — RoBERTa Fine-Tuning

End-to-end NLP classification pipeline fine-tuning **RoBERTa-base** (`roberta-base`) across **50,840** legal and policy documents spanning **30 imbalanced classes** (up to `1008:1` class imbalance ratio).

Developed for the **IIT Madras Deep Learning Practice (DLP) Competition**, achieving **72.38% validation accuracy** and **0.73 weighted F1-score** on long-tail multi-class legal text.

---

## Key Technical Highlights

- **Head+Tail Token Truncation:** Exploratory token-length analysis revealed that **61.6%** of documents exceeded RoBERTa's 512-token limit (mean: `1,681` tokens, 99th percentile: `19,327` tokens). Implemented a custom paired-sequence **Head+Tail truncation strategy** (`128` opening tokens + `384` closing tokens) to capture both introductory clauses and concluding rulings/signatures.
- **Imbalance-Aware Optimization:** Addressed extreme class skew (`7` to `7,058` samples per class) via a custom Hugging Face `Trainer` subclass computing inverse-frequency **class-weighted Cross-Entropy Loss** alongside stratified train/validation splitting.
- **Upfront Batched Tokenization & Memory Efficiency:** Pre-tokenized the entire dataset in batched fast-tokenizer calls to eliminate per-epoch CPU bottlenecks, paired with `FP16` mixed precision, `8-bit AdamW` (`bitsandbytes`), gradient accumulation, and early stopping.
- **Modular Architecture:** Built with configurable support for **LoRA / QLoRA** (`PEFT`), `StratifiedKFold` cross-validation, and probability-level model ensembling.

---

## Model & Training Configuration

| Component | Configuration |
| :--- | :--- |
| **Base Checkpoint** | `roberta-base` |
| **Dataset Size** | `50,840` training documents (`30` classes) / `12,710` test documents |
| **Truncation Strategy** | Head+Tail (`128` head tokens + `384` tail tokens, `MAX_LEN = 512`) |
| **Loss Function** | Inverse-Frequency Class-Weighted `CrossEntropyLoss` |
| **Optimizer & LR** | `adamw_bnb_8bit` (8-bit AdamW), `LR = 2e-5`, `weight_decay = 0.01`, `warmup_ratio = 0.06` |
| **Batch Size** | `8` per device × `2` gradient accumulation steps (Effective batch size: `16`) |
| **Training Regime** | `8` epochs on NVIDIA T4 GPU (`FP16` mixed precision, Early Stopping patience = `2`) |

---

## Validation Results Progression

Evaluated per epoch on a stratified 10% validation holdout (`5,084` documents):

| Epoch | Training Loss | Validation Loss | Validation Accuracy |
| :---: | :---: | :---: | :---: |
| 1 | 3.0238 | 1.4634 | 64.83% |
| 2 | 2.2471 | 1.2154 | 67.98% |
| 3 | 1.9888 | 1.2180 | 70.32% |
| 4 | 1.6305 | 1.1768 | 70.44% |
| 5 | 1.4563 | 1.1753 | 71.64% |
| 6 | 1.0025 | 1.2560 | 71.66% |
| 7 | 0.9454 | 1.2836 | 72.13% |
| **8 (Best)** | **0.9748** | **1.2994** | **72.38% (Weighted F1: 0.73)** |

---

## Repository Structure

```text
├── roberta-legal-doc-classification.ipynb   # Full EDA, head+tail tokenization, weighted-loss training, and inference notebook
└── README.md                                # Project documentation, methodology, and validation metrics
```

---

## Tech Stack

- **Deep Learning & NLP:** PyTorch, Hugging Face (`transformers`, `peft`, `accelerate`), `bitsandbytes`
- **Data Processing & Evaluation:** `pandas`, `numpy`, `scikit-learn`

---

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install transformers datasets accelerate peft bitsandbytes evaluate scikit-learn
   ```
2. **Dataset Setup:**
   Place `train.csv` and `test.csv` in your working input directory and verify `TRAIN_PATH` and `TEST_PATH` in the `CONFIG` dictionary.
3. **Execute Pipeline:**
   Run the notebook cells sequentially to perform EDA, apply text normalization and head+tail tokenization, train `RobertaForSequenceClassification` with class-weighted cross-entropy, and generate `submission.csv`.
