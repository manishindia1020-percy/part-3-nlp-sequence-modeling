# Part 3: NLP and Sequence Modeling Mini Project

## Overview
This project builds an NLP pipeline for text classification, comparing a TF-IDF + Logistic Regression baseline against a Bidirectional LSTM sequence model.

**Dataset source:** [Google Drive Shared Folder](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)  
Place the Part 3 CSV in the same directory as `notebook.ipynb`. If not found, a small synthetic sentiment dataset is used for demonstration.

---

## Repository Structure
```
part-3-nlp-sequence-modeling/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── dataset_exploration.png
    ├── model_evaluation.png
    ├── model_comparison.csv
    └── sample_predictions.txt
```

---

## Approach

### Task 1 – Dataset Understanding
- Loaded text and label columns.
- Analysed record count, class distribution, and text-length distribution.

### Task 2 – Text Preprocessing
The `clean_text()` function applies:
1. Lowercase conversion
2. HTML tag removal
3. URL removal
4. Non-alphabetic character removal
5. Stopword filtering

### Task 3 – Text Vectorization

| Method | Used For | Notes |
|---|---|---|
| TF-IDF (1+2 grams, top 10 k) | Baseline model | Encodes term importance |
| Keras Tokenizer + Padding | LSTM model | Preserves word order |

**Why vectorize?** Models require numeric tensors. Text is symbolic; vectorization encodes content numerically so the model can learn from it.

### Task 4 – Baseline Model: TF-IDF + Logistic Regression
Simple, fast, and interpretable. Evaluated with accuracy, precision, recall, F1, and confusion matrix.

### Task 5 – Sequence Model: Bidirectional LSTM

**Architecture:**

| Layer | Details |
|---|---|
| Embedding | vocab_size=10k, embed_dim=64, input_len=100 |
| BiLSTM | 64 units, return_sequences=True |
| Dropout | 0.3 |
| LSTM | 32 units |
| Dropout | 0.3 |
| Dense | 32 units, ReLU |
| Output | sigmoid (binary) / softmax (multi-class) |

The Bidirectional wrapper processes sequences in both forward and backward directions, capturing richer context.

---

## Task 6: Attention and Transformer Reflection

### RNNs and Long-Term Dependencies
Vanilla RNNs suffer from the **vanishing gradient** problem — gradients shrink exponentially during backpropagation through time, causing the model to "forget" tokens far back in the sequence.

### LSTMs and Memory
LSTMs use three gates (forget, input, output) and a dedicated cell state that acts as a long-term memory conveyor belt, preserving relevant information over many time steps.

### What Attention Solves
In encoder-decoder models, a fixed-size context vector is a bottleneck for long inputs. Attention allows the decoder to query all encoder states at each step, weighting the most relevant source positions — dramatically improving performance on long sequences.

### Why Transformers Matter
Transformers replace recurrence with self-attention, enabling:
- Full **parallelism** during training (major speedup)
- Direct **long-range attention** between any two tokens
- Massive **scalability** → emergent capabilities in LLMs (GPT, BERT, Claude, Gemini)
- Powerful **transfer learning**: pre-train once, fine-tune on any downstream task

---

## How to Run

```bash
git clone <repo-url>
cd part-3-nlp-sequence-modeling
pip install -r requirements.txt
# Place dataset CSV here (or synthetic data will be used)
jupyter notebook notebook.ipynb
```
