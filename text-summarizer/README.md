# Text Summarizer — NLP-based Automatic Text Summarization

A hybrid extractive text summarization engine that condenses long articles into concise summaries using two NLP approaches — TextRank (graph-based) and word-frequency scoring — with quantitative comparison via ROUGE-1 and compression ratio.

## Problem Statement

Reading long articles, reports, or documents takes time. This project automatically extracts the most important sentences from a text, producing a shorter summary that preserves the core meaning — useful for news aggregation, research review, and content curation.

## Approach

Two extractive summarization methods were implemented and benchmarked:

1. **TextRank (Graph-based)**
   - Sentences are converted to TF-IDF vectors
   - A sentence-similarity graph is built using cosine similarity
   - PageRank is run on this graph to score sentence "importance" (sentences similar to many other sentences rank higher)
   - Top-N ranked sentences are selected as the summary

2. **Frequency-based (Baseline)**
   - Word frequencies are computed across the document (stopwords removed)
   - Each sentence is scored by the average frequency of its words
   - Top-N scoring sentences are selected

### Evaluation Metrics

- **ROUGE-1 F1** — unigram overlap between generated summary and a human-written reference summary
- **Compression Ratio** — how much shorter the summary is vs. the original
- **Inference Time** — speed comparison between methods

## Results

Benchmarked on 3 sample articles (AI in Industry, Climate Change, Remote Work Trends):

| Method | Avg Compression Ratio | Avg ROUGE-1 F1 | Avg Time (s) |
|---|---|---|---|
| TextRank | 0.578 | 0.282 | 0.023 |
| Frequency-based | 0.535 | 0.291 | 0.0015 |

Both methods perform comparably on ROUGE-1; TextRank tends to pick more diverse, less redundant sentences while frequency-based is significantly faster. See `outputs/` for per-article comparison charts.

## Project Structure

```
text-summarizer/
├── data/
│   └── sample_articles.json    # Sample articles + reference summaries
├── src/
│   ├── summarizer.py            # Core summarization algorithms
│   └── evaluate.py              # Benchmarking across articles + plots
├── outputs/                      # Comparison charts, benchmark results, metrics
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
python src/summarizer.py    # quick demo on a sample paragraph
python src/evaluate.py      # full benchmark across articles + generates plots
```

## Tech Stack

Python · NLTK · scikit-learn (TF-IDF) · NetworkX (PageRank) · pandas · matplotlib

## Future Improvements

- Add abstractive summarization using a transformer model (e.g. BART, T5, Pegasus)
- Support multi-document summarization
- Build a simple web UI (Streamlit/Flask) for pasting text and getting instant summaries
- Evaluate on a standard benchmark dataset (CNN/DailyMail) for comparability
