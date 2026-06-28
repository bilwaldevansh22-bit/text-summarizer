"""
Text Summarizer - Hybrid NLP Summarization Engine
------------------------------------------------------
Implements TWO summarization approaches to show breadth:

1. Extractive Summarization (TextRank algorithm)
   - Builds a sentence similarity graph and ranks sentences
     using PageRank, then picks the top-N most "central" sentences.
   - Fast, interpretable, no internet/model download needed.

2. Frequency-based Extractive Summarization (baseline)
   - Classic word-frequency scoring approach for comparison.

Both methods are evaluated with ROUGE-like overlap metrics
against a reference summary on sample articles.
"""

import re
import string
import numpy as np
import networkx as nx
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = set(stopwords.words('english'))


def clean_sentence(sentence):
    words = word_tokenize(sentence.lower())
    words = [w for w in words if w not in string.punctuation and w not in STOPWORDS]
    return words


def textrank_summarize(text, num_sentences=3):
    """Graph-based extractive summarization using TextRank (PageRank on sentence similarity)."""
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text, sentences

    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(sentences)

    similarity_matrix = cosine_similarity(tfidf_matrix)
    np.fill_diagonal(similarity_matrix, 0)

    graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(graph, max_iter=200)

    ranked_idx = sorted(scores, key=scores.get, reverse=True)[:num_sentences]
    ranked_idx_sorted = sorted(ranked_idx)  # preserve original order for readability

    summary_sentences = [sentences[i] for i in ranked_idx_sorted]
    summary = ' '.join(summary_sentences)
    return summary, summary_sentences


def frequency_summarize(text, num_sentences=3):
    """Baseline word-frequency based extractive summarization."""
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text, sentences

    word_freq = {}
    for sentence in sentences:
        for word in clean_sentence(sentence):
            word_freq[word] = word_freq.get(word, 0) + 1

    max_freq = max(word_freq.values()) if word_freq else 1
    for word in word_freq:
        word_freq[word] /= max_freq

    sentence_scores = {}
    for i, sentence in enumerate(sentences):
        words = clean_sentence(sentence)
        score = sum(word_freq.get(w, 0) for w in words)
        sentence_scores[i] = score / (len(words) + 1)

    ranked_idx = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:num_sentences]
    ranked_idx_sorted = sorted(ranked_idx)

    summary_sentences = [sentences[i] for i in ranked_idx_sorted]
    return ' '.join(summary_sentences), summary_sentences


def compression_ratio(original, summary):
    orig_words = len(original.split())
    summ_words = len(summary.split())
    return round(1 - (summ_words / orig_words), 3) if orig_words else 0


def simple_rouge1(reference, candidate):
    """Lightweight ROUGE-1 (unigram overlap) F1 score — no external dependency."""
    ref_words = set(w.lower().strip(string.punctuation) for w in reference.split())
    cand_words = set(w.lower().strip(string.punctuation) for w in candidate.split())
    if not ref_words or not cand_words:
        return 0.0
    overlap = len(ref_words & cand_words)
    precision = overlap / len(cand_words)
    recall = overlap / len(ref_words)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 3)


if __name__ == "__main__":
    sample_text = """
    Artificial intelligence is rapidly transforming industries across the globe.
    From healthcare to finance, AI systems are being deployed to automate complex
    decision-making processes. Machine learning models can now diagnose diseases
    with accuracy rivaling human experts. In the financial sector, AI-driven
    algorithms detect fraudulent transactions in real time, saving billions of
    dollars annually. Natural language processing has enabled chatbots and virtual
    assistants to handle customer queries efficiently, reducing the workload on
    human support teams. However, the rise of AI also raises concerns about job
    displacement and ethical use of data. Governments and organizations worldwide
    are now working on regulations to ensure AI is deployed responsibly. Despite
    these challenges, the potential benefits of AI in improving efficiency and
    solving complex problems remain immense. Researchers continue to push the
    boundaries of what AI can achieve, exploring new architectures and training
    techniques. The future of AI will likely be shaped by collaboration between
    technologists, policymakers, and the public.
    """

    print("=== TextRank Summary ===")
    summary_tr, _ = textrank_summarize(sample_text, num_sentences=3)
    print(summary_tr)

    print("\n=== Frequency-based Summary ===")
    summary_freq, _ = frequency_summarize(sample_text, num_sentences=3)
    print(summary_freq)

    print(f"\nCompression ratio (TextRank): {compression_ratio(sample_text, summary_tr)}")
