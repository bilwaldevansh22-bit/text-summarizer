"""
Text Summarizer - Evaluation & Benchmarking
------------------------------------------------
Runs both summarization methods (TextRank vs Frequency-based)
across multiple sample articles, computes compression ratio and
ROUGE-1 F1 score against human-written reference summaries, and
generates comparison visualizations.
"""

import json
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import sys
sys.path.append('/home/claude/projects/text-summarizer/src')
from summarizer import textrank_summarize, frequency_summarize, compression_ratio, simple_rouge1

OUTPUT_DIR = '/home/claude/projects/text-summarizer/outputs'
DATA_DIR = '/home/claude/projects/text-summarizer/data'

ARTICLES = [
    {
        "title": "AI in Industry",
        "text": """Artificial intelligence is rapidly transforming industries across the globe.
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
        solving complex problems remain immense.""",
        "reference": """AI is transforming healthcare and finance through automation and fraud
        detection, while raising concerns about job displacement, prompting governments
        to consider regulation despite AI's immense potential benefits."""
    },
    {
        "title": "Climate Change Impact",
        "text": """Climate change continues to pose a significant threat to global ecosystems
        and human societies. Rising global temperatures are causing more frequent and
        severe weather events, including hurricanes, droughts, and floods. Polar ice
        caps are melting at an unprecedented rate, contributing to rising sea levels
        that threaten coastal communities worldwide. Agricultural productivity is also
        being affected, with changing rainfall patterns disrupting traditional farming
        cycles in many regions. Scientists warn that without immediate and coordinated
        global action to reduce greenhouse gas emissions, these effects will worsen
        substantially over the coming decades. Renewable energy adoption, reforestation
        efforts, and international climate agreements are seen as critical steps toward
        mitigating the worst outcomes. Many countries have pledged to reach net-zero
        emissions by 2050, though progress varies significantly across nations.""",
        "reference": """Climate change is causing severe weather, melting ice caps, and
        disrupted agriculture, requiring urgent global action through renewable energy
        and emission reduction commitments."""
    },
    {
        "title": "Remote Work Trends",
        "text": """The shift to remote work has fundamentally changed how companies operate
        since the global pandemic accelerated this transition. Many organizations have
        adopted hybrid models, allowing employees to split time between home and office
        environments. Studies show that remote work can increase productivity for certain
        tasks while creating challenges for collaboration and company culture. Employees
        report greater flexibility and improved work-life balance, though some struggle
        with isolation and blurred boundaries between personal and professional life.
        Companies are investing heavily in digital collaboration tools and cybersecurity
        infrastructure to support distributed teams. Real estate markets in major cities
        have also been affected, as demand for large office spaces declines while suburban
        and rural housing markets see increased interest from remote workers seeking more
        space and lower costs of living.""",
        "reference": """Remote work has changed company operations through hybrid models,
        offering flexibility but creating collaboration challenges, while reshaping real
        estate demand away from city offices."""
    },
]


def run_benchmark():
    rows = []
    for article in ARTICLES:
        text = article['text']
        reference = article['reference']

        t0 = time.time()
        tr_summary, _ = textrank_summarize(text, num_sentences=3)
        tr_time = time.time() - t0

        t0 = time.time()
        freq_summary, _ = frequency_summarize(text, num_sentences=3)
        freq_time = time.time() - t0

        rows.append({
            'article': article['title'],
            'method': 'TextRank',
            'compression_ratio': compression_ratio(text, tr_summary),
            'rouge1_f1': simple_rouge1(reference, tr_summary),
            'time_seconds': round(tr_time, 4),
            'summary_word_count': len(tr_summary.split()),
        })
        rows.append({
            'article': article['title'],
            'method': 'Frequency-based',
            'compression_ratio': compression_ratio(text, freq_summary),
            'rouge1_f1': simple_rouge1(reference, freq_summary),
            'time_seconds': round(freq_time, 4),
            'summary_word_count': len(freq_summary.split()),
        })

    df = pd.DataFrame(rows)
    df.to_csv(f'{OUTPUT_DIR}/benchmark_results.csv', index=False)

    # Visualization 1: ROUGE-1 F1 comparison
    pivot = df.pivot(index='article', columns='method', values='rouge1_f1')
    pivot.plot(kind='bar', figsize=(8, 5), color=['#2563eb', '#f59e0b'])
    plt.title('ROUGE-1 F1 Score: TextRank vs Frequency-based')
    plt.ylabel('ROUGE-1 F1 Score')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/rouge_comparison.png', dpi=150)
    plt.close()

    # Visualization 2: Compression ratio comparison
    pivot2 = df.pivot(index='article', columns='method', values='compression_ratio')
    pivot2.plot(kind='bar', figsize=(8, 5), color=['#16a34a', '#dc2626'])
    plt.title('Compression Ratio: TextRank vs Frequency-based')
    plt.ylabel('Compression Ratio (higher = shorter summary)')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/compression_comparison.png', dpi=150)
    plt.close()

    summary_stats = df.groupby('method')[['compression_ratio', 'rouge1_f1', 'time_seconds']].mean().round(4)

    results = {
        'per_article_results': df.to_dict(orient='records'),
        'average_by_method': summary_stats.to_dict(orient='index'),
        'best_method_by_rouge1': summary_stats['rouge1_f1'].idxmax(),
    }

    with open(f'{OUTPUT_DIR}/model_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    return df


if __name__ == "__main__":
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    # Save sample articles as a "dataset" for the repo
    with open(f'{DATA_DIR}/sample_articles.json', 'w') as f:
        json.dump(ARTICLES, f, indent=2)
    run_benchmark()
