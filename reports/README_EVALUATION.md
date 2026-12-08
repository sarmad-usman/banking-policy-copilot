# Evaluation notes

Run the two scripts from the project root after installing requirements and building the index.

- `compare_chunking.py`: evaluates configurations A/B/C with fixed source labels and keyword relevance judgments.
- `evaluate.py`: compares dense, BM25 and RRF hybrid on the same 60 questions, top-k=3.

The scripts generate JSON result files locally. This package does not include invented benchmark numbers. The current automatic answer metric checks expected keywords, so it should be supplemented with a manual review of factual correctness, evidence support and citation meaning. Latency varies by CPU, model warm-up, disk and network.
