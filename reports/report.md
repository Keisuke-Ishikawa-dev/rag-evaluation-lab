# RAG Retrieval Evaluation

| Configuration | Chunks | Recall@K | MRR | Context precision | Term coverage | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| fixed size=45 overlap=10 k=3 | 18 | 1.000 | 1.000 | 0.722 | 0.528 | 0.026 ms |
| fixed size=80 overlap=15 k=3 | 12 | 1.000 | 1.000 | 0.611 | 0.528 | 0.021 ms |
| paragraph size=90 overlap=0 k=3 | 6 | 1.000 | 1.000 | 0.389 | 0.528 | 0.018 ms |

Best configuration: **{'strategy': 'fixed', 'size': 45, 'overlap': 10, 'k': 3, 'retriever': 'bm25'}**
