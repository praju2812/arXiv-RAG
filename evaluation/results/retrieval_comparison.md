
## Retrieval Strategy Comparison

Evaluated on 12 test queries retrieving top-5 papers per query.

### Overlap Analysis

| Comparison | Avg Overlap (/5) | Agreement % |
|------------|-------------------|-------------|
| BM25 ∩ SPECTER | 0.17 | 3.3% |
| BM25 ∩ Hybrid | 2.75 | 55.0% |
| SPECTER ∩ Hybrid | 1.75 | 35.0% |

**Key Finding:** BM25 and SPECTER have low overlap (3.3%), confirming they capture different aspects of relevance. Hybrid retrieval combines both strategies using Reciprocal Rank Fusion (RRF).

### When to Use Each Strategy

- **BM25 (Sparse):** Best for exact keyword matches ("BERT", "YOLO", specific model names)
- **SPECTER (Dense):** Best for semantic similarity ("language models" ≈ "transformers")  
- **Hybrid (RRF):** Best general-purpose strategy - combines strengths of both
