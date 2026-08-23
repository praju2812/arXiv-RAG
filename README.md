---
title: arXiv RAG
emoji: 📚
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.35.0
app_file: app/streamlit_app.py
pinned: false
---

# arXiv-RAG

Retrieval-Augmented Generation over ~5,000 arXiv CS/ML paper abstracts. Ask a natural-language question and get an answer grounded in the retrieved papers, with the source papers shown alongside.

**Live demo:** https://huggingface.co/spaces/Prajakta2812/arxiv-rag

## Results

Three retrieval strategies compared with RAGAS on a 28-query benchmark. Judge model: `llama3.1:8b` served locally via Ollama. Scores are averaged across queries.

| Metric            | Dense (SPECTER) | BM25  | Hybrid (RRF) | Hybrid vs Dense |
|-------------------|:---------------:|:-----:|:------------:|:---------------:|
| Context recall    | 0.539           | 0.669 | **0.790**    | **+47%**        |
| Context precision | 0.866           | 0.824 | **0.941**    | **+9%**         |
| Faithfulness      | 0.638           | 0.727 | 0.587        | −8%             |
| Answer relevancy  | 0.669           | 0.743 | 0.687        | +3%             |

Reading: hybrid retrieval (BM25 + dense, fused with Reciprocal Rank Fusion) returns the most complete and precise context, improving context recall by 47% and context precision by 9% over the dense baseline. BM25 alone produces the most faithful answers, because its tightly keyword-matched abstracts keep the generator close to the source text. No single strategy wins every metric.

The judge is an 8B local model and the benchmark is 28 queries, so treat the absolute values as indicative and focus on the relative differences.

## Architecture

```
Query
  ├─ BM25 (sparse, rank-bm25)
  └─ SPECTER dense embeddings (cosine, L2-normalized) → ChromaDB
        └─ Reciprocal Rank Fusion → top-3 abstracts
              └─ LLM (Groq gpt-oss-20b on the Space; Ollama locally)
                    └─ grounded answer + source papers
```

## Stack

- **Embeddings:** SPECTER (`allenai/specter`), 768-dim, designed for scientific document representation
- **Retrieval:** dense (ChromaDB, cosine, L2-normalized) and sparse (BM25), fused with Reciprocal Rank Fusion
- **Generation:** configurable via `GENERATOR_MODEL` — Groq (`openai/gpt-oss-20b`) in the deployed Space, Ollama (`llama3.1:8b`) locally
- **Evaluation:** RAGAS (faithfulness, answer relevancy, context precision, context recall)
- **UI:** Streamlit

## Data

Built from the [arXiv metadata dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) on Kaggle, filtered to a focused subset:

- **Categories:** `cs.LG`, `cs.AI`, `cs.CL`, `cs.CV`, `stat.ML`
- **Size:** 5,000 papers, filtered by category and an update-date cutoff (2024-01-01)
- **Fields:** `id`, `title`, `abstract`, `authors`, `categories`, `update_date`

The full snapshot (~4GB) is stream-processed into a ~7MB filtered file; see `scripts/prepare_data.py`.

Note: `update_date` is when the arXiv record was last updated, not the publication date, so the subset includes older papers whose metadata was updated recently.

Reproduce the subset:
1. Download `arxiv-metadata-oai-snapshot.json` from Kaggle
2. Place it in `data/`
3. Run `python scripts/prepare_data.py`

## Run locally

```bash
git clone https://github.com/praju2812/arXiv-RAG.git
cd arXiv-RAG
pip install -r requirements.txt
```

Set environment variables in a `.env` file:

```
GENERATOR_MODEL=llama3.1:8b      # local Ollama, or a Groq model id
GROQ_API_KEY=...                 # only needed for a Groq model
HF_TOKEN=...                     # to download the SPECTER model
```

Local generation uses Ollama, so install it and pull the model:

```bash
ollama pull llama3.1:8b
```

Build the index (after preparing the data), then start the app:

```bash
python scripts/build_index.py
streamlit run app/streamlit_app.py
```

## Evaluation

```bash
python evaluation/ragas_eval.py
```

Runs RAGAS across the retrieval strategies and writes per-strategy scores and a comparison table to `evaluation/results/`. The judge model is read from `JUDGE_MODEL` (local Ollama by default), so evaluation runs offline with no API cost.

## Project structure

```
src/
  embeddings.py        SPECTER embedder (L2-normalized)
  vector_store.py      ChromaDB wrapper (cosine space)
  retriever.py         dense retriever
  retrievers/          bm25_retriever.py, hybrid_retriever.py (RRF)
  pipeline.py          retrieve (k=3) then generate
  generator.py         Groq or Ollama, selected by GENERATOR_MODEL
evaluation/
  ragas_eval.py        multi-strategy RAGAS evaluation
  results/             strategy_comparison.{json,md}
scripts/
  prepare_data.py      filter the arXiv metadata dump
  build_index.py       embed and index into ChromaDB
  build_testset.py     corpus exploration and query validation
app/
  streamlit_app.py     demo UI
```

## Limitations

- 5,000-paper subset, abstracts only (no full text).
- Evaluated on 28 queries with a local 8B judge, so results are indicative rather than a large-scale benchmark.
- Corpus coverage is uneven across ML subfields, so some topics retrieve better than others.
- The deployed demo generates with a different model (`gpt-oss-20b`) than the local evaluation (`llama3.1:8b`). The reported scores describe the evaluation setup; the retrieval metrics (recall, precision) are independent of the generation model.

## License

MIT