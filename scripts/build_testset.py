"""
One helper to build a good test set, run top to bottom:
  1. explore()        -> see what topics the corpus actually covers
  2. dump_abstracts() -> read top papers per query, to write grounded ground truths
  3. validate()       -> flag queries that retrieve nothing decent

Run from project root:  python scripts/build_testset.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retriever import Retriever
from src.retrievers.bm25_retriever import BM25Retriever
from src.retrievers.hybrid_retriever import HybridRetriever

# ---------------- config ----------------
DATA_PATH = "data/arxiv_cs_ml_subset.jsonl"

STOPWORDS = {
    "for", "and", "of", "a", "in", "with", "the", "on", "to", "an", "is", "are",
    "using", "based", "via", "from", "we", "our", "by", "at", "as", "this", "that",
    "learning"
}

CANDIDATE_QUERIES = [
    # Keyword-heavy (BM25 should shine)
    "What are adversarial attacks on neural networks?",
    "How does image segmentation work in deep learning?",
    "What is reinforcement learning used for?",
    "How do graph neural networks work?",
    "What methods exist for object detection?",
    "What is knowledge distillation in neural networks?",
    "How do multi-armed bandit algorithms work?",             
    "What are kernel methods used for in classification?",     
    "How does transfer learning work in deep networks?",
    "How does variational inference work?",                    
    # Conceptual / semantic (dense should shine)
    "How can models be made robust to noisy data?",
    "How do you reduce the computational cost of training large models?",
    "How do models handle limited labeled data?",
    "How is uncertainty estimated in machine learning predictions?",
    "How can neural networks be compressed for efficiency?",
    "What approaches improve generalization in deep learning?",
    "How do models deal with imbalanced datasets?",
    "How is model performance evaluated on out-of-distribution data?",
    "How can training be made more sample-efficient?",
    "What techniques prevent overfitting in deep networks?",
    # Mixed
    "How are convolutional neural networks used for image classification?",
    "What optimization methods are used to train deep networks?",
    "How does adversarial training improve robustness?",
    "How are graph methods applied to node classification?",
    "What are the challenges in medical image segmentation?",
    "How is reinforcement learning applied to control problems?",
    "How is uncertainty quantified with Bayesian methods?",    
    "What methods exist for anomaly detection?",
]

def explore(filepath: str = DATA_PATH):
    """
    Print what's in the corpus so you can pick queries that land on real content.
    Shows: total count, date range, top categories, sample titles, keyword frequency.
    """
    with open(filepath) as f:
        papers = [json.loads(line) for line in f]

    print(f"\nTotal papers: {len(papers)}")

    # Date range 
    dates = [p.get("update_date", "") for p in papers if p.get("update_date")]
    if dates:
        print(f"Date range: {min(dates)} to {max(dates)}")

    # Categories
    all_categories = []
    for paper in papers:
        all_categories.extend(paper.get("categories", "").split())
    print("\nTop 10 categories:")
    for cat, count in Counter(all_categories).most_common(10):
        print(f"  {cat}: {count} papers")

    # Sample titles
    print("\nSample titles:")
    for paper in papers[:20]:
        print(f"  {paper.get('title', 'No title')}")

    # Keyword frequency: whole tokens, stopwords and short tokens removed
    keyword_freq = Counter()
    for paper in papers:
        for word in paper.get("title", "").lower().split():
            word = word.strip(".,:()-\"'")
            if word in STOPWORDS or len(word) <= 2:
                continue
            keyword_freq[word] += 1
    print("\nTop 25 keywords:")
    for word, count in keyword_freq.most_common(25):
        print(f"  {word}: {count}")


def dump_abstracts(queries=CANDIDATE_QUERIES, k: int = 3):
    """
    For each query, print the top-k retrieved abstracts so you can hand-write
    a ground truth grounded ONLY in what these abstracts actually say.

    Uses the HYBRID retriever: broadest recall, so the ground truth you write
    is answerable by all three strategies you'll later compare.

    save the results to evaluation/ground_truth_draft.md
    """
    retriever = HybridRetriever(documents_path=DATA_PATH)

    for query in queries:
        print(f"Processing Query: {query}")

        results = retriever.retrieve(query, k=k)
        if not results:
            print("  NO RESULTS - drop or rephrase this query")
            continue

        # for i, doc in enumerate(results, 1):
        #     if "title" in doc and "abstract" in doc:
        #         print(f"\n{i}. Title: {doc['title']}")
        #         print(f"   Abstract: {doc['abstract'][:600]}...")
        #     else:
        #         print(f"\n{i}. Document missing title or abstract: {doc}")

        # Save to file for later reference
        with open("evaluation/ground_truth_draft.md", "a") as f:
            f.write(f"\n{'=' * 70}\n")
            f.write(f"Query: {query}\n")
            f.write(f"{'=' * 70}\n")
            for i, doc in enumerate(results, 1):
                if "title" in doc and "abstract" in doc:
                    f.write(f"\n{i}. Title: {doc['title']}\n")
                    f.write(f"   Abstract: {doc['abstract'][:600]}...\n")
                else:
                    f.write(f"\n{i}. Document missing title or abstract: {doc}\n")


def validate(queries=CANDIDATE_QUERIES, k: int = 3):
    """
    Sanity-check each query retrieves something decent before it enters the set.
    Shows BM25 top-k (by score), SPECTER top-k (by distance), and their overlap,
    then warns on weak retrieval. Reports each retriever independently so one
    empty result never hides the other's output.
    """
    bm25 = BM25Retriever(documents_path=DATA_PATH)
    specter = Retriever(collection_name="arxiv_papers", persist_dir="./chroma_db")

    for query in queries:
        print(f"\n{'=' * 70}")
        print(f"Query: {query}")
        print("=" * 70)

        # BM25
        print("\nBM25 Results:")
        bm25_results = bm25.retrieve(query, k=k)
        if not bm25_results:
            print("  NO RESULTS")
        else:
            for i, doc in enumerate(bm25_results, 1):
                print(f"{i}. [Score: {doc['score']:.1f}] {doc['title'][:60]}")
            if bm25_results[0]["score"] < 10:
                print("  Warning: low BM25 score - may lack relevant papers")

        # SPECTER
        print("\nSPECTER Results:")
        specter_results = specter.retrieve(query)
        if not specter_results:
            print("  NO RESULTS")
        else:
            for i, doc in enumerate(specter_results[:k], 1):
                print(f"{i}. [Dist: {doc['distance']:.1f}] {doc['title'][:60]}")
            if specter_results[0]["distance"] > 0.35:
                print("  Warning: high SPECTER distance - may lack relevant papers")

        # Overlap (only if both returned something)
        if bm25_results and specter_results:
            bm25_ids = {doc["id"] for doc in bm25_results}
            specter_ids = {doc["id"] for doc in specter_results[:k]}
            print(f"\nOverlap: {len(bm25_ids & specter_ids)}/{k}")


def main():
    # explore()
    dump_abstracts()
    # validate()


if __name__ == "__main__":
    main()