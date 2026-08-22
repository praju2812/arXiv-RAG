"""
Validate test queries work with your dataset.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retriever import Retriever
from src.retrievers.bm25_retriever import BM25Retriever

def main():
    print("Initializing retrievers...")
    
    specter = Retriever(
        collection_name="arxiv_papers",
        persist_dir="./chroma_db"
    )
    
    bm25 = BM25Retriever(
        documents_path="/Users/prajaktapriyadarsini/Documents/Projects/arXiv-RAG/data/arxiv_cs_ml_subset.jsonl"  # ← CORRECT filename
    )
    
    # Test queries from your test_queries.json
    test_queries = [
        "How does deep reinforcement learning work for game playing?",
        "What are convolutional neural networks used for in image recognition?",
        "How does self-attention work in transformer models?",
    ]
    
    for query in test_queries:
        print(f"\n{'='*70}")
        print(f"Query: {query}")
        print('='*70)
        
        # BM25
        print(f"\n🔵 BM25 Results:")
        bm25_results = bm25.retrieve(query, k=3)
        for i, doc in enumerate(bm25_results, 1):
            print(f"{i}. [Score: {doc['score']:.1f}] {doc['title'][:60]}")
        
        # SPECTER
        print(f"\n🟢 SPECTER Results:")
        specter_results = specter.retrieve(query)
        for i, doc in enumerate(specter_results[:3], 1):
            print(f"{i}. [Dist: {doc['distance']:.1f}] {doc['title'][:60]}")
        
        # Check overlap
        bm25_ids = {doc['id'] for doc in bm25_results}
        specter_ids = {doc['id'] for doc in specter_results[:3]}
        overlap = bm25_ids & specter_ids
        
        print(f"\n📊 Overlap: {len(overlap)}/3")
        
        # Quality check
        if bm25_results[0]['score'] < 10:
            print("⚠️  Warning: Low BM25 score - might not have relevant papers")
        if specter_results[0]['distance'] > 150:
            print("⚠️  Warning: High SPECTER distance - might not have relevant papers")

if __name__ == "__main__":
    main()