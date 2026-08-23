"""
Hybrid Retriever Module
This module implements a hybrid retrieval strategy that combines the strengths of both BM25 and Specter.
BM25 is a sparse retrieval method that excels at keyword matching, while Specter is a dense retrieval method that captures semantic meaning. 
By combining these two methods using Reciprocal Rank Fusion (RRF), the HybridRetriever aims to provide more accurate and relevant document retrieval results.

RRF Formula:
RRF(d) = sum(1 / (k + rank_i(d))) for i in {BM25, Specter}
where:
- d is a document
- rank_i(d) is the rank of document d in the i-th retrieval method (BM25 or Specter)
- k is a constant (default: 60) that controls the influence of lower-ranked documents.
A higher k value reduces the influence of lower-ranked documents, while a lower k value increases their influence.
"""

from typing import Dict, List
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrievers.bm25_retriever import BM25Retriever
from src.retriever import Retriever

class HybridRetriever: 
    """
    Combines BM25 (sparse) and SPECTER (dense) retrievers using Reciprocal Rank Fusion.
    """

    def __init__(self, k=60, documents_path: str = "data/arxiv_cs_ml_subset.jsonl"):
        """
        Initialize the HybridRetriever with BM25 and Specter retrievers.
        
        Args:
            bm25_retriever: An instance of BM25Retriever
            specter_retriever: An instance of SPECTERRetriever
            k (int): The RRF constant that controls the influence of lower-ranked documents.
        """
        self.bm25_retriever =BM25Retriever(documents_path)
        self.specter_retriever = Retriever()
        self.k = k

    def retrieve(self, query: str, k: int = 3, fetch_size: int = 20) -> List[Dict]:
        """
        Retrieve top k papers using hybrid approach.
        
        Args:
            query: User query string
            k: Number of final results to return
            fetch_size: How many results to fetch from each retriever before fusion
                    (larger = more comprehensive but slower)
        
        Returns:
            List of paper dicts with keys: id, rrf_score, abstract, authors, title, categories
            Sorted by RRF score (descending)
        """
        # Retrieve results from both retrievers
        bm_25_results = self.bm25_retriever.retrieve(query, k=fetch_size)
        specter_results = self.specter_retriever.retrieve(query, k=fetch_size)

        # Create a dictionary to hold RRF scores
        rrf_scores = self._compute_rrf_scores(bm_25_results, specter_results)

        # Get the unique papers from both results
        # Add RRF scores to the paper dict
        paper_dict={}
        for paper in bm_25_results:
            paper['rrf_score'] = rrf_scores.get(paper['id'], 0)
            paper_dict[paper['id']] = paper

        for paper in specter_results:
            if paper['id'] not in paper_dict:
                paper['rrf_score'] = rrf_scores.get(paper['id'], 0)
                paper_dict[paper['id']] = paper

       
        # Return the top k results
        return sorted(paper_dict.values(), key=lambda x: x['rrf_score'], reverse=True)[:k]
    

    def _compute_rrf_scores(self, bm_25_results: List[Dict], specter_results: List[Dict]) -> Dict[str, float]:
        """
        Compute RRF scores for papers from both BM25 and Specter results.
        RRF score is calculated as 1 / (k + rank + 1) to avoid division by zero and to give higher weight to top-ranked papers

        
        Args:
            bm_25_results: List of paper dicts from BM25 retriever
            specter_results: List of paper dicts from Specter retriever
        Returns:
            Dictionary mapping paper IDs to their RRF scores
        """
        rrf_scores = {}
        # Compute RRF scores for BM25 results
        for rank, paper in enumerate(bm_25_results):
            # calculate bm25 RRF score and add to the dictionary
            rrf_scores[paper['id']] = rrf_scores.get(paper['id'], 0) + 1 / (self.k + rank + 1)

        # Compute RRF scores for Specter results
        for rank, paper in enumerate(specter_results):
            # calculate specter RRF score and add to the dictionary
            rrf_scores[paper['id']] = rrf_scores.get(paper['id'], 0) + 1 / (self.k + rank + 1)

        return rrf_scores

    
    def get_retrieval_details(
        self, 
        query: str, 
        k: int = 3, 
        fetch_size: int = 20
    ) -> Dict:
        """
        Return detailed retrieval information for analysis/debugging.
        
        This is useful for understanding WHY hybrid retrieval improves results.
        
        Returns:
            Dict with keys:
                - hybrid_results: Final hybrid results
                - bm25_only: Papers only in BM25 top-k
                - specter_only: Papers only in SPECTER top-k
                - overlap: Papers in both top-k lists
        """

        # Retrieve results from both retrievers
        bm_25_results = self.bm25_retriever.retrieve(query, k=fetch_size)
        specter_results = self.specter_retriever.retrieve(query, k=fetch_size)
        hybrid_results = self.retrieve(query, k=k, fetch_size=fetch_size)

        # Analyze overlap in top-k
        bm25_ids = {p['id'] for p in bm_25_results[:k]}
        specter_ids = {p['id'] for p in specter_results[:k]}
        
        overlap_ids = bm25_ids & specter_ids
        bm25_only_ids = bm25_ids - specter_ids
        specter_only_ids = specter_ids - bm25_ids

        return {
            "hybrid_results": hybrid_results,
            "bm25_only": [p for p in bm_25_results if p['id'] in bm25_only_ids],
            "specter_only": [p for p in specter_results if p['id'] in specter_only_ids],
            "overlap": [p for p in bm_25_results if p['id'] in overlap_ids] + [p for p in specter_results if p['id'] in overlap_ids]    
        }
        


if __name__ == "__main__":
    hybrid_retriever = HybridRetriever()
    query = "What are the latest advancements in machine learning?"
    results = hybrid_retriever.retrieve(query, k=3)
    print("Hybrid Retrieval Results:")
    for paper in results:
        print(f"- {paper['title']} (RRF Score: {paper['rrf_score']:.4f})")