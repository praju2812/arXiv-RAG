"""

Pipeline module that orchestrates the retrieval and generation of answers based on a query.
This module defines the Pipeline class, which integrates the Retriever and Generator components to process a query and return a generated answer along with relevant research papers.

"""

import sys

from src.retriever import Retriever
from src.generator import Generator 
from src.retrievers.hybrid_retriever import HybridRetriever
from src.retrievers.bm25_retriever import BM25Retriever

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # Add project root to path

class Pipeline:
    """
    Main pipeline function to process the query and return answer + papers

    Args:
        query (str): The input query string

    Returns:
        dict: A dictionary containing the generated answer and retrieved papers
    """

    def __init__(self, retriever_strategy: str = "hybrid"):
        """
        Initialize the Pipeline with a specified retrieval strategy.
        """
        if retriever_strategy == "hybrid":
            self.retriever = HybridRetriever(documents_path="data/arxiv_cs_ml_subset.jsonl")
        elif retriever_strategy == "bm25":
            self.retriever = BM25Retriever(documents_path="data/arxiv_cs_ml_subset.jsonl")
        elif retriever_strategy == "specter":
            self.retriever = Retriever()
        self.generator = Generator()

    def run ( self, query: str) -> dict:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        
        retrieved_papers = self.retriever.retrieve(query,k=3)
        abstracts = [paper["abstract"] for paper in retrieved_papers]

        if abstracts:
            try:
                answer = self.generator.generate_answers(query=query, context=abstracts)
            except Exception as e:
                raise RuntimeError(f"Error generating answer: {e}")
        else:
            raise ValueError("No relevant papers found.")

        return {
            "answer": answer,
            "papers": retrieved_papers
        }

if __name__ == "__main__":
    pipeline = Pipeline()
    query = "What are the latest advancements in machine learning?"
    result = pipeline.run(query)
    print("Generated Answer:")
    print(result["answer"])
    print("\nRetrieved Papers:")
    for paper in result["papers"]:
        print(f"- {paper['title']} by {paper['authors']} (ID: {paper['id']})")