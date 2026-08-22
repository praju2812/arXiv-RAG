"""
BM25 Retriever module for document retrieval using the BM25 algorithm. BM25 stores all tokenised documents and computes score for each document based on the query. 
The score is a measure of relevance of the document to the query. The higher the score, the more relevant the document is to the query.
The score is calculated using the formula:
score(D, Q) = sum( IDF(t) * (f(t, D) * (k1 + 1)) / (f(t, D) + k1 *(1 - b + b * (|D| / avgdl))) )
where:
    - D is the document
    - Q is the query
    - t is a term in the query
    - f(t, D) is the term frequency of t in D
    - |D| is the length of the document D in words
    - avgdl is the average document length in the corpus
    - k1 and b are hyperparameters that control the term frequency saturation and length normalization respectively
    - IDF(t) is the inverse document frequency of term t, calculated as:
        IDF(t) = log((N - n(t) + 0.5) / (n(t) + 0.5) + 1)
        where:
            - N is the total number of documents in the corpus
            - n(t) is the number of documents containing term t
            
"""

from pydoc import doc

from rank_bm25 import BM25Okapi
from typing import List, Dict
import numpy as np
import json

class BM25Retriever:
    """
    Sparse retrieval using BM25. 
    Arguments:
        documents_path: Path to the JSONL file containing the documents.
        k1: Term frequency saturation parameter (default: 1.5).
        b: Length normalization parameter (default: 0.75).
    """
    
    def __init__(self, documents_path: str, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 retriever.
        
        Args:
            documents_path: Path to arxiv_cs_ml_subset.jsonl
            k1: Term frequency saturation parameter
            b: Length normalization parameter
        """
        # Load documents
        self.documents= self._load_documents(documents_path)

        # Tokenize documents
        self.tokenized_docs= [self._tokenize(doc['title'] + ' ' + doc['abstract']) for doc in self.documents]

        # Build BM25 index
        
        self.bm25= BM25Okapi(self.tokenized_docs, k1=k1, b=b)
    
    def _load_documents(self, path: str) -> List[Dict]:
        """Load papers from JSONL file."""

        with open(path, 'r') as f:
            return [json.loads(line) for line in f]
         
    def _tokenize(self, text: str) -> List[str]:
        """Split text into lowercase words."""
        return text.lower().split()
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """ Tokenise the query similar to how documents are tokenised. Retrieve top-k papers for query."""

        # Tokenize the query
        tokenized_query= self._tokenize(query)

        # Get scores for all documents based on the query
        scores= self.bm25.get_scores(tokenized_query)

        # Get indices of top-k scores
        top_k_indices= np.argsort(scores)[::-1][:k]
        
        # Return the top-k documents with scores
        result_docs=[]
        for idx in top_k_indices:
            # Get the document and add the score to it
            copy_doc= self.documents[idx].copy()
            copy_doc['score']= scores[idx]
            result_docs.append(copy_doc)
        return result_docs
    
# test the BM25Retriever
if __name__ == "__main__":
    # Example usage
    retriever= BM25Retriever(documents_path="/Users/prajaktapriyadarsini/Documents/Projects/arXiv-RAG/data/arxiv_cs_ml_subset.jsonl")
    query= "What are the latest advancements in machine learning?"
    results= retriever.retrieve(query, k=5)
    for res in results:
        print(f"Title: {res['title']}, Score: {res['score']}")


