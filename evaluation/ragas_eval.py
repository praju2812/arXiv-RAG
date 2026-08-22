"""Ragas evaluation script for arXiv RAG demo."""
import json
import os
import sys
from pathlib import Path

 # Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent)) 
from langchain_groq import ChatGroq

from langchain_huggingface import HuggingFaceEmbeddings

from typing import Dict, List
from src.pipeline import Pipeline
from datasets import Dataset
from ragas import evaluate 
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from ragas.run_config import RunConfig

from dotenv import load_dotenv
load_dotenv()

class RagasEvaluator:
    """
    Evaluator for the RAG demo using RAGAS framework.
    """
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def load_test_queries(self, filepath) -> List[Dict]:
        """Load test queries from a JSON file."""
        try:
            with open(filepath, 'r') as f:
                queries = json.load(f)
        except Exception as e:
            print(f"Error occurred while loading test queries from {filepath}")
            print(f"Error: {e}")
            queries = []
        return queries
    
    def prepare_ragas_dataset(self, test_queries, pipeline) -> Dataset:
        """
        Prepare a RAGAS-compatible dataset from test queries and pipeline results.
        
        Args:
            test_queries: List of test query dictionaries.
            pipeline: The RAG pipeline to run queries through.
        """
        # Initialize empty dict with 4 keys
        data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
        }
        successful= 0
        error_count= 0

        for i,test_query in enumerate(test_queries):

            print(f"Processing query {i+1}/{len(test_queries)}: {test_query['query']}")
            #  Get query text and ground truth
            query_text= test_query["query"]
            ground_truth= test_query.get("ground_truth", "")


            # Run the pipeline to get answer and relevant papers
            try:
                result= pipeline.run(query_text)
                successful+=1
            except Exception as e:
                error_count+=1
                print(f"Error occurred while running pipeline for query: {query_text}")
                print(f"Error: {e}")
                continue

            answer= result["answer"]
            relevant_papers= result["papers"]
            abstracts = [paper["abstract"] for paper in relevant_papers]

            # Append everything to the dict

            data["question"].append(query_text)
            data["answer"].append(answer)
            data["contexts"].append(abstracts)
            data["ground_truth"].append(ground_truth)

        print(f"Successfully processed {successful} queries, {error_count} errors.")

        # Convert dict to Dataset object
        ragas_dataset = Dataset.from_dict(data)

        # Return it
        return ragas_dataset

if __name__ == "__main__":
    # Initialise the pipeline
    print("Initialising the pipeline.")
    pipeline = Pipeline(retriever_strategy='specter')

    # Initialise the evaluator
    print("Initialising the RAGAS evaluator.")
    evaluator = RagasEvaluator(pipeline)

    # Load test queries
    print("Loading test queries...")
    test_queries = evaluator.load_test_queries("data/test_queries.json")

    # Prepare RAGAS dataset
    print("Preparing RAGAS dataset using test queries and pipeline.")
    ragas_dataset = evaluator.prepare_ragas_dataset(test_queries, pipeline)
    print(f"Loaded {len(test_queries)} test queries")

    # After preparing the dataset (around line 130)
    print("GENERATED ANSWERS - INSPECT THESE FOR FAITHFULNESS ISSUES")

    for i in range(len(ragas_dataset)):
        print(f"QUERY {i+1}: {ragas_dataset[i]['question']}")
        print(f"\nGENERATED ANSWER:\n{ragas_dataset[i]['answer']}")
        print(f"\nCONTEXTS PROVIDED ({len(ragas_dataset[i]['contexts'])} papers):")
        for j, context in enumerate(ragas_dataset[i]['contexts'][:2], 1):  # Show first 2
            print(f"\n  Paper {j}: {context[:200]}...")  # First 200 chars

    print("NOW RUNNING RAGAS EVALUATION...")

    run_config = RunConfig(max_workers=2, timeout=300, max_retries=10, max_wait=60)

    # Configure RAGAS - LLM
    print("\nConfiguring RAGAS to use Groq LLM for evaluation...")
    groq_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
    max_tokens=2048,   # clears the earlier truncation; 8B is verbose on faithfulness
    n=1,
    )

    # Configure RAGAS to use HuggingFace for embeddings
    print("Configuring RAGAS to use HuggingFace embeddings.")
    hf_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Evaluate using RAGAS
    print("Evaluating using RAGAS ")
    answer_relevancy.strictness = 1
    results = evaluate(ragas_dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall], llm=groq_llm, embeddings=hf_embeddings, run_config=run_config)

    # Print results
    df = results.to_pandas()
    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    results_dict = {col: float(df[col].mean()) for col in metric_cols if col in df.columns}
    print("Evaluation Results:")
    for metric, score in results_dict.items():
        print(f"{metric}: {score}")

    # Save results to a JSON file
    # convert all values to float for JSON serialization
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "ragas_results.json"

    with open(output_file, "w") as f:
        json.dump(results_dict, f, indent=4)

    print(f"\n Results saved to {output_file}")
        