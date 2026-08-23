"""Ragas evaluation script for arXiv RAG demo."""
import json
import os
import sys
from pathlib import Path

 # Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent)) 
from langchain_ollama import ChatOllama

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
print(repr(os.getenv('JUDGE_MODEL')))
from ragas.metrics import answer_relevancy

STRATEGIES  = ["specter", "bm25", "hybrid"]  # "specter" = dense baseline
BASELINE    = "specter"
METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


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

    @staticmethod
    def score_dataset(dataset, judge, embeddings, run_config):
        """
        Run RAGAS on the dataset and evaluate the metrics.
        Return a dict of mean scores for each metric in METRIC_NAMES.
        """

        # evaluate the dataset using RAGAS
        print("Evaluating using RAGAS ")
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

        results = evaluate(dataset, metrics=metrics, llm=judge, embeddings=embeddings, run_config=run_config)
    
        # convert results to pandas
        df = results.to_pandas()

        # compute mean scores for each metric and return as a dictionary
        results_dict = {col: float(df[col].mean()) for col in METRIC_NAMES if col in df.columns}
        print("Evaluation Results:")
        for metric, score in results_dict.items():
            print(f"{metric}: {score}")
    
        return results_dict

if __name__ == "__main__":
    
    # Load test queries
    print("Loading test queries...")
    evaluator = RagasEvaluator(pipeline=None)  # pipeline will be set later
    test_queries = evaluator.load_test_queries("data/test_queries.json")

    # warn if len(queries) < 25  (small set = noisy, weak claim)
    if len(test_queries) < 25:
        print(f"WARNING: Only {len(test_queries)} test queries loaded. This is a small set and may yield noisy results.")
  
    # build the judge llm for RAGAS evaluation
    print("\nConfiguring RAGAS to use Groq LLM for evaluation...")

    judge_llm = ChatOllama(
        model=os.getenv("JUDGE_MODEL"),
        temperature=0,
        num_predict=2048,  
    )
        
    # Configure RAGAS to use HuggingFace for embeddings
    print("Configuring RAGAS to use HuggingFace embeddings.")
    hf_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    all_scores = {}

    # for each strategy in STRATEGIES, build a pipeline, prepare the dataset, and run RAGAS evaluation

    run_config = RunConfig(max_workers=2, timeout=300, max_retries=10, max_wait=60)
    answer_relevancy.strictness = 1


    for strat in STRATEGIES:
        print(f"\nEvaluating strategy: {strat}")

        # build Pipeline
        print(f"Building pipeline with retriever strategy: {strat}")
        pipeline = Pipeline(retriever_strategy=strat)

        # build evaluator
        print("Building RAGAS evaluator with the pipeline.")
        evaluator = RagasEvaluator(pipeline)

        # prepare RAGAS dataset
        print("Preparing RAGAS dataset using test queries and pipeline.")
        dataset = evaluator.prepare_ragas_dataset(test_queries, pipeline)

        # Optional: Inspect generated answers for faithfulness issues
        INSPECT = False
        if INSPECT:
            print("GENERATED ANSWERS - INSPECT THESE FOR FAITHFULNESS ISSUES")
            for i in range(len(dataset)):
                print(f"QUERY {i+1}: {dataset[i]['question']}")
                print(f"\nGENERATED ANSWER:\n{dataset[i]['answer']}")
                print(f"\nCONTEXTS PROVIDED ({len(dataset[i]['contexts'])} papers):")
                for j, context in enumerate(dataset[i]['contexts'][:2], 1):  # Show first 2
                    print(f"\n  Paper {j}: {context[:200]}...")  # First 200 chars

        print("NOW RUNNING RAGAS EVALUATION...")

        all_scores[strat] = RagasEvaluator.score_dataset(dataset, judge=judge_llm, embeddings=hf_embeddings, run_config=run_config)
 
    # ---- load-merge-save: accumulate results across separate runs ----
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "strategy_comparison.json"

    # 1. Load whatever is already saved from previous runs (if any)
    if output_file.exists():
        with open(output_file) as f:
            results_with_deltas = json.load(f)
    else:
        results_with_deltas = {}

    # 2. Merge in the strategy/strategies from THIS run
    for strat, scores in all_scores.items():
        results_with_deltas[strat] = {
            "strategy": strat,
            "scores": scores,
            "judge_model": os.getenv("JUDGE_MODEL"),
            "num_test_queries": len(test_queries),
        }

    # 3. Recompute deltas vs baseline, using baseline scores from the
    #    merged file (so it works even if baseline was run on a previous day)
    baseline_entry = results_with_deltas.get(BASELINE, {})
    baseline_scores = baseline_entry.get("scores", {})

    for strat, entry in results_with_deltas.items():
        if strat == BASELINE:
            entry.pop("deltas_vs_baseline", None)  # baseline has no delta
            continue
        if not baseline_scores:
            continue  # baseline not run yet; skip deltas for now
        deltas = {}
        for metric in METRIC_NAMES:
            b = baseline_scores.get(metric, 0)
            s = entry.get("scores", {}).get(metric, 0)
            deltas[metric] = None if b == 0 else (s - b) / b * 100
        entry["deltas_vs_baseline"] = deltas

    # 4. Save merged results
    with open(output_file, "w") as f:
        json.dump(results_with_deltas, f, indent=4)
    print(f"\nSaved/merged results to {output_file}")
    print(f"Strategies now in file: {list(results_with_deltas.keys())}")

    # ---- markdown table (guarded so partial runs don't crash) ----
    def cell(strat, metric):
        v = results_with_deltas.get(strat, {}).get("scores", {}).get(metric)
        return f"{v:.4f}" if v is not None else "-"

    markdown_table = "| Metric | Dense (Specter) | BM25 | Hybrid | Hybrid vs Dense |\n"
    markdown_table += "|--------|-----------------|------|--------|----------------|\n"
    for metric in METRIC_NAMES:
        hybrid_delta = (
            results_with_deltas.get("hybrid", {})
            .get("deltas_vs_baseline", {})
            .get(metric)
        )
        delta_str = f"{hybrid_delta:.2f}%" if hybrid_delta is not None else "N/A"
        markdown_table += (
            f"| {metric} | {cell('specter', metric)} | {cell('bm25', metric)} "
            f"| {cell('hybrid', metric)} | {delta_str} |\n"
        )

    output_md_file = output_dir / "strategy_comparison.md"
    with open(output_md_file, "w") as f:
        f.write(markdown_table)
    print("Wrote markdown table.")
