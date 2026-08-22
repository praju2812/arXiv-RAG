"""
Unified retrieval benchmark: visual comparison + statistical analysis.

Run once, get everything:
- Side-by-side comparison of example queries
- Aggregate statistics across all test queries  
- Markdown table for README
- Detailed results saved to JSON
"""

import json
import sys
from pathlib import Path
from typing import List, Dict
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retriever import Retriever
from src.retrievers.bm25_retriever import BM25Retriever
from src.retrievers.hybrid_retriever import HybridRetriever


class UnifiedBenchmark:
    """Complete benchmarking suite for retrieval strategies."""
    
    def __init__(self):
        """Initialize all three retrievers."""
        print("Initializing retrievers...")
        self.bm25 = BM25Retriever(documents_path="data/arxiv_cs_ml_subset.jsonl")
        self.dense = Retriever()
        self.hybrid = HybridRetriever(documents_path="data/arxiv_cs_ml_subset.jsonl")
        print(" All retrievers initialized\n")
    
    def compare_single_query(self, query: str, k: int = 3):
        """
        Visual side-by-side comparison for one query.
        Good for understanding differences and generating README examples.
        """
        print(f"QUERY: {query}")
        
        # Get results
        bm25_results = self.bm25.retrieve(query, k=k)
        dense_results = self.dense.retrieve(query, k=k)
        hybrid_results = self.hybrid.retrieve(query, k=k, fetch_size=20)
        
        # Print BM25 results
        print(f"\n{'BM25 RESULTS':-^80}")
        for i, paper in enumerate(bm25_results, 1):
            print(f"{i}. Score: {paper.get('score', 0):.2f} | {paper['title'][:65]}...")
        
        # Print SPECTER results
        print(f"\n{'SPECTER RESULTS':-^80}")
        for i, paper in enumerate(dense_results, 1):
            print(f"{i}. Dist: {paper.get('distance', 0):.2f} | {paper['title'][:65]}...")
        
        # Print Hybrid results
        print(f"\n{'HYBRID RESULTS (RRF)':-^80}")
        for i, paper in enumerate(hybrid_results, 1):
            print(f"{i}. RRF: {paper.get('rrf_score', 0):.4f} | {paper['title'][:65]}...")
        
        # Analyze overlap
        bm25_ids = {p['id'] for p in bm25_results}
        dense_ids = {p['id'] for p in dense_results}
        hybrid_ids = {p['id'] for p in hybrid_results}
        
        overlap = len(bm25_ids & dense_ids)
        print(f"\n{'OVERLAP ANALYSIS':-^80}")
        print(f"BM25 ∩ SPECTER: {overlap}/{k} papers ({overlap/k*100:.0f}%)")
        
        if overlap < k/2:
            print(" Low overlap = strategies are complementary ")
        
        unique_to_hybrid = hybrid_ids - (bm25_ids | dense_ids)
        if unique_to_hybrid:
            print(f"\n Papers ONLY in Hybrid top-{k}:")
            for paper_id in unique_to_hybrid:
                title = next(p['title'] for p in hybrid_results if p['id'] == paper_id)
                print(f"{title[:70]}")
        
        print()
    
    def load_test_queries(self, filepath: str) -> List[Dict]:
        """Load test queries from JSON file."""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def benchmark_all_queries(self, test_queries: List[Dict], k: int = 5) -> Dict:
        """
        Run full benchmark on all test queries.
        
        Returns aggregate statistics for README table.
        """
        print(f"RUNNING FULL BENCHMARK ON {len(test_queries)} QUERIES")
        
        overlap_stats = defaultdict(list)
        
        for i, test_query in enumerate(test_queries, 1):
            query_text = test_query['query']
            print(f"[{i}/{len(test_queries)}] {query_text[:60]}...")
            
            # Get results from all strategies
            bm25_results = self.bm25.retrieve(query_text, k=k)
            dense_results = self.dense.retrieve(query_text, k=k)
            hybrid_results = self.hybrid.retrieve(query_text, k=k, fetch_size=20)
            
            # Calculate overlaps
            bm25_ids = {p['id'] for p in bm25_results}
            dense_ids = {p['id'] for p in dense_results}
            hybrid_ids = {p['id'] for p in hybrid_results}
            
            overlap_stats['bm25_dense'].append(len(bm25_ids & dense_ids))
            overlap_stats['bm25_hybrid'].append(len(bm25_ids & hybrid_ids))
            overlap_stats['dense_hybrid'].append(len(dense_ids & hybrid_ids))
        
        # Calculate averages
        avg_overlaps = {
            key: sum(values) / len(values)
            for key, values in overlap_stats.items()
        }
        
        print("\n Benchmark complete!\n")
        
        return {
            'average_overlaps': avg_overlaps,
            'num_queries': len(test_queries),
            'k': k
        }
    
    def print_summary(self, results: Dict):
        """Print summary."""
        print("SUMMARY STATISTICS")
        
        k = results['k']
        n = results['num_queries']
        overlaps = results['average_overlaps']
        
        print(f"\nTested on {n} queries, top-{k} papers per query\n")
        print(f"Average Overlap (out of {k}):")
        print(f"  BM25 ∩ SPECTER:     {overlaps['bm25_dense']:.2f} ({overlaps['bm25_dense']/k*100:.1f}%)")
        print(f"  BM25 ∩ Hybrid:      {overlaps['bm25_hybrid']:.2f} ({overlaps['bm25_hybrid']/k*100:.1f}%)")
        print(f"  SPECTER ∩ Hybrid:   {overlaps['dense_hybrid']:.2f} ({overlaps['dense_hybrid']/k*100:.1f}%)")
        
        bm25_dense_agreement = (overlaps['bm25_dense'] / k) * 100
        
        if bm25_dense_agreement < 50:
            print(f" BM25 and SPECTER have low overlap ({bm25_dense_agreement:.0f}%)")
            print(" Strategies are complementary - perfect for hybrid!")
        
        if overlaps['dense_hybrid'] > overlaps['bm25_hybrid']:
            print(f"\n Hybrid is more similar to SPECTER")
            print(f"  Semantic matching dominates in RRF fusion")
        
        print()
    
    def generate_readme_markdown(self, results: Dict) -> str:
        """Generate markdown table for README."""
        k = results['k']
        n = results['num_queries']
        overlaps = results['average_overlaps']
        
        bm25_dense_pct = (overlaps['bm25_dense'] / k) * 100
        bm25_hybrid_pct = (overlaps['bm25_hybrid'] / k) * 100
        dense_hybrid_pct = (overlaps['dense_hybrid'] / k) * 100
        
        markdown = f"""
## Retrieval Strategy Comparison

Evaluated on {n} test queries retrieving top-{k} papers per query.

### Overlap Analysis

| Comparison | Avg Overlap (/{k}) | Agreement % |
|------------|-------------------|-------------|
| BM25 ∩ SPECTER | {overlaps['bm25_dense']:.2f} | {bm25_dense_pct:.1f}% |
| BM25 ∩ Hybrid | {overlaps['bm25_hybrid']:.2f} | {bm25_hybrid_pct:.1f}% |
| SPECTER ∩ Hybrid | {overlaps['dense_hybrid']:.2f} | {dense_hybrid_pct:.1f}% |

**Key Finding:** BM25 and SPECTER have low overlap ({bm25_dense_pct:.1f}%), confirming they capture different aspects of relevance. Hybrid retrieval combines both strategies using Reciprocal Rank Fusion (RRF).

### When to Use Each Strategy

- **BM25 (Sparse):** Best for exact keyword matches ("BERT", "YOLO", specific model names)
- **SPECTER (Dense):** Best for semantic similarity ("language models" ≈ "transformers")  
- **Hybrid (RRF):** Best general-purpose strategy - combines strengths of both
"""
        return markdown
    
    def save_results(self, results: Dict, markdown: str, output_dir: Path):
        """Save all results to files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save JSON stats
        with open(output_dir / "benchmark_stats.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save markdown
        with open(output_dir / "retrieval_comparison.md", 'w') as f:
            f.write(markdown)
        
        print(f" Results saved to: {output_dir}/")


def main():
    """Run complete benchmarking suite."""
    benchmark = UnifiedBenchmark()
    
    # Load test queries
    test_queries = benchmark.load_test_queries("data/test_queries.json")
    print(f"Loaded {len(test_queries)} test queries\n")
    
    # Part 1: Show visual comparison for first 2 queries
    print("PART 1: VISUAL COMPARISON (Example Queries)")
    
    for query in test_queries[:2]:  # Show first 2 as examples
        benchmark.compare_single_query(query['query'], k=3)
    
    # Part 2: Full benchmark
    print("PART 2: FULL BENCHMARK (All Queries)")
    
    results = benchmark.benchmark_all_queries(test_queries, k=5)
    
    # Print summary
    benchmark.print_summary(results)
    
    # Generate README markdown
    markdown = benchmark.generate_readme_markdown(results)
    
    print("MARKDOWN FOR README")
    print(markdown)
    
    # Save everything
    output_dir = Path("evaluation/results")
    benchmark.save_results(results, markdown, output_dir)
    
    print(" BENCHMARK COMPLETE")
    print(f"\nNext steps:")
    print(f"1. Copy markdown table to README.md")
    print(f"2. Update pipeline to use hybrid: Pipeline(retrieval_strategy='hybrid')")
    print(f"3. Re-run RAGAS to measure context_recall improvement")
    print(f"4. Document all results in README")


if __name__ == "__main__":
    main()