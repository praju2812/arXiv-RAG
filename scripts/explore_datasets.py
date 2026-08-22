"""
Explore your new dataset to see what topics are covered.
"""

import json
from collections import Counter

def explore_dataset(filepath: str):
    """Analyze dataset to help create good test queries."""
    
    # print("="*70)
    # print("DATASET EXPLORATION")
    # print("="*70)
    
    # papers = []
    # with open(filepath, 'r') as f:
    #     for line in f:
    #         papers.append(json.loads(line))
    
    # print(f"\nTotal papers: {len(papers)}")
    
    # # Date range
    # dates = [p.get('update_date', '') for p in papers]
    # print(f"Date range: {min(dates)} to {max(dates)}")
    
    # # Categories
    # all_categories = []
    # for paper in papers:
    #     cats = paper.get('categories', '').split()
    #     all_categories.extend(cats)
    
    # print(f"\nTop 10 categories:")
    # for cat, count in Counter(all_categories).most_common(10):
    #     print(f"  {cat}: {count} papers")
    
    # # Sample titles to get topic ideas
    # print(f"\nSample paper titles (first 20):")
    # print("-"*70)
    # for i, paper in enumerate(papers[:20], 1):
    #     print(f"{i}. {paper['title']}")
    
    # # Keyword analysis - look for common ML terms
    # print(f"\n" + "="*70)
    # print("KEYWORD FREQUENCY (in titles)")
    # print("="*70)
    
    # keywords = [
    #     'transformer', 'transformers', 'attention',
    #     'bert', 'gpt', 'llm', 'language model',
    #     'diffusion', 'stable diffusion',
    #     'reinforcement learning', 'rl', 
    #     'vision', 'image', 'video',
    #     'multimodal',
    #     'fine-tuning', 'finetuning',
    #     'prompt', 'prompting',
    #     'reasoning', 'chain-of-thought',
    #     'retrieval', 'rag',
    # ]
    
    # title_text = ' '.join([p['title'].lower() for p in papers])
    
    # print("\nKeyword occurrences in titles:")
    # for keyword in keywords:
    #     count = title_text.count(keyword.lower())
    #     if count > 0:
    #         print(f"  '{keyword}': {count}")
    
    # print("\n" + "="*70)
    # print("Use this info to create relevant test queries!")
    # print("="*70)


    with open(filepath) as f:
        papers = [json.loads(line) for line in f]

    # Check papers from different positions
    print("\nDate verification:")
    print("First 5 papers:")
    for p in papers[:5]:
        print(f"  {p['update_date']}: {p['title'][:60]}")

    print("\nMiddle 5 papers (around position 2500):")
    for p in papers[2495:2500]:
        print(f"  {p['update_date']}: {p['title'][:60]}")

    print("\nLast 5 papers:")
    for p in papers[-5:]:
        print(f"  {p['update_date']}: {p['title'][:60]}")

if __name__ == "__main__":
    explore_dataset("/Users/prajaktapriyadarsini/Documents/Projects/arXiv-RAG/data/arxiv_cs_ml_subset.jsonl")