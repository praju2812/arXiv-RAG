# tests/sanity_check.py
import sys

import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.retriever import Retriever


r = Retriever()

# Test 1: Does distance separate a known-relevant from a known-irrelevant query?
for q in ["adversarial attacks on neural networks",
          "medieval French poetry and courtly love"]:
    hits = r.retrieve(q, k=3)
    print(f"\nQ: {q}")
    for h in hits:
        print(f"  {h['distance']:.3f}  {h['title'][:60]}")

# Test 2: Spread within one query.
hits = r.retrieve("reinforcement learning for control", k=20)
print([round(h['distance'], 3) for h in hits])

# Test 3: Self-retrieval on a strong-topic paper (not the first line this time).
papers = [json.loads(l) for l in open("data/arxiv_cs_ml_subset.jsonl")]
target = next(p for p in papers if "reinforcement" in p["title"].lower())
print("TARGET:", target["title"])
for h in r.retrieve(target["abstract"], k=3):
    print(f"  {h['distance']:.3f}  {h['title'][:60]}")

# Test 4: Sanity-check the "off" results are corpus, not code.
for h in r.retrieve("diffusion models for image generation", k=5):
    print(f"  {h['distance']:.3f}  {h['title'][:70]}")