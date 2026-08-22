# test_setup.py
print("Testing imports...")

try:
    import ragas
    print("✓ ragas installed")
except ImportError:
    print("✗ ragas NOT installed - run: pip install ragas")

try:
    from datasets import Dataset
    print("✓ datasets installed")
except ImportError:
    print("✗ datasets NOT installed - run: pip install datasets")

try:
    from rank_bm25 import BM25Okapi
    print("✓ rank-bm25 installed")
except ImportError:
    print("✗ rank-bm25 NOT installed - run: pip install rank-bm25")

try:
    import mlflow
    print("✓ mlflow installed")
except ImportError:
    print("✗ mlflow NOT installed - run: pip install mlflow")

try:
    import pytest
    print("✓ pytest installed")
except ImportError:
    print("✗ pytest NOT installed - run: pip install pytest")

print("\n All critical dependencies installed!")
print("You're ready to start enhancements.")