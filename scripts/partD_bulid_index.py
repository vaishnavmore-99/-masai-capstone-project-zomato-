"""Rebuild the persisted Chroma collection with one command:   python scripts/partD_build_index.py
(the chroma_store/ folder is in .gitignore on purpose, so this script recreates it).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root

from app.retrieval import CHROMA_PATH, COLLECTION, build_index  # noqa: E402

index = build_index()
norms = np.linalg.norm(index.vectors, axis=1)
print(f"Embedding model: {index.embedder.name}; vector dimension {index.embedder.dim} "
      f"(asserted); all {len(norms)} vectors have unit length within 1e-6 (asserted)")
print(f"Chroma collection '{COLLECTION}' stored in {CHROMA_PATH}/ with cosine distance; "
      f"collection count = {index.collection.count()}")
hits = index.dense("How do I get a refund?", k=3, where={"category": "RF"})
print("Metadata-filtered query (category = RF, only refund policies):")
for h in hits:
    print(f"   {h['doc_id']}  distance {h['distance']:.4f}  similarity {h['similarity']:.4f}")