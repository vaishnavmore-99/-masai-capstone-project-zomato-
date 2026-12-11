"""Retrieval index for the help-centre policies: embeddings plus a persisted Chroma collection.

Every document is indexed as the string "<doc_id>: <text>" because customers quote policy
identifiers and the identifier is part of what they search for. The collection uses cosine
distance, so similarity = 1 - distance. If the sentence-embedding model cannot be loaded, TF-IDF
vectors with cosine similarity are the dense stand-in (the embedder's name says which one ran).
"""
import json
import os

import numpy as np

CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "all-MiniLM-L6-v2"                       # 384-dimensional sentence embeddings


def load_docs(path="data/help_center.json"):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}",
             "category": d["doc_id"].split("-")[1]}          # the two letters after ZPOL-
            for d in raw]


class Embedder:
    """The same model embeds documents and queries; vectors are normalised to unit length."""

    def __init__(self, corpus_texts):
        try:
            if os.environ.get("PARTD_FORCE_TFIDF") == "1":
                raise RuntimeError("forced by PARTD_FORCE_TFIDF")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMBED_MODEL)
            self.name, self.is_fallback = EMBED_MODEL, False
            get_dim = getattr(self.model, "get_embedding_dimension",
                              getattr(self.model, "get_sentence_embedding_dimension", None))
            self.dim = int(get_dim())
        except Exception as exc:
            print(f"[retrieval] embedding model unavailable ({type(exc).__name__}: {exc}); "
                  "using TF-IDF vectors with cosine similarity as the dense stand-in")
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+").fit(corpus_texts)
            self.name, self.is_fallback = "TF-IDF (dense stand-in)", True
            self.dim = len(self.model.vocabulary_)

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        if self.is_fallback:
            vectors = self.model.transform(list(texts)).toarray()          # rows already unit length
        else:
            vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(vectors, dtype=float)


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ", "")):
    """Recursive character splitter: split on the coarsest separator that works, then merge pieces
    back together up to chunk_size characters."""
    if len(text) <= chunk_size:
        return [text]
    for position, sep in enumerate(separators):
        if sep == "":
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        if sep in text:
            chunks, current = [], ""
            for piece in text.split(sep):
                candidate = piece if not current else current + sep + piece
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = piece
            if current:
                chunks.append(current)
            out = []
            for chunk in chunks:
                out.extend(recursive_split(chunk, chunk_size, separators[position + 1:])
                           if len(chunk) > chunk_size else [chunk])
            return out
    return [text]


class SupportIndex:
    def __init__(self, docs, embedder, collection, vectors):
        self.docs, self.embedder, self.collection, self.vectors = docs, embedder, collection, vectors
        self.by_id = {d["doc_id"]: d for d in docs}

    def dense(self, query, k=10, where=None):
        """Top-k documents by cosine similarity (similarity = 1 - Chroma distance)."""
        q = self.embedder.encode(query)[0]
        if np.linalg.norm(q) == 0:                                        # query shares no vocabulary
            return []
        kwargs = dict(query_embeddings=[q.tolist()], n_results=min(k, self.collection.count()),
                      include=["documents", "distances", "metadatas"])
        if where:
            kwargs["where"] = where
        res = self.collection.query(**kwargs)
        return [{"doc_id": i, "distance": float(d), "similarity": 1.0 - float(d), "text": doc,
                 "category": meta["category"]}
                for i, d, doc, meta in zip(res["ids"][0], res["distances"][0], res["documents"][0],
                                           res["metadatas"][0])]


def _create_cosine_collection(client):
    """Create a collection whose distance space is cosine. Tries the simple metadata form first
    (works across most chromadb versions); falls back to a configuration object for versions that
    require it; raises a clear error only if neither works."""
    last_exc = None
    try:
        return client.create_collection(name=COLLECTION, metadata={"hnsw:space": "cosine"})
    except Exception as exc:
        last_exc = exc
    try:
        return client.create_collection(name=COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    except Exception as exc:
        last_exc = exc
    raise RuntimeError(
        "could not create a cosine-distance Chroma collection with this chromadb version; "
        f"last error: {last_exc}") from last_exc


def build_index(persist_path=CHROMA_PATH):
    """Rebuild the persisted collection from data/help_center.json (one command, deterministic)."""
    import chromadb
    docs = load_docs()
    embedder = Embedder([d["indexed"] for d in docs])
    vectors = embedder.encode([d["indexed"] for d in docs])
    assert vectors.shape == (len(docs), embedder.dim), "unexpected vector dimension"
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6), "vectors are not unit length"
    client = chromadb.PersistentClient(path=persist_path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = _create_cosine_collection(client)
    collection.add(ids=[d["doc_id"] for d in docs], embeddings=vectors.tolist(),
                   documents=[d["indexed"] for d in docs],
                   metadatas=[{"category": d["category"]} for d in docs])
    return SupportIndex(docs, embedder, collection, vectors)