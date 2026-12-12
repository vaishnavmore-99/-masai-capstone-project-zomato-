"""Retrieval index for the help-centre policies: embeddings plus a persisted Chroma collection.

Every document is indexed as the string "<doc_id>: <text>" because customers quote policy
identifiers and the identifier is part of what they search for. The collection uses cosine
distance, so similarity = 1 - distance. If the sentence-embedding model cannot be loaded, TF-IDF
vectors with cosine similarity are the dense stand-in (the embedder's name says which one ran).
"""
import json
import os
import math
import re
from collections import Counter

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
        self.bm25 = BM25([tokenize(d["indexed"]) for d in docs])   # indexed string: id + text

    def bm25_rank(self, query, k=10):
        """Top-k document ids by BM25 score (ties broken by the original document order)."""
        scores = self.bm25.scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.docs[i]["doc_id"] for i in order]

    def dense_rank(self, query, k=10):
        return [h["doc_id"] for h in self.dense(query, k=k)]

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

# ============================================================ TASK 3: four retrievers

def tokenize(text):
    """Letters-and-digits tokeniser: splits on anything that is not a letter or a digit, so
    'ZPOL-GC-04' becomes ['zpol', 'gc', '04'] (a whitespace split would keep it as one token that
    no query matches)."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Own implementation (term frequency, inverse document frequency, length normalisation),
    the Okapi BM25 formula with k1=1.5, b=0.75."""

    def __init__(self, token_lists, k1=1.5, b=0.75):
        self.token_lists = token_lists
        self.N = len(token_lists)
        self.doc_len = [len(t) for t in token_lists]
        self.avgdl = sum(self.doc_len) / self.N
        self.tf = [Counter(t) for t in token_lists]
        df = Counter()
        for toks in token_lists:
            df.update(set(toks))
        self.idf = {term: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for term, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query_tokens):
        out = np.zeros(self.N)
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in range(self.N):
                f = self.tf[i].get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                out[i] += idf * f * (self.k1 + 1) / denom
        return out


class CrossEncoderReranker:
    """Cross-encoder re-ranker for hybrid retrieval, with the fallback the brief allows: if no
    cross-encoder can be run, row (d) is reported identical to row (c)."""
    CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        try:
            if os.environ.get("PARTD_FORCE_NO_CROSSENCODER") == "1":
                raise RuntimeError("forced by PARTD_FORCE_NO_CROSSENCODER")
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.CROSS_MODEL)
            self.name, self.is_fallback = self.CROSS_MODEL, False
        except Exception as exc:
            print(f"[retrieval] cross-encoder unavailable ({type(exc).__name__}: {exc}); "
                  "row (d) will be reported identical to row (c)")
            self.model, self.name, self.is_fallback = None, "none (row (d) = row (c))", True

    def rerank(self, query, doc_ids, by_id):
        """Re-order doc_ids by the cross-encoder score of (query, indexed text)."""
        if self.is_fallback or not doc_ids:
            return list(doc_ids)
        pairs = [(query, by_id[d]["indexed"]) for d in doc_ids]
        scores = np.asarray(self.model.predict(pairs), dtype=float)
        return [doc_ids[i] for i in np.argsort(-scores)]


def reciprocal_rank_fusion(dense_ids, bm25_ids, k=60):
    """RRF score = 1/(k + rank) per list (1-indexed), summed over whichever lists a document is
    in; a document absent from a list contributes nothing from that list."""
    scores = {}
    for ranked in (dense_ids, bm25_ids):
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda kv: -kv[1])]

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

# ============================================================ TASK 4: grounded answers
REFUSAL_TEXT = "I don't have information about that. Please contact support."


def retrieve_with(retriever_name, index, cross, query, k=3):
    """Return the top-k document ids using whichever retriever name task 3 found best."""
    dense_ids = index.dense_rank(query, k=10)
    if retriever_name.startswith("(a)"):
        return dense_ids[:k]
    bm25_ids = index.bm25_rank(query, k=10)
    if retriever_name.startswith("(b)"):
        return bm25_ids[:k]
    hybrid_ids = reciprocal_rank_fusion(dense_ids, bm25_ids, k=60)[:10]
    if retriever_name.startswith("(c)"):
        return hybrid_ids[:k]
    return cross.rerank(query, hybrid_ids, index.by_id)[:k]


def dense_top_similarity(index, query):
    """The top dense cosine similarity for a query (1 - Chroma distance); 0.0 if nothing matches."""
    hits = index.dense(query, k=1)
    return float(hits[0]["similarity"]) if hits else 0.0


def answer(question, index, cross, llm, prompt_template, retriever_name, threshold):
    """Grounded RAG answer with the similarity-threshold guardrail.
    Returns a dict: answer, refused (bool), dense_similarity, context_doc_ids."""
    sim = dense_top_similarity(index, question)
    if sim < threshold:
        return {"answer": REFUSAL_TEXT, "refused": True, "dense_similarity": sim, "context_doc_ids": []}
    doc_ids = retrieve_with(retriever_name, index, cross, question, k=3)
    context = "\n".join(index.by_id[d]["indexed"] for d in doc_ids)
    prompt = prompt_template.replace("{context}", context).replace("{question}", question)
    raw = llm.generate(prompt, max_new_tokens=120)
    return {"answer": raw.strip(), "refused": False, "dense_similarity": sim, "context_doc_ids": doc_ids}