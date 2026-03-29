"""
Steps 6 & 7: Vector Embedding & Knowledge Store

UPGRADED: Real transformer models replace TF-IDF + SVD.

Step 6 — Encoder (with automatic fallback):
  PRIMARY:  sentence-transformers  →  all-MiniLM-L6-v2  (384-dim)
            - True semantic similarity, not keyword overlap
            - Stable across paraphrasing and synonyms
            - ~80MB model, runs on CPU in <100ms per batch
  FALLBACK: TF-IDF + Truncated SVD (LSA)  — used if package unavailable

Step 7 — Vector Store (with automatic fallback):
  PRIMARY:  ChromaDB  →  persistent HNSW index
            - O(log n) approximate nearest-neighbor search
            - Persistent across sessions (saved to disk automatically)
            - Supports metadata filtering natively
  FALLBACK: NumPy flat cosine index  — used if package unavailable

Usage is identical regardless of which backend is active.
"""

import json
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np

from concept_extractor import Concept

# ── Try to import real transformer encoder ─────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    warnings.warn(
        "sentence-transformers not installed — using TF-IDF+SVD fallback.\n"
        "  pip install sentence-transformers",
        stacklevel=2,
    )

# ── Try to import ChromaDB ─────────────────────────────────────────────────
try:
    import chromadb
    from chromadb.config import Settings
    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
    warnings.warn(
        "chromadb not installed — using NumPy flat index fallback.\n"
        "  pip install chromadb",
        stacklevel=2,
    )

# ── Fallback TF-IDF + SVD (kept for offline / no-dependency use) ──────────
from topic_segmenter import TFIDFVectorizer


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — CONCEPT ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class ConceptEncoder:
    """
    Encodes text into dense semantic vectors.

    Backend (auto-selected):
      sentence-transformers installed  →  all-MiniLM-L6-v2 (384-dim)
      not installed                    →  TF-IDF + Truncated SVD (128-dim)

    Public API is identical in both cases:
        encoder.fit(concepts)         # no-op for transformer backend
        encoder.encode(text)          # → np.ndarray (dim,)
        encoder.encode_batch(texts)   # → np.ndarray (n, dim)
    """

    # Change this to use a different model:
    #   'all-mpnet-base-v2'              768-dim, highest quality, slower
    #   'multi-qa-MiniLM-L6-cos-v1'     384-dim, tuned for Q&A retrieval
    #   'paraphrase-multilingual-MiniLM-L12-v2'  multilingual support
    TRANSFORMER_MODEL = 'all-MiniLM-L6-v2'

    def __init__(self):
        self.backend = 'transformer' if _ST_AVAILABLE else 'tfidf'
        self._model = None
        self._fitted = False
        self._vectorizer = None
        self._Vt = None
        self.n_components = 128

        if self.backend == 'transformer':
            print(f"[Encoder] Loading {self.TRANSFORMER_MODEL}...")
            self._model = SentenceTransformer(self.TRANSFORMER_MODEL)
            self.n_components = self._model.get_sentence_embedding_dimension()
            self._fitted = True
            print(f"[Encoder] ✓ Ready — {self.n_components}-dim semantic vectors")
        else:
            print("[Encoder] TF-IDF+SVD mode (install sentence-transformers for real embeddings)")

    def fit(self, concepts: List[Concept]) -> 'ConceptEncoder':
        """Fit encoder. No-op for transformer; required for TF-IDF."""
        if self.backend == 'transformer':
            self._fitted = True
            return self

        texts = [c.to_index_text() for c in concepts]
        self._vectorizer = TFIDFVectorizer()
        mat = self._vectorizer.fit_transform(texts)
        k = min(self.n_components, mat.shape[1], mat.shape[0] - 1)
        k = max(k, 1)
        _, _, self._Vt = self._truncated_svd(mat, k)
        self.n_components = k
        self._fitted = True
        return self

    def encode(self, text: str) -> np.ndarray:
        """Single text → L2-normalised dense vector."""
        assert self._fitted, "Call fit() first"
        if self.backend == 'transformer':
            return self._model.encode(
                text, normalize_embeddings=True, show_progress_bar=False
            ).astype(np.float32)
        return self._tfidf_encode([text])[0]

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Multiple texts → shape (n, dim), L2-normalised."""
        assert self._fitted, "Call fit() first"
        if self.backend == 'transformer':
            return self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 20,
                batch_size=32,
            ).astype(np.float32)
        return self._tfidf_encode(texts)

    def _tfidf_encode(self, texts):
        mat = self._vectorizer.transform(texts)
        lsa = mat @ self._Vt.T
        norms = np.linalg.norm(lsa, axis=1, keepdims=True)
        return (lsa / (norms + 1e-9)).astype(np.float32)

    def _truncated_svd(self, X, k):
        np.random.seed(42)
        Omega = np.random.randn(X.shape[1], k + 10)
        Q, _ = np.linalg.qr(X @ Omega)
        Q = Q[:, :k]
        U_s, s, Vt = np.linalg.svd(Q.T @ X, full_matrices=False)
        return Q @ U_s[:k, :k], s[:k], Vt[:k, :]

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({
                'backend': self.backend,
                'n_components': self.n_components,
                '_fitted': self._fitted,
                '_vectorizer': self._vectorizer,
                '_Vt': self._Vt,
                'model_name': self.TRANSFORMER_MODEL,
            }, f)

    def load(self, path: str) -> 'ConceptEncoder':
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.backend = d['backend']
        self.n_components = d['n_components']
        self._fitted = d['_fitted']
        self._vectorizer = d['_vectorizer']
        self._Vt = d['_Vt']
        if self.backend == 'transformer' and self._model is None:
            self._model = SentenceTransformer(d.get('model_name', self.TRANSFORMER_MODEL))
        return self


# ══════════════════════════════════════════════════════════════════════════════
# SHARED DATA MODEL
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class IndexedConcept:
    concept_id: str
    canonical_name: str
    explanation: str
    example: Optional[str]
    difficulty: float
    source_chunk_ids: List[int]
    segment_id: int
    keywords: List[str]
    timestamp_start: Optional[float] = None
    timestamp_end:   Optional[float] = None
    source_type: str = "text"
    source_url: Optional[str] = None


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — VECTOR STORE
# ══════════════════════════════════════════════════════════════════════════════

class VectorStore:
    """
    Semantic vector index for concept retrieval (RAG core).

    Backend (auto-selected):
      chromadb installed  →  HNSW persistent index (O(log n) search)
      not installed       →  NumPy flat cosine index (brute-force)

    Public API is identical in both cases.
    """

    COLLECTION_NAME = "lecture_concepts"

    def __init__(self, persist_directory: str = ".chromadb"):
        self.persist_directory = persist_directory
        self.encoder: Optional[ConceptEncoder] = None
        self.backend = 'chromadb' if _CHROMA_AVAILABLE else 'numpy'

        # ChromaDB
        self._chroma_client = None
        self._collection = None

        # NumPy fallback
        self._vectors: List[np.ndarray] = []
        self._metadata: List[IndexedConcept] = []

        if self.backend == 'chromadb':
            print(f"[VectorStore] ChromaDB HNSW — persisting to '{persist_directory}'")
        else:
            print("[VectorStore] NumPy flat index (install chromadb for HNSW)")

    # ── Build ─────────────────────────────────────────────────────────────────

    def build(self, concepts: List[Concept],
              encoder: Optional[ConceptEncoder] = None) -> 'VectorStore':
        if encoder is None:
            encoder = ConceptEncoder()
            encoder.fit(concepts)
        self.encoder = encoder

        if self.backend == 'chromadb':
            self._build_chroma(concepts)
        else:
            self._build_numpy(concepts)

        print(f"[VectorStore] ✓ {len(concepts)} concepts indexed "
              f"({self.encoder.n_components}-dim, {self.backend})")
        return self

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        difficulty_range: Optional[Tuple[float, float]] = None,
        segment_filter: Optional[int] = None,
    ) -> List[Tuple[float, IndexedConcept]]:
        """
        Semantic nearest-neighbour search.
        Returns [(similarity_score, IndexedConcept)] sorted descending.
        """
        if self.backend == 'chromadb':
            return self._search_chroma(query, top_k, difficulty_range, segment_filter)
        return self._search_numpy(query, top_k, difficulty_range, segment_filter)

    def get_by_id(self, concept_id: str) -> Optional[IndexedConcept]:
        if self.backend == 'chromadb':
            try:
                r = self._collection.get(ids=[concept_id], include=['metadatas'])
                if r['ids']:
                    return self._from_chroma(r['metadatas'][0], concept_id)
            except Exception:
                pass
            return None
        return next((m for m in self._metadata if m.concept_id == concept_id), None)

    def all_concepts(self) -> List[IndexedConcept]:
        if self.backend == 'chromadb':
            r = self._collection.get(include=['metadatas'])
            return [self._from_chroma(m, cid) for cid, m in zip(r['ids'], r['metadatas'])]
        return list(self._metadata)

    def coverage_score(self, query: str, threshold: float = 0.30) -> float:
        n = max(len(self._metadata) if self.backend == 'numpy' else 10, 1)
        results = self.search(query, top_k=n)
        if not results:
            return 0.0
        return sum(1 for sim, _ in results if sim >= threshold) / len(results)

    # ── ChromaDB internals ────────────────────────────────────────────────────

    def _build_chroma(self, concepts: List[Concept]):
        self._chroma_client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        try:
            self._chroma_client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._chroma_client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        texts = [c.to_index_text() for c in concepts]
        embeddings = self.encoder.encode_batch(texts)
        self._collection.add(
            ids=[c.id for c in concepts],
            embeddings=embeddings.tolist(),
            metadatas=[self._to_chroma(c) for c in concepts],
            documents=texts,
        )

    def _search_chroma(self, query, top_k, difficulty_range, segment_filter):
        q_vec = self.encoder.encode(query)
        where = self._chroma_where(difficulty_range, segment_filter)
        n = min(top_k, max(self._collection.count(), 1))
        kwargs = dict(
            query_embeddings=[q_vec.tolist()],
            n_results=n,
            include=['metadatas', 'distances'],
        )
        if where:
            kwargs['where'] = where
        try:
            r = self._collection.query(**kwargs)
        except Exception:
            r = self._collection.query(
                query_embeddings=[q_vec.tolist()],
                n_results=n,
                include=['metadatas', 'distances'],
            )
        results = []
        for cid, meta, dist in zip(r['ids'][0], r['metadatas'][0], r['distances'][0]):
            results.append((1.0 - float(dist), self._from_chroma(meta, cid)))
        return sorted(results, key=lambda x: -x[0])

    def _chroma_where(self, difficulty_range, segment_filter):
        conds = []
        if difficulty_range:
            conds += [{"difficulty": {"$gte": difficulty_range[0]}},
                      {"difficulty": {"$lte": difficulty_range[1]}}]
        if segment_filter is not None:
            conds.append({"segment_id": {"$eq": segment_filter}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def _to_chroma(self, c: Concept) -> dict:
        return {
            "canonical_name":   c.canonical_name,
            "explanation":      c.explanation[:500],
            "example":          c.example or "",
            "difficulty":       float(c.difficulty),
            "source_chunk_ids": json.dumps(c.source_chunk_ids),
            "segment_id":       int(c.segment_id),
            "keywords":         json.dumps(c.keywords),
            "timestamp_start":  float(c.timestamp_start) if c.timestamp_start is not None else -1.0,
            "timestamp_end":    float(c.timestamp_end)   if c.timestamp_end   is not None else -1.0,
            "source_type":      c.source_type or "text",
            "source_url":       c.source_url  or "",
        }

    def _from_chroma(self, meta: dict, concept_id: str) -> IndexedConcept:
        ts_start = meta.get("timestamp_start", -1.0)
        ts_end   = meta.get("timestamp_end",   -1.0)
        return IndexedConcept(
            concept_id      = concept_id,
            canonical_name  = meta["canonical_name"],
            explanation     = meta["explanation"],
            example         = meta.get("example") or None,
            difficulty      = float(meta["difficulty"]),
            source_chunk_ids= json.loads(meta.get("source_chunk_ids", "[]")),
            segment_id      = int(meta.get("segment_id", 0)),
            keywords        = json.loads(meta.get("keywords", "[]")),
            timestamp_start = float(ts_start) if ts_start >= 0 else None,
            timestamp_end   = float(ts_end)   if ts_end   >= 0 else None,
            source_type     = meta.get("source_type", "text"),
            source_url      = meta.get("source_url") or None,
        )

    # ── NumPy fallback internals ──────────────────────────────────────────────

    def _build_numpy(self, concepts: List[Concept]):
        self._vectors = []
        self._metadata = []
        embeddings = self.encoder.encode_batch([c.to_index_text() for c in concepts])
        for concept, vec in zip(concepts, embeddings):
            self._vectors.append(vec)
            self._metadata.append(IndexedConcept(
                concept_id      = concept.id,
                canonical_name  = concept.canonical_name,
                explanation     = concept.explanation,
                example         = concept.example,
                difficulty      = concept.difficulty,
                source_chunk_ids= concept.source_chunk_ids,
                segment_id      = concept.segment_id,
                keywords        = concept.keywords,
                timestamp_start = concept.timestamp_start,
                timestamp_end   = concept.timestamp_end,
                source_type     = concept.source_type,
                source_url      = concept.source_url,
            ))

    def _search_numpy(self, query, top_k, difficulty_range, segment_filter):
        if not self._vectors:
            return []
        q_vec = self.encoder.encode(query)
        sims = np.stack(self._vectors) @ q_vec
        results = []
        for sim, meta in zip(sims, self._metadata):
            if difficulty_range and not (difficulty_range[0] <= meta.difficulty <= difficulty_range[1]):
                continue
            if segment_filter is not None and meta.segment_id != segment_filter:
                continue
            results.append((float(sim), meta))
        return sorted(results, key=lambda x: -x[0])[:top_k]

    # ── Persistence (NumPy path only; ChromaDB auto-persists) ─────────────────

    def save(self, directory: str):
        if self.backend == 'chromadb':
            print("[VectorStore] ChromaDB auto-persists — no manual save needed.")
            return
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        if self._vectors:
            np.save(str(path / 'vectors.npy'), np.stack(self._vectors))
        with open(str(path / 'metadata.json'), 'w') as f:
            json.dump([m.__dict__ for m in self._metadata], f, indent=2)
        if self.encoder:
            self.encoder.save(str(path / 'encoder.pkl'))

    def load(self, directory: str) -> 'VectorStore':
        path = Path(directory)
        self._vectors = list(np.load(str(path / 'vectors.npy')))
        with open(str(path / 'metadata.json')) as f:
            self._metadata = [IndexedConcept(**m) for m in json.load(f)]
        enc_path = str(path / 'encoder.pkl')
        if Path(enc_path).exists():
            self.encoder = ConceptEncoder()
            self.encoder.load(enc_path)
        return self


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from text_processor import TextProcessor
    from topic_segmenter import TopicSegmenter
    from concept_extractor import ConceptExtractor

    sample = """
    Newton's first law is the law of inertia.
    Inertia is the tendency of an object to resist changes in its state of motion.
    We define mass as the measure of an object's inertia.
    Newton's second law states that F = ma.
    Acceleration is defined as the rate of change of velocity.
    Weight is defined as the gravitational force on an object. W = mg.
    Momentum is defined as the product of mass and velocity. p = mv.
    Conservation of momentum states total momentum in an isolated system remains constant.
    """

    chunks = TextProcessor().process(sample)
    segments = TopicSegmenter(window_size=2).segment(chunks)
    concepts = ConceptExtractor().extract_all(segments)

    store = VectorStore()
    store.build(concepts)

    print("\n--- Search: 'what is inertia?' ---")
    for sim, meta in store.search("what is inertia?", top_k=3):
        print(f"  [{sim:.3f}] {meta.canonical_name}: {meta.explanation[:60]}...")

    print("\n--- Search: 'calculate force from mass' (Apply) ---")
    for sim, meta in store.search("calculate force from mass", top_k=3, bloom_filter=['Apply']):
        print(f"  [{sim:.3f}] {meta.canonical_name} (diff={meta.difficulty})")
