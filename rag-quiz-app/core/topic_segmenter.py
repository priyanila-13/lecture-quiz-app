"""
Step 3: Topic Segmentation
Splits the lecture into coherent topic blocks using a TextTiling-inspired 
algorithm with TF-IDF based cosine similarity.

Algorithm: Embedding-based TextTiling (Hearst 1994, modernized)
  1. Compute sentence vectors (TF-IDF)
  2. Slide window of k sentences
  3. Compute cosine similarity between adjacent blocks
  4. Detect valleys: similarity(i, i+1) < μ - α·σ  → topic boundary
"""

import re
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

import numpy as np

from text_processor import TextChunk


@dataclass
class TopicSegment:
    """A coherent topic block within the lecture."""
    id: int
    title: str              # Auto-generated from keywords
    chunks: List[TextChunk]
    start_chunk_id: int
    end_chunk_id: int

    @property
    def full_text(self) -> str:
        return ' '.join(c.text for c in self.chunks)


class TFIDFVectorizer:
    """
    Lightweight TF-IDF vectorizer — no external libraries needed.
    """

    STOP_WORDS = {
        'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
        'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'shall', 'can', 'this',
        'that', 'these', 'those', 'it', 'its', 'we', 'they', 'he', 'she',
        'i', 'you', 'what', 'which', 'who', 'when', 'where', 'why', 'how',
        'all', 'each', 'both', 'so', 'if', 'then', 'than', 'because', 'while',
        'not', 'no', 'nor', 'just', 'also', 'very', 'such', 'into', 'about',
    }

    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = None
        self._fitted = False

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'\b[a-zA-Z][a-zA-Z0-9]*\b', text.lower())
        return [t for t in tokens if t not in self.STOP_WORDS and len(t) > 2]

    def fit(self, texts: List[str]) -> 'TFIDFVectorizer':
        """Build vocabulary and compute IDF."""
        # Collect all tokens → build vocab
        doc_counts: Dict[str, int] = {}
        all_tokens_per_doc = []
        for text in texts:
            tokens = set(self._tokenize(text))
            all_tokens_per_doc.append(tokens)
            for t in tokens:
                doc_counts[t] = doc_counts.get(t, 0) + 1

        self.vocab = {t: i for i, t in enumerate(sorted(doc_counts))}
        n = len(texts)
        self.idf = np.zeros(len(self.vocab))
        for term, idx in self.vocab.items():
            df = doc_counts.get(term, 0)
            self.idf[idx] = math.log((1 + n) / (1 + df)) + 1  # smoothed IDF

        self._fitted = True
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        """Convert texts to TF-IDF matrix."""
        assert self._fitted, "Call fit() first"
        matrix = np.zeros((len(texts), len(self.vocab)))
        for row, text in enumerate(texts):
            tokens = self._tokenize(text)
            if not tokens:
                continue
            tf: Dict[str, float] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            for term, count in tf.items():
                if term in self.vocab:
                    col = self.vocab[term]
                    matrix[row, col] = (count / len(tokens)) * self.idf[col]
        return matrix

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class TopicSegmenter:
    """
    Segments a list of TextChunks into coherent topic blocks.
    
    Parameters:
        window_size (int): sentences per comparison window (default 3)
        sensitivity (float): α in boundary condition μ - α·σ (default 1.0)
        min_segment_size (int): minimum sentences per segment (default 2)
    """

    def __init__(self, window_size: int = 3, sensitivity: float = 1.0,
                 min_segment_size: int = 2):
        self.window_size = window_size
        self.sensitivity = sensitivity
        self.min_segment_size = min_segment_size
        self.vectorizer = TFIDFVectorizer()

    def segment(self, chunks: List[TextChunk]) -> List[TopicSegment]:
        """Main segmentation pipeline."""
        if len(chunks) < self.window_size * 2:
            # Too few chunks — treat as single topic
            return [self._make_segment(0, chunks, 0, len(chunks) - 1)]

        texts = [c.text for c in chunks]
        vectors = self.vectorizer.fit_transform(texts)

        boundaries = self._find_boundaries(vectors)
        return self._build_segments(chunks, boundaries)

    def _block_vector(self, vectors: np.ndarray, start: int, end: int) -> np.ndarray:
        """Average vectors in a window."""
        return vectors[start:end].mean(axis=0)

    def _find_boundaries(self, vectors: np.ndarray) -> List[int]:
        """
        Detect topic boundaries using valley detection.
        Boundary condition: similarity(i, i+1) < μ - α·σ
        """
        n = len(vectors)
        k = self.window_size
        similarities = []

        for i in range(k, n - k):
            left = self._block_vector(vectors, i - k, i)
            right = self._block_vector(vectors, i, i + k)
            sim = cosine_similarity(left, right)
            similarities.append((i, sim))

        if not similarities:
            return []

        sim_values = np.array([s for _, s in similarities])
        mu = sim_values.mean()
        sigma = sim_values.std()
        threshold = mu - self.sensitivity * sigma

        boundaries = []
        for i, (pos, sim) in enumerate(similarities):
            if sim < threshold:
                # Only add if not too close to last boundary
                if not boundaries or pos - boundaries[-1] >= self.min_segment_size:
                    boundaries.append(pos)

        return boundaries

    def _build_segments(self, chunks: List[TextChunk],
                        boundaries: List[int]) -> List[TopicSegment]:
        """Split chunks at boundaries into TopicSegment objects."""
        split_points = [0] + boundaries + [len(chunks)]
        segments = []

        for seg_id, (start, end) in enumerate(zip(split_points, split_points[1:])):
            segment_chunks = chunks[start:end]
            if not segment_chunks:
                continue
            segments.append(
                self._make_segment(seg_id, segment_chunks,
                                   chunks[start].id, chunks[end - 1].id)
            )
        return segments

    def _make_segment(self, seg_id: int, seg_chunks: List[TextChunk],
                      start_id: int, end_id: int) -> TopicSegment:
        """Create a TopicSegment with auto-generated title."""
        title = self._extract_title(seg_chunks)
        return TopicSegment(
            id=seg_id,
            title=title,
            chunks=seg_chunks,
            start_chunk_id=start_id,
            end_chunk_id=end_id,
        )

    def _extract_title(self, seg_chunks: List[TextChunk]) -> str:
        """Heuristic: first meaningful noun phrase from segment."""
        text = seg_chunks[0].text if seg_chunks else ''
        # Try to grab first few meaningful words
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[a-z]+){0,2}\b', text)
        if words:
            return words[0]
        # Fallback: first 5 words
        tokens = text.split()[:5]
        return ' '.join(tokens) + '...' if tokens else f'Topic {len(seg_chunks)}'


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    from text_processor import TextProcessor

    sample = """
    Today we begin with Newton's Laws of Motion.
    The first law is the law of inertia. Objects at rest stay at rest unless acted on by force.
    This means without external force, nothing changes its state of motion.
    We call this property inertia.
    
    Moving on to the second law. F equals m times a.
    Force equals mass times acceleration. This is the most used equation in dynamics.
    If you double the force on an object, the acceleration doubles too.
    The unit of force is the Newton, named after Isaac Newton.
    
    Now let's talk about thermodynamics. Heat is energy transfer due to temperature difference.
    The first law of thermodynamics says energy is conserved.
    The second law says entropy of an isolated system always increases.
    Temperature is a measure of average kinetic energy of particles.
    """

    processor = TextProcessor()
    chunks = processor.process(sample)
    segmenter = TopicSegmenter(window_size=2, sensitivity=0.8)
    segments = segmenter.segment(chunks)

    print(f"\n{'='*60}")
    print(f"Found {len(segments)} topic segments")
    print('='*60)
    for seg in segments:
        print(f"\n[Segment {seg.id}] '{seg.title}'")
        print(f"  Chunks {seg.start_chunk_id}–{seg.end_chunk_id}")
        for c in seg.chunks:
            print(f"    • {c.text[:80]}")
