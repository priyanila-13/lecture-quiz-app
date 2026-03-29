"""
Steps 4 & 5: Concept Extraction & Consolidation

Step 4 uses a 3-stage pipeline:
  4.1 Keyphrase Extraction
        PRIMARY:  spaCy noun_chunks + dependency parsing (real NLP)
        FALLBACK: regex noun-phrase patterns
  4.2 Definition Detection — regex patterns on definitional sentences
  4.3 Concept Consolidation
        PRIMARY:  sklearn AgglomerativeClustering with cosine affinity
        FALLBACK: greedy TF-IDF cosine merge

Step 5 — Difficulty Scoring:
        Heuristic based on word length, mathematical notation,
        and sentence complexity (spaCy dependency tree depth)

Note: Bloom's taxonomy is NOT assigned here.
It is handled dynamically at quiz generation time based on
difficulty setting, cycling through all six levels per session.
"""

import re
import uuid
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

import numpy as np

from text_processor import TextChunk
from topic_segmenter import TopicSegment, TFIDFVectorizer, cosine_similarity

# ── Try spaCy ─────────────────────────────────────────────────────────────
try:
    import spacy
    # Load small English model — run once: python -m spacy download en_core_web_sm
    try:
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        _SPACY_AVAILABLE = True
        print("[ConceptExtractor] ✓ spaCy en_core_web_sm loaded")
    except OSError:
        _SPACY_AVAILABLE = False
        warnings.warn(
            "spaCy model 'en_core_web_sm' not found. Run:\n"
            "  python -m spacy download en_core_web_sm\n"
            "Falling back to regex-based NLP.",
            stacklevel=2,
        )
except ImportError:
    _SPACY_AVAILABLE = False
    _nlp = None
    warnings.warn(
        "spaCy not installed — using regex fallback.\n"
        "  pip install spacy && python -m spacy download en_core_web_sm",
        stacklevel=2,
    )

# ── Try sklearn ───────────────────────────────────────────────────────────
try:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.preprocessing import normalize as sk_normalize
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    warnings.warn(
        "scikit-learn not installed — using greedy cosine merge.\n"
        "  pip install scikit-learn",
        stacklevel=2,
    )


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODEL
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Concept:
    """An atomic teachable unit extracted from the lecture."""
    id: str
    canonical_name: str
    explanation: str
    example: Optional[str]
    difficulty: float           # 0.0 (easy) to 1.0 (hard)
    source_chunk_ids: List[int]
    segment_id: int
    keywords: List[str] = field(default_factory=list)
    timestamp_start: Optional[float] = None   # seconds — from source audio/video
    timestamp_end:   Optional[float] = None
    source_type: str = "text"
    source_url: Optional[str] = None

    def to_index_text(self) -> str:
        """Text used for vector embedding / retrieval."""
        parts = [self.canonical_name, self.explanation]
        if self.example:
            parts.append(self.example)
        return ' '.join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4.1 — KEYPHRASE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

class KeyphraseExtractor:
    """
    Extracts noun-phrase keyphrases.

    PRIMARY  (spaCy available): Uses real dependency parse + noun_chunks
      - Correctly identifies multi-word noun phrases: "gravitational acceleration"
      - Filters by POS tags: NOUN, PROPN, compound modifiers
      - Ranks by tf × position weight

    FALLBACK (no spaCy): Regex-based noun phrase heuristics (original approach)
    """

    # Stop words to filter from extracted keyphrases
    _STOP = {
        'this', 'that', 'these', 'those', 'which', 'what', 'where', 'when',
        'there', 'here', 'then', 'also', 'just', 'very', 'such', 'each',
    }

    def extract(self, text: str, top_k: int = 8) -> List[str]:
        if _SPACY_AVAILABLE:
            return self._extract_spacy(text, top_k)
        return self._extract_regex(text, top_k)

    # ── spaCy path ────────────────────────────────────────────────────────────

    def _extract_spacy(self, text: str, top_k: int) -> List[str]:
        doc = _nlp(text)
        candidates = []

        # 1. Noun chunks (spaCy's built-in NP detector)
        for chunk in doc.noun_chunks:
            phrase = chunk.text.strip()
            # Keep root + left modifiers; strip determiners
            root = chunk.root
            if root.pos_ in ('NOUN', 'PROPN') and len(phrase) > 3:
                clean = self._clean_phrase(phrase)
                if clean and clean.lower() not in self._STOP:
                    candidates.append(clean)

        # 2. Single important nouns not captured in chunks
        for token in doc:
            if token.pos_ in ('NOUN', 'PROPN') and len(token.text) > 3:
                if token.text.lower() not in self._STOP:
                    candidates.append(token.text)

        return self._rank_and_dedupe(candidates, text, top_k)

    def _clean_phrase(self, phrase: str) -> str:
        """Remove leading determiners (a, an, the, this, that)."""
        return re.sub(r'^(a|an|the|this|that|these|those)\s+', '', phrase, flags=re.I).strip()

    # ── Regex fallback ────────────────────────────────────────────────────────

    def _extract_regex(self, text: str, top_k: int) -> List[str]:
        candidates = []
        multi = re.findall(
            r'\b(?:[A-Z][a-z]+ )?(?:[A-Z][a-z]+|[a-z]+(?:tion|ism|ity|ence|ance|ment|ness))\b',
            text
        )
        candidates.extend(multi)
        technical = re.findall(
            r'\b[A-Z][a-z]{3,}\b|\b[a-z]+(?:tion|ism|ity|ence|ance|ment|ness|ing)\b',
            text
        )
        candidates.extend(technical)
        return self._rank_and_dedupe(candidates, text, top_k)

    # ── Shared ranking ────────────────────────────────────────────────────────

    def _rank_and_dedupe(self, candidates: List[str], text: str, top_k: int) -> List[str]:
        text_lower = text.lower()
        scored = []
        for phrase in candidates:
            freq = text_lower.count(phrase.lower())
            length_bonus = min(len(phrase.split()), 3) / 3
            cap_bonus = 0.2 if phrase and phrase[0].isupper() else 0
            score = freq * (0.5 + length_bonus + cap_bonus)
            scored.append((phrase, score))

        seen: set = set()
        result = []
        for phrase, _ in sorted(scored, key=lambda x: -x[1]):
            key = phrase.lower()
            if key not in seen and len(phrase) > 3:
                seen.add(key)
                result.append(phrase)
        return result[:top_k]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4.2 — DEFINITION DETECTION
# ══════════════════════════════════════════════════════════════════════════════

class DefinitionDetector:
    """
    Detects definitional sentences using dependency-parse-inspired patterns.
    e.g., "X is defined as Y", "X refers to Y", "X is the Y of Z"
    """

    DEFINITION_PATTERNS = [
        # "X is defined as Y"
        re.compile(r'^(.{3,50}?)\s+is\s+defined\s+as\s+(.+)$', re.I),
        # "X refers to Y" / "X is known as Y"
        re.compile(r'^(.{3,50}?)\s+(?:refers?\s+to|is\s+known\s+as|is\s+called)\s+(.+)$', re.I),
        # "X is [a/an/the] [adjective*] noun phrase"
        re.compile(r'^(.{3,50}?)\s+is\s+(?:a|an|the)\s+(.{5,})$', re.I),
        # "X is the rate/measure/process/property of Y"
        re.compile(
            r'^(.{3,50}?)\s+is\s+the\s+(?:rate|measure|process|property|tendency|'
            r'ability|capacity|state|principle|law|force|energy|change|increase|decrease)\s+(.+)$',
            re.I
        ),
        # "We define X as Y"
        re.compile(r'^[Ww]e\s+(?:define|call)\s+(.{3,50}?)\s+as\s+(.+)$', re.I),
    ]

    def detect(self, sentence: str) -> Optional[Tuple[str, str]]:
        """
        Returns (subject, definition) if sentence is definitional, else None.
        """
        sentence = sentence.strip().rstrip('.')
        for pattern in self.DEFINITION_PATTERNS:
            m = pattern.match(sentence)
            if m:
                subject = m.group(1).strip()
                definition = m.group(2).strip()
                # Filter out very short or very long matches
                if 2 < len(subject.split()) < 8 and len(definition) > 10:
                    return (subject, definition)
        return None


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4.3 — CONCEPT CONSOLIDATION (Agglomerative Clustering)
# ══════════════════════════════════════════════════════════════════════════════

class ConceptConsolidator:
    """
    Merges near-duplicate concepts.

    PRIMARY  (sklearn available): AgglomerativeClustering with cosine affinity
      - Ward/average linkage on TF-IDF + L2-normalised vectors
      - Proper dendrogram-based clustering, not greedy merging
      - Handles chains of similar concepts correctly

    FALLBACK (no sklearn): Greedy pairwise cosine merge (original approach)
    """

    def __init__(self, similarity_threshold: float = 0.75):
        self.threshold = similarity_threshold

    def consolidate(self, concepts: List[Concept]) -> List[Concept]:
        if len(concepts) <= 1:
            return concepts
        if _SKLEARN_AVAILABLE:
            return self._consolidate_sklearn(concepts)
        return self._consolidate_greedy(concepts)

    # ── sklearn path ──────────────────────────────────────────────────────────

    def _consolidate_sklearn(self, concepts: List[Concept]) -> List[Concept]:
        names = [c.canonical_name for c in concepts]
        vec = TFIDFVectorizer()
        raw = vec.fit_transform(names)
        # L2-normalise so cosine distance = 1 - cosine_similarity
        normed = sk_normalize(raw, norm='l2')

        n = len(concepts)
        distance_threshold = 1.0 - self.threshold  # convert similarity → distance

        if n < 2:
            return concepts

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric='cosine',
            linkage='average',
            distance_threshold=distance_threshold,
        )
        labels = clustering.fit_predict(normed)

        return self._merge_by_labels(concepts, labels)

    # ── Greedy fallback ───────────────────────────────────────────────────────

    def _consolidate_greedy(self, concepts: List[Concept]) -> List[Concept]:
        names = [c.canonical_name for c in concepts]
        vec = TFIDFVectorizer()
        vectors = vec.fit_transform(names)
        n = len(concepts)

        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                s = cosine_similarity(vectors[i], vectors[j])
                sim_matrix[i, j] = sim_matrix[j, i] = s

        merged = [False] * n
        labels = list(range(n))
        for i in range(n):
            if merged[i]:
                continue
            for j in range(i + 1, n):
                if not merged[j] and sim_matrix[i, j] >= self.threshold:
                    labels[j] = i
                    merged[j] = True

        return self._merge_by_labels(concepts, labels)

    # ── Shared merge logic ────────────────────────────────────────────────────

    def _merge_by_labels(self, concepts: List[Concept], labels) -> List[Concept]:
        clusters: Dict[int, List[int]] = {}
        for idx, label in enumerate(labels):
            clusters.setdefault(int(label), []).append(idx)

        result = []
        for cluster_indices in clusters.values():
            if len(cluster_indices) == 1:
                result.append(concepts[cluster_indices[0]])
            else:
                # Keep the concept with the longest explanation; merge chunk IDs
                best_idx = max(cluster_indices, key=lambda i: len(concepts[i].explanation))
                base = concepts[best_idx]
                all_chunks = []
                for idx in cluster_indices:
                    all_chunks.extend(concepts[idx].source_chunk_ids)
                base.source_chunk_ids = sorted(set(all_chunks))
                result.append(base)
        return result


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CONCEPT EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════

class ConceptExtractor:
    """
    Orchestrates the full concept extraction pipeline for a lecture segment.
    """

    def __init__(self):
        self.keyphrase_extractor = KeyphraseExtractor()
        self.definition_detector = DefinitionDetector()
        self.consolidator = ConceptConsolidator(similarity_threshold=0.70)

    def extract_from_segment(self, segment: TopicSegment) -> List[Concept]:
        """Extract concepts from a single topic segment."""
        raw_concepts = []

        for chunk in segment.chunks:
            definition_match = self.definition_detector.detect(chunk.text)

            if definition_match:
                subject, definition = definition_match
                keywords   = self.keyphrase_extractor.extract(chunk.text)
                difficulty = self._estimate_difficulty(chunk.text)

                concept = Concept(
                    id               = str(uuid.uuid4())[:8],
                    canonical_name   = subject,
                    explanation      = definition,
                    example          = None,
                    difficulty       = difficulty,
                    source_chunk_ids = [chunk.id],
                    segment_id       = segment.id,
                    keywords         = keywords,
                    timestamp_start  = getattr(chunk, 'timestamp_start', None),
                    timestamp_end    = getattr(chunk, 'timestamp_end',   None),
                    source_type      = getattr(chunk, 'source_type',     'text'),
                    source_url       = getattr(chunk, 'source_url',      None),
                )
                raw_concepts.append(concept)

        # If no definitions found, extract from whole segment text
        if not raw_concepts:
            segment_text = segment.full_text
            keywords     = self.keyphrase_extractor.extract(segment_text, top_k=5)
            difficulty   = self._estimate_difficulty(segment_text)

            # Use timestamp from first chunk in segment
            first_chunk  = segment.chunks[0] if segment.chunks else None

            if keywords:
                concept = Concept(
                    id               = str(uuid.uuid4())[:8],
                    canonical_name   = keywords[0],
                    explanation      = segment_text[:300],
                    example          = None,
                    difficulty       = difficulty,
                    source_chunk_ids = [c.id for c in segment.chunks],
                    segment_id       = segment.id,
                    keywords         = keywords,
                    timestamp_start  = getattr(first_chunk, 'timestamp_start', None) if first_chunk else None,
                    timestamp_end    = getattr(first_chunk, 'timestamp_end',   None) if first_chunk else None,
                    source_type      = getattr(first_chunk, 'source_type',     'text') if first_chunk else 'text',
                    source_url       = getattr(first_chunk, 'source_url',      None) if first_chunk else None,
                )
                raw_concepts.append(concept)

        return self.consolidator.consolidate(raw_concepts)

    def extract_all(self, segments: List[TopicSegment]) -> List[Concept]:
        """Extract and consolidate concepts from all segments."""
        all_concepts = []
        for seg in segments:
            all_concepts.extend(self.extract_from_segment(seg))
        # Global consolidation across segments
        return self.consolidator.consolidate(all_concepts)

    def _estimate_difficulty(self, text: str) -> float:
        """
        Heuristic difficulty estimation.
        Uses spaCy POS tags when available for more accurate scoring.
        """
        score = 0.3

        if _SPACY_AVAILABLE:
            doc = _nlp(text)
            # Math tokens
            if any(t.like_num or t.text in '=+*/^' for t in doc):
                score += 0.3
            # Long / rare words (proxy for jargon)
            words = [t for t in doc if not t.is_stop and not t.is_punct]
            long_words = sum(1 for t in words if len(t.text) > 8)
            score += min(long_words / max(len(words), 1), 0.3)
            # Complex sentence structure (many clauses)
            if sum(1 for t in doc if t.dep_ in ('advcl', 'relcl', 'ccomp')) >= 2:
                score += 0.1
        else:
            if re.search(r'[=+\-*/^]|\b\d+\.?\d*\b', text):
                score += 0.3
            words = text.split()
            long_words = sum(1 for w in words if len(w) > 8)
            score += min(long_words / max(len(words), 1), 0.3)
            if text.count(',') > 2 or text.count(';') > 0:
                score += 0.1

        return min(round(score, 2), 1.0)


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    from text_processor import TextProcessor
    from topic_segmenter import TopicSegmenter

    sample = """
    Newton's first law is the law of inertia. An object at rest stays at rest unless acted on by a net force.
    Inertia is the tendency of an object to resist changes in its state of motion.
    We define mass as the measure of an object's inertia.
    
    Newton's second law states that force equals mass times acceleration. F = ma.
    Acceleration is the rate of change of velocity. We can calculate acceleration as a = F/m.
    If you apply a force of 10 N to a 2 kg object, the acceleration is 5 m/s^2.
    
    Gravitational acceleration is the acceleration due to gravity near Earth's surface.
    The gravitational acceleration is approximately 9.8 m/s^2.
    This is why all objects fall at the same rate in a vacuum.
    """

    processor = TextProcessor()
    chunks = processor.process(sample)

    segmenter = TopicSegmenter(window_size=2)
    segments = segmenter.segment(chunks)

    extractor = ConceptExtractor()
    concepts = extractor.extract_all(segments)

    print(f"\nExtracted {len(concepts)} concepts:\n")
    for c in concepts:
        print(f"  [{c.id}] '{c.canonical_name}'")
        print(f"       Difficulty: {c.difficulty}")
        print(f"       Explanation: {c.explanation[:80]}...")
        print(f"       Keywords: {c.keywords[:4]}")
        print()
