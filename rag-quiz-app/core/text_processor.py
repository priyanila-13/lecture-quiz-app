"""
Step 1 & 2: Text Input Processing & Cleaning
Converts raw text input into clean, indexed sentences.
Supports timestamps from audio/video transcription for Socratic remediation.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TextChunk:
    """A cleaned sentence or text unit with metadata."""
    id: int
    text: str
    char_start: int
    char_end: int
    paragraph_idx: int
    timestamp_start: Optional[float] = None   # seconds — from Whisper/VTT
    timestamp_end:   Optional[float] = None   # seconds
    source_type:     str = "text"             # "text"|"pdf"|"audio"|"video"|"youtube"
    source_url:      Optional[str] = None     # YouTube URL if applicable


class TextProcessor:
    """
    Cleans and segments raw lecture text into indexed chunks.
    Uses deterministic NLP (regex + rule-based) - no ML needed here.
    """

    # Filler words to remove
    FILLERS = re.compile(
        r'\b(uh+|um+|er+|like I said|you know|right\?|okay so|so basically|'
        r'kind of|sort of|I mean)\b',
        re.IGNORECASE
    )

    # Abbreviation normalization
    ABBREV_MAP = {
        r'\bw/\b': 'with',
        r'\bw/o\b': 'without',
        r'\be\.g\.': 'for example',
        r'\bi\.e\.': 'that is',
        r'\betc\.\b': 'et cetera',
        r'\bvs\.\b': 'versus',
    }

    def process(self, raw_text: str) -> List[TextChunk]:
        """
        Main pipeline: clean → split sentences → index.
        Returns list of TextChunk objects.
        """
        cleaned = self._clean(raw_text)
        sentences = self._split_sentences(cleaned)
        return self._index_chunks(sentences)

    def process_with_timestamps(
        self,
        raw_text: str,
        segments: List[dict],
        source_type: str = "text",
        source_url: Optional[str] = None,
    ) -> List[TextChunk]:
        """
        Process text with timestamp segments from Whisper/VTT.
        Each TextChunk gets the timestamp of its best-matching segment.

        segments format: [{"start": float, "end": float, "text": str}, ...]
        """
        chunks = self.process(raw_text)

        if not segments:
            return chunks

        # For each chunk, find the best matching segment by word overlap
        for chunk in chunks:
            chunk.source_type = source_type
            chunk.source_url  = source_url
            chunk_words = set(chunk.text.lower().split())
            best_overlap = 0
            best_seg     = None

            for seg in segments:
                seg_words = set(seg.get("text", "").lower().split())
                overlap   = len(chunk_words & seg_words)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_seg     = seg

            if best_seg and best_overlap >= 2:
                chunk.timestamp_start = best_seg.get("start")
                chunk.timestamp_end   = best_seg.get("end")

        return chunks

    def _clean(self, text: str) -> str:
        """Remove noise while preserving meaning."""
        # Normalize whitespace
        text = re.sub(r'\r\n|\r', '\n', text)
        text = re.sub(r'[ \t]+', ' ', text)

        # Remove fillers
        text = self.FILLERS.sub('', text)

        # Normalize abbreviations
        for pattern, replacement in self.ABBREV_MAP.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        # Normalize units (e.g., m/s² → m/s^2)
        text = re.sub(r'([a-zA-Z])²', r'\1^2', text)
        text = re.sub(r'([a-zA-Z])³', r'\1^3', text)

        # Remove excessive blank lines but preserve paragraph breaks
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Clean up extra spaces left by filler removal
        text = re.sub(r'  +', ' ', text)
        text = re.sub(r' ([.,;:!?])', r'\1', text)

        return text.strip()

    def _split_sentences(self, text: str) -> List[tuple]:
        """
        Split text into (paragraph_idx, sentence) tuples.
        Uses rule-based splitting — stable and deterministic.
        """
        results = []
        paragraphs = re.split(r'\n\n+', text)

        for para_idx, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue

            # Split on sentence boundaries
            # Handle abbreviations to avoid false splits
            protected = re.sub(r'(Mr|Mrs|Dr|Prof|vs|etc|i\.e|e\.g)\.',
                                r'\1<DOT>', para)

            # Split on .!? followed by space+capital or end of string
            raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', protected)

            for sent in raw_sentences:
                sent = sent.replace('<DOT>', '.').strip()
                if len(sent) > 10:  # skip tiny fragments
                    results.append((para_idx, sent))

        return results

    def _index_chunks(self, sentences: List[tuple]) -> List[TextChunk]:
        """Assign IDs and character positions."""
        chunks = []
        pos = 0
        for idx, (para_idx, sent) in enumerate(sentences):
            chunk = TextChunk(
                id=idx,
                text=sent,
                char_start=pos,
                char_end=pos + len(sent),
                paragraph_idx=para_idx
            )
            chunks.append(chunk)
            pos += len(sent) + 1
        return chunks


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    sample = """
    Uh, so today we're going to talk about Newton's Laws of Motion.
    
    The first law, you know, is the law of inertia. It states that an object at rest 
    stays at rest, and an object in motion stays in motion unless acted upon by a 
    net external force.
    
    The second law, like I said earlier, relates force and acceleration. F = ma, 
    where F is force in Newtons, m is mass in kg, and a is acceleration in m/s².
    
    The third law states that for every action there is an equal and opposite reaction.
    """

    processor = TextProcessor()
    chunks = processor.process(sample)
    for c in chunks:
        print(f"[{c.id}] Para {c.paragraph_idx}: {c.text}")
