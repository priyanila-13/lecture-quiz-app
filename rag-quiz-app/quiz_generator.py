"""
Step 8: Adaptive Quiz Generation Engine (RAG + Claude API)

Architecture:
  1. RAG: Retrieve the most relevant concept from the vector store  (local ML)
  2. Claude: Generate a well-formed question grounded ONLY in that concept text
  3. Parse structured JSON response back into QuizQuestion dataclass

Claude is CONTEXT-BOUNDED — the prompt explicitly forbids it from going
outside the supplied concept text. This keeps questions 100% lecture-grounded
while producing natural, coherent language.

Fallback: if the API key is missing or the call fails, we fall back to the
improved template generator (still better-formatted than before).

Supported question types:
  - MCQ          (4 options, one correct)
  - TRUE_FALSE   (True / False)
  - FILL_BLANK   (blank the key term)
  - SHORT_ANSWER (open-ended, evaluated by vector similarity)
"""

import os
import re
import json
import uuid
import random
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

from vector_store import VectorStore, IndexedConcept


# ── Load .env ─────────────────────────────────────────────────────────────────
def _load_env():
    for candidate in [
        os.path.join(os.path.dirname(__file__), '..', '.env'),
        os.path.join(os.path.dirname(__file__), '.env'),
        '.env',
    ]:
        path = os.path.normpath(candidate)
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, _, v = line.partition('=')
                        k = k.strip(); v = v.strip().strip('"').strip("'")
                        if k and k not in os.environ:
                            os.environ[k] = v
            break

_load_env()


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

QUESTION_TYPES = ['MCQ', 'TRUE_FALSE', 'FILL_BLANK', 'SHORT_ANSWER']

@dataclass
class QuizQuestion:
    """A generated quiz question anchored to a concept."""
    id: str
    question_text: str
    question_type: str
    options: List[str]          # MCQ: ["A. ...", "B. ...", ...] | T/F: ["True","False"] | else: []
    correct_answer: str         # e.g. "A. Newton's first law..."  or "True" or a phrase
    correct_index: int          # index in options; -1 for open-ended
    explanation: str
    concept_id: str
    concept_name: str
    bloom_level: str
    difficulty: float
    source_text: str
    generated_by: str = "fallback"   # "claude" | "fallback"

@dataclass
class QuizConfig:
    """User-configurable quiz generation parameters."""
    question_types: List[str] = field(default_factory=lambda: ['MCQ'])
    difficulty: str = 'mixed'
    bloom_levels: List[str] = field(default_factory=lambda: ['Remember', 'Understand'])
    num_questions: int = 5
    topic_focus: Optional[str] = None


# ══════════════════════════════════════════════════════════════════════════════
# CLAUDE API CALLER
# ══════════════════════════════════════════════════════════════════════════════

class ClaudeQuestionGenerator:
    """
    Calls Claude API to generate one well-formed question per concept.
    The concept explanation is injected as strict context.
    Response is constrained to JSON so it can be parsed deterministically.
    """

    MODEL   = "claude-haiku-4-5-20251001"   # fast + cheap for quiz gen
    MAX_TOK = 512

    SYSTEM = (
        "You are a quiz question generator for an educational system. "
        "You will receive a concept name, its explanation from a lecture, "
        "and a question type. Generate exactly ONE quiz question. "
        "You MUST base the question ONLY on the provided concept text — "
        "do not use any outside knowledge. "
        "Respond ONLY with a valid JSON object. No extra text, no markdown."
    )

    TYPE_INSTRUCTIONS = {
        "MCQ": (
            "Generate a multiple-choice question with exactly 4 options (A, B, C, D). "
            "Exactly one option must be correct. The other three must be plausible but wrong. "
            "All options must be short (under 15 words each) and distinct. "
            "JSON format:\n"
            '{"question": "...", "options": ["A. ...", "B. ...", "C. ...", "D. ..."], '
            '"correct_index": 0, "correct_answer": "A. ...", "explanation": "..."}'
        ),
        "TRUE_FALSE": (
            "Generate a True/False statement directly about the concept. "
            "Make it unambiguous — clearly true or clearly false based on the text. "
            "If false, change a key fact (number, direction, name). "
            "JSON format:\n"
            '{"question": "True or False: [statement]", "options": ["True", "False"], '
            '"correct_index": 0, "correct_answer": "True", "explanation": "..."}'
            "\n(correct_index: 0 for True, 1 for False)"
        ),
        "FILL_BLANK": (
            "Take a key sentence from the concept explanation. "
            "Replace the most important term or phrase with '________'. "
            "The blank should be the concept name or a core term from the explanation. "
            "JSON format:\n"
            '{"question": "Fill in the blank: [sentence with ________]", "options": [], '
            '"correct_index": -1, "correct_answer": "[the blanked word/phrase]", "explanation": "..."}'
        ),
        "SHORT_ANSWER": (
            "Generate an open-ended question that requires the student to explain "
            "the concept in their own words. It should be answerable from the given text. "
            "JSON format:\n"
            '{"question": "...", "options": [], '
            '"correct_index": -1, "correct_answer": "[model answer based on text]", "explanation": "..."}'
        ),
    }

    def generate(
        self,
        concept: IndexedConcept,
        q_type: str,
        bloom_level: str,
    ) -> Optional[dict]:
        """
        Call Claude and return parsed JSON dict, or None on failure.
        """
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            print("[Claude API] No ANTHROPIC_API_KEY found — using fallback templates.")
            print(f"[Claude API] .env search paths checked: core/../.env, core/.env, .env")
            return None
        print(f"[Claude API] Key found (sk-...{api_key[-6:]}), calling API for [{q_type}] '{concept.canonical_name}'...")

        type_instr = self.TYPE_INSTRUCTIONS.get(q_type, self.TYPE_INSTRUCTIONS["MCQ"])

        user_msg = (
            f"Concept name: {concept.canonical_name}\n"
            f"Bloom's level: {bloom_level}\n"
            f"Concept explanation (from lecture):\n{concept.explanation}\n\n"
            f"Question type: {q_type}\n"
            f"{type_instr}"
        )

        payload = json.dumps({
            "model":      self.MODEL,
            "max_tokens": self.MAX_TOK,
            "system":     self.SYSTEM,
            "messages":   [{"role": "user", "content": user_msg}],
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type":      "application/json",
                "x-api-key":         api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw = "".join(
                    b.get("text", "") for b in data.get("content", [])
                    if b.get("type") == "text"
                ).strip()
                # Strip markdown fences if Claude adds them
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)
                return json.loads(raw)

        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            print(f"[Claude API] HTTPError {e.code}: {body[:300]}")
            return None
        except urllib.error.URLError as e:
            print(f"[Claude API] URLError (network/SSL): {e.reason}")
            print("[Claude API] Tip: this is often an SSL certificate issue on Windows.")
            print("[Claude API] Fix: pip install certifi  then set SSL_CERT_FILE in your env.")
            return None
        except json.JSONDecodeError as e:
            print(f"[Claude API] JSON parse error: {e}")
            return None
        except Exception as e:
            print(f"[Claude API] Unexpected error ({type(e).__name__}): {e}")
            return None


# ══════════════════════════════════════════════════════════════════════════════
# FALLBACK TEMPLATE GENERATOR (used when no API key / API fails)
# ══════════════════════════════════════════════════════════════════════════════

class FallbackGenerator:
    """
    Improved template-based generator.
    Produces well-structured questions when the API is unavailable.
    Unlike the old version, options are short and clearly labelled.
    """

    def gen_mcq(self, concept: IndexedConcept, all_concepts: List[IndexedConcept]) -> dict:
        name  = concept.canonical_name
        expln = concept.explanation

        # Correct answer: first sentence of explanation, capped at 12 words
        correct_text = self._short(expln)

        # Distractors from other concepts
        others = [c for c in all_concepts if c.concept_id != concept.concept_id]
        random.shuffle(others)
        distractors = [self._short(c.explanation) for c in others[:3]]
        while len(distractors) < 3:
            distractors.append(f"None of the above properties apply to {name}")

        options_raw = distractors + [correct_text]
        random.shuffle(options_raw)
        ci = options_raw.index(correct_text)
        options = [f"{chr(65+i)}. {opt}" for i, opt in enumerate(options_raw)]

        return {
            "question":      f"Which of the following best describes {name}?",
            "options":       options,
            "correct_index": ci,
            "correct_answer": options[ci],
            "explanation":   expln,
        }

    def gen_true_false(self, concept: IndexedConcept) -> dict:
        is_true = random.random() > 0.4
        stmt    = self._short(concept.explanation, 20)

        if not is_true:
            stmt = self._falsify(stmt)

        return {
            "question":      f"True or False: {stmt}",
            "options":       ["True", "False"],
            "correct_index": 0 if is_true else 1,
            "correct_answer": "True" if is_true else "False",
            "explanation":   concept.explanation,
        }

    def gen_fill_blank(self, concept: IndexedConcept) -> dict:
        name  = concept.canonical_name
        expln = concept.explanation

        blanked = re.sub(re.escape(name), "________", expln, count=1, flags=re.I)
        if blanked == expln:
            blanked = f"________ refers to: {self._short(expln, 15)}"

        return {
            "question":      f"Fill in the blank: {blanked}",
            "options":       [],
            "correct_index": -1,
            "correct_answer": name,
            "explanation":   expln,
        }

    def gen_short_answer(self, concept: IndexedConcept) -> dict:
        bloom_q = {
            "Remember":    f"Define {concept.canonical_name} in one sentence.",
            "Understand":  f"Explain what {concept.canonical_name} means in your own words.",
            "Apply":       f"Give a real-world example of {concept.canonical_name}.",
            "Analyze":     f"Why is {concept.canonical_name} important? Explain your reasoning.",
        }
        q = bloom_q.get(concept.bloom_level, f"Describe {concept.canonical_name}.")
        return {
            "question":      q,
            "options":       [],
            "correct_index": -1,
            "correct_answer": concept.explanation,
            "explanation":   concept.explanation,
        }

    # ── helpers ───────────────────────────────────────────────────────────────

    def _short(self, text: str, max_words: int = 12) -> str:
        """Return first sentence, capped at max_words words."""
        first = re.split(r'[.!?]', text)[0].strip()
        words = first.split()
        if len(words) > max_words:
            return ' '.join(words[:max_words]) + '...'
        return first if first else text[:80]

    def _falsify(self, text: str) -> str:
        subs = [
            (r'\bincreases\b', 'decreases'), (r'\bdecreases\b', 'increases'),
            (r'\bconserved\b', 'not conserved'), (r'\bequal\b', 'unequal'),
            (r'\bconstant\b', 'variable'), (r'\bdirectly\b', 'inversely'),
            (r'\b9\.8\b', '5.0'), (r'\bpositive\b', 'negative'),
        ]
        for pat, rep in subs:
            new = re.sub(pat, rep, text, count=1, flags=re.I)
            if new != text:
                return new
        words = text.split()
        if len(words) > 3:
            words.insert(3, 'not')
        return ' '.join(words)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN QUIZ GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class QuizGenerator:
    """
    Generates quiz questions using:
      1. RAG  — retrieve relevant concept from vector store   (always local)
      2. Claude API — generate coherent question from concept (if key present)
      3. Fallback template — if API unavailable               (no key / error)
    """

    def __init__(self, store: VectorStore):
        self.store     = store
        self.claude    = ClaudeQuestionGenerator()
        self.fallback  = FallbackGenerator()

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_quiz(self, config: QuizConfig) -> List[QuizQuestion]:
        bloom_filter = config.bloom_levels or None
        diff_range   = self._difficulty_range(config.difficulty)

        query   = config.topic_focus or 'key concepts from the lecture'
        results = self.store.search(
            query=query,
            top_k=config.num_questions * 2,
            bloom_filter=bloom_filter,
            difficulty_range=diff_range,
        )
        if not results:
            results = self.store.search(query=query, top_k=config.num_questions)

        all_concepts = self.store.all_concepts()
        questions, used = [], set()

        for _sim, concept in results:
            if len(questions) >= config.num_questions:
                break
            if concept.concept_id in used:
                continue
            used.add(concept.concept_id)

            q_type   = self._choose_type(config.question_types, concept.bloom_level)
            question = self._generate_question(concept, q_type, all_concepts)
            if question:
                questions.append(question)

        return questions

    def generate_for_concept(self, concept_id: str, question_type: str = 'MCQ') -> Optional[QuizQuestion]:
        concept = self.store.get_by_id(concept_id)
        if not concept:
            return None
        return self._generate_question(concept, question_type, self.store.all_concepts())

    # ── Internal dispatch ─────────────────────────────────────────────────────

    def _generate_question(
        self,
        concept: IndexedConcept,
        q_type: str,
        all_concepts: List[IndexedConcept],
    ) -> Optional[QuizQuestion]:
        """Try Claude first, fall back to templates."""

        # ── Attempt Claude API ────────────────────────────────────────────────
        parsed = self.claude.generate(concept, q_type, concept.bloom_level)
        generated_by = "claude" if parsed is not None else "fallback"

        # ── Fallback to template if API failed / no key ───────────────────────
        if parsed is None:
            if q_type == 'MCQ':
                parsed = self.fallback.gen_mcq(concept, all_concepts)
            elif q_type == 'TRUE_FALSE':
                parsed = self.fallback.gen_true_false(concept)
            elif q_type == 'FILL_BLANK':
                parsed = self.fallback.gen_fill_blank(concept)
            elif q_type == 'SHORT_ANSWER':
                parsed = self.fallback.gen_short_answer(concept)
            else:
                return None

        # ── Build QuizQuestion from parsed dict ───────────────────────────────
        return QuizQuestion(
            id            = str(uuid.uuid4())[:8],
            question_text = parsed.get("question", ""),
            question_type = q_type,
            options       = parsed.get("options", []),
            correct_answer= parsed.get("correct_answer", ""),
            correct_index = int(parsed.get("correct_index", -1)),
            explanation   = parsed.get("explanation", concept.explanation),
            concept_id    = concept.concept_id,
            concept_name  = concept.canonical_name,
            bloom_level   = concept.bloom_level,
            difficulty    = concept.difficulty,
            source_text   = concept.explanation,
            generated_by  = generated_by,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _choose_type(self, allowed: List[str], bloom_level: str) -> str:
        if not allowed:
            return 'MCQ'
        return random.choice(allowed)

    def _difficulty_range(self, difficulty: str) -> Optional[Tuple[float, float]]:
        return {
            'easy':   (0.0, 0.4),
            'medium': (0.3, 0.7),
            'hard':   (0.6, 1.0),
            'mixed':  None,
        }.get(difficulty)


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from text_processor import TextProcessor
    from topic_segmenter import TopicSegmenter
    from concept_extractor import ConceptExtractor

    sample = """
    Newton's first law is the law of inertia. Inertia is the tendency of an object
    to resist changes in its state of motion. We define mass as the measure of inertia.

    Newton's second law states that F = ma. Acceleration is the rate of change of velocity.
    If a 5 kg object experiences 20 N of force, its acceleration is 4 m/s².

    Momentum is defined as the product of mass and velocity: p = mv.
    Conservation of momentum states that total momentum in an isolated system is constant.
    """

    chunks   = TextProcessor().process(sample)
    segments = TopicSegmenter(window_size=2).segment(chunks)
    concepts = ConceptExtractor().extract_all(segments)
    store    = VectorStore().build(concepts)

    config = QuizConfig(
        question_types=['MCQ', 'TRUE_FALSE', 'FILL_BLANK'],
        difficulty='mixed',
        bloom_levels=['Remember', 'Understand', 'Apply'],
        num_questions=5,
    )

    gen       = QuizGenerator(store)
    questions = gen.generate_quiz(config)

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"\n{'='*65}")
    print(f"  GENERATED QUIZ  ({len(questions)} questions)")
    print(f"  Mode: {'Claude API' if has_key else 'Fallback templates (no API key)'}")
    print('='*65)

    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. [{q.question_type} | {q.bloom_level} | diff={q.difficulty:.1f}]")
        print(f"   {q.question_text}")
        for opt in q.options:
            mark = " ✓" if opt == q.correct_answer else ""
            print(f"     {opt}{mark}")
        if not q.options:
            print(f"   ✓ Answer: {q.correct_answer}")
        print(f"   📖 {q.explanation[:80]}...")
