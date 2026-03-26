"""
Step 8: Adaptive Quiz Generation Engine (RAG + Claude API)

Key design changes:
  - Bloom's taxonomy is now INTERNAL — driven by difficulty setting
  - Question TYPE is decided by Claude (not the user)
  - Infinite quiz mode: concepts recycled via BKT (weakest first)
  - Bloom cycles per difficulty:
      Easy   → Remember → Understand → Apply → Analyze → Evaluate → Create → (repeat)
      Medium → Apply → Analyze → Evaluate → Create → Remember → Understand → (repeat)
      Hard   → Evaluate → Create → Remember → Understand → Apply → Analyze → (repeat)
"""

import os, re, json, uuid, random, time, urllib.request, urllib.error
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

from vector_store import VectorStore, IndexedConcept


# ── Load .env ─────────────────────────────────────────────────────────────────
def _load_env():
    """
    Search for .env file in multiple locations and load into os.environ.
    Handles both flat layout (all files in one folder) and
    nested layout (core/ subfolder).
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cwd        = os.getcwd()

    candidates = [
        os.path.join(script_dir, '.env'),           # same folder as this file
        os.path.join(script_dir, '..', '.env'),     # one level up (core/ layout)
        os.path.join(cwd, '.env'),                  # current working directory
        os.path.join(cwd, '..', '.env'),            # one level up from cwd
    ]

    for candidate in candidates:
        path = os.path.normpath(candidate)
        if os.path.exists(path):
            loaded = []
            try:
                # Read with utf-8-sig to strip BOM if present (common on Windows)
                with open(path, encoding="utf-8-sig") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith('#') or '=' not in line:
                            continue
                        k, _, v = line.partition('=')
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if k:
                            os.environ[k] = v   # always overwrite to ensure latest value
                            loaded.append(k)
                print(f"[ENV] Loaded {path}")
                print(f"[ENV] Keys found: {loaded}")
            except Exception as e:
                print(f"[ENV] Error reading {path}: {e}")
            return  # stop after first found

    print("[ENV] No .env file found. Checked:")
    for c in candidates:
        print(f"  {os.path.normpath(c)}")

_load_env()


# ══════════════════════════════════════════════════════════════════════════════
# BLOOM TAXONOMY CYCLE ENGINE
# ══════════════════════════════════════════════════════════════════════════════

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]

BLOOM_CYCLES: Dict[str, List[str]] = {
    "easy":   ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"],
    "medium": ["Apply", "Analyze", "Evaluate", "Create", "Remember", "Understand"],
    "hard":   ["Evaluate", "Create", "Remember", "Understand", "Apply", "Analyze"],
}

def get_bloom_for_question(difficulty: str, question_number: int) -> str:
    """
    Returns the Bloom level for the nth question given a difficulty.
    Cycles through the full 6-level sequence.
    question_number is 0-indexed.
    """
    cycle = BLOOM_CYCLES.get(difficulty, BLOOM_CYCLES["easy"])
    return cycle[question_number % len(cycle)]


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class QuizQuestion:
    id: str
    question_text: str
    question_type: str          # Decided by Claude: MCQ | TRUE_FALSE | FILL_BLANK | SHORT_ANSWER
    options: List[str]          # MCQ: ["A. ...", ...] | T/F: ["True","False"] | else: []
    correct_answer: str
    correct_index: int          # -1 for open-ended
    explanation: str
    concept_id: str
    concept_name: str
    bloom_level: str            # Internal — not shown in config UI
    difficulty: str             # "easy" | "medium" | "hard"
    source_text: str
    generated_by: str = "fallback"  # "claude" | "fallback"


@dataclass
class QuizConfig:
    difficulty: str = "easy"         # "easy" | "medium" | "hard"
    topic_focus: Optional[str] = None


# ══════════════════════════════════════════════════════════════════════════════
# GROQ API — question generator
# Free tier: very generous rate limits, extremely fast inference
# Model: llama-3.3-70b-versatile (best quality on free tier)
# Get key: https://console.groq.com/keys
# Add to .env: GROQ_API_KEY=gsk_...
# ══════════════════════════════════════════════════════════════════════════════

class GroqQuestionGenerator:
    MODEL   = "llama-3.3-70b-versatile"
    URL     = "https://api.groq.com/openai/v1/chat/completions"

    SYSTEM = (
        "You are a quiz question generator for an adaptive educational system. "
        "You will receive a concept, its explanation from a lecture, "
        "a Bloom's taxonomy level, and a difficulty. "
        "Your job is to:\n"
        "  1. Choose the BEST question format for this concept + Bloom level "
        "     (MCQ, TRUE_FALSE, FILL_BLANK, or SHORT_ANSWER).\n"
        "  2. Generate one high-quality question grounded ONLY in the provided text.\n"
        "  3. Return a JSON object — no extra text, no markdown fences.\n\n"
        "Format selection guide:\n"
        "  - Remember/Understand → MCQ or FILL_BLANK work well\n"
        "  - Apply/Analyze → MCQ or SHORT_ANSWER\n"
        "  - Evaluate/Create → SHORT_ANSWER usually best\n"
        "  - TRUE_FALSE only when the concept has a clear true/false statement\n\n"
        "JSON schema (always include all fields, return ONLY the JSON object):\n"
        '{\n'
        '  "question_type": "MCQ"|"TRUE_FALSE"|"FILL_BLANK"|"SHORT_ANSWER",\n'
        '  "question": "the question text",\n'
        '  "options": ["A. ...", "B. ...", "C. ...", "D. ..."] or ["True","False"] or [],\n'
        '  "correct_index": 0-3 for MCQ, 0 for True / 1 for False, -1 for open-ended,\n'
        '  "correct_answer": "the correct option string or model answer",\n'
        '  "explanation": "why this answer is correct, from the lecture text"\n'
        '}'
    )

    def generate(self, concept: IndexedConcept, bloom_level: str, difficulty: str) -> Optional[dict]:
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            print("[Groq API] No GROQ_API_KEY found — using fallback templates.")
            print("[Groq API] Get a free key at: https://console.groq.com/keys")
            print("[Groq API] Add to .env: GROQ_API_KEY=gsk_...")
            return None

        print(f"[Groq API] Calling for '{concept.canonical_name}' [{bloom_level} / {difficulty}]...")

        user_msg = (
            f"Concept: {concept.canonical_name}\n"
            f"Bloom's level: {bloom_level}\n"
            f"Difficulty: {difficulty}\n"
            f"Lecture text:\n{concept.explanation}\n\n"
            "Generate the best question for this concept and Bloom level. "
            "Return ONLY the JSON object, no other text."
        )

        payload = json.dumps({
            "model":       self.MODEL,
            "messages":    [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            "temperature": 0.4,
            "max_tokens":  600,
        }).encode("utf-8")

        req = urllib.request.Request(
            self.URL,
            data=payload,
            headers={
                "Content-Type":  "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
            },
            method="POST",
        )

        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data  = json.loads(resp.read().decode("utf-8"))
                    raw   = data["choices"][0]["message"]["content"].strip()
                    raw   = re.sub(r"^```(?:json)?\s*", "", raw)
                    raw   = re.sub(r"\s*```$",           "", raw)
                    parsed = json.loads(raw)
                    print(f"[Groq API] ✓ Got {parsed.get('question_type')} question")
                    return parsed

            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "ignore")
                if e.code == 429:
                    wait = 5 * (attempt + 1)
                    print(f"[Groq API] 429 rate limit — waiting {wait}s (attempt {attempt+1}/3)...")
                    time.sleep(wait)
                    continue
                if e.code == 401:
                    print(f"[Groq API] 401 Unauthorised — check your GROQ_API_KEY in .env")
                    break
                print(f"[Groq API] HTTPError {e.code}: {body[:300]}")
                break
            except urllib.error.URLError as e:
                print(f"[Groq API] URLError: {e.reason}")
                print("[Groq API] SSL issue on Windows? Run: pip install certifi")
                break
            except (KeyError, IndexError) as e:
                print(f"[Groq API] Unexpected response structure: {e}")
                break
            except json.JSONDecodeError as e:
                print(f"[Groq API] JSON parse error: {e}")
                break
            except Exception as e:
                print(f"[Groq API] Unexpected error ({type(e).__name__}): {e}")
                break

        print("[Groq API] All attempts failed — using fallback template")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# FALLBACK TEMPLATE GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class FallbackGenerator:
    """Used when API key is absent or API call fails."""

    def generate(self, concept: IndexedConcept, bloom_level: str) -> dict:
        # Choose type based on Bloom level
        if bloom_level in ("Remember", "Understand"):
            return self._mcq(concept)
        elif bloom_level in ("Apply", "Analyze"):
            return self._mcq(concept)
        else:  # Evaluate, Create
            return self._short_answer(concept)

    def _mcq(self, concept: IndexedConcept) -> dict:
        name  = concept.canonical_name
        expln = concept.explanation
        correct = self._short(expln)
        # Simple distractors
        distractors = [
            f"The opposite of {name}",
            f"A property unrelated to {name}",
            f"An incorrect definition of {name}",
        ]
        opts = distractors + [correct]
        random.shuffle(opts)
        ci = opts.index(correct)
        labeled = [f"{chr(65+i)}. {o}" for i, o in enumerate(opts)]
        return {
            "question_type":  "MCQ",
            "question":       f"Which of the following best describes {name}?",
            "options":        labeled,
            "correct_index":  ci,
            "correct_answer": labeled[ci],
            "explanation":    expln,
        }

    def _short_answer(self, concept: IndexedConcept) -> dict:
        bloom_q = {
            "Evaluate": f"Evaluate the importance of {concept.canonical_name} and justify your reasoning.",
            "Create":   f"How would you apply {concept.canonical_name} to design a solution to a real problem?",
        }
        q = bloom_q.get(bloom_level, f"Explain {concept.canonical_name} in your own words.")
        return {
            "question_type":  "SHORT_ANSWER",
            "question":       q,
            "options":        [],
            "correct_index":  -1,
            "correct_answer": concept.explanation,
            "explanation":    concept.explanation,
        }

    def _short(self, text: str, max_words: int = 12) -> str:
        first = re.split(r'[.!?]', text)[0].strip()
        words = first.split()
        return ' '.join(words[:max_words]) + ('...' if len(words) > max_words else '')


# ══════════════════════════════════════════════════════════════════════════════
# CONCEPT SEQUENCER — BKT-driven infinite concept selection
# ══════════════════════════════════════════════════════════════════════════════

class ConceptSequencer:
    """
    Tracks which concepts have been asked and selects the next one.
    
    First pass: all concepts in order (search-ranked).
    Subsequent passes: BKT-prioritised — weakest mastery first.
    """

    def __init__(self, all_concepts: List[IndexedConcept]):
        self.all_concepts = all_concepts
        self.used_ids: List[str] = []          # ordered history
        self.question_count = 0

    def next_concept(
        self,
        topic_query: Optional[str],
        store: VectorStore,
        bkt_masteries: Optional[Dict[str, float]] = None,
    ) -> Optional[IndexedConcept]:
        """
        Return next concept to quiz on.
        - First pass: use similarity search order
        - Recycling: pick weakest BKT mastery concept
        """
        all_ids = {c.concept_id for c in self.all_concepts}
        used_set = set(self.used_ids)
        unused_ids = all_ids - used_set

        if unused_ids:
            # First pass — search-ranked
            if topic_query:
                results = store.search(topic_query, top_k=len(self.all_concepts))
                for _sim, concept in results:
                    if concept.concept_id in unused_ids:
                        self.used_ids.append(concept.concept_id)
                        self.question_count += 1
                        return concept
            # Fallback: any unused
            for concept in self.all_concepts:
                if concept.concept_id in unused_ids:
                    self.used_ids.append(concept.concept_id)
                    self.question_count += 1
                    return concept

        # All concepts used — recycle via BKT (weakest first)
        if bkt_masteries:
            sorted_concepts = sorted(
                self.all_concepts,
                key=lambda c: bkt_masteries.get(c.concept_id, 0.0)
            )
        else:
            sorted_concepts = list(self.all_concepts)
            random.shuffle(sorted_concepts)

        if sorted_concepts:
            concept = sorted_concepts[0]
            self.question_count += 1
            return concept

        return None


# ══════════════════════════════════════════════════════════════════════════════
# MAIN QUIZ GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class QuizGenerator:
    """
    Infinite adaptive quiz generator.
    
    Each call to next_question() returns one question,
    cycling through Bloom levels based on difficulty and BKT state.
    """

    def __init__(self, store: VectorStore):
        self.store     = store
        self.groq      = GroqQuestionGenerator()
        self.fallback  = FallbackGenerator()
        self.sequencer = ConceptSequencer(store.all_concepts())

    def next_question(
        self,
        config: QuizConfig,
        question_number: int,
        bkt_masteries: Optional[Dict[str, float]] = None,
    ) -> Optional[QuizQuestion]:
        """
        Generate the next question in the infinite quiz.
        question_number is 0-indexed — used to determine Bloom level.
        """
        bloom_level = get_bloom_for_question(config.difficulty, question_number)

        concept = self.sequencer.next_concept(
            topic_query=config.topic_focus,
            store=self.store,
            bkt_masteries=bkt_masteries,
        )
        if not concept:
            return None

        return self._build_question(concept, bloom_level, config.difficulty)

    def _build_question(
        self,
        concept: IndexedConcept,
        bloom_level: str,
        difficulty: str,
    ) -> QuizQuestion:
        # Try Groq first
        parsed       = self.groq.generate(concept, bloom_level, difficulty)
        generated_by = "groq" if parsed is not None else "fallback"

        if parsed is None:
            parsed = self.fallback.generate(concept, bloom_level)

        q_type = parsed.get("question_type", "MCQ")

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
            bloom_level   = bloom_level,
            difficulty    = difficulty,
            source_text   = concept.explanation,
            generated_by  = generated_by,
        )

    # Keep backwards compat for any code that calls generate_quiz
    def generate_quiz(self, config, num_questions: int = 5, bkt_masteries=None):
        qs = []
        # Reset sequencer for a fresh quiz
        self.sequencer = ConceptSequencer(self.store.all_concepts())
        for i in range(num_questions):
            q = self.next_question(config, i, bkt_masteries)
            if q:
                qs.append(q)
        return qs
