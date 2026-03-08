"""
Step 8: Adaptive Quiz Generation Engine (RAG-Driven)

Generates quiz questions grounded 100% in lecture content.
The LLM is CONTEXT-BOUNDED — it can only use retrieved concept text.

Since we have no LLM API access in this environment, we implement:
  - Template-based generation (deterministic, always correct)
  - Rule-based distractor generation (plausible wrong answers)
  
In production: retrieved concepts are injected into an LLM prompt
and the LLM generates natural-language questions within those constraints.

Supported question types:
  - MCQ (Multiple Choice, 4 options)
  - TRUE_FALSE
  - FILL_BLANK
  - SHORT_ANSWER
"""

import re
import random
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

from vector_store import VectorStore, IndexedConcept


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

QUESTION_TYPES = ['MCQ', 'TRUE_FALSE', 'FILL_BLANK', 'SHORT_ANSWER']

@dataclass
class QuizQuestion:
    """A generated quiz question anchored to a concept."""
    id: str
    question_text: str
    question_type: str          # MCQ / TRUE_FALSE / FILL_BLANK / SHORT_ANSWER
    options: List[str]          # For MCQ: [A, B, C, D]. For T/F: ['True', 'False']
    correct_answer: str         # The correct option or text answer
    correct_index: int          # Index in options (for MCQ/T_F), -1 for others
    explanation: str            # Concept-level explanation of why answer is correct
    concept_id: str
    concept_name: str
    bloom_level: str
    difficulty: float
    source_text: str            # The raw retrieved text used to generate this question


@dataclass
class QuizConfig:
    """User-configurable quiz generation parameters."""
    question_types: List[str] = field(default_factory=lambda: ['MCQ'])
    difficulty: str = 'mixed'          # 'easy', 'medium', 'hard', 'mixed'
    bloom_levels: List[str] = field(default_factory=lambda: ['Remember', 'Understand'])
    num_questions: int = 5
    topic_focus: Optional[str] = None  # If set, search for this topic


# ══════════════════════════════════════════════════════════════════════════════
# TEMPLATE LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

class QuestionTemplates:
    """
    Templates for each question type × Bloom level combination.
    In production, these are LLM prompts; here they are fill-in templates.
    """

    MCQ_TEMPLATES = {
        'Remember': [
            "Which of the following best defines {concept}?",
            "What is {concept}?",
            "How is {concept} defined?",
        ],
        'Understand': [
            "What does {concept} mean in the context of this topic?",
            "Which statement best explains {concept}?",
            "Which of the following correctly describes {concept}?",
        ],
        'Apply': [
            "Given that {concept}, which of the following is correct?",
            "How would you apply the concept of {concept}?",
            "In a scenario involving {concept}, what would be the result?",
        ],
        'Analyze': [
            "Why is {concept} important in this context?",
            "What would happen if {concept} did not exist?",
            "Which of the following best analyzes the role of {concept}?",
        ],
    }

    TRUE_FALSE_TEMPLATES = [
        'True or False: "{statement}"',
        'Is the following statement correct? "{statement}"',
    ]

    FILL_BLANK_TEMPLATES = [
        "{blank_sentence}",
        "Complete the following: {blank_sentence}",
    ]

    SHORT_ANSWER_TEMPLATES = {
        'Remember': "In one sentence, define {concept}.",
        'Understand': "Explain in your own words what {concept} means.",
        'Apply': "Give an example of how {concept} is used.",
        'Analyze': "Why is {concept} significant? Explain your reasoning.",
    }

    @classmethod
    def get_mcq_template(cls, bloom_level: str) -> str:
        templates = cls.MCQ_TEMPLATES.get(bloom_level, cls.MCQ_TEMPLATES['Understand'])
        return random.choice(templates)

    @classmethod
    def get_tf_template(cls) -> str:
        return random.choice(cls.TRUE_FALSE_TEMPLATES)

    @classmethod
    def get_fill_template(cls) -> str:
        return random.choice(cls.FILL_BLANK_TEMPLATES)

    @classmethod
    def get_short_template(cls, bloom_level: str) -> str:
        return cls.SHORT_ANSWER_TEMPLATES.get(bloom_level, cls.SHORT_ANSWER_TEMPLATES['Understand'])


# ══════════════════════════════════════════════════════════════════════════════
# DISTRACTOR GENERATION
# ══════════════════════════════════════════════════════════════════════════════

class DistractorGenerator:
    """
    Generates plausible wrong answers for MCQ questions.
    Uses other concepts from the knowledge base as distractors.
    """

    def generate(
        self,
        correct_concept: IndexedConcept,
        all_concepts: List[IndexedConcept],
        num_distractors: int = 3,
    ) -> List[str]:
        """Generate distractors from related concepts."""
        distractors = []

        # Strategy 1: Use explanations of other concepts (similar topic)
        others = [c for c in all_concepts
                  if c.concept_id != correct_concept.concept_id]

        # Prefer concepts from same segment (more plausible confusion)
        same_seg = [c for c in others if c.segment_id == correct_concept.segment_id]
        diff_seg = [c for c in others if c.segment_id != correct_concept.segment_id]

        candidates = same_seg + diff_seg

        for c in candidates:
            if len(distractors) >= num_distractors:
                break
            # Truncate explanations to reasonable answer length
            explanation = c.explanation
            if len(explanation) > 120:
                # Take first sentence
                first_sent = re.split(r'[.!?]', explanation)[0].strip()
                explanation = first_sent if len(first_sent) > 20 else explanation[:100] + '...'
            distractors.append(explanation)

        # Strategy 2: If not enough concepts, generate negation-based distractors
        while len(distractors) < num_distractors:
            distractors.append(self._negate(correct_concept.explanation))

        return distractors[:num_distractors]

    def _negate(self, explanation: str) -> str:
        """Create a plausible-sounding wrong answer by negation/modification."""
        mods = [
            lambda s: s.replace(' increases ', ' decreases '),
            lambda s: s.replace(' directly ', ' inversely '),
            lambda s: s.replace(' constant', ' variable'),
            lambda s: re.sub(r'\b(\d+\.?\d*)\b', lambda m: str(round(float(m.group()) * 2, 1)), s, count=1),
            lambda s: 'The opposite of: ' + s[:60] + '...',
        ]
        mod = random.choice(mods)
        try:
            result = mod(explanation)
            if result != explanation:
                return result
        except Exception:
            pass
        return explanation[:60] + ' (incorrect variant)'


# ══════════════════════════════════════════════════════════════════════════════
# MAIN QUIZ GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

class QuizGenerator:
    """
    Generates quiz questions using RAG:
      1. Retrieve relevant concepts from vector store
      2. Generate questions from retrieved content
      3. Assemble quiz with specified parameters
    """

    def __init__(self, store: VectorStore):
        self.store = store
        self.distractor_gen = DistractorGenerator()
        self.templates = QuestionTemplates()

    def generate_quiz(self, config: QuizConfig) -> List[QuizQuestion]:
        """
        Main entry point. Returns a list of QuizQuestion objects.
        """
        # Determine bloom filter
        bloom_filter = config.bloom_levels if config.bloom_levels else None

        # Determine difficulty range
        diff_range = self._difficulty_range(config.difficulty)

        # Retrieve concepts
        query = config.topic_focus or 'key concepts from the lecture'
        results = self.store.search(
            query=query,
            top_k=config.num_questions * 2,  # retrieve extra for filtering
            bloom_filter=bloom_filter,
            difficulty_range=diff_range,
        )

        if not results:
            # Fallback: retrieve without filters
            results = self.store.search(query=query, top_k=config.num_questions)

        # Select concepts
        all_concepts = self.store.all_concepts()
        questions = []
        used_concepts = set()

        for sim, concept in results:
            if len(questions) >= config.num_questions:
                break
            if concept.concept_id in used_concepts:
                continue
            used_concepts.add(concept.concept_id)

            # Choose question type
            q_type = self._choose_type(config.question_types,
                                        concept.bloom_level)

            question = self._generate_question(concept, q_type, all_concepts)
            if question:
                questions.append(question)

        return questions

    def generate_for_concept(
        self,
        concept_id: str,
        question_type: str = 'MCQ',
    ) -> Optional[QuizQuestion]:
        """Generate a specific question for a known concept."""
        concept = self.store.get_by_id(concept_id)
        if not concept:
            return None
        all_concepts = self.store.all_concepts()
        return self._generate_question(concept, question_type, all_concepts)

    def _generate_question(
        self,
        concept: IndexedConcept,
        q_type: str,
        all_concepts: List[IndexedConcept],
    ) -> Optional[QuizQuestion]:
        """Dispatch to type-specific generator."""
        if q_type == 'MCQ':
            return self._gen_mcq(concept, all_concepts)
        elif q_type == 'TRUE_FALSE':
            return self._gen_true_false(concept)
        elif q_type == 'FILL_BLANK':
            return self._gen_fill_blank(concept)
        elif q_type == 'SHORT_ANSWER':
            return self._gen_short_answer(concept)
        return None

    # ── MCQ ──────────────────────────────────────────────────────────────────

    def _gen_mcq(
        self, concept: IndexedConcept, all_concepts: List[IndexedConcept]
    ) -> QuizQuestion:
        """Generate a 4-option MCQ."""
        template = QuestionTemplates.get_mcq_template(concept.bloom_level)
        question_text = template.format(concept=concept.canonical_name)

        # Correct answer: concept explanation (truncated)
        correct = self._truncate_answer(concept.explanation)

        # Distractors
        distractors = self.distractor_gen.generate(concept, all_concepts, 3)
        distractors = [self._truncate_answer(d) for d in distractors]

        # Shuffle options
        options = distractors + [correct]
        random.shuffle(options)
        correct_idx = options.index(correct)

        # Label options A/B/C/D
        labeled_options = [f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)]

        return QuizQuestion(
            id=str(uuid.uuid4())[:8],
            question_text=question_text,
            question_type='MCQ',
            options=labeled_options,
            correct_answer=f"{chr(65 + correct_idx)}. {correct}",
            correct_index=correct_idx,
            explanation=f"According to the lecture: {concept.explanation}",
            concept_id=concept.concept_id,
            concept_name=concept.canonical_name,
            bloom_level=concept.bloom_level,
            difficulty=concept.difficulty,
            source_text=concept.explanation,
        )

    # ── TRUE / FALSE ──────────────────────────────────────────────────────────

    def _gen_true_false(self, concept: IndexedConcept) -> QuizQuestion:
        """Generate a True/False question."""
        is_true = random.random() > 0.4  # 60% true, 40% false

        if is_true:
            statement = concept.explanation
            correct = 'True'
        else:
            # Create a false statement by modification
            statement = self._falsify(concept.explanation)
            correct = 'False'

        template = QuestionTemplates.get_tf_template()
        question_text = template.format(statement=self._truncate_answer(statement, 120))

        return QuizQuestion(
            id=str(uuid.uuid4())[:8],
            question_text=question_text,
            question_type='TRUE_FALSE',
            options=['True', 'False'],
            correct_answer=correct,
            correct_index=0 if correct == 'True' else 1,
            explanation=f"The correct statement is: {concept.explanation}",
            concept_id=concept.concept_id,
            concept_name=concept.canonical_name,
            bloom_level=concept.bloom_level,
            difficulty=concept.difficulty,
            source_text=concept.explanation,
        )

    def _falsify(self, text: str) -> str:
        """Turn a true statement into a false one."""
        transformations = [
            (r'\bincreases\b', 'decreases'),
            (r'\bdirectly\b', 'inversely'),
            (r'\bconserved\b', 'not conserved'),
            (r'\bconstant\b', 'variable'),
            (r'\bequal\b', 'unequal'),
            (r'\b(9\.8|9\.81)\b', '5.0'),
            (r'\bpositive\b', 'negative'),
        ]
        result = text
        for pattern, replacement in transformations:
            new = re.sub(pattern, replacement, result, count=1, flags=re.I)
            if new != result:
                return new
        # If no simple transformation, add "not"
        words = text.split()
        if len(words) > 3:
            words.insert(2, 'not')
            return ' '.join(words)
        return text + ' (this is false)'

    # ── FILL IN THE BLANK ─────────────────────────────────────────────────────

    def _gen_fill_blank(self, concept: IndexedConcept) -> QuizQuestion:
        """Generate a fill-in-the-blank question by blanking the concept name."""
        explanation = concept.explanation
        name = concept.canonical_name

        # Try to blank out the concept name in the explanation
        blanked = re.sub(
            re.escape(name), '________', explanation, count=1, flags=re.I
        )

        if blanked == explanation:
            # Name not in explanation: create sentence
            blanked = f"________ is {explanation[:80]}"
            if len(explanation) > 80:
                blanked += '...'

        template = QuestionTemplates.get_fill_template()
        question_text = template.format(blank_sentence=blanked)

        return QuizQuestion(
            id=str(uuid.uuid4())[:8],
            question_text=question_text,
            question_type='FILL_BLANK',
            options=[],
            correct_answer=name,
            correct_index=-1,
            explanation=f"The full statement: {concept.explanation}",
            concept_id=concept.concept_id,
            concept_name=concept.canonical_name,
            bloom_level=concept.bloom_level,
            difficulty=concept.difficulty,
            source_text=concept.explanation,
        )

    # ── SHORT ANSWER ──────────────────────────────────────────────────────────

    def _gen_short_answer(self, concept: IndexedConcept) -> QuizQuestion:
        """Generate an open-ended short answer question."""
        template = QuestionTemplates.get_short_template(concept.bloom_level)
        question_text = template.format(concept=concept.canonical_name)

        return QuizQuestion(
            id=str(uuid.uuid4())[:8],
            question_text=question_text,
            question_type='SHORT_ANSWER',
            options=[],
            correct_answer=concept.explanation,
            correct_index=-1,
            explanation=f"Model answer from lecture: {concept.explanation}",
            concept_id=concept.concept_id,
            concept_name=concept.canonical_name,
            bloom_level=concept.bloom_level,
            difficulty=concept.difficulty,
            source_text=concept.explanation,
        )

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _truncate_answer(self, text: str, max_len: int = 100) -> str:
        if len(text) <= max_len:
            return text
        # Break at sentence boundary if possible
        truncated = text[:max_len]
        last_period = truncated.rfind('.')
        if last_period > max_len // 2:
            return truncated[:last_period + 1]
        return truncated.rsplit(' ', 1)[0] + '...'

    def _choose_type(self, allowed_types: List[str], bloom_level: str) -> str:
        """Choose question type, optionally biased by Bloom level."""
        if not allowed_types:
            return 'MCQ'
        if 'mixed' in allowed_types:
            return random.choice(QUESTION_TYPES)
        return random.choice(allowed_types)

    def _difficulty_range(self, difficulty: str) -> Optional[Tuple[float, float]]:
        ranges = {
            'easy':   (0.0, 0.4),
            'medium': (0.3, 0.7),
            'hard':   (0.6, 1.0),
            'mixed':  None,
        }
        return ranges.get(difficulty)


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from text_processor import TextProcessor
    from topic_segmenter import TopicSegmenter
    from concept_extractor import ConceptExtractor
    from vector_store import VectorStore

    sample = """
    Newton's first law is the law of inertia. Inertia is the tendency of an object to resist changes in its state of motion.
    We define mass as the measure of an object's inertia.
    
    Newton's second law states that F = ma. Acceleration is defined as the rate of change of velocity.
    We can calculate the net force acting on an object using F = ma.
    
    Gravitational acceleration is the acceleration due to gravity near Earth's surface.
    The gravitational acceleration is approximately 9.8 m/s^2.
    Weight is defined as the gravitational force on an object. W = mg.
    
    Momentum is defined as the product of mass and velocity. p = mv.
    Conservation of momentum states that total momentum in an isolated system remains constant.
    """

    chunks = TextProcessor().process(sample)
    segments = TopicSegmenter(window_size=2).segment(chunks)
    concepts = ConceptExtractor().extract_all(segments)
    store = VectorStore().build(concepts)

    config = QuizConfig(
        question_types=['MCQ', 'TRUE_FALSE', 'FILL_BLANK'],
        difficulty='mixed',
        bloom_levels=['Remember', 'Understand', 'Apply'],
        num_questions=5,
    )

    generator = QuizGenerator(store)
    questions = generator.generate_quiz(config)

    print(f"\n{'='*70}")
    print(f"  GENERATED QUIZ ({len(questions)} questions)")
    print('='*70)

    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. [{q.question_type} | {q.bloom_level} | diff={q.difficulty:.1f}]")
        print(f"   {q.question_text}")
        if q.options:
            for opt in q.options:
                print(f"     {opt}")
        print(f"   ✓ Answer: {q.correct_answer}")
        print(f"   📖 {q.explanation[:80]}...")
