"""
Steps 9 & 10: Answer Evaluation, Error Diagnosis & Socratic Saboteur Mode

Step 9: Answer–Concept Alignment via vector geometry
  1. Encode student answer → vector
  2. Compute cosine similarity with:
     - correct answer embedding
     - concept explanation embedding  
  3. Classify error type using decision table

Step 10: Socratic Saboteur Mode — Finite-State Dialogue Policy
  States: S0 (concept probe) → S1 (reasoning hint) → S2 (analogy) → S3 (reveal)
  Transitions based on answer correctness + confidence score
  NOT a chatbot — deterministic state machine with templated outputs
"""

import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Tuple

import numpy as np

from quiz_generator import QuizQuestion
from vector_store import VectorStore


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — ANSWER EVALUATION & ERROR DIAGNOSIS
# ══════════════════════════════════════════════════════════════════════════════

class ErrorType(Enum):
    CORRECT            = "correct"
    CARELESS_MISTAKE   = "careless_mistake"       # Close to answer, far from concept
    PARTIAL_UNDERSTANDING = "partial_understanding"  # Close to concept, far from answer
    CONCEPTUAL_GAP     = "conceptual_gap"          # Far from both
    GUESSING           = "guessing"                # Very fast + wrong


@dataclass
class AnswerEvaluation:
    """Result of evaluating a student's answer."""
    is_correct: bool
    error_type: ErrorType
    similarity_to_correct: float    # cosine sim to correct answer
    similarity_to_concept: float    # cosine sim to concept explanation
    confidence: float               # 0–1, how sure we are of the diagnosis
    feedback: str                   # brief feedback message
    needs_remediation: bool


class AnswerEvaluator:
    """
    Evaluates student answers using vector geometry (Step 9).
    
    Decision logic:
      ┌─────────────────────────────────┬──────────────────────────────┐
      │ Condition                       │ Classification               │
      ├─────────────────────────────────┼──────────────────────────────┤
      │ Close to correct answer          │ Careless mistake             │
      │ Close to concept, far from ans  │ Partial understanding        │
      │ Far from both                   │ Conceptual gap               │
      └─────────────────────────────────┴──────────────────────────────┘
    """

    # Similarity thresholds
    CORRECT_THRESHOLD = 0.85      # above this → correct
    HIGH_SIM = 0.50               # "close to"
    LOW_SIM  = 0.25               # "far from"

    def __init__(self, store: VectorStore):
        self.store = store

    def evaluate(
        self,
        question: QuizQuestion,
        student_answer: str,
        time_taken_seconds: Optional[float] = None,
    ) -> AnswerEvaluation:
        """Evaluate a student's answer to a question."""

        # ── Exact match for MCQ / True-False ──────────────────────────────────
        if question.question_type in ('MCQ', 'TRUE_FALSE'):
            return self._evaluate_exact(question, student_answer, time_taken_seconds)

        # ── Semantic match for Fill-Blank / Short-Answer ──────────────────────
        return self._evaluate_semantic(question, student_answer, time_taken_seconds)

    def _evaluate_exact(
        self, question: QuizQuestion, student_answer: str, time_taken: Optional[float]
    ) -> AnswerEvaluation:
        """Evaluate exact-choice questions (MCQ, T/F)."""
        # Normalize: accept "A", "A.", "A. Some text", "True", "true"
        student_norm = student_answer.strip().upper().split('.')[0].strip()
        correct_norm = question.correct_answer.strip().upper().split('.')[0].strip()

        is_correct = (student_norm == correct_norm)

        if is_correct:
            return AnswerEvaluation(
                is_correct=True,
                error_type=ErrorType.CORRECT,
                similarity_to_correct=1.0,
                similarity_to_concept=1.0,
                confidence=1.0,
                feedback="✓ Correct!",
                needs_remediation=False,
            )

        # Wrong answer: diagnose via semantic similarity
        sim_answer, sim_concept = self._compute_similarities(
            student_answer, question.correct_answer, question.source_text
        )

        # Check for guessing (very fast, very low similarity)
        if time_taken and time_taken < 3.0 and sim_answer < self.LOW_SIM:
            error_type = ErrorType.GUESSING
            confidence = 0.7
            feedback = "It looks like you might have guessed. Let's review this concept."
        elif sim_answer >= self.HIGH_SIM:
            error_type = ErrorType.CARELESS_MISTAKE
            confidence = 0.75
            feedback = "You were close — this might be a careless mistake. Review the exact wording."
        elif sim_concept >= self.HIGH_SIM:
            error_type = ErrorType.PARTIAL_UNDERSTANDING
            confidence = 0.80
            feedback = "You show partial understanding but the answer is not quite right."
        else:
            error_type = ErrorType.CONCEPTUAL_GAP
            confidence = 0.85
            feedback = "This concept needs more review."

        return AnswerEvaluation(
            is_correct=False,
            error_type=error_type,
            similarity_to_correct=sim_answer,
            similarity_to_concept=sim_concept,
            confidence=confidence,
            feedback=feedback,
            needs_remediation=error_type in (ErrorType.CONCEPTUAL_GAP, ErrorType.PARTIAL_UNDERSTANDING),
        )

    def _evaluate_semantic(
        self, question: QuizQuestion, student_answer: str, time_taken: Optional[float]
    ) -> AnswerEvaluation:
        """Evaluate open-ended answers using semantic similarity."""
        sim_answer, sim_concept = self._compute_similarities(
            student_answer, question.correct_answer, question.source_text
        )

        if sim_answer >= self.CORRECT_THRESHOLD:
            return AnswerEvaluation(
                is_correct=True,
                error_type=ErrorType.CORRECT,
                similarity_to_correct=sim_answer,
                similarity_to_concept=sim_concept,
                confidence=0.9,
                feedback=f"✓ Excellent! (similarity: {sim_answer:.0%})",
                needs_remediation=False,
            )
        elif sim_answer >= self.HIGH_SIM:
            return AnswerEvaluation(
                is_correct=False,
                error_type=ErrorType.CARELESS_MISTAKE,
                similarity_to_correct=sim_answer,
                similarity_to_concept=sim_concept,
                confidence=0.7,
                feedback="Good attempt — your answer is in the right direction but not complete.",
                needs_remediation=False,
            )
        elif sim_concept >= self.HIGH_SIM:
            return AnswerEvaluation(
                is_correct=False,
                error_type=ErrorType.PARTIAL_UNDERSTANDING,
                similarity_to_correct=sim_answer,
                similarity_to_concept=sim_concept,
                confidence=0.75,
                feedback="You show partial understanding. Let's think through this more carefully.",
                needs_remediation=True,
            )
        else:
            return AnswerEvaluation(
                is_correct=False,
                error_type=ErrorType.CONCEPTUAL_GAP,
                similarity_to_correct=sim_answer,
                similarity_to_concept=sim_concept,
                confidence=0.85,
                feedback="Let's revisit this concept from the beginning.",
                needs_remediation=True,
            )

    def _compute_similarities(
        self, student_answer: str, correct_answer: str, concept_text: str
    ) -> Tuple[float, float]:
        """
        Compute cosine similarities using the store's encoder.
        Returns (sim_to_answer, sim_to_concept).
        """
        encoder = self.store.encoder
        if encoder is None or not encoder._fitted:
            # Fallback: token overlap
            return self._token_overlap(student_answer, correct_answer), \
                   self._token_overlap(student_answer, concept_text)

        vecs = encoder.encode_batch([student_answer, correct_answer, concept_text])
        sv = vecs[0]
        cv = vecs[1]
        cpv = vecs[2]

        sim_answer = float(np.dot(sv, cv))
        sim_concept = float(np.dot(sv, cpv))
        return max(0.0, sim_answer), max(0.0, sim_concept)

    def _token_overlap(self, a: str, b: str) -> float:
        """Simple Jaccard overlap as fallback."""
        tokens_a = set(re.findall(r'\b\w+\b', a.lower()))
        tokens_b = set(re.findall(r'\b\w+\b', b.lower()))
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 — SOCRATIC SABOTEUR MODE
# ══════════════════════════════════════════════════════════════════════════════

class SocraticState(Enum):
    S0_CONCEPT_PROBE   = 0   # Ask about underlying concept
    S1_REASONING_HINT  = 1   # Give a reasoning hint
    S2_ANALOGY         = 2   # Provide an analogy or simplified version
    S3_REVEAL          = 3   # Reveal answer + explain


@dataclass
class SocraticTurn:
    """One turn of the Socratic dialogue."""
    state: SocraticState
    prompt: str           # What to show the student
    hint_given: bool      # Whether a hint was implicitly given
    reveal: bool          # Whether the answer was revealed


@dataclass
class SocraticSession:
    """Tracks the state of a Socratic dialogue for one question."""
    session_id: str
    question_id: str
    concept_id: str
    current_state: SocraticState
    turn_count: int
    resolved: bool        # Student got it right
    turns: List[SocraticTurn] = field(default_factory=list)


class SocraticSaboteur:
    """
    Finite-State Dialogue Policy for guided remediation (Step 10).
    
    State machine:
      S0 → probe understanding → if wrong → S1
      S1 → give reasoning hint → if wrong → S2
      S2 → give analogy → if wrong → S3
      S3 → reveal answer + full explanation
    
    This is NOT a free chatbot — every response is deterministic and
    tied to the concept node from the knowledge base.
    """

    # Prompt templates for each state
    PROMPTS = {
        SocraticState.S0_CONCEPT_PROBE: [
            "Let's think about this step by step. Can you tell me: what is {concept} in your own words?",
            "Before we review, try to explain: what do you understand about {concept}?",
            "Let's go back to basics. How would you describe {concept} to someone who's never heard of it?",
        ],
        SocraticState.S1_REASONING_HINT: [
            "Here's a hint: think about {keyword}. Now, what does {concept} have to do with this?",
            "Consider this: {explanation_partial}. Does that change your answer?",
            "Think about what happens when {keyword} changes — how does that relate to {concept}?",
        ],
        SocraticState.S2_ANALOGY: [
            "Let's use a simpler example. Imagine {analogy}. Now think about {concept} the same way.",
            "Think of it this way: {concept} is like {analogy}. Does that help clarify your understanding?",
        ],
        SocraticState.S3_REVEAL: [
            "Let me explain this clearly: {correct_answer}. Remember: {explanation}",
        ],
    }

    def start_session(self, question: QuizQuestion) -> SocraticSession:
        """Begin a new Socratic session for a question."""
        session = SocraticSession(
            session_id=str(uuid.uuid4())[:8],
            question_id=question.id,
            concept_id=question.concept_id,
            current_state=SocraticState.S0_CONCEPT_PROBE,
            turn_count=0,
            resolved=False,
        )
        return session

    def next_turn(
        self,
        session: SocraticSession,
        question: QuizQuestion,
        student_response: str,
        evaluation: AnswerEvaluation,
    ) -> Tuple[SocraticTurn, SocraticSession]:
        """
        Process one Socratic turn.
        Returns (turn_to_show_student, updated_session).
        """
        session.turn_count += 1

        # If student got it right, confirm and exit
        if evaluation.is_correct:
            session.resolved = True
            turn = SocraticTurn(
                state=session.current_state,
                prompt=(
                    f"✓ That's right! {question.explanation} "
                    f"You've demonstrated understanding of '{question.concept_name}'."
                ),
                hint_given=False,
                reveal=True,
            )
            session.turns.append(turn)
            return turn, session

        # Generate turn based on current state
        turn = self._generate_turn(session.current_state, question)
        session.turns.append(turn)

        # Advance state
        session.current_state = self._next_state(session.current_state)

        return turn, session

    def _generate_turn(self, state: SocraticState, question: QuizQuestion) -> SocraticTurn:
        """Generate the content for a Socratic turn."""
        import random

        # Extract usable fields
        concept = question.concept_name
        explanation = question.source_text
        correct_answer = question.correct_answer

        # Get a keyword from source text
        words = [w for w in re.findall(r'\b[a-zA-Z]{4,}\b', explanation)
                 if w.lower() not in {'this', 'that', 'with', 'from', 'which', 'their'}]
        keyword = words[0] if words else concept

        # Partial explanation (first half of explanation)
        explanation_partial = explanation[:len(explanation)//2].rsplit(' ', 1)[0]

        # Simple analogy generation
        analogy = self._make_analogy(concept, explanation)

        templates = self.PROMPTS[state]
        template = random.choice(templates)

        prompt = template.format(
            concept=concept,
            keyword=keyword,
            explanation_partial=explanation_partial,
            analogy=analogy,
            correct_answer=correct_answer,
            explanation=explanation,
        )

        return SocraticTurn(
            state=state,
            prompt=prompt,
            hint_given=(state != SocraticState.S0_CONCEPT_PROBE),
            reveal=(state == SocraticState.S3_REVEAL),
        )

    def _next_state(self, current: SocraticState) -> SocraticState:
        """Advance to next Socratic state."""
        order = [
            SocraticState.S0_CONCEPT_PROBE,
            SocraticState.S1_REASONING_HINT,
            SocraticState.S2_ANALOGY,
            SocraticState.S3_REVEAL,
        ]
        idx = order.index(current)
        return order[min(idx + 1, len(order) - 1)]

    def _make_analogy(self, concept: str, explanation: str) -> str:
        """Generate a simple analogy based on common physics/science patterns."""
        analogies = {
            r'velocity|speed': "a car's speedometer showing how fast it moves",
            r'accelerat': "a car pressing the gas pedal — speed changes over time",
            r'force': "a push or pull, like pushing a shopping cart",
            r'mass': "how heavy a bag of groceries feels",
            r'momentum': "a rolling bowling ball that's hard to stop",
            r'energy': "a charged battery storing power",
            r'inertia': "a heavy box that resists being pushed",
            r'gravity': "an apple falling from a tree",
            r'pressure': "the weight of a stack of books pressing down",
        }
        for pattern, analogy in analogies.items():
            if re.search(pattern, concept + explanation, re.I):
                return analogy
        return f"a simple everyday example of {concept}"

    def is_session_complete(self, session: SocraticSession) -> bool:
        """Returns True when the session should end."""
        return (session.resolved or
                session.current_state == SocraticState.S3_REVEAL or
                len(session.turns) >= 4)


# ══════════════════════════════════════════════════════════════════════════════
# ATTEMPT TRACKER (Step 5 data)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class QuizAttempt:
    """Records a student's attempt at a single question."""
    attempt_id: str
    question_id: str
    concept_id: str
    student_answer: str
    time_taken: float
    evaluation: AnswerEvaluation
    socratic_turns: int = 0


class AttemptTracker:
    """Stores and analyzes quiz attempt history."""

    def __init__(self):
        self.attempts: List[QuizAttempt] = []

    def record(
        self,
        question: QuizQuestion,
        student_answer: str,
        evaluation: AnswerEvaluation,
        time_taken: float = 0.0,
        socratic_turns: int = 0,
    ) -> QuizAttempt:
        attempt = QuizAttempt(
            attempt_id=str(uuid.uuid4())[:8],
            question_id=question.id,
            concept_id=question.concept_id,
            student_answer=student_answer,
            time_taken=time_taken,
            evaluation=evaluation,
            socratic_turns=socratic_turns,
        )
        self.attempts.append(attempt)
        return attempt

    def accuracy(self) -> float:
        if not self.attempts:
            return 0.0
        correct = sum(1 for a in self.attempts if a.evaluation.is_correct)
        return correct / len(self.attempts)

    def weak_concepts(self) -> List[str]:
        """Returns concept IDs where the student failed more than once."""
        concept_fails: Dict[str, int] = {}
        for a in self.attempts:
            if not a.evaluation.is_correct:
                concept_fails[a.concept_id] = concept_fails.get(a.concept_id, 0) + 1
        return [cid for cid, count in concept_fails.items() if count >= 1]

    def error_breakdown(self) -> Dict[str, int]:
        breakdown: Dict[str, int] = {}
        for a in self.attempts:
            key = a.evaluation.error_type.value
            breakdown[key] = breakdown.get(key, 0) + 1
        return breakdown


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from text_processor import TextProcessor
    from topic_segmenter import TopicSegmenter
    from concept_extractor import ConceptExtractor
    from vector_store import VectorStore
    from quiz_generator import QuizGenerator, QuizConfig

    sample = """
    Newton's first law is the law of inertia.
    Inertia is the tendency of an object to resist changes in its state of motion.
    We define mass as the measure of an object's inertia.
    
    Newton's second law states that F = ma. Acceleration is defined as the rate of change of velocity.
    Gravitational acceleration is the acceleration due to gravity near Earth's surface, approximately 9.8 m/s^2.
    """

    chunks = TextProcessor().process(sample)
    segments = TopicSegmenter(window_size=2).segment(chunks)
    concepts = ConceptExtractor().extract_all(segments)
    store = VectorStore().build(concepts)

    config = QuizConfig(question_types=['MCQ'], num_questions=2)
    questions = QuizGenerator(store).generate_quiz(config)

    evaluator = AnswerEvaluator(store)
    saboteur = SocraticSaboteur()
    tracker = AttemptTracker()

    print('\n' + '='*60)
    print('ANSWER EVALUATION + SOCRATIC DEMO')
    print('='*60)

    for q in questions[:1]:
        print(f"\nQ: {q.question_text}")
        for opt in q.options:
            print(f"   {opt}")

        # Simulate wrong answer
        wrong_option = 'B' if q.correct_index != 1 else 'A'
        print(f"\n→ Student answers: {wrong_option} (incorrect)")

        evaluation = evaluator.evaluate(q, wrong_option, time_taken_seconds=15)
        print(f"  Error type: {evaluation.error_type.value}")
        print(f"  Feedback: {evaluation.feedback}")
        print(f"  Needs remediation: {evaluation.needs_remediation}")

        tracker.record(q, wrong_option, evaluation, time_taken=15)

        # Socratic session
        if evaluation.needs_remediation:
            print("\n--- Socratic Saboteur Activated ---")
            session = saboteur.start_session(q)

            for turn_num in range(3):
                turn, session = saboteur.next_turn(session, q, wrong_option, evaluation)
                print(f"\n[{turn.state.name}] {turn.prompt}")
                if turn.reveal:
                    break

    print(f"\n--- Tracker Summary ---")
    print(f"  Accuracy: {tracker.accuracy():.0%}")
    print(f"  Errors: {tracker.error_breakdown()}")
