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

import os
import json
import uuid
import re
import time
from dataclasses import dataclass, field
from enum import Enum
import urllib.request
import urllib.error
from typing import List, Optional, Dict, Tuple

import numpy as np

from quiz_generator import QuizQuestion
from vector_store import VectorStore

from quiz_generator import _load_env
_load_env()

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
    AI-Powered Finite-State Dialogue Policy (Step 10).
    Uses Groq (Llama 3) to generate dynamic, context-aware Socratic hints.
    """
    MODEL = "llama-3.3-70b-versatile"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self):
        self.api_key = os.environ.get("GROQ_API_KEY", "").strip()

    def _call_groq_socratic(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            return "Check your .env for GROQ_API_KEY."
        
        payload = json.dumps({
            "model": self.MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.5,
            "max_tokens": 150,
        }).encode("utf-8")

        req = urllib.request.Request(
            self.URL, data=payload,
            headers={
                "Content-Type": "application/json", 
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "Mozilla/5.0"
            },
            method="POST"
        )

        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw_json = resp.read().decode("utf-8")
                data = json.loads(raw_json)
                
                def find_content(obj):
                    """Recursively search for the 'content' key in any structure."""
                    if isinstance(obj, dict):
                        if "content" in obj and isinstance(obj["content"], str):
                            return obj["content"]
                        for v in obj.values():
                            result = find_content(v)
                            if result: return result
                    elif isinstance(obj, list):
                        for item in obj:
                            result = find_content(item)
                            if result: return result
                    return None

                ai_text = find_content(data)
                
                if ai_text:
                    return ai_text.strip()
                # ──────────────────────────────────────────────────────────────

                print(f"[Socratic AI] Deep search failed. Data: {str(data)[:200]}")
                return "Interesting. Let's look at the lecture text again for a hint."
                # ──────────────────────────────────────────────────────────────

        except Exception as e:
            print(f"[Socratic AI Error] {e}")
            return "Let's think about the definition provided in the lecture."
   
    def start_session(self, question: QuizQuestion) -> SocraticSession:
        return SocraticSession(
            session_id=str(uuid.uuid4())[:8],
            question_id=question.id,
            concept_id=question.concept_id,
            current_state=SocraticState.S0_CONCEPT_PROBE,
            turn_count=0,
            resolved=False,
        )

    def next_turn(self, session: SocraticSession, question: QuizQuestion, 
                  student_response: str, evaluation: AnswerEvaluation) -> Tuple[SocraticTurn, SocraticSession]:
        
        if evaluation.is_correct:
            session.resolved = True
            turn = SocraticTurn(
                state=session.current_state, 
                prompt=f"Exactly! {question.explanation}", 
                hint_given=False, 
                reveal=True
            )
            session.turns.append(turn)
            return turn, session

        # 2. Increment turn count AFTER checking correctness
        session.turn_count += 1
        
        # 3. Determine if this turn should be a reveal based on count
        # Turn 1: Probe, Turn 2: Hint, Turn 3: Analogy, Turn 4: Reveal
        is_final_reveal = (session.turn_count >= 4)
        if is_final_reveal:
            session.current_state = SocraticState.S3_REVEAL

        # AI Prompt Generation based on State
        system_msg = (
            "You are a Socratic Tutor. Never give the answer directly. "
            "Use the student's wrong answer to guide them. Keep it under 2 sentences."
        )
        
        state_goals = {
            SocraticState.S0_CONCEPT_PROBE: "Ask the student to define the concept in their own words.",
            SocraticState.S1_REASONING_HINT: "Provide a subtle hint about the underlying logic or a keyword.",
            SocraticState.S2_ANALOGY: "Provide a creative real-world analogy to explain the concept.",
            SocraticState.S3_REVEAL: f"Explain that the answer is {question.correct_answer} because {question.explanation}"
        }

        user_msg = (
            f"Concept: {question.concept_name}\n"
            f"Lecture Context: {question.source_text}\n"
            f"Student's Wrong Answer: {student_response}\n"
            f"Tutor Goal: {state_goals[session.current_state]}"
        )

        ai_prompt = self._call_groq_socratic(system_msg, user_msg)
        
        turn = SocraticTurn(
            state=session.current_state,
            prompt=ai_prompt,
            hint_given=(session.current_state != SocraticState.S0_CONCEPT_PROBE),
            reveal=is_final_reveal
        )
        
        session.turns.append(turn)

        # 4. Advance state for the NEXT turn call
        if not is_final_reveal:
            session.current_state = self._next_state(session.current_state)
            
        return turn, session

    def is_session_complete(self, session: SocraticSession) -> bool:
        # Session is complete if resolved, or if we have finished the 4th turn (Reveal)
        return session.resolved or session.turn_count >= 4
    
    def _next_state(self, current: SocraticState) -> SocraticState:
        """Advance to the next logical Socratic state."""
        order = [
            SocraticState.S0_CONCEPT_PROBE, 
            SocraticState.S1_REASONING_HINT, 
            SocraticState.S2_ANALOGY, 
            SocraticState.S3_REVEAL
        ]
        try:
            idx = order.index(current)
            # Stay at Reveal if we are already there, otherwise move forward
            return order[min(idx + 1, len(order) - 1)]
        except ValueError:
            # Fallback if state is unknown
            return SocraticState.S3_REVEAL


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
