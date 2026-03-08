"""
RAG Quiz System — Main Orchestrator

Ties all modules together into a clean, usable API.
This is the single entry point for the system.

Usage:
    system = RAGQuizSystem()
    system.load_lecture(text)
    quiz = system.generate_quiz(num_questions=5)
    system.run_interactive_quiz(quiz)
"""

import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Dict

# Add core to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))

from text_processor import TextProcessor, TextChunk
from topic_segmenter import TopicSegmenter, TopicSegment
from concept_extractor import ConceptExtractor, Concept
from vector_store import VectorStore, IndexedConcept
from quiz_generator import QuizGenerator, QuizConfig, QuizQuestion
from evaluator import AnswerEvaluator, SocraticSaboteur, AttemptTracker, ErrorType
from personalization import HierarchicalRAG, BayesianKnowledgeTracer


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM STATE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class LectureProcessingResult:
    """Result of processing a lecture."""
    chunks: List[TextChunk]
    segments: List[TopicSegment]
    concepts: List[Concept]
    num_concepts: int
    segment_titles: List[str]


# ══════════════════════════════════════════════════════════════════════════════
# MAIN SYSTEM
# ══════════════════════════════════════════════════════════════════════════════

class RAGQuizSystem:
    """
    Complete RAG-based adaptive quiz system.
    
    Pipeline:
      Text → Clean → Segment → Extract Concepts → Index → Quiz → Evaluate → Adapt
    """

    def __init__(self):
        # Core components
        self.text_processor = TextProcessor()
        self.segmenter = TopicSegmenter(window_size=2, sensitivity=0.9)
        self.concept_extractor = ConceptExtractor()
        self.store = VectorStore()
        self.quiz_generator: Optional[QuizGenerator] = None
        self.evaluator: Optional[AnswerEvaluator] = None
        self.saboteur = SocraticSaboteur()
        self.tracker = AttemptTracker()
        self.rag: Optional[HierarchicalRAG] = None
        self.bkt = BayesianKnowledgeTracer()

        # State
        self.lecture_loaded = False
        self.processing_result: Optional[LectureProcessingResult] = None

    def load_lecture(self, text: str) -> LectureProcessingResult:
        """
        Full processing pipeline for a text lecture.
        Returns a LectureProcessingResult with all extracted information.
        """
        print("\n[1/5] Processing text...")
        chunks = self.text_processor.process(text)
        print(f"      → {len(chunks)} sentences extracted")

        print("[2/5] Segmenting into topics...")
        segments = self.segmenter.segment(chunks)
        print(f"      → {len(segments)} topic segments found")
        for seg in segments:
            print(f"        • [{seg.id}] {seg.title} ({len(seg.chunks)} sentences)")

        print("[3/5] Extracting concepts...")
        concepts = self.concept_extractor.extract_all(segments)
        print(f"      → {len(concepts)} concepts extracted")
        for c in concepts:
            print(f"        • {c.canonical_name} [{c.bloom_level}, diff={c.difficulty:.1f}]")

        print("[4/5] Building vector index...")
        self.store.build(concepts)

        print("[5/5] Initializing quiz engine and BKT...")
        self.quiz_generator = QuizGenerator(self.store)
        self.evaluator = AnswerEvaluator(self.store)
        self.rag = HierarchicalRAG(self.store)

        # Initialize BKT for all concepts
        for concept in concepts:
            self.bkt.initialize_concept(concept.id, concept.canonical_name)

        result = LectureProcessingResult(
            chunks=chunks,
            segments=segments,
            concepts=concepts,
            num_concepts=len(concepts),
            segment_titles=[s.title for s in segments],
        )
        self.processing_result = result
        self.lecture_loaded = True
        print(f"\n✓ Lecture loaded: {len(concepts)} concepts ready for quiz generation.\n")
        return result

    def generate_quiz(
        self,
        num_questions: int = 5,
        question_types: Optional[List[str]] = None,
        difficulty: str = 'mixed',
        bloom_levels: Optional[List[str]] = None,
        topic_focus: Optional[str] = None,
    ) -> List[QuizQuestion]:
        """Generate a quiz from the loaded lecture."""
        self._require_loaded()

        config = QuizConfig(
            question_types=question_types or ['MCQ', 'TRUE_FALSE', 'FILL_BLANK'],
            difficulty=difficulty,
            bloom_levels=bloom_levels or ['Remember', 'Understand', 'Apply'],
            num_questions=num_questions,
            topic_focus=topic_focus,
        )
        questions = self.quiz_generator.generate_quiz(config)
        print(f"Generated {len(questions)} questions.")
        return questions

    def evaluate_answer(
        self,
        question: QuizQuestion,
        student_answer: str,
        time_taken: float = 0.0,
    ):
        """Evaluate a student's answer and update BKT."""
        self._require_loaded()
        evaluation = self.evaluator.evaluate(question, student_answer, time_taken)
        self.tracker.record(question, student_answer, evaluation, time_taken)
        self.bkt.update(question.concept_id, evaluation.is_correct)
        return evaluation

    def get_hint(self, question: QuizQuestion, query: Optional[str] = None) -> str:
        """
        Get a hierarchical RAG hint for a question.
        Returns explanation tagged with its knowledge source level.
        """
        self._require_loaded()
        q = query or question.concept_name
        result = self.rag.retrieve(q, concept_id=question.concept_id)
        return f"{result.source_badge}\n{result.text}"

    def get_performance_summary(self) -> Dict:
        """Returns BKT-based performance summary."""
        return self.bkt.summary()

    def recommend_next_concept(self) -> Optional[str]:
        """Returns the name of the next concept to study."""
        if not self.processing_result:
            return None
        all_ids = [c.id for c in self.processing_result.concepts]
        next_id = self.bkt.recommend_next(all_ids)
        if next_id:
            state = self.bkt.get_mastery(next_id)
            return state.concept_name if state else None
        return None

    def run_interactive_quiz(self, questions: Optional[List[QuizQuestion]] = None):
        """
        Run a full interactive quiz session in the terminal.
        """
        self._require_loaded()

        if questions is None:
            questions = self.generate_quiz(num_questions=5)

        if not questions:
            print("No questions generated. Check that the lecture was processed correctly.")
            return

        print(f"\n{'='*65}")
        print(f"  📝 ADAPTIVE QUIZ  ({len(questions)} questions)")
        print(f"{'='*65}")

        for q_num, question in enumerate(questions, 1):
            print(f"\n──────────────────────────────────────────────────────────")
            print(f"Q{q_num}/{len(questions)}  [{question.question_type}]  "
                  f"[{question.bloom_level}]  [Difficulty: {question.difficulty:.1f}]")
            print(f"\n  {question.question_text}\n")

            if question.options:
                for opt in question.options:
                    print(f"    {opt}")
                print()

            # Get student answer
            start_time = time.time()
            if question.question_type == 'MCQ':
                user_input = input("  Your answer (A/B/C/D): ").strip().upper()
            elif question.question_type == 'TRUE_FALSE':
                user_input = input("  Your answer (True/False): ").strip()
            else:
                user_input = input("  Your answer: ").strip()

            time_taken = time.time() - start_time

            # Evaluate
            evaluation = self.evaluate_answer(question, user_input, time_taken)

            # Show feedback
            print(f"\n  {evaluation.feedback}")

            if evaluation.is_correct:
                print(f"  💡 {question.explanation[:100]}...")
                mastery = self.bkt.get_mastery(question.concept_id)
                if mastery:
                    print(f"  📊 Concept mastery: {mastery.P_mastery:.0%} ({mastery.mastery_label})")

            elif evaluation.needs_remediation:
                # Socratic mode
                print(f"\n  🤔 Let's work through this together...")
                session = self.saboteur.start_session(question)

                while not self.saboteur.is_session_complete(session):
                    turn, session = self.saboteur.next_turn(
                        session, question, user_input, evaluation
                    )
                    print(f"\n  💬 {turn.prompt}")

                    if turn.reveal:
                        break

                    # Ask for new attempt
                    user_input = input("\n  Your response: ").strip()
                    evaluation = self.evaluate_answer(question, user_input, 0)
                    if evaluation.is_correct:
                        print(f"\n  ✓ That's it! Well done.")
                        break

            else:
                print(f"  ✓ Correct answer: {question.correct_answer}")
                print(f"  💡 {question.explanation[:100]}...")

        # Final summary
        self._print_summary()

    def _print_summary(self):
        """Print end-of-quiz performance summary."""
        summary = self.get_performance_summary()
        print(f"\n{'='*65}")
        print(f"  📊 QUIZ COMPLETE — PERFORMANCE SUMMARY")
        print(f"{'='*65}")
        print(f"  Overall accuracy:  {summary['overall_accuracy']:.0%}")
        print(f"  Concepts mastered: {summary['mastery_rate']}")
        print(f"  Avg mastery:       {summary['average_mastery']:.0%}")

        if summary['weak_concepts']:
            print(f"\n  ⚠  Concepts to review:")
            for name in summary['weak_concepts']:
                print(f"     • {name}")

        next_concept = self.recommend_next_concept()
        if next_concept:
            print(f"\n  📌 Recommended next: '{next_concept}'")

        errors = self.tracker.error_breakdown()
        if errors:
            print(f"\n  Error breakdown:")
            for error_type, count in sorted(errors.items()):
                print(f"     • {error_type}: {count}")

    def _require_loaded(self):
        if not self.lecture_loaded:
            raise RuntimeError("No lecture loaded. Call load_lecture(text) first.")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

SAMPLE_LECTURE = """
Newton's Laws of Motion form the foundation of classical mechanics.

Newton's first law is the law of inertia. It states that an object at rest stays at rest,
and an object in motion stays in motion at constant velocity, unless acted upon by a net
external force. Inertia is the tendency of an object to resist changes in its state of motion.
We define mass as the measure of an object's inertia.

Newton's second law states that the net force acting on an object equals its mass times its
acceleration. F = ma. Acceleration is defined as the rate of change of velocity with respect
to time. If you apply a force of 10 Newtons to a 2 kg object, the acceleration is 5 m/s^2.
The unit of force is the Newton, which equals 1 kg times m/s^2.

Newton's third law states that for every action, there is an equal and opposite reaction.
When you push against a wall, the wall pushes back on you with equal force in the opposite direction.
This is why rockets work — the engine pushes exhaust gases backward, and the rocket moves forward.

Gravitational acceleration is the acceleration due to gravity near Earth's surface.
The gravitational acceleration is approximately 9.8 m/s^2 downward.
Weight is defined as the gravitational force acting on an object. W = mg.
All objects fall with the same acceleration in a vacuum, regardless of their mass.

Momentum is defined as the product of mass and velocity. p = mv.
Momentum is a vector quantity — it has both magnitude and direction.
The law of conservation of momentum states that in an isolated system,
the total momentum remains constant if no external forces act on it.
"""


if __name__ == '__main__':
    system = RAGQuizSystem()
    system.load_lecture(SAMPLE_LECTURE)
    system.run_interactive_quiz()
