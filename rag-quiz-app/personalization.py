"""
Steps 11 & 13: Hierarchical RAG Coverage Detection & Personalization Engine

Step 11: Coverage Score Computation
  - Detects when lecture content is insufficient
  - Activates hierarchical knowledge levels:
      Level 1: Lecture content (primary)
      Level 2: Instructor-approved materials
      Level 3: Curated external explanations
      Level 4: Anthropic Claude API (last resort — only when L1-L3 fail)
  - Each response tagged with source level

Step 13: Bayesian Knowledge Tracing (BKT) — classic educational ML model
  - Tracks probability of concept mastery per student
  - Updates after each answer attempt
  - Drives adaptive question sequencing
  - Parameters: P(L0), P(T), P(G), P(S) — standard BKT
"""

import os
import json
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

import numpy as np

from vector_store import VectorStore, IndexedConcept

# ── Load .env file if present (simple parser, no dependency needed) ───────────
def _load_env():
    """Load .env from project root into os.environ if not already set."""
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
                        key, _, val = line.partition('=')
                        key = key.strip()
                        val = val.strip().strip('"').strip("'")
                        if key and key not in os.environ:
                            os.environ[key] = val
            break

_load_env()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 11 — HIERARCHICAL RAG / COVERAGE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

class KnowledgeLevel:
    LECTURE   = 1   # Primary: lecture content
    APPROVED  = 2   # Instructor-approved supplementary materials
    CURATED   = 3   # Curated external explanations
    LLM       = 4   # Last resort: LLM reasoning


@dataclass
class RetrievedExplanation:
    """An explanation with its source level tagged."""
    text: str
    source_level: int
    source_label: str
    concept_id: Optional[str]
    similarity: float

    @property
    def source_badge(self) -> str:
        badges = {
            1: "📖 From your lecture",
            2: "📚 From approved materials",
            3: "🌐 From curated sources",
            4: "🤖 AI-generated (verify independently)",
        }
        return badges.get(self.source_level, "Unknown source")


class HierarchicalRAG:
    """
    Coverage-aware retrieval system.
    
    Algorithm:
      1. Query vector store
      2. Compute coverage score
      3. If coverage < θ, escalate to next knowledge level
    
    Coverage = Retrieved_tokens_above_threshold / Expected_tokens
    """

    COVERAGE_THRESHOLD = 0.25    # θ: minimum acceptable coverage
    SIM_THRESHOLD      = 0.20    # minimum similarity to count as relevant

    def __init__(self, store: VectorStore):
        self.store = store

        # Level 2: Instructor-approved materials (in-memory for now)
        self.approved_materials: List[Dict] = []

        # Level 3: Curated explanations (static fallbacks)
        self.curated_explanations: Dict[str, str] = {
            'velocity':       "Velocity is the rate of change of position with respect to time. It is a vector quantity with both magnitude and direction.",
            'acceleration':   "Acceleration is the rate of change of velocity. a = Δv/Δt. SI unit: m/s^2.",
            'force':          "Force is any interaction that changes the motion of an object. F = ma (Newton's 2nd Law). Unit: Newton (N).",
            'momentum':       "Momentum is the product of mass and velocity (p = mv). It is conserved in isolated systems.",
            'energy':         "Energy is the capacity to do work. It exists in many forms: kinetic (KE = ½mv²), potential, thermal, etc.",
            'gravity':        "Gravity is the attractive force between masses. Near Earth's surface, g ≈ 9.8 m/s². W = mg.",
            'inertia':        "Inertia is the resistance of an object to changes in motion. Mass is the measure of inertia.",
            'thermodynamics': "Thermodynamics studies energy, heat, and work. 1st Law: energy is conserved. 2nd Law: entropy increases.",
            'pressure':       "Pressure is force per unit area. P = F/A. Unit: Pascal (Pa).",
            'work':           "Work is the energy transferred by a force over a displacement. W = F·d·cosθ. Unit: Joule (J).",
        }

    def retrieve(
        self, query: str, concept_id: Optional[str] = None, top_k: int = 3
    ) -> RetrievedExplanation:
        """
        Retrieve best explanation, escalating hierarchy as needed.
        """
        # Level 1: Lecture content
        results = self.store.search(query, top_k=top_k)
        coverage = self._compute_coverage(results)

        if coverage >= self.COVERAGE_THRESHOLD and results:
            best_sim, best_meta = results[0]
            return RetrievedExplanation(
                text=best_meta.explanation,
                source_level=KnowledgeLevel.LECTURE,
                source_label="Lecture content",
                concept_id=best_meta.concept_id,
                similarity=best_sim,
            )

        # Level 2: Approved materials
        approved = self._search_approved(query)
        if approved:
            return RetrievedExplanation(
                text=approved,
                source_level=KnowledgeLevel.APPROVED,
                source_label="Approved supplementary material",
                concept_id=None,
                similarity=0.5,
            )

        # Level 3: Curated explanations
        curated = self._search_curated(query)
        if curated:
            return RetrievedExplanation(
                text=curated,
                source_level=KnowledgeLevel.CURATED,
                source_label="Curated educational resource",
                concept_id=None,
                similarity=0.4,
            )

        # Level 4: Anthropic Claude API — only if L1, L2, L3 all failed
        llm_text = self._call_anthropic(query, concept_id)
        return RetrievedExplanation(
            text=llm_text,
            source_level=KnowledgeLevel.LLM,
            source_label="AI-generated guidance (verify with instructor)",
            concept_id=None,
            similarity=0.0,
        )

    def add_approved_material(self, title: str, content: str, topic: str):
        """Add instructor-approved supplementary material."""
        self.approved_materials.append({
            'title': title,
            'content': content,
            'topic': topic.lower(),
        })

    def _call_anthropic(self, query: str, concept_id: Optional[str] = None) -> str:
        """
        Level 4 fallback: call Anthropic Claude API.
        Only reached when lecture content + approved + curated all failed.

        Requires ANTHROPIC_API_KEY in environment or .env file.
        Uses only stdlib (urllib) — no extra dependencies.
        """
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()

        if not api_key:
            return (
                f"This concept ('{query}') was not found in the lecture or curated sources. "
                f"Please consult your textbook or instructor. "
                f"(Tip: add ANTHROPIC_API_KEY to your .env file for AI-generated hints.)"
            )

        # Build a tightly scoped educational prompt
        system_prompt = (
            "You are a helpful educational assistant. "
            "A student is studying and needs a concise, accurate explanation of a concept "
            "that wasn't covered in their lecture notes. "
            "Provide a clear 2-3 sentence explanation suitable for a student. "
            "Be factual and concise. Do not add disclaimers or meta-commentary."
        )
        user_message = f"Please explain this concept concisely for a student: {query}"

        payload = json.dumps({
            "model": "claude-haiku-4-5-20251001",   # fast + cheap for hint fallback
            "max_tokens": 256,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_message}],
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
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = "".join(
                    block.get("text", "")
                    for block in data.get("content", [])
                    if block.get("type") == "text"
                ).strip()
                return text if text else f"No explanation available for '{query}'."

        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            if e.code == 401:
                return f"Invalid API key — check your ANTHROPIC_API_KEY in .env. (query: '{query}')"
            if e.code == 429:
                return f"API rate limit reached. Please try again shortly. (query: '{query}')"
            return f"API error {e.code}: {body[:120]}"

        except Exception as e:
            return (
                f"Could not reach AI service ({type(e).__name__}). "
                f"Please consult your textbook for: '{query}'."
            )

    def _compute_coverage(self, results: List[Tuple[float, IndexedConcept]]) -> float:
        """Coverage = fraction of results above similarity threshold."""
        if not results:
            return 0.0
        above = sum(1 for sim, _ in results if sim >= self.SIM_THRESHOLD)
        return above / len(results)

    def _search_approved(self, query: str) -> Optional[str]:
        """Simple keyword search over approved materials."""
        q_tokens = set(query.lower().split())
        for mat in self.approved_materials:
            mat_tokens = set(mat['content'].lower().split())
            overlap = len(q_tokens & mat_tokens) / max(len(q_tokens), 1)
            if overlap > 0.3:
                # Return relevant snippet
                return f"[{mat['title']}] {mat['content'][:300]}"
        return None

    def _search_curated(self, query: str) -> Optional[str]:
        """Match query against curated topic explanations."""
        q_lower = query.lower()
        best_match = None
        best_score = 0

        for topic, explanation in self.curated_explanations.items():
            if topic in q_lower:
                return explanation
            # Partial token match
            score = sum(1 for word in topic.split() if word in q_lower)
            if score > best_score:
                best_score = score
                best_match = explanation

        return best_match if best_score > 0 else None


# ══════════════════════════════════════════════════════════════════════════════
# STEP 13 — BAYESIAN KNOWLEDGE TRACING (BKT)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BKTParams:
    """
    Standard BKT parameters per concept.
    
    P_L0:  Prior probability of knowing the concept
    P_T:   Probability of learning (transition) after one attempt
    P_G:   Probability of guessing correctly (even if unknown)
    P_S:   Probability of slipping (wrong even if known)
    """
    P_L0: float = 0.3   # prior: 30% chance student already knows it
    P_T:  float = 0.1   # 10% chance of learning from each attempt
    P_G:  float = 0.2   # 20% guess rate
    P_S:  float = 0.1   # 10% slip rate


@dataclass
class ConceptMastery:
    """Tracks mastery of a single concept for one student."""
    concept_id: str
    concept_name: str
    P_mastery: float                  # Current P(knows concept)
    attempts: int = 0
    correct_attempts: int = 0
    history: List[bool] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct_attempts / max(self.attempts, 1)

    @property
    def mastery_label(self) -> str:
        if self.P_mastery >= 0.95:
            return "Mastered ✓"
        elif self.P_mastery >= 0.7:
            return "Proficient"
        elif self.P_mastery >= 0.4:
            return "Developing"
        else:
            return "Needs Review ⚠"


class BayesianKnowledgeTracer:
    """
    Implements BKT for adaptive learning path management.
    
    BKT Update Rule (one step):
      P(L_n | correct) = P(L_{n-1}) × (1-P_S) / P(correct | L_{n-1})
      P(L_n | wrong)   = P(L_{n-1}) × P_S      / P(wrong  | L_{n-1})
      
      P(correct) = P(L) × (1-P_S) + (1-P(L)) × P_G
      
      After update, apply learning:
      P(L_n+1) = P(L_n | obs) + (1 - P(L_n | obs)) × P_T
    
    Mastery threshold: P(mastery) >= 0.95
    """

    MASTERY_THRESHOLD = 0.95

    def __init__(self, params: Optional[BKTParams] = None):
        self.params = params or BKTParams()
        self.concept_states: Dict[str, ConceptMastery] = {}

    def initialize_concept(
        self, concept_id: str, concept_name: str
    ) -> ConceptMastery:
        """Set up initial mastery state for a concept."""
        state = ConceptMastery(
            concept_id=concept_id,
            concept_name=concept_name,
            P_mastery=self.params.P_L0,
        )
        self.concept_states[concept_id] = state
        return state

    def update(self, concept_id: str, is_correct: bool) -> ConceptMastery:
        """
        Update BKT state after one answer attempt.
        Returns updated ConceptMastery.
        """
        if concept_id not in self.concept_states:
            # Auto-initialize if not seen before
            self.initialize_concept(concept_id, concept_id)

        state = self.concept_states[concept_id]
        p = state.P_mastery
        p_s = self.params.P_S
        p_g = self.params.P_G
        p_t = self.params.P_T

        # P(observation) — for normalization
        if is_correct:
            p_obs = p * (1 - p_s) + (1 - p) * p_g
            # Posterior: P(knows | correct)
            p_posterior = (p * (1 - p_s)) / max(p_obs, 1e-9)
        else:
            p_obs = p * p_s + (1 - p) * (1 - p_g)
            # Posterior: P(knows | wrong)
            p_posterior = (p * p_s) / max(p_obs, 1e-9)

        # Apply learning transition
        p_new = p_posterior + (1 - p_posterior) * p_t

        # Clamp to [0, 1]
        p_new = min(max(p_new, 0.0), 1.0)

        # Update state
        state.P_mastery = round(p_new, 4)
        state.attempts += 1
        state.history.append(is_correct)
        if is_correct:
            state.correct_attempts += 1

        self.concept_states[concept_id] = state
        return state

    def get_mastery(self, concept_id: str) -> Optional[ConceptMastery]:
        return self.concept_states.get(concept_id)

    def is_mastered(self, concept_id: str) -> bool:
        state = self.concept_states.get(concept_id)
        return state is not None and state.P_mastery >= self.MASTERY_THRESHOLD

    def weakest_concepts(self, n: int = 5) -> List[ConceptMastery]:
        """Return the n concepts with lowest mastery."""
        states = list(self.concept_states.values())
        return sorted(states, key=lambda s: s.P_mastery)[:n]

    def strongest_concepts(self, n: int = 5) -> List[ConceptMastery]:
        """Return the n concepts with highest mastery."""
        states = list(self.concept_states.values())
        return sorted(states, key=lambda s: -s.P_mastery)[:n]

    def recommend_next(self, all_concept_ids: List[str]) -> Optional[str]:
        """
        Recommend the next concept to practice.
        Priority: not mastered + most attempted (near mastery).
        """
        unmastered = [
            cid for cid in all_concept_ids
            if not self.is_mastered(cid)
        ]
        if not unmastered:
            return None

        # Sort by P_mastery descending (near-mastery first — most efficient to push over threshold)
        def sort_key(cid: str) -> float:
            state = self.concept_states.get(cid)
            return state.P_mastery if state else 0.0

        return max(unmastered, key=sort_key)

    def summary(self) -> Dict:
        """Returns a summary of all concept mastery states."""
        states = list(self.concept_states.values())
        total = len(states)
        mastered = sum(1 for s in states if s.P_mastery >= self.MASTERY_THRESHOLD)
        avg_mastery = np.mean([s.P_mastery for s in states]) if states else 0.0
        total_attempts = sum(s.attempts for s in states)
        overall_accuracy = (
            sum(s.correct_attempts for s in states) / max(total_attempts, 1)
        )

        return {
            'total_concepts': total,
            'mastered': mastered,
            'mastery_rate': f"{mastered}/{total}",
            'average_mastery': round(float(avg_mastery), 3),
            'total_attempts': total_attempts,
            'overall_accuracy': round(overall_accuracy, 3),
            'weak_concepts': [s.concept_name for s in self.weakest_concepts(3)],
        }


# ─── Quick demo ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from text_processor import TextProcessor
    from topic_segmenter import TopicSegmenter
    from concept_extractor import ConceptExtractor
    from vector_store import VectorStore

    sample = """
    Newton's first law is the law of inertia.
    Inertia is the tendency of an object to resist changes in its state of motion.
    We define mass as the measure of an object's inertia.
    Acceleration is defined as the rate of change of velocity.
    Gravitational acceleration is approximately 9.8 m/s^2 near Earth's surface.
    """

    chunks = TextProcessor().process(sample)
    segments = TopicSegmenter(window_size=2).segment(chunks)
    concepts = ConceptExtractor().extract_all(segments)
    store = VectorStore().build(concepts)

    # ── Hierarchical RAG ──────────────────────────────────────────────────────
    rag = HierarchicalRAG(store)
    print("\n--- Hierarchical RAG ---")
    for query in ['what is inertia?', 'what is pressure?', 'explain thermodynamics']:
        result = rag.retrieve(query)
        print(f"\nQuery: '{query}'")
        print(f"  {result.source_badge}")
        print(f"  Text: {result.text[:80]}...")

    # ── BKT ──────────────────────────────────────────────────────────────────
    print("\n--- Bayesian Knowledge Tracing ---")
    bkt = BayesianKnowledgeTracer()
    concept_ids = [c.id for c in concepts]

    # Simulate a student session
    for c in concepts:
        bkt.initialize_concept(c.id, c.canonical_name)

    # Simulate attempts
    import random
    for _ in range(10):
        cid = random.choice(concept_ids)
        is_correct = random.random() > 0.4
        state = bkt.update(cid, is_correct)

    summary = bkt.summary()
    print(f"  Mastery: {summary['mastery_rate']}")
    print(f"  Avg P(mastery): {summary['average_mastery']:.2f}")
    print(f"  Accuracy: {summary['overall_accuracy']:.0%}")
    print(f"  Weak concepts: {summary['weak_concepts']}")

    next_concept = bkt.recommend_next(concept_ids)
    if next_concept:
        state = bkt.get_mastery(next_concept)
        print(f"\n  Recommended next: '{state.concept_name}' (P={state.P_mastery:.2f})")
