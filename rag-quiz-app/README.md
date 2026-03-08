# RAG-Based Lecture-to-Quiz Adaptive Learning System

A complete, dependency-light implementation of the proposed adaptive learning architecture.
Built with **Python + NumPy only** — no internet required, no heavy ML frameworks.

---

## Architecture

```
Lecture Text
    │
    ▼
[1] TextProcessor        → Cleans fillers, normalizes text, splits sentences
    │
    ▼
[2] TopicSegmenter       → TextTiling (TF-IDF embeddings + valley detection)
    │                       Splits lecture into coherent topic blocks
    ▼
[3] ConceptExtractor     → KeyphraseExtractor + DefinitionDetector + Bloom Classifier
    │                       Produces atomic concepts with Bloom's level + difficulty
    ▼
[4] VectorStore          → TF-IDF + Truncated SVD (LSA) embeddings
    │                       Flat cosine-similarity index (HNSW in production)
    ▼
[5] QuizGenerator        → RAG: retrieve concepts → fill templates
    │                       MCQ, True/False, Fill-in-Blank, Short Answer
    ▼
[6] AnswerEvaluator      → Vector geometry diagnosis:
    │                       Correct / Careless / Partial / Conceptual Gap / Guessing
    ▼
[7] SocraticSaboteur     → Finite-state dialogue: S0→S1→S2→S3
    │                       Guides reasoning, never dumps answers
    ▼
[8] HierarchicalRAG      → Coverage score → escalate through knowledge levels
    │                       L1: Lecture | L2: Approved | L3: Curated | L4: LLM
    ▼
[9] BKT Personalization  → Bayesian Knowledge Tracing per concept
                            Recommends next concept to study
```

---

## Files

```
rag_quiz_system/
├── main.py                        # Orchestrator + interactive quiz runner
└── core/
    ├── text_processor.py          # Steps 1-2: Text cleaning & sentence splitting
    ├── topic_segmenter.py         # Step 3: TextTiling-based topic segmentation
    ├── concept_extractor.py       # Steps 4-5: Keyphrase + Bloom classification
    ├── vector_store.py            # Steps 6-7: LSA embeddings + vector index
    ├── quiz_generator.py          # Step 8: RAG-driven question generation
    ├── evaluator.py               # Steps 9-10: Answer eval + Socratic Saboteur
    └── personalization.py         # Steps 11+13: Hierarchical RAG + BKT
```

---

## Quick Start

```python
import sys
sys.path.insert(0, 'core')

from main import RAGQuizSystem

system = RAGQuizSystem()

# Load your lecture text
system.load_lecture("""
    Newton's first law is the law of inertia.
    Inertia is the tendency of an object to resist changes in motion.
    ...
""")

# Generate and run quiz interactively
system.run_interactive_quiz()
```

Or run from terminal:
```bash
cd rag_quiz_system
python main.py
```

---

## Algorithms Used (Per Module)

| Module | Algorithm | Type |
|--------|-----------|------|
| Text cleaning | Regex + rule-based | Deterministic |
| Topic segmentation | TextTiling + cosine valleys | Statistical NLP |
| Keyphrase extraction | Noun-phrase POS + TF-IDF ranking | Rule-based ML |
| Definition detection | Dependency parse patterns | Rule-based NLP |
| Concept consolidation | Agglomerative clustering (cosine) | Unsupervised ML |
| Bloom classification | Verb indicator scoring | Heuristic ML |
| Embeddings | TF-IDF + Truncated SVD (LSA) | Linear algebra |
| Vector search | Flat cosine index (HNSW in prod) | Approximate NN |
| Quiz generation | Retrieve-then-generate (RAG) | RAG pattern |
| Answer evaluation | Vector geometry decision table | Linear algebra |
| Error diagnosis | Cosine sim thresholds | Rule-based |
| Socratic mode | Finite-state dialogue policy | State machine |
| Coverage detection | Token ratio threshold | Deterministic |
| Personalization | Bayesian Knowledge Tracing (BKT) | Probabilistic ML |

---

## Key Design Decisions

**No hallucination**: All questions are grounded in retrieved lecture content.
The LLM (or template engine here) is context-bounded.

**Interpretable ML**: Every component has a clear, explainable algorithm.
No black-box predictions.

**Dependency-free**: Only NumPy required. Drop in `sentence-transformers` + 
`chromadb` for production-grade embeddings and HNSW indexing.

**Modular**: Each core module is independently testable and replaceable.

---

## Production Upgrades (When Dependencies Available)

| Current | Production replacement |
|---------|----------------------|
| TF-IDF + SVD | `sentence-transformers` (all-MiniLM-L6-v2) |
| Flat cosine search | `chromadb` or `faiss` (HNSW) |
| Template questions | Claude API (context-bounded RAG prompt) |
| Heuristic Bloom | Fine-tuned multiclass logistic regression |
| Static distractors | LLM-generated plausible distractors |
