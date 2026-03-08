"""
Flask API — RAG Quiz System Backend
====================================
Exposes the full ML pipeline as REST endpoints consumed by the React frontend.

All heavy lifting is done by the local ML modules:
  - Text processing, segmentation, concept extraction  (Steps 1-5)
  - Vector embeddings + HNSW index                     (Steps 6-7)
  - RAG-driven quiz generation                         (Step 8)
  - Vector-geometry answer evaluation                  (Step 9)
  - Socratic finite-state machine                      (Step 10)
  - Hierarchical RAG (L1→L4 escalation)                (Step 11)
  - Bayesian Knowledge Tracing                         (Step 13)

Claude API is called ONLY at Level 4 of HierarchicalRAG —
when lecture content + curated materials are genuinely insufficient.

Endpoints:
  POST /api/process          — load lecture text, run full pipeline
  GET  /api/status           — current session state
  POST /api/quiz/generate    — generate quiz from loaded lecture
  POST /api/quiz/answer      — submit answer, get evaluation + BKT update
  POST /api/socratic/start   — begin Socratic session for a wrong answer
  POST /api/socratic/respond — send student response, get next Socratic turn
  GET  /api/hint/<concept_id>— hierarchical RAG hint (L1→L4)
  GET  /api/performance      — BKT mastery summary
  POST /api/reset            — clear session
"""

import os
import sys
import uuid
import json
import time
from dataclasses import asdict
from typing import Optional

from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS

# ── Add core to path ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))

from text_processor import TextProcessor
from topic_segmenter import TopicSegmenter
from concept_extractor import ConceptExtractor
from vector_store import VectorStore
from quiz_generator import QuizGenerator, QuizConfig, QuizQuestion
from evaluator import AnswerEvaluator, SocraticSaboteur, AttemptTracker, ErrorType
from personalization import HierarchicalRAG, BayesianKnowledgeTracer, KnowledgeLevel

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# In production this would be per-user (Redis / DB).
# For local dev, a single global session is sufficient.
# ══════════════════════════════════════════════════════════════════════════════

class Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lecture_text: Optional[str] = None
        self.segments = []
        self.concepts = []

        # ML components — recreated fresh per lecture load
        self.store: Optional[VectorStore] = None
        self.quiz_generator: Optional[QuizGenerator] = None
        self.evaluator: Optional[AnswerEvaluator] = None
        self.saboteur = SocraticSaboteur()
        self.tracker = AttemptTracker()
        self.rag: Optional[HierarchicalRAG] = None
        self.bkt = BayesianKnowledgeTracer()

        # Active quiz state
        self.questions: list = []             # list of QuizQuestion
        self.question_map: dict = {}          # id → QuizQuestion
        self.socratic_sessions: dict = {}     # question_id → SocraticSession

        self.loaded = False


SESSION = Session()

# ── Reusable processors (stateless, safe to share) ───────────────────────────
TEXT_PROCESSOR = TextProcessor()
SEGMENTER      = TopicSegmenter(window_size=2, sensitivity=0.9)
EXTRACTOR      = ConceptExtractor()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def question_to_dict(q: QuizQuestion) -> dict:
    return {
        "id":           q.id,
        "question":     q.question_text,
        "type":         q.question_type,
        "options":      q.options,
        "bloom":        q.bloom_level,
        "difficulty":   q.difficulty,
        "concept_id":   q.concept_id,
        "concept_name": q.concept_name,
        "generated_by": q.generated_by,   # "claude" | "fallback"
        # NOTE: correct answer is NOT sent to frontend until submitted
    }

def question_to_dict_with_answer(q: QuizQuestion) -> dict:
    d = question_to_dict(q)
    d["correct_answer"] = q.correct_answer
    d["correct_index"]  = q.correct_index
    d["explanation"]    = q.explanation
    return d

def err(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: POST /api/process
# Runs the full ML pipeline on submitted lecture text.
# Streams progress events so the frontend can show a live log.
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/process", methods=["POST"])
def process_lecture():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()

    if not text:
        return err("No text provided")
    if len(text.split()) < 30:
        return err("Text too short — please provide at least 30 words")

    def generate():
        """Server-Sent Events stream so UI shows live processing log."""
        def send(event: str, payload: dict):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"

        SESSION.reset()
        SESSION.lecture_text = text

        # ── Step 1-2: Text processing ──────────────────────────────────────
        yield send("step", {"step": 1, "msg": "Cleaning and tokenising text..."})
        chunks = TEXT_PROCESSOR.process(text)
        yield send("step", {"step": 1, "msg": f"✓ {len(chunks)} sentences extracted", "done": True})

        # ── Step 3: Topic segmentation ────────────────────────────────────
        yield send("step", {"step": 2, "msg": "Segmenting into topic blocks (TextTiling)..."})
        segments = SEGMENTER.segment(chunks)
        SESSION.segments = segments
        seg_titles = [s.title for s in segments]
        yield send("step", {"step": 2, "msg": f"✓ {len(segments)} topic segments found: {', '.join(seg_titles)}", "done": True})

        # ── Steps 4-5: Concept extraction + Bloom ────────────────────────
        yield send("step", {"step": 3, "msg": "Extracting concepts (keyphrase + definition detection + Bloom classification)..."})
        concepts = EXTRACTOR.extract_all(segments)
        SESSION.concepts = concepts
        concept_names = [c.canonical_name for c in concepts]
        yield send("step", {"step": 3, "msg": f"✓ {len(concepts)} concepts extracted: {', '.join(concept_names)}", "done": True})

        if not concepts:
            yield send("error", {"msg": "No concepts could be extracted. Please provide more detailed content."})
            return

        # ── Steps 6-7: Vector embeddings + index ─────────────────────────
        yield send("step", {"step": 4, "msg": "Building semantic vector index (TF-IDF + SVD / sentence-transformers)..."})
        store = VectorStore()
        store.build(concepts)
        SESSION.store = store

        backend = store.backend
        dims    = store.encoder.n_components
        yield send("step", {"step": 4, "msg": f"✓ Vector index ready — {dims}-dim embeddings, backend: {backend}", "done": True})

        # ── Steps 8-10: Quiz engine, evaluator, Socratic ──────────────────
        yield send("step", {"step": 5, "msg": "Initialising quiz engine, answer evaluator, Socratic FSM, BKT..."})
        SESSION.quiz_generator = QuizGenerator(store)
        SESSION.evaluator      = AnswerEvaluator(store)
        SESSION.rag            = HierarchicalRAG(store)

        for concept in concepts:
            SESSION.bkt.initialize_concept(concept.id, concept.canonical_name)

        SESSION.loaded = True
        yield send("step", {"step": 5, "msg": "✓ All systems ready", "done": True})

        # ── Final summary ─────────────────────────────────────────────────
        concept_summary = [
            {
                "id":         c.id,
                "name":       c.canonical_name,
                "bloom":      c.bloom_level,
                "difficulty": c.difficulty,
                "keywords":   c.keywords[:4],
            }
            for c in concepts
        ]
        yield send("ready", {
            "num_concepts":  len(concepts),
            "num_segments":  len(segments),
            "concepts":      concept_summary,
            "embeddings":    f"{dims}-dim ({backend})",
        })

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: GET /api/status
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/status", methods=["GET"])
def status():
    if not SESSION.loaded:
        return jsonify({"loaded": False})
    return jsonify({
        "loaded":       True,
        "num_concepts": len(SESSION.concepts),
        "concepts":     [{"id": c.id, "name": c.canonical_name, "bloom": c.bloom_level, "difficulty": c.difficulty} for c in SESSION.concepts],
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: POST /api/quiz/generate
# Step 8: RAG-driven quiz generation
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/quiz/generate", methods=["POST"])
def generate_quiz():
    if not SESSION.loaded:
        return err("No lecture loaded. Call /api/process first.", 400)

    data = request.get_json(force=True)

    config = QuizConfig(
        question_types = data.get("question_types", ["MCQ", "TRUE_FALSE", "FILL_BLANK"]),
        difficulty     = data.get("difficulty", "mixed"),
        bloom_levels   = data.get("bloom_levels", ["Remember", "Understand", "Apply"]),
        num_questions  = min(int(data.get("num_questions", 5)), 15),
        topic_focus    = data.get("topic_focus"),
    )

    questions = SESSION.quiz_generator.generate_quiz(config)
    SESSION.questions   = questions
    SESSION.question_map = {q.id: q for q in questions}
    SESSION.socratic_sessions = {}

    # ── Log generation source for easy verification ───────────────────────────
    claude_count   = sum(1 for q in questions if q.generated_by == "claude")
    fallback_count = len(questions) - claude_count
    print(f"\n[Quiz] {len(questions)} questions generated: "
          f"{claude_count} by Claude API, {fallback_count} by fallback templates")
    for q in questions:
        tag = "🤖 Claude  " if q.generated_by == "claude" else "📋 template"
        print(f"  [{tag}] [{q.question_type}] {q.question_text[:60]}...")

    return jsonify({
        "questions": [question_to_dict(q) for q in questions],
        "total":     len(questions),
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: POST /api/quiz/answer
# Steps 9 + 13: Evaluate answer → diagnose error type → update BKT
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/quiz/answer", methods=["POST"])
def submit_answer():
    if not SESSION.loaded:
        return err("No lecture loaded", 400)

    data       = request.get_json(force=True)
    q_id       = data.get("question_id")
    answer     = (data.get("answer") or "").strip()
    time_taken = float(data.get("time_taken", 0))

    if not q_id or not answer:
        return err("question_id and answer are required")

    question = SESSION.question_map.get(q_id)
    if not question:
        return err(f"Unknown question id: {q_id}", 404)

    # ── Step 9: Vector-geometry evaluation ───────────────────────────────────
    evaluation = SESSION.evaluator.evaluate(question, answer, time_taken)
    SESSION.tracker.record(question, answer, evaluation, time_taken)

    # ── Step 13: BKT update ───────────────────────────────────────────────────
    SESSION.bkt.update(question.concept_id, evaluation.is_correct)
    mastery = SESSION.bkt.get_mastery(question.concept_id)

    return jsonify({
        "is_correct":          evaluation.is_correct,
        "error_type":          evaluation.error_type.value,
        "similarity_correct":  round(evaluation.similarity_to_correct, 3),
        "similarity_concept":  round(evaluation.similarity_to_concept, 3),
        "feedback":            evaluation.feedback,
        "needs_remediation":   evaluation.needs_remediation,
        "correct_answer":      question.correct_answer,
        "correct_index":       question.correct_index,
        "explanation":         question.explanation,
        "bkt": {
            "concept_id":   question.concept_id,
            "concept_name": question.concept_name,
            "p_mastery":    round(mastery.P_mastery, 3) if mastery else 0,
            "label":        mastery.mastery_label if mastery else "Unknown",
            "attempts":     mastery.attempts if mastery else 0,
        },
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: POST /api/socratic/start
# Step 10: Begin Socratic FSM session after wrong answer
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/socratic/start", methods=["POST"])
def socratic_start():
    if not SESSION.loaded:
        return err("No lecture loaded", 400)

    data       = request.get_json(force=True)
    q_id       = data.get("question_id")
    wrong_ans  = data.get("wrong_answer", "")

    question = SESSION.question_map.get(q_id)
    if not question:
        return err(f"Unknown question id: {q_id}", 404)

    # Create fresh Socratic session
    soc_session = SESSION.saboteur.start_session(question)
    SESSION.socratic_sessions[q_id] = soc_session

    # Build a dummy "wrong" evaluation to feed the FSM
    evaluation = SESSION.evaluator.evaluate(question, wrong_ans or "wrong", 0)

    turn, updated = SESSION.saboteur.next_turn(
        soc_session, question, wrong_ans, evaluation
    )
    SESSION.socratic_sessions[q_id] = updated

    return jsonify({
        "state":      turn.state.name,
        "state_num":  turn.state.value,
        "prompt":     turn.prompt,
        "hint_given": turn.hint_given,
        "reveal":     turn.reveal,
        "complete":   SESSION.saboteur.is_session_complete(updated),
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: POST /api/socratic/respond
# Step 10: Process student Socratic response, advance FSM
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/socratic/respond", methods=["POST"])
def socratic_respond():
    if not SESSION.loaded:
        return err("No lecture loaded", 400)

    data       = request.get_json(force=True)
    q_id       = data.get("question_id")
    response   = (data.get("response") or "").strip()

    question   = SESSION.question_map.get(q_id)
    soc_session = SESSION.socratic_sessions.get(q_id)

    if not question:
        return err(f"Unknown question id: {q_id}", 404)
    if not soc_session:
        return err("No active Socratic session for this question. Call /api/socratic/start first.", 400)
    if not response:
        return err("response is required")

    # Re-evaluate student's latest attempt
    evaluation = SESSION.evaluator.evaluate(question, response, 0)

    # If correct now — confirm and close
    if evaluation.is_correct:
        SESSION.bkt.update(question.concept_id, True)
        return jsonify({
            "resolved":  True,
            "prompt":    f"That's it! {question.explanation}",
            "reveal":    True,
            "complete":  True,
            "state":     "RESOLVED",
            "state_num": -1,
        })

    # Advance FSM
    turn, updated = SESSION.saboteur.next_turn(
        soc_session, question, response, evaluation
    )
    SESSION.socratic_sessions[q_id] = updated

    return jsonify({
        "resolved":  False,
        "state":     turn.state.name,
        "state_num": turn.state.value,
        "prompt":    turn.prompt,
        "hint_given": turn.hint_given,
        "reveal":    turn.reveal,
        "complete":  SESSION.saboteur.is_session_complete(updated),
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: GET /api/hint/<question_id>
# Step 11: Hierarchical RAG — L1 lecture → L2 approved → L3 curated → L4 LLM
# Claude is only called at Level 4 when local content is genuinely insufficient
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/hint/<question_id>", methods=["GET"])
def get_hint(question_id):
    if not SESSION.loaded:
        return err("No lecture loaded", 400)

    question = SESSION.question_map.get(question_id)
    if not question:
        return err(f"Unknown question id: {question_id}", 404)

    result = SESSION.rag.retrieve(
        query=question.concept_name,
        concept_id=question.concept_id,
    )

    source_labels = {
        1: "lecture",
        2: "approved",
        3: "curated",
        4: "ai_generated",
    }

    return jsonify({
        "text":         result.text,
        "source_level": result.source_level,
        "source_label": source_labels.get(result.source_level, "unknown"),
        "badge":        result.source_badge,
        "similarity":   round(result.similarity, 3),
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: GET /api/performance
# Step 13: BKT mastery summary + weak concept recommendations
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/performance", methods=["GET"])
def performance():
    if not SESSION.loaded:
        return err("No lecture loaded", 400)

    summary = SESSION.bkt.summary()

    # Per-concept mastery detail
    concept_mastery = []
    for c in SESSION.concepts:
        state = SESSION.bkt.get_mastery(c.id)
        if state:
            concept_mastery.append({
                "concept_id":   c.id,
                "concept_name": c.canonical_name,
                "bloom":        c.bloom_level,
                "p_mastery":    round(state.P_mastery, 3),
                "label":        state.mastery_label,
                "attempts":     state.attempts,
                "accuracy":     round(state.accuracy, 3),
                "history":      state.history[-10:],  # last 10 attempts
            })

    # Error breakdown from tracker
    errors = SESSION.tracker.error_breakdown()

    # Next recommended concept
    all_ids    = [c.id for c in SESSION.concepts]
    next_id    = SESSION.bkt.recommend_next(all_ids)
    next_state = SESSION.bkt.get_mastery(next_id) if next_id else None

    return jsonify({
        "summary":        summary,
        "concept_mastery": concept_mastery,
        "error_breakdown": errors,
        "recommended_next": {
            "concept_id":   next_id,
            "concept_name": next_state.concept_name if next_state else None,
            "p_mastery":    round(next_state.P_mastery, 3) if next_state else None,
        } if next_id else None,
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: GET /api/debug
# Tests API key loading and makes a minimal live Claude API call
# Visit http://localhost:5000/api/debug in your browser to diagnose issues
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/debug", methods=["GET"])
def debug():
    import urllib.request as ur
    import urllib.error

    # ── Check .env loading ────────────────────────────────────────────────────
    env_paths = []
    for candidate in [
        os.path.join(os.path.dirname(__file__), '.env'),
        os.path.join(os.path.dirname(__file__), 'core', '..', '.env'),
        '.env',
    ]:
        p = os.path.normpath(candidate)
        env_paths.append({"path": p, "exists": os.path.exists(p)})

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    key_status = {
        "found":   bool(api_key),
        "preview": f"sk-...{api_key[-6:]}" if api_key else "NOT SET",
        "length":  len(api_key),
    }

    # ── Make a minimal live API call ──────────────────────────────────────────
    api_test = {"attempted": False, "success": False, "error": None, "response_preview": None}

    if api_key:
        api_test["attempted"] = True
        payload = json.dumps({
            "model":      "claude-haiku-4-5-20251001",
            "max_tokens": 20,
            "messages":   [{"role": "user", "content": "Reply with the single word: WORKING"}],
        }).encode("utf-8")

        req = ur.Request(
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
            with ur.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = "".join(
                    b.get("text","") for b in data.get("content",[])
                    if b.get("type")=="text"
                )
                api_test["success"]          = True
                api_test["response_preview"] = text.strip()
        except ur.HTTPError as e:
            api_test["error"] = f"HTTP {e.code}: {e.read().decode('utf-8','ignore')[:200]}"
        except ur.URLError as e:
            api_test["error"] = f"URLError: {e.reason} — likely SSL issue on Windows. Run: pip install certifi"
        except Exception as e:
            api_test["error"] = f"{type(e).__name__}: {e}"

    return jsonify({
        "env_file_search": env_paths,
        "api_key":         key_status,
        "api_test":        api_test,
        "session_loaded":  SESSION.loaded,
        "python_cwd":      os.getcwd(),
    })




@app.route("/api/reset", methods=["POST"])
def reset():
    SESSION.reset()
    return jsonify({"ok": True, "msg": "Session cleared"})


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n{'='*55}")
    print(f"  RAG Quiz System — Flask API")
    print(f"  http://localhost:{port}")
    print(f"{'='*55}\n")
    app.run(debug=True, port=port, threaded=True)
