"""
Flask API — RAG Quiz System Backend
====================================
Endpoints:
  POST /api/process            — load lecture, run full ML pipeline (SSE stream)
  GET  /api/status             — session state
  POST /api/quiz/start         — start a new infinite quiz session
  GET  /api/quiz/next          — get the next question (infinite mode)
  POST /api/quiz/answer        — submit answer → evaluation + BKT update
  POST /api/socratic/start     — begin Socratic session (max 3 turns)
  POST /api/socratic/respond   — advance Socratic FSM
  GET  /api/hint/<question_id> — hierarchical RAG hint (L1→L4)
  GET  /api/performance        — BKT mastery summary
  POST /api/reset              — clear session
  GET  /api/debug              — diagnose API key / connectivity
"""

import os, sys, json, time
from typing import Optional

# ── Load .env FIRST — before any other imports ────────────────────────────────
def _load_env():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cwd        = os.getcwd()
    candidates = [
        os.path.join(script_dir, '.env'),        # same folder as api.py  ← correct for flat layout
        os.path.join(cwd, '.env'),               # current working directory
        os.path.join(script_dir, '..', '.env'),  # one level up
        os.path.join(cwd, '..', '.env'),
    ]
    for candidate in candidates:
        path = os.path.normpath(candidate)
        if os.path.exists(path):
            loaded = []
            try:
                with open(path, encoding="utf-8-sig") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith('#') or '=' not in line:
                            continue
                        k, _, v = line.partition('=')
                        k = k.strip(); v = v.strip().strip('"').strip("'")
                        if k:
                            os.environ[k] = v
                            loaded.append(k)
                print(f"[ENV] Loaded: {path}")
                print(f"[ENV] Keys:   {loaded}")
            except Exception as e:
                print(f"[ENV] Error reading {path}: {e}")
            return
    print("[ENV] WARNING: No .env file found!")

_load_env()
# ─────────────────────────────────────────────────────────────────────────────

from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))

from text_processor import TextProcessor
from topic_segmenter import TopicSegmenter
from concept_extractor import ConceptExtractor
from vector_store import VectorStore
from quiz_generator import QuizGenerator, QuizConfig, QuizQuestion, ConceptSequencer
from evaluator import AnswerEvaluator, SocraticSaboteur, AttemptTracker
from personalization import HierarchicalRAG, BayesianKnowledgeTracer

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

SOCRATIC_MAX_TURNS = 3   # reveal after this many failed attempts


# ══════════════════════════════════════════════════════════════════════════════
# SESSION
# ══════════════════════════════════════════════════════════════════════════════

class Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lecture_text   = None
        self.segments       = []
        self.concepts       = []
        self.store          = None
        self.quiz_generator = None
        self.evaluator      = None
        self.saboteur       = SocraticSaboteur()
        self.tracker        = AttemptTracker()
        self.rag            = None
        self.bkt            = BayesianKnowledgeTracer()

        # Infinite quiz state
        self.quiz_config        = None      # QuizConfig
        self.question_number    = 0         # 0-indexed, drives Bloom cycling
        self.question_map       = {}        # id → QuizQuestion
        self.socratic_sessions  = {}        # question_id → SocraticSession
        self.loaded             = False


SESSION = Session()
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
        "generated_by": q.generated_by,
        # correct answer withheld until submitted
    }

def err(msg, code=400):
    return jsonify({"error": msg}), code

def get_bkt_masteries() -> dict:
    """Return {concept_id: p_mastery} for BKT-driven recycling."""
    masteries = {}
    for c in SESSION.concepts:
        state = SESSION.bkt.get_mastery(c.id)
        masteries[c.id] = state.P_mastery if state else 0.0
    return masteries


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/process — SSE streaming pipeline
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/process", methods=["POST"])
def process_lecture():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return err("No text provided")
    if len(text.split()) < 30:
        return err("Text too short — need at least 30 words")

    def generate():
        def send(event, payload):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"

        SESSION.reset()
        SESSION.lecture_text = text

        yield send("step", {"step": 1, "msg": "Cleaning and tokenising text..."})
        chunks = TEXT_PROCESSOR.process(text)
        yield send("step", {"step": 1, "msg": f"✓ {len(chunks)} sentences extracted", "done": True})

        yield send("step", {"step": 2, "msg": "Segmenting into topic blocks (TextTiling)..."})
        segments = SEGMENTER.segment(chunks)
        SESSION.segments = segments
        yield send("step", {"step": 2, "msg": f"✓ {len(segments)} topic segments: {', '.join(s.title for s in segments)}", "done": True})

        yield send("step", {"step": 3, "msg": "Extracting concepts and definitions..."})
        concepts = EXTRACTOR.extract_all(segments)
        SESSION.concepts = concepts
        yield send("step", {"step": 3, "msg": f"✓ {len(concepts)} concepts: {', '.join(c.canonical_name for c in concepts)}", "done": True})

        if not concepts:
            yield send("error", {"msg": "No concepts found. Please provide more detailed content."})
            return

        yield send("step", {"step": 4, "msg": "Building semantic vector index..."})
        store = VectorStore()
        store.build(concepts)
        SESSION.store = store
        yield send("step", {"step": 4, "msg": f"✓ Vector index ready ({store.encoder.n_components}-dim, {store.backend})", "done": True})

        yield send("step", {"step": 5, "msg": "Initialising quiz engine, evaluator, Socratic FSM, BKT..."})
        SESSION.quiz_generator = QuizGenerator(store)
        SESSION.evaluator      = AnswerEvaluator(store)
        SESSION.rag            = HierarchicalRAG(store)
        for concept in concepts:
            SESSION.bkt.initialize_concept(concept.id, concept.canonical_name)
        SESSION.loaded = True
        yield send("step", {"step": 5, "msg": "✓ All systems ready", "done": True})

        yield send("ready", {
            "num_concepts": len(concepts),
            "num_segments": len(segments),
            "concepts": [
                {"id": c.id, "name": c.canonical_name, "difficulty": c.difficulty}
                for c in concepts
            ],
            "embeddings": f"{store.encoder.n_components}-dim ({store.backend})",
        })

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/quiz/start — initialise an infinite quiz session
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/quiz/start", methods=["POST"])
def quiz_start():
    if not SESSION.loaded:
        return err("No lecture loaded. Call /api/process first.")

    data = request.get_json(force=True)
    difficulty  = data.get("difficulty", "easy").lower()
    topic_focus = data.get("topic_focus") or None

    if difficulty not in ("easy", "medium", "hard"):
        difficulty = "easy"

    SESSION.quiz_config     = QuizConfig(difficulty=difficulty, topic_focus=topic_focus)
    SESSION.question_number = 0
    SESSION.question_map    = {}
    SESSION.socratic_sessions = {}

    # Reset sequencer for a fresh run
    SESSION.quiz_generator.sequencer = ConceptSequencer(SESSION.store.all_concepts())

    return jsonify({"ok": True, "difficulty": difficulty, "topic_focus": topic_focus})


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/quiz/next — fetch the next question in the infinite quiz
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/quiz/next", methods=["GET"])
def quiz_next():
    if not SESSION.loaded:
        return err("No lecture loaded.")
    if SESSION.quiz_config is None:
        return err("Quiz not started. Call /api/quiz/start first.")

    bkt_masteries = get_bkt_masteries()

    q = SESSION.quiz_generator.next_question(
        config          = SESSION.quiz_config,
        question_number = SESSION.question_number,
        bkt_masteries   = bkt_masteries,
    )

    if not q:
        return err("No more concepts available.", 404)

    SESSION.question_map[q.id] = q
    SESSION.question_number   += 1

    tag = "🤖 Claude" if q.generated_by == "claude" else "📋 template"
    print(f"[Quiz Q{SESSION.question_number}] [{tag}] [{q.bloom_level}] [{q.question_type}] {q.question_text[:60]}...")

    return jsonify(question_to_dict(q))


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/quiz/answer — evaluate answer + update BKT
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/quiz/answer", methods=["POST"])
def submit_answer():
    if not SESSION.loaded:
        return err("No lecture loaded.")

    data       = request.get_json(force=True)
    q_id       = data.get("question_id")
    answer     = (data.get("answer") or "").strip()
    time_taken = float(data.get("time_taken", 0))

    if not q_id or not answer:
        return err("question_id and answer are required")

    question = SESSION.question_map.get(q_id)
    if not question:
        return err(f"Unknown question id: {q_id}", 404)

    evaluation = SESSION.evaluator.evaluate(question, answer, time_taken)
    SESSION.tracker.record(question, answer, evaluation, time_taken)
    SESSION.bkt.update(question.concept_id, evaluation.is_correct)
    mastery = SESSION.bkt.get_mastery(question.concept_id)

    return jsonify({
        "is_correct":         evaluation.is_correct,
        "error_type":         evaluation.error_type.value,
        "similarity_correct": round(evaluation.similarity_to_correct, 3),
        "similarity_concept": round(evaluation.similarity_to_concept, 3),
        "feedback":           evaluation.feedback,
        "needs_remediation":  evaluation.needs_remediation,
        "correct_answer":     question.correct_answer,
        "correct_index":      question.correct_index,
        "explanation":        question.explanation,
        "bkt": {
            "concept_id":   question.concept_id,
            "concept_name": question.concept_name,
            "p_mastery":    round(mastery.P_mastery, 3) if mastery else 0,
            "label":        mastery.mastery_label if mastery else "Unknown",
            "attempts":     mastery.attempts if mastery else 0,
        },
    })


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/socratic/start
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/socratic/start", methods=["POST"])
def socratic_start():
    if not SESSION.loaded:
        return err("No lecture loaded.")

    data      = request.get_json(force=True)
    q_id      = data.get("question_id")
    wrong_ans = data.get("wrong_answer", "")

    question = SESSION.question_map.get(q_id)
    if not question:
        return err(f"Unknown question id: {q_id}", 404)

    soc_session = SESSION.saboteur.start_session(question)
    SESSION.socratic_sessions[q_id] = soc_session

    evaluation = SESSION.evaluator.evaluate(question, wrong_ans or "wrong", 0)
    turn, updated = SESSION.saboteur.next_turn(soc_session, question, wrong_ans, evaluation)
    SESSION.socratic_sessions[q_id] = updated

    complete = SESSION.saboteur.is_session_complete(updated) or updated.turn_count >= SOCRATIC_MAX_TURNS

    return jsonify({
        "state":      turn.state.name,
        "state_num":  turn.state.value,
        "prompt":     turn.prompt,
        "hint_given": turn.hint_given,
        "reveal":     turn.reveal or complete,
        "complete":   complete,
    })


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/socratic/respond
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/socratic/respond", methods=["POST"])
def socratic_respond():
    if not SESSION.loaded:
        return err("No lecture loaded.")

    data     = request.get_json(force=True)
    q_id     = data.get("question_id")
    response = (data.get("response") or "").strip()

    question    = SESSION.question_map.get(q_id)
    soc_session = SESSION.socratic_sessions.get(q_id)

    if not question:
        return err(f"Unknown question id: {q_id}", 404)
    if not soc_session:
        return err("No active Socratic session. Call /api/socratic/start first.")
    if not response:
        return err("response is required")

    evaluation = SESSION.evaluator.evaluate(question, response, 0)

    # Correct — resolve immediately
    if evaluation.is_correct:
        SESSION.bkt.update(question.concept_id, True)
        return jsonify({
            "resolved":  True,
            "prompt":    f"That's correct! {question.explanation}",
            "reveal":    True,
            "complete":  True,
            "state":     "RESOLVED",
            "state_num": -1,
        })

    turn, updated = SESSION.saboteur.next_turn(soc_session, question, response, evaluation)
    SESSION.socratic_sessions[q_id] = updated

    # Enforce 3-turn hard cap
    force_reveal = updated.turn_count >= SOCRATIC_MAX_TURNS
    complete     = SESSION.saboteur.is_session_complete(updated) or force_reveal

    return jsonify({
        "resolved":   False,
        "state":      turn.state.name,
        "state_num":  turn.state.value,
        "prompt":     turn.prompt if not force_reveal else f"The answer is: {question.correct_answer}. {question.explanation}",
        "hint_given": turn.hint_given,
        "reveal":     turn.reveal or force_reveal,
        "complete":   complete,
    })


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/hint/<question_id> — hierarchical RAG
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/hint/<question_id>", methods=["GET"])
def get_hint(question_id):
    if not SESSION.loaded:
        return err("No lecture loaded.")

    question = SESSION.question_map.get(question_id)
    if not question:
        return err(f"Unknown question id: {question_id}", 404)

    result = SESSION.rag.retrieve(query=question.concept_name, concept_id=question.concept_id)
    source_labels = {1: "lecture", 2: "approved", 3: "curated", 4: "ai_generated"}

    return jsonify({
        "text":         result.text,
        "source_level": result.source_level,
        "source_label": source_labels.get(result.source_level, "unknown"),
        "badge":        result.source_badge,
        "similarity":   round(result.similarity, 3),
    })


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/performance — BKT summary
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/performance", methods=["GET"])
def performance():
    if not SESSION.loaded:
        return err("No lecture loaded.")

    summary = SESSION.bkt.summary()

    concept_mastery = []
    for c in SESSION.concepts:
        state = SESSION.bkt.get_mastery(c.id)
        if state:
            concept_mastery.append({
                "concept_id":   c.id,
                "concept_name": c.canonical_name,
                "p_mastery":    round(state.P_mastery, 3),
                "label":        state.mastery_label,
                "attempts":     state.attempts,
                "accuracy":     round(state.accuracy, 3),
                "history":      state.history[-10:],
            })

    all_ids    = [c.id for c in SESSION.concepts]
    next_id    = SESSION.bkt.recommend_next(all_ids)
    next_state = SESSION.bkt.get_mastery(next_id) if next_id else None

    return jsonify({
        "summary":         summary,
        "concept_mastery": concept_mastery,
        "error_breakdown": SESSION.tracker.error_breakdown(),
        "questions_asked": SESSION.question_number,
        "recommended_next": {
            "concept_id":   next_id,
            "concept_name": next_state.concept_name if next_state else None,
            "p_mastery":    round(next_state.P_mastery, 3) if next_state else None,
        } if next_id else None,
    })


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/status
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/status", methods=["GET"])
def status():
    if not SESSION.loaded:
        return jsonify({"loaded": False})
    return jsonify({
        "loaded":       True,
        "num_concepts": len(SESSION.concepts),
        "concepts":     [{"id": c.id, "name": c.canonical_name} for c in SESSION.concepts],
    })


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/reset
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/reset", methods=["POST"])
def reset():
    SESSION.reset()
    return jsonify({"ok": True})


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/debug — diagnose API key and connectivity
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/debug", methods=["GET"])
def debug():
    import urllib.request as ur, urllib.error

    env_paths = []
    for candidate in [
        os.path.join(os.path.dirname(__file__), '.env'),
        os.path.join(os.path.dirname(__file__), 'core', '..', '.env'),
        '.env',
    ]:
        p = os.path.normpath(candidate)
        env_paths.append({"path": p, "exists": os.path.exists(p)})

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    key_status = {
        "found":   bool(api_key),
        "preview": f"gsk_...{api_key[-6:]}" if api_key else "NOT SET",
        "length":  len(api_key),
        "env_var": "GROQ_API_KEY",
    }

    api_test = {"attempted": False, "success": False, "error": None, "response": None}
    if api_key:
        api_test["attempted"] = True
        payload = json.dumps({
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": "Reply with the single word: WORKING"}],
            "max_tokens": 10,
        }).encode("utf-8")
        req = ur.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type":  "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
            },
            method="POST",
        )
        try:
            with ur.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"].strip()
                api_test["success"]  = True
                api_test["response"] = text
        except ur.HTTPError as e:
            api_test["error"] = f"HTTP {e.code}: {e.read().decode('utf-8','ignore')[:200]}"
        except ur.URLError as e:
            api_test["error"] = f"URLError: {e.reason} — SSL issue? Run: pip install certifi"
        except Exception as e:
            api_test["error"] = f"{type(e).__name__}: {e}"

    return jsonify({
        "env_file_search": env_paths,
        "api_key":         key_status,
        "api_test":        api_test,
        "session_loaded":  SESSION.loaded,
        "python_cwd":      os.getcwd(),
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n{'='*55}\n  RAG Quiz System — Flask API\n  http://localhost:{port}\n{'='*55}\n")
    app.run(debug=True, port=port, threaded=True)
