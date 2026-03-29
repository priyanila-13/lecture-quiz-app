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

from core.text_processor import TextProcessor
from core.topic_segmenter import TopicSegmenter
from core.concept_extractor import ConceptExtractor
from core.vector_store import VectorStore
from core.quiz_generator import QuizGenerator, QuizConfig, QuizQuestion, ConceptSequencer
from core.evaluator import AnswerEvaluator, SocraticSaboteur, AttemptTracker
from core.personalization import HierarchicalRAG, BayesianKnowledgeTracer
from core.input_processor import process_input, check_availability

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

SOCRATIC_MAX_TURNS = 4

# ── Dynamic difficulty settings ───────────────────────────────────────────────
ESCALATE_AFTER   = 3   # consecutive correct  → bump difficulty up
DEESCALATE_AFTER = 2   # consecutive wrong    → drop difficulty down
DIFFICULTY_ORDER = ["easy", "medium", "hard"]


# ══════════════════════════════════════════════════════════════════════════════
# SESSION
# ══════════════════════════════════════════════════════════════════════════════

class Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lecture_text    = None
        self.source_type     = "text"
        self.source_url      = None
        self.processed_input = None          # ProcessedInput object
        self.segments        = []
        self.concepts        = []
        self.store           = None
        self.quiz_generator  = None
        self.evaluator       = None
        self.saboteur        = SocraticSaboteur()
        self.tracker         = AttemptTracker()
        self.rag             = None
        self.bkt             = BayesianKnowledgeTracer()

        # Infinite quiz state
        self.quiz_config       = None
        self.question_number   = 0
        self.question_map      = {}
        self.socratic_sessions = {}
        self.loaded            = False

        # Dynamic difficulty state
        self.base_difficulty   = "easy"   # what user originally chose
        self.streak_correct    = 0        # consecutive correct answers
        self.streak_wrong      = 0        # consecutive wrong answers
        self.difficulty_history = []      # list of difficulty changes

    def update_difficulty(self, is_correct: bool) -> dict:
        """
        Update streak counters and escalate/de-escalate difficulty.
        Returns dict describing any difficulty change.
        """
        if is_correct:
            self.streak_correct += 1
            self.streak_wrong    = 0
        else:
            self.streak_wrong   += 1
            self.streak_correct  = 0

        current = self.quiz_config.difficulty
        new_difficulty = current
        change_reason  = None

        if self.streak_correct >= ESCALATE_AFTER:
            idx = DIFFICULTY_ORDER.index(current)
            if idx < len(DIFFICULTY_ORDER) - 1:
                new_difficulty = DIFFICULTY_ORDER[idx + 1]
                change_reason  = f"escalated after {ESCALATE_AFTER} correct answers"
                self.streak_correct = 0

        elif self.streak_wrong >= DEESCALATE_AFTER:
            idx = DIFFICULTY_ORDER.index(current)
            if idx > 0:
                new_difficulty = DIFFICULTY_ORDER[idx - 1]
                change_reason  = f"de-escalated after {DEESCALATE_AFTER} wrong answers"
                self.streak_wrong = 0

        if new_difficulty != current:
            self.quiz_config.difficulty = new_difficulty
            # Reset Bloom cycle position when difficulty changes
            self.question_number = 0
            event = {
                "changed":   True,
                "from":      current,
                "to":        new_difficulty,
                "reason":    change_reason,
                "direction": "up" if DIFFICULTY_ORDER.index(new_difficulty) > DIFFICULTY_ORDER.index(current) else "down",
            }
            self.difficulty_history.append(event)
            print(f"[DynDiff] {change_reason}: {current} → {new_difficulty}")
            return event

        return {
            "changed":        False,
            "current":        current,
            "streak_correct": self.streak_correct,
            "streak_wrong":   self.streak_wrong,
        }


SESSION        = Session()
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
    }

def err(msg, code=400):
    return jsonify({"error": msg}), code

def get_bkt_masteries() -> dict:
    masteries = {}
    for c in SESSION.concepts:
        state = SESSION.bkt.get_mastery(c.id)
        masteries[c.id] = state.P_mastery if state else 0.0
    return masteries

def _format_timestamp(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"

def _run_pipeline(processed_input, send):
    """
    Core ML pipeline — shared by all input format endpoints.
    processed_input: ProcessedInput object from input_processor
    send: SSE event sender function
    """
    SESSION.reset()
    SESSION.lecture_text    = processed_input.text
    SESSION.source_type     = processed_input.source_type
    SESSION.source_url      = processed_input.source_url
    SESSION.processed_input = processed_input

    yield send("step", {"step": 1, "msg": "Cleaning and tokenising text..."})
    if processed_input.segments:
        chunks = TEXT_PROCESSOR.process_with_timestamps(
            processed_input.text,
            processed_input.segments,
            source_type = processed_input.source_type,
            source_url  = processed_input.source_url,
        )
    else:
        chunks = TEXT_PROCESSOR.process(processed_input.text)
    yield send("step", {"step": 1, "msg": f"✓ {len(chunks)} sentences extracted", "done": True})

    yield send("step", {"step": 2, "msg": "Segmenting into topic blocks (TextTiling)..."})
    segments = SEGMENTER.segment(chunks)
    SESSION.segments = segments
    yield send("step", {"step": 2, "msg": f"✓ {len(segments)} segments: {', '.join(s.title for s in segments)}", "done": True})

    yield send("step", {"step": 3, "msg": "Extracting concepts and definitions..."})
    concepts = EXTRACTOR.extract_all(segments)
    SESSION.concepts = concepts
    yield send("step", {"step": 3, "msg": f"✓ {len(concepts)} concepts: {', '.join(c.canonical_name for c in concepts)}", "done": True})

    if not concepts:
        yield send("error", {"msg": "No concepts found. Please provide more detailed content."})
        return

    yield send("step", {"step": 4, "msg": "Building semantic vector index (ChromaDB HNSW)..."})
    store = VectorStore()
    store.build(concepts)
    SESSION.store = store
    yield send("step", {"step": 4, "msg": f"✓ {store.encoder.n_components}-dim embeddings, {store.backend} backend", "done": True})

    yield send("step", {"step": 5, "msg": "Initialising quiz engine, evaluator, Socratic FSM, BKT..."})
    SESSION.quiz_generator = QuizGenerator(store)
    SESSION.evaluator      = AnswerEvaluator(store)
    SESSION.rag            = HierarchicalRAG(store)
    for concept in concepts:
        SESSION.bkt.initialize_concept(concept.id, concept.canonical_name)
    SESSION.loaded = True
    yield send("step", {"step": 5, "msg": "✓ All systems ready", "done": True})

    # Count concepts with timestamps
    ts_count = sum(1 for c in concepts if c.timestamp_start is not None)

    yield send("ready", {
        "title":          processed_input.title,
        "num_concepts":   len(concepts),
        "num_segments":   len(segments),
        "source_type":    processed_input.source_type,
        "has_timestamps": ts_count > 0,
        "ts_count":       ts_count,
        "duration":       processed_input.duration,
        "concepts": [
            {"id": c.id, "name": c.canonical_name, "difficulty": c.difficulty,
             "timestamp": _format_timestamp(c.timestamp_start) if c.timestamp_start else None}
            for c in concepts
        ],
        "embeddings": f"{store.encoder.n_components}-dim ({store.backend})",
    })


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/input/formats — which formats are available
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/input/formats", methods=["GET"])
def input_formats():
    return jsonify(check_availability())


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/process — plain text (SSE stream)
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/process", methods=["POST"])
def process_lecture():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return err("No text provided")
    if len(text.split()) < 30:
        return err("Text too short — need at least 30 words")

    from input_processor import ProcessedInput as PI
    pi = PI(text=text, source_type="text")

    def generate():
        def send(event, payload):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"
        yield from _run_pipeline(pi, send)

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/process/pdf — PDF file upload (SSE stream)
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/process/pdf", methods=["POST"])
def process_pdf_upload():
    if "file" not in request.files:
        return err("No file uploaded. Send as multipart/form-data with field 'file'")

    f = request.files["file"]
    if not f.filename.lower().endswith(".pdf"):
        return err("File must be a PDF")

    file_bytes = f.read()

    def generate():
        def send(event, payload):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"
        yield send("step", {"step": 0, "msg": f"Reading PDF: {f.filename}..."})
        try:
            from input_processor import process_pdf
            pi = process_pdf(file_bytes)
            yield send("step", {"step": 0, "msg": f"✓ Extracted {pi.pages} pages", "done": True})
            yield from _run_pipeline(pi, send)
        except Exception as e:
            yield send("error", {"msg": str(e)})

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/process/audio — audio file upload (SSE stream)
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/process/audio", methods=["POST"])
def process_audio_upload():
    if "file" not in request.files:
        return err("No file uploaded")

    f = request.files["file"]
    file_bytes = f.read()

    def generate():
        def send(event, payload):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"
        yield send("step", {"step": 0, "msg": f"Transcribing audio: {f.filename} (this may take a minute)..."})
        try:
            from input_processor import process_audio
            pi = process_audio(file_bytes, f.filename)
            yield send("step", {"step": 0, "msg": f"✓ Transcribed {len(pi.segments)} segments", "done": True})
            yield from _run_pipeline(pi, send)
        except Exception as e:
            yield send("error", {"msg": str(e)})

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/process/video — video file upload (SSE stream)
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/process/video", methods=["POST"])
def process_video_upload():
    if "file" not in request.files:
        return err("No file uploaded")

    f = request.files["file"]
    file_bytes = f.read()

    def generate():
        def send(event, payload):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"
        yield send("step", {"step": 0, "msg": f"Extracting audio from video: {f.filename}..."})
        try:
            from core.input_processor import process_video
            pi = process_video(file_bytes, f.filename)
            yield send("step", {"step": 0, "msg": f"✓ Transcribed {len(pi.segments)} segments", "done": True})
            yield from _run_pipeline(pi, send)
        except Exception as e:
            yield send("error", {"msg": str(e)})

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/process/youtube — YouTube URL (SSE stream)
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/process/youtube", methods=["POST"])
def process_youtube_url():
    data = request.get_json(force=True)
    url  = (data.get("url") or "").strip()
    if not url:
        return err("url is required")
    if "youtube.com" not in url and "youtu.be" not in url:
        return err("Not a valid YouTube URL")

    def generate():
        def send(event, payload):
            return f"data: {json.dumps({'event': event, **payload})}\n\n"
        yield send("step", {"step": 0, "msg": f"Fetching YouTube video: {url}..."})
        try:
            from core.input_processor import process_youtube
            pi = process_youtube(url)
            yield send("step", {"step": 0, "msg": f"✓ Ingested: {pi.title}", "done": True})
            yield from _run_pipeline(pi, send)
        except Exception as e:
            yield send("error", {"msg": str(e)})

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/quiz/start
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

    SESSION.quiz_config        = QuizConfig(difficulty=difficulty, topic_focus=topic_focus)
    SESSION.base_difficulty    = difficulty
    SESSION.question_number    = 0
    SESSION.question_map       = {}
    SESSION.socratic_sessions  = {}
    SESSION.streak_correct     = 0
    SESSION.streak_wrong       = 0
    SESSION.difficulty_history = []
    SESSION.quiz_generator.sequencer = ConceptSequencer(SESSION.store.all_concepts())

    return jsonify({
        "ok":         True,
        "difficulty": difficulty,
        "topic_focus": topic_focus,
    })


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/quiz/next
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

    tag = "🤖 Groq" if q.generated_by == "groq" else "📋 template"
    print(f"[Quiz Q{SESSION.question_number}] [{tag}] [{q.bloom_level}] [{q.question_type}] "
          f"[diff={SESSION.quiz_config.difficulty}] {q.question_text[:55]}...")

    return jsonify({
        **question_to_dict(q),
        "current_difficulty": SESSION.quiz_config.difficulty,
        "streak_correct":     SESSION.streak_correct,
        "streak_wrong":       SESSION.streak_wrong,
    })


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/quiz/answer — evaluate + BKT + dynamic difficulty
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

    # ── Dynamic difficulty update ─────────────────────────────────────────────
    diff_change = SESSION.update_difficulty(evaluation.is_correct)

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
        "difficulty": diff_change,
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

    if not question or not soc_session:
        return err("Session or Question not found", 404)

    evaluation = SESSION.evaluator.evaluate(question, response, 0)

    # 1. Correct Answer — Success
    if evaluation.is_correct:
        SESSION.bkt.update(question.concept_id, True)
        return jsonify({
            "resolved":  True,
            "prompt":    f"✓ Correct! {question.explanation}",
            "reveal":    True,
            "complete":  True,
            "state":     "RESOLVED"
        })

    # 2. Get the next AI Socratic turn
    turn, updated = SESSION.saboteur.next_turn(soc_session, question, response, evaluation)
    SESSION.socratic_sessions[q_id] = updated

    # 3. Logic for the Final Reveal
    # We reveal after 4 total turns (1 start + 3 responds)
    force_reveal = updated.turn_count >= SOCRATIC_MAX_TURNS
    complete     = SESSION.saboteur.is_session_complete(updated) or force_reveal

    # ── THE CRITICAL FIX ─────────────────────────────────────────────────────
    # If it's time to reveal, we MUST override the 'turn.prompt' with the answer
    if force_reveal:
        display_text = f"The answer is: **{question.correct_answer}**. \n\n{question.explanation}"
        
        # Add timestamp if it's a video/audio source
        indexed = SESSION.store.get_by_id(question.concept_id)
        if indexed and indexed.timestamp_start is not None:
            ts = _format_timestamp(indexed.timestamp_start)
            display_text += f"\n\n📍 *Review this at {ts} in the source.*"
    else:
        # Otherwise, just show the AI's hint/analogy
        display_text = turn.prompt
    # ──────────────────────────────────────────────────────────────────────────

    return jsonify({
        "resolved":   False,
        "state":      turn.state.name,
        "prompt":     display_text, # We send the display_text we just built
        "reveal":     force_reveal,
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
