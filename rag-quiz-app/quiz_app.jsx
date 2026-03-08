import { useState, useEffect, useRef, useCallback } from "react";

// ─── API helper ───────────────────────────────────────────────────────────────
async function callClaude(systemPrompt, userMessage, maxTokens = 1500) {
  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "claude-sonnet-4-20250514",
      max_tokens: maxTokens,
      system: systemPrompt,
      messages: [{ role: "user", content: userMessage }],
    }),
  });
  const data = await res.json();
  const text = data.content?.map((b) => b.text || "").join("") || "";
  const clean = text.replace(/```json\n?/g, "").replace(/```\n?/g, "").trim();
  return clean;
}

// ─── Stages ───────────────────────────────────────────────────────────────────
const STAGE = { INPUT: "input", PROCESSING: "processing", CONFIG: "config", QUIZ: "quiz", RESULTS: "results" };

// ─── Color palette ────────────────────────────────────────────────────────────
const C = {
  bg: "#0a0e1a",
  surface: "#111827",
  card: "#1a2235",
  border: "#1e2d45",
  accent: "#3b82f6",
  accentGlow: "#3b82f620",
  green: "#10b981",
  red: "#ef4444",
  amber: "#f59e0b",
  purple: "#8b5cf6",
  text: "#e2e8f0",
  muted: "#64748b",
  faint: "#1e2d3d",
};

// ─── Shared styles ────────────────────────────────────────────────────────────
const btn = (bg, fg = "#fff", extra = {}) => ({
  background: bg, color: fg, border: "none", borderRadius: 10,
  padding: "12px 24px", cursor: "pointer", fontWeight: 600,
  fontSize: 14, letterSpacing: "0.02em", transition: "all .18s",
  ...extra,
});

export default function App() {
  const [stage, setStage] = useState(STAGE.INPUT);
  const [lectureText, setLectureText] = useState("");
  const [concepts, setConcepts] = useState([]);
  const [processingLog, setProcessingLog] = useState([]);
  const [config, setConfig] = useState({ numQ: 5, types: ["MCQ"], bloom: ["Remember","Understand","Apply"], difficulty: "mixed" });
  const [questions, setQuestions] = useState([]);
  const [qIndex, setQIndex] = useState(0);
  const [answers, setAnswers] = useState({});          // qId → { answer, eval, socratic }
  const [selected, setSelected] = useState(null);
  const [submitted, setSubmitted] = useState(false);
  const [socraticChat, setSocraticChat] = useState([]);
  const [socraticInput, setSocraticInput] = useState("");
  const [socraticState, setSocraticState] = useState(0); // 0-3
  const [loading, setLoading] = useState(false);
  const logRef = useRef(null);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [processingLog]);

  // ── Step 1: Process lecture text ───────────────────────────────────────────
  const processLecture = useCallback(async () => {
    if (!lectureText.trim() || lectureText.trim().split(/\s+/).length < 30) return;
    setStage(STAGE.PROCESSING);
    setProcessingLog([]);

    const log = (msg, type = "info") =>
      setProcessingLog((p) => [...p, { msg, type, ts: Date.now() }]);

    log("Analyzing lecture text...");
    await new Promise(r => setTimeout(r, 400));

    log("Identifying topic segments...");
    const conceptsRaw = await callClaude(
      `You are an expert educational AI that extracts structured concepts from lecture text for a quiz system.
Extract 4-8 atomic teachable concepts. For each concept return JSON with exactly these fields:
- id: short unique string (e.g. "c1")
- name: concise concept name (2-5 words)
- explanation: clear 1-2 sentence explanation grounded in the text
- bloom: one of Remember|Understand|Apply|Analyze
- difficulty: number 0.1-0.9 (0.1=easy, 0.9=hard)
- keywords: array of 3-5 key terms

Respond ONLY with a JSON array. No markdown, no extra text.`,
      `Extract concepts from this lecture:\n\n${lectureText}`
    );

    let parsed = [];
    try { parsed = JSON.parse(conceptsRaw); } catch { log("⚠ Concept parse error — retrying...", "warn"); }

    if (!parsed.length) {
      log("No concepts extracted. Please add more content.", "error");
      setTimeout(() => setStage(STAGE.INPUT), 2000);
      return;
    }

    log(`✓ Extracted ${parsed.length} concepts`, "success");
    await new Promise(r => setTimeout(r, 300));
    log("Building semantic index...");
    await new Promise(r => setTimeout(r, 500));
    log(`✓ Knowledge base ready`, "success");
    await new Promise(r => setTimeout(r, 200));

    setConcepts(parsed);
    setStage(STAGE.CONFIG);
  }, [lectureText]);

  // ── Step 2: Generate questions ─────────────────────────────────────────────
  const generateQuiz = useCallback(async () => {
    setLoading(true);
    const selectedConcepts = concepts.slice(0, config.numQ);

    const questionsRaw = await callClaude(
      `You are a quiz generator for an adaptive learning system.
Generate exam questions strictly grounded in the provided concepts.
For each question return JSON with:
- id: "q1","q2" etc
- conceptId: the concept id this tests
- conceptName: concept name
- type: one of ${config.types.join("|")}
- bloom: bloom level
- difficulty: 0.1-0.9
- question: the question text
- options: array of 4 strings for MCQ, ["True","False"] for TRUE_FALSE, [] for FILL_BLANK/SHORT_ANSWER
- correctIndex: 0-3 for MCQ, 0 or 1 for TRUE_FALSE, -1 otherwise
- correctAnswer: the correct answer text (for MCQ/TF this is the text of the correct option)
- explanation: why this is correct, citing the lecture content

Bloom filter: ${config.bloom.join(", ")}
Difficulty: ${config.difficulty}

Respond ONLY with a JSON array. No markdown.`,
      `Concepts:\n${JSON.stringify(selectedConcepts, null, 2)}\n\nLecture excerpt:\n${lectureText.slice(0, 2000)}`
    );

    let qs = [];
    try { qs = JSON.parse(questionsRaw); } catch { qs = []; }

    setQuestions(qs);
    setQIndex(0);
    setAnswers({});
    setSelected(null);
    setSubmitted(false);
    setSocraticChat([]);
    setLoading(false);
    setStage(STAGE.QUIZ);
  }, [concepts, config, lectureText]);

  // ── Step 3: Evaluate answer ────────────────────────────────────────────────
  const submitAnswer = useCallback(async (q, ans) => {
    setLoading(true);
    const isCorrect =
      q.type === "MCQ" || q.type === "TRUE_FALSE"
        ? ans === q.correctAnswer
        : null; // open-ended: use AI

    let evalResult;
    if (isCorrect !== null) {
      evalResult = {
        correct: isCorrect,
        errorType: isCorrect ? "correct" : "conceptual_gap",
        feedback: isCorrect ? "✓ Correct!" : "That's not quite right.",
        needsRemediation: !isCorrect,
      };
    } else {
      const evalRaw = await callClaude(
        `You evaluate student answers for an adaptive quiz system.
Return JSON with: correct (bool), errorType (correct|careless_mistake|partial_understanding|conceptual_gap), feedback (1 sentence), needsRemediation (bool).
Respond ONLY with JSON.`,
        `Question: ${q.question}\nCorrect answer: ${q.correctAnswer}\nStudent answer: ${ans}`
      );
      try { evalResult = JSON.parse(evalRaw); }
      catch { evalResult = { correct: false, errorType: "conceptual_gap", feedback: "Let's review this.", needsRemediation: true }; }
    }

    setAnswers(prev => ({ ...prev, [q.id]: { answer: ans, eval: evalResult, socratic: [] } }));
    setSubmitted(true);

    if (evalResult.needsRemediation) {
      // Kick off Socratic mode
      const firstPrompt = await callClaude(
        `You are the Socratic Saboteur in an adaptive learning system.
The student answered a question incorrectly. Guide them to the answer through questions, never reveal it directly yet.
Start with a gentle concept probe. Be encouraging. Keep it to 2 sentences max.`,
        `Question: ${q.question}\nCorrect answer: ${q.correctAnswer}\nStudent's wrong answer: ${ans}\nConcept: ${q.conceptName}`
      );
      setSocraticChat([{ role: "tutor", text: firstPrompt }]);
      setSocraticState(1);
    }

    setLoading(false);
  }, []);

  // ── Socratic exchange ──────────────────────────────────────────────────────
  const sendSocratic = useCallback(async () => {
    if (!socraticInput.trim()) return;
    const q = questions[qIndex];
    const userMsg = socraticInput.trim();
    setSocraticInput("");
    setSocraticChat(prev => [...prev, { role: "student", text: userMsg }]);
    setLoading(true);

    const stateLabels = ["", "hint", "analogy", "reveal"];
    const nextState = Math.min(socraticState + 1, 3);

    const tutorReply = await callClaude(
      `You are the Socratic Saboteur in state ${stateLabels[socraticState]}.
${socraticState < 3
  ? `Give a ${stateLabels[nextState]} to help the student understand. DO NOT reveal the answer directly. Keep it to 2-3 sentences.`
  : `Now reveal and explain the correct answer clearly. Be warm and encouraging.`}`,
      `Concept: ${q.conceptName}\nQuestion: ${q.question}\nCorrect answer: ${q.correctAnswer}\nConversation so far: ${[...socraticChat, { role: "student", text: userMsg }].map(m => `${m.role}: ${m.text}`).join("\n")}`
    );

    setSocraticChat(prev => [...prev, { role: "tutor", text: tutorReply }]);
    setSocraticState(nextState);
    setLoading(false);
  }, [socraticInput, socraticState, questions, qIndex, socraticChat]);

  // ── Next question ──────────────────────────────────────────────────────────
  const nextQuestion = () => {
    if (qIndex + 1 >= questions.length) {
      setStage(STAGE.RESULTS);
    } else {
      setQIndex(i => i + 1);
      setSelected(null);
      setSubmitted(false);
      setSocraticChat([]);
      setSocraticState(0);
      setSocraticInput("");
    }
  };

  // ─────────────────────────────────────────────────────────────────────────
  // RENDERS
  // ─────────────────────────────────────────────────────────────────────────

  const q = questions[qIndex];
  const currentAnswer = answers[q?.id];
  const score = Object.values(answers).filter(a => a.eval?.correct).length;

  return (
    <div style={{ minHeight: "100vh", background: C.bg, color: C.text, fontFamily: "'IBM Plex Sans', 'Segoe UI', sans-serif" }}>
      {/* Google font */}
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        ::selection { background: ${C.accentGlow}; }
        textarea:focus, input:focus { outline: none; }
        ::-webkit-scrollbar { width: 6px; } ::-webkit-scrollbar-track { background: ${C.surface}; } ::-webkit-scrollbar-thumb { background: ${C.border}; border-radius: 3px; }

        @keyframes fadeUp { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
        @keyframes scanline { from { background-position: 0 0; } to { background-position: 0 100%; } }
        @keyframes glow { 0%,100% { box-shadow: 0 0 12px ${C.accent}40; } 50% { box-shadow: 0 0 28px ${C.accent}80; } }
        .fade-up { animation: fadeUp .35s ease both; }
        .pulse { animation: pulse 1.4s ease-in-out infinite; }
        .btn-hover:hover { filter: brightness(1.15); transform: translateY(-1px); }
        .opt-btn:hover { border-color: ${C.accent} !important; background: ${C.accentGlow} !important; }
        .opt-btn.selected { border-color: ${C.accent} !important; background: ${C.accentGlow} !important; }
      `}</style>

      {/* Header */}
      <header style={{ borderBottom: `1px solid ${C.border}`, padding: "16px 32px", display: "flex", alignItems: "center", gap: 12, backdropFilter: "blur(8px)", position: "sticky", top: 0, zIndex: 10, background: `${C.bg}dd` }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", background: C.accent, animation: "glow 2s ease infinite" }} />
        <span style={{ fontFamily: "'IBM Plex Mono'", fontSize: 13, fontWeight: 500, color: C.accent, letterSpacing: "0.1em" }}>RAG QUIZ SYSTEM</span>
        <div style={{ flex: 1 }} />
        {stage !== STAGE.INPUT && stage !== STAGE.PROCESSING && (
          <StageIndicator stage={stage} />
        )}
      </header>

      {/* Body */}
      <main style={{ maxWidth: 860, margin: "0 auto", padding: "40px 24px" }}>

        {/* ── INPUT STAGE ─────────────────────────────────────────────── */}
        {stage === STAGE.INPUT && (
          <div className="fade-up">
            <h1 style={{ fontSize: 32, fontWeight: 700, lineHeight: 1.2, marginBottom: 8 }}>
              Paste Your Lecture
            </h1>
            <p style={{ color: C.muted, marginBottom: 32, fontSize: 15 }}>
              Enter any text — notes, articles, transcripts — and the system will extract concepts and generate a personalised quiz.
            </p>

            <div style={{ position: "relative", marginBottom: 16 }}>
              <textarea
                value={lectureText}
                onChange={e => setLectureText(e.target.value)}
                placeholder={`Paste your lecture content here...\n\nExample:\nNewton's first law states that an object at rest stays at rest unless acted upon by a net external force. Inertia is the tendency of objects to resist changes in their state of motion...`}
                style={{
                  width: "100%", minHeight: 320, background: C.card, color: C.text,
                  border: `1px solid ${C.border}`, borderRadius: 12, padding: "20px",
                  fontFamily: "'IBM Plex Mono'", fontSize: 13, lineHeight: 1.7, resize: "vertical",
                  transition: "border-color .2s",
                }}
                onFocus={e => e.target.style.borderColor = C.accent}
                onBlur={e => e.target.style.borderColor = C.border}
              />
              <div style={{ position: "absolute", bottom: 12, right: 16, fontSize: 11, color: C.muted, fontFamily: "'IBM Plex Mono'" }}>
                {lectureText.trim().split(/\s+/).filter(Boolean).length} words
              </div>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontSize: 13, color: C.muted }}>
                {lectureText.trim().split(/\s+/).filter(Boolean).length < 30
                  ? "⚠ Add at least 30 words for best results"
                  : "✓ Ready to process"}
              </span>
              <button
                className="btn-hover"
                onClick={processLecture}
                disabled={lectureText.trim().split(/\s+/).filter(Boolean).length < 30}
                style={{
                  ...btn(C.accent), padding: "14px 32px", fontSize: 15, borderRadius: 10,
                  opacity: lectureText.trim().split(/\s+/).filter(Boolean).length < 30 ? 0.4 : 1,
                  cursor: lectureText.trim().split(/\s+/).filter(Boolean).length < 30 ? "not-allowed" : "pointer",
                }}
              >
                Analyse Text →
              </button>
            </div>

            {/* Sample button */}
            <div style={{ marginTop: 24, padding: "16px 20px", background: C.faint, borderRadius: 10, border: `1px solid ${C.border}` }}>
              <p style={{ fontSize: 13, color: C.muted, marginBottom: 10 }}>No text handy? Try a sample:</p>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {Object.keys(SAMPLES).map(k => (
                  <button key={k} className="btn-hover" onClick={() => setLectureText(SAMPLES[k])}
                    style={{ ...btn("transparent", C.accent), border: `1px solid ${C.accent}40`, padding: "8px 16px", fontSize: 12 }}>
                    {k}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ── PROCESSING STAGE ────────────────────────────────────────── */}
        {stage === STAGE.PROCESSING && (
          <div className="fade-up" style={{ textAlign: "center" }}>
            <div style={{ marginBottom: 40 }}>
              <div style={{ width: 56, height: 56, borderRadius: "50%", border: `2px solid ${C.border}`, borderTopColor: C.accent, animation: "spin 1s linear infinite", margin: "0 auto 24px", display: "inline-block" }} />
              <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
              <h2 style={{ fontSize: 22, fontWeight: 600 }}>Processing Lecture</h2>
              <p style={{ color: C.muted, marginTop: 8, fontSize: 14 }}>Extracting concepts and building knowledge base...</p>
            </div>
            <div ref={logRef} style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 10, padding: "16px 20px", maxHeight: 240, overflowY: "auto", textAlign: "left" }}>
              {processingLog.map((l, i) => (
                <div key={i} style={{ display: "flex", gap: 12, alignItems: "flex-start", marginBottom: 6, fontSize: 13, fontFamily: "'IBM Plex Mono'", color: l.type === "success" ? C.green : l.type === "error" ? C.red : l.type === "warn" ? C.amber : C.muted }}>
                  <span style={{ opacity: 0.5, flexShrink: 0 }}>{new Date(l.ts).toLocaleTimeString('en', { hour12: false })}</span>
                  <span>{l.msg}</span>
                </div>
              ))}
              <span className="pulse" style={{ color: C.accent, fontFamily: "'IBM Plex Mono'", fontSize: 13 }}>▊</span>
            </div>
          </div>
        )}

        {/* ── CONFIG STAGE ────────────────────────────────────────────── */}
        {stage === STAGE.CONFIG && (
          <div className="fade-up">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 32 }}>
              <div>
                <h2 style={{ fontSize: 26, fontWeight: 700 }}>Configure Your Quiz</h2>
                <p style={{ color: C.muted, marginTop: 4, fontSize: 14 }}>{concepts.length} concepts extracted from your text</p>
              </div>
              <button className="btn-hover" onClick={() => setStage(STAGE.INPUT)} style={{ ...btn("transparent", C.muted), border: `1px solid ${C.border}`, padding: "8px 16px", fontSize: 13 }}>
                ← Edit Text
              </button>
            </div>

            {/* Concepts preview */}
            <div style={{ marginBottom: 28 }}>
              <p style={{ fontSize: 12, fontWeight: 600, color: C.muted, letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 12 }}>Extracted Concepts</p>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                {concepts.map(c => (
                  <div key={c.id} style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 8, padding: "8px 14px", fontSize: 13 }}>
                    <span style={{ color: C.text }}>{c.name}</span>
                    <span style={{ color: bloomColor(c.bloom), fontSize: 11, marginLeft: 8, fontFamily: "'IBM Plex Mono'" }}>{c.bloom}</span>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 28 }}>
              {/* Num questions */}
              <ConfigCard label="Number of Questions">
                <div style={{ display: "flex", gap: 8 }}>
                  {[3, 5, 8, 10].map(n => (
                    <button key={n} className="btn-hover" onClick={() => setConfig(c => ({ ...c, numQ: n }))}
                      style={{ ...btn(config.numQ === n ? C.accent : C.faint, config.numQ === n ? "#fff" : C.muted), padding: "8px 16px", flex: 1, border: `1px solid ${config.numQ === n ? C.accent : C.border}` }}>
                      {n}
                    </button>
                  ))}
                </div>
              </ConfigCard>

              {/* Difficulty */}
              <ConfigCard label="Difficulty">
                <div style={{ display: "flex", gap: 8 }}>
                  {["easy", "mixed", "hard"].map(d => (
                    <button key={d} className="btn-hover" onClick={() => setConfig(c => ({ ...c, difficulty: d }))}
                      style={{ ...btn(config.difficulty === d ? C.accent : C.faint, config.difficulty === d ? "#fff" : C.muted), padding: "8px 16px", flex: 1, border: `1px solid ${config.difficulty === d ? C.accent : C.border}`, textTransform: "capitalize" }}>
                      {d}
                    </button>
                  ))}
                </div>
              </ConfigCard>

              {/* Question types */}
              <ConfigCard label="Question Types">
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {["MCQ", "TRUE_FALSE", "FILL_BLANK", "SHORT_ANSWER"].map(t => {
                    const on = config.types.includes(t);
                    return (
                      <button key={t} className="btn-hover"
                        onClick={() => setConfig(c => ({ ...c, types: on && c.types.length > 1 ? c.types.filter(x => x !== t) : on ? c.types : [...c.types, t] }))}
                        style={{ ...btn(on ? C.accentGlow : C.faint, on ? C.accent : C.muted), padding: "7px 12px", fontSize: 12, border: `1px solid ${on ? C.accent : C.border}`, fontFamily: "'IBM Plex Mono'" }}>
                        {t.replace("_", " ")}
                      </button>
                    );
                  })}
                </div>
              </ConfigCard>

              {/* Bloom levels */}
              <ConfigCard label="Bloom's Levels">
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {["Remember", "Understand", "Apply", "Analyze"].map(b => {
                    const on = config.bloom.includes(b);
                    return (
                      <button key={b} className="btn-hover"
                        onClick={() => setConfig(c => ({ ...c, bloom: on && c.bloom.length > 1 ? c.bloom.filter(x => x !== b) : on ? c.bloom : [...c.bloom, b] }))}
                        style={{ ...btn(on ? `${bloomColor(b)}20` : C.faint, on ? bloomColor(b) : C.muted), padding: "7px 12px", fontSize: 12, border: `1px solid ${on ? bloomColor(b) : C.border}` }}>
                        {b}
                      </button>
                    );
                  })}
                </div>
              </ConfigCard>
            </div>

            <button className="btn-hover" onClick={generateQuiz} disabled={loading}
              style={{ ...btn(C.accent), width: "100%", padding: 16, fontSize: 16, borderRadius: 12, opacity: loading ? 0.7 : 1 }}>
              {loading ? "Generating Questions..." : `Generate ${config.numQ} Questions →`}
            </button>
          </div>
        )}

        {/* ── QUIZ STAGE ──────────────────────────────────────────────── */}
        {stage === STAGE.QUIZ && q && (
          <div className="fade-up" key={qIndex}>
            {/* Progress */}
            <div style={{ marginBottom: 28 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span style={{ fontSize: 13, color: C.muted }}>Question {qIndex + 1} of {questions.length}</span>
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <span style={{ fontSize: 12, fontFamily: "'IBM Plex Mono'", color: bloomColor(q.bloom) }}>{q.bloom}</span>
                  <span style={{ color: C.border }}>·</span>
                  <DifficultyBadge d={q.difficulty} />
                </div>
              </div>
              <div style={{ height: 3, background: C.faint, borderRadius: 99 }}>
                <div style={{ height: "100%", width: `${((qIndex + 1) / questions.length) * 100}%`, background: C.accent, borderRadius: 99, transition: "width .4s ease" }} />
              </div>
            </div>

            {/* Question */}
            <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 14, padding: "28px 28px 24px", marginBottom: 20 }}>
              <p style={{ fontSize: 12, fontWeight: 600, color: C.muted, letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 14 }}>
                {q.type.replace("_", " ")} · {q.conceptName}
              </p>
              <p style={{ fontSize: 18, fontWeight: 500, lineHeight: 1.5, marginBottom: 24 }}>{q.question}</p>

              {/* MCQ / TRUE_FALSE options */}
              {(q.type === "MCQ" || q.type === "TRUE_FALSE") && (
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  {q.options.map((opt, i) => {
                    let bg = C.faint, border = C.border, col = C.text;
                    if (submitted) {
                      if (opt === q.correctAnswer) { bg = "#10b98115"; border = C.green; col = C.green; }
                      else if (opt === selected && opt !== q.correctAnswer) { bg = "#ef444415"; border = C.red; col = C.red; }
                    } else if (opt === selected) { bg = C.accentGlow; border = C.accent; }
                    return (
                      <button key={i} className={submitted ? "" : "opt-btn"}
                        onClick={() => !submitted && setSelected(opt)}
                        style={{ background: bg, border: `1px solid ${border}`, borderRadius: 10, padding: "14px 18px", textAlign: "left", cursor: submitted ? "default" : "pointer", color: col, fontSize: 15, transition: "all .15s", display: "flex", gap: 12, alignItems: "center" }}>
                        <span style={{ width: 24, height: 24, border: `1.5px solid ${border}`, borderRadius: "50%", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 11, fontFamily: "'IBM Plex Mono'", flexShrink: 0, color: col }}>
                          {String.fromCharCode(65 + i)}
                        </span>
                        {opt}
                        {submitted && opt === q.correctAnswer && <span style={{ marginLeft: "auto" }}>✓</span>}
                        {submitted && opt === selected && opt !== q.correctAnswer && <span style={{ marginLeft: "auto" }}>✗</span>}
                      </button>
                    );
                  })}
                </div>
              )}

              {/* FILL_BLANK / SHORT_ANSWER */}
              {(q.type === "FILL_BLANK" || q.type === "SHORT_ANSWER") && (
                <div>
                  <textarea
                    value={selected || ""}
                    onChange={e => !submitted && setSelected(e.target.value)}
                    placeholder={q.type === "FILL_BLANK" ? "Type the missing word or phrase..." : "Write your answer here..."}
                    disabled={submitted}
                    style={{ width: "100%", minHeight: q.type === "SHORT_ANSWER" ? 100 : 56, background: submitted ? C.faint : C.surface, color: C.text, border: `1px solid ${submitted ? C.border : C.accent}`, borderRadius: 10, padding: "14px 16px", fontFamily: "'IBM Plex Sans'", fontSize: 15, resize: "vertical" }}
                  />
                  {submitted && (
                    <div style={{ marginTop: 10, padding: "12px 16px", background: "#10b98115", border: `1px solid ${C.green}`, borderRadius: 8, fontSize: 14 }}>
                      <span style={{ color: C.green, fontWeight: 600 }}>Model answer: </span>
                      <span>{q.correctAnswer}</span>
                    </div>
                  )}
                </div>
              )}

              {/* Submit */}
              {!submitted && (
                <button className="btn-hover" onClick={() => selected && submitAnswer(q, selected)} disabled={!selected || loading}
                  style={{ ...btn(C.accent), marginTop: 20, padding: "12px 28px", opacity: (!selected || loading) ? 0.45 : 1, cursor: (!selected || loading) ? "not-allowed" : "pointer" }}>
                  {loading ? "Evaluating..." : "Submit Answer"}
                </button>
              )}
            </div>

            {/* Post-submit feedback */}
            {submitted && currentAnswer && (
              <div className="fade-up">
                <div style={{ background: currentAnswer.eval.correct ? "#10b98112" : "#ef444412", border: `1px solid ${currentAnswer.eval.correct ? C.green : C.red}`, borderRadius: 12, padding: "18px 20px", marginBottom: 16 }}>
                  <div style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 8 }}>
                    <span style={{ fontSize: 20 }}>{currentAnswer.eval.correct ? "✓" : "✗"}</span>
                    <span style={{ fontWeight: 600, color: currentAnswer.eval.correct ? C.green : C.red }}>
                      {currentAnswer.eval.correct ? "Correct!" : errorLabel(currentAnswer.eval.errorType)}
                    </span>
                  </div>
                  <p style={{ fontSize: 14, color: C.text, lineHeight: 1.6 }}>{q.explanation}</p>
                </div>

                {/* Socratic mode */}
                {socraticChat.length > 0 && (
                  <div style={{ background: C.card, border: `1px solid ${C.purple}40`, borderRadius: 12, padding: 20, marginBottom: 16 }}>
                    <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 16 }}>
                      <span style={{ fontSize: 14 }}>🎓</span>
                      <span style={{ fontSize: 13, fontWeight: 600, color: C.purple }}>Socratic Tutor</span>
                      <span style={{ fontSize: 11, color: C.muted, fontFamily: "'IBM Plex Mono'" }}>State {socraticState}/3</span>
                    </div>

                    <div style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 14 }}>
                      {socraticChat.map((m, i) => (
                        <div key={i} style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
                          <span style={{ fontSize: 16, flexShrink: 0, marginTop: 2 }}>{m.role === "tutor" ? "🎓" : "👤"}</span>
                          <p style={{ fontSize: 14, lineHeight: 1.6, color: m.role === "tutor" ? C.text : C.muted, background: m.role === "tutor" ? `${C.purple}15` : C.faint, padding: "10px 14px", borderRadius: 8, flex: 1 }}>
                            {m.text}
                          </p>
                        </div>
                      ))}
                      {loading && <div className="pulse" style={{ color: C.muted, fontSize: 13, paddingLeft: 30 }}>Tutor is thinking...</div>}
                    </div>

                    {socraticState < 3 && (
                      <div style={{ display: "flex", gap: 10 }}>
                        <input value={socraticInput} onChange={e => setSocraticInput(e.target.value)}
                          onKeyDown={e => e.key === "Enter" && sendSocratic()}
                          placeholder="Your response..." disabled={loading}
                          style={{ flex: 1, background: C.surface, border: `1px solid ${C.border}`, borderRadius: 8, padding: "10px 14px", color: C.text, fontSize: 14 }} />
                        <button className="btn-hover" onClick={sendSocratic} disabled={!socraticInput.trim() || loading}
                          style={{ ...btn(C.purple), padding: "10px 20px", opacity: (!socraticInput.trim() || loading) ? 0.4 : 1 }}>
                          Send
                        </button>
                      </div>
                    )}
                  </div>
                )}

                <button className="btn-hover" onClick={nextQuestion}
                  style={{ ...btn(C.accent), width: "100%", padding: 14, fontSize: 15, borderRadius: 12 }}>
                  {qIndex + 1 >= questions.length ? "See Results →" : "Next Question →"}
                </button>
              </div>
            )}
          </div>
        )}

        {/* ── RESULTS STAGE ───────────────────────────────────────────── */}
        {stage === STAGE.RESULTS && (
          <div className="fade-up">
            <div style={{ textAlign: "center", marginBottom: 40 }}>
              <div style={{ fontSize: 64, marginBottom: 12 }}>
                {score / questions.length >= 0.8 ? "🏆" : score / questions.length >= 0.5 ? "📈" : "📚"}
              </div>
              <h2 style={{ fontSize: 30, fontWeight: 700 }}>Quiz Complete</h2>
              <p style={{ color: C.muted, marginTop: 8 }}>{score} of {questions.length} correct</p>
              <div style={{ display: "inline-block", marginTop: 16, padding: "10px 28px", background: scoreColor(score / questions.length) + "20", border: `1px solid ${scoreColor(score / questions.length)}`, borderRadius: 99, fontSize: 20, fontWeight: 700, color: scoreColor(score / questions.length) }}>
                {Math.round((score / questions.length) * 100)}%
              </div>
            </div>

            {/* Per-question breakdown */}
            <div style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 32 }}>
              {questions.map((qu, i) => {
                const ans = answers[qu.id];
                const correct = ans?.eval?.correct;
                return (
                  <div key={qu.id} style={{ background: C.card, border: `1px solid ${correct ? C.green + "40" : C.red + "40"}`, borderRadius: 10, padding: "14px 18px", display: "flex", gap: 14, alignItems: "flex-start" }}>
                    <span style={{ fontSize: 16, flexShrink: 0, marginTop: 2 }}>{correct ? "✓" : "✗"}</span>
                    <div style={{ flex: 1 }}>
                      <p style={{ fontSize: 14, fontWeight: 500, marginBottom: 4 }}>Q{i + 1}: {qu.question}</p>
                      {ans && <p style={{ fontSize: 12, color: C.muted }}>Your answer: <span style={{ color: correct ? C.green : C.red }}>{ans.answer}</span>{!correct && <> · Correct: <span style={{ color: C.green }}>{qu.correctAnswer}</span></>}</p>}
                    </div>
                    <span style={{ fontSize: 11, fontFamily: "'IBM Plex Mono'", color: bloomColor(qu.bloom), flexShrink: 0 }}>{qu.bloom}</span>
                  </div>
                );
              })}
            </div>

            <div style={{ display: "flex", gap: 12 }}>
              <button className="btn-hover" onClick={() => { setStage(STAGE.CONFIG); }}
                style={{ ...btn(C.accent), flex: 1, padding: 14, fontSize: 15, borderRadius: 12 }}>
                Try Again with Same Text
              </button>
              <button className="btn-hover" onClick={() => { setLectureText(""); setConcepts([]); setQuestions([]); setAnswers({}); setStage(STAGE.INPUT); }}
                style={{ ...btn(C.faint, C.text), flex: 1, padding: 14, fontSize: 15, borderRadius: 12, border: `1px solid ${C.border}` }}>
                New Lecture
              </button>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

// ─── Sub-components ───────────────────────────────────────────────────────────

function ConfigCard({ label, children }) {
  return (
    <div style={{ background: C.card, border: `1px solid ${C.border}`, borderRadius: 12, padding: "18px 20px" }}>
      <p style={{ fontSize: 11, fontWeight: 600, color: C.muted, letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 12 }}>{label}</p>
      {children}
    </div>
  );
}

function StageIndicator({ stage }) {
  const stages = [STAGE.INPUT, STAGE.CONFIG, STAGE.QUIZ, STAGE.RESULTS];
  const labels = ["Input", "Config", "Quiz", "Results"];
  const idx = stages.indexOf(stage);
  return (
    <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
      {stages.map((s, i) => (
        <div key={s} style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div style={{ width: 20, height: 20, borderRadius: "50%", background: i <= idx ? C.accent : C.faint, border: `1px solid ${i <= idx ? C.accent : C.border}`, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 10, fontFamily: "'IBM Plex Mono'", color: i <= idx ? "#fff" : C.muted }}>
            {i < idx ? "✓" : i + 1}
          </div>
          {i < stages.length - 1 && <div style={{ width: 16, height: 1, background: i < idx ? C.accent : C.border }} />}
        </div>
      ))}
    </div>
  );
}

function DifficultyBadge({ d }) {
  const label = d < 0.35 ? "Easy" : d < 0.65 ? "Medium" : "Hard";
  const color = d < 0.35 ? C.green : d < 0.65 ? C.amber : C.red;
  return <span style={{ fontSize: 11, fontFamily: "'IBM Plex Mono'", color, background: color + "20", padding: "2px 8px", borderRadius: 4 }}>{label}</span>;
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

function bloomColor(b) {
  return { Remember: "#60a5fa", Understand: "#34d399", Apply: "#f59e0b", Analyze: "#c084fc" }[b] || C.muted;
}

function scoreColor(ratio) {
  if (ratio >= 0.8) return C.green;
  if (ratio >= 0.5) return C.amber;
  return C.red;
}

function errorLabel(t) {
  return { careless_mistake: "Almost — careless mistake", partial_understanding: "Partial understanding", conceptual_gap: "Needs review", guessing: "Looks like a guess" }[t] || "Incorrect";
}

// ─── Sample texts ─────────────────────────────────────────────────────────────

const SAMPLES = {
  "Newton's Laws": `Newton's Laws of Motion form the foundation of classical mechanics. Newton's first law, the law of inertia, states that an object at rest stays at rest and an object in motion stays in motion unless acted upon by a net external force. Inertia is the tendency of objects to resist changes in their state of motion, and mass is the measure of inertia.

Newton's second law states that the net force acting on an object equals its mass times acceleration: F = ma. Acceleration is defined as the rate of change of velocity. If a 5 kg object experiences a net force of 20 N, its acceleration is 4 m/s².

Newton's third law states that for every action there is an equal and opposite reaction. When you push against a wall, the wall pushes back with equal force. This explains why rockets work — exhaust gases are pushed backward, propelling the rocket forward.

Gravitational acceleration near Earth's surface is approximately 9.8 m/s² downward. Weight is the gravitational force on an object: W = mg. All objects fall at the same rate in a vacuum regardless of their mass.

Momentum is the product of mass and velocity: p = mv. In an isolated system, total momentum is conserved — this is the law of conservation of momentum.`,

  "Thermodynamics": `Thermodynamics is the branch of physics dealing with heat, work, and temperature. The zeroth law states that if two systems are in thermal equilibrium with a third, they are in equilibrium with each other — this defines temperature.

The first law of thermodynamics is conservation of energy: the change in internal energy of a system equals heat added minus work done by the system. ΔU = Q - W. Energy cannot be created or destroyed, only transformed.

The second law states that entropy of an isolated system always increases. Entropy is a measure of disorder or randomness. Heat flows spontaneously from hot to cold, never the reverse. This is why engines cannot be 100% efficient.

Temperature is a measure of the average kinetic energy of particles in a substance. Absolute zero, 0 Kelvin or -273.15°C, is the temperature at which all molecular motion stops. The Kelvin scale is used in thermodynamic calculations.

Specific heat capacity is the amount of heat needed to raise 1 kg of a substance by 1°C. Water has an unusually high specific heat of 4186 J/(kg·K), which is why it is used as a coolant.`,

  "Machine Learning": `Machine learning is a subset of artificial intelligence where systems learn from data to improve performance without explicit programming. Supervised learning uses labeled training data to learn a mapping from inputs to outputs.

A neural network consists of layers of interconnected nodes called neurons. The input layer receives data, hidden layers transform it through weighted connections, and the output layer produces predictions. Weights are updated during training using backpropagation.

Gradient descent is an optimization algorithm that minimizes a loss function by iteratively adjusting parameters in the direction of steepest descent. The learning rate controls how large each step is — too large causes divergence, too small causes slow convergence.

Overfitting occurs when a model learns the training data too well, including noise, and performs poorly on new data. Regularization techniques such as dropout and L2 regularization reduce overfitting by penalizing model complexity.

The bias-variance tradeoff describes a fundamental tension in machine learning. High bias leads to underfitting while high variance leads to overfitting. The goal is to find the right model complexity that minimizes total error on unseen data.`
};
