import { useState, useEffect, useRef, useCallback } from "react";

const API = "http://localhost:5000/api";

// ── API helpers ───────────────────────────────────────────────────────────────
async function post(path, body = {}) {
  const r = await fetch(`${API}${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.error || r.statusText); }
  return r.json();
}
async function get(path) {
  const r = await fetch(`${API}${path}`);
  if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.error || r.statusText); }
  return r.json();
}

// SSE stream — works for all input format endpoints
function streamEndpoint(url, body, onEvent, isFormData = false) {
  return new Promise((resolve, reject) => {
    const opts = isFormData
      ? { method: "POST", body }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };

    fetch(url, opts).then(async (res) => {
      if (!res.ok) {
        const e = await res.json().catch(() => ({}));
        reject(new Error(e.error || res.statusText)); return;
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n"); buf = lines.pop();
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          try {
            const p = JSON.parse(line.slice(6));
            onEvent(p);
            if (p.event === "ready") resolve(p);
            if (p.event === "error") reject(new Error(p.msg));
          } catch (_) {}
        }
      }
    }).catch(reject);
  });
}

// ── Stages / constants ────────────────────────────────────────────────────────
const S = { INPUT:"input", PROCESSING:"processing", CONFIG:"config", QUIZ:"quiz", RESULTS:"results" };

const C = {
  bg:"#080c14", surface:"#0f1724", card:"#141e2e", border:"#1a2a40",
  accent:"#2563eb", accentH:"#3b82f6", accentG:"#2563eb18",
  green:"#10b981", red:"#ef4444", amber:"#f59e0b", purple:"#8b5cf6",
  teal:"#14b8a6", text:"#e2e8f0", muted:"#4b6180", faint:"#111827",
};
const SOURCE_COL = { lecture:C.green, approved:C.teal, curated:C.amber, ai_generated:C.purple };
const SOURCE_ICO = { lecture:"📖", approved:"📚", curated:"🔖", ai_generated:"🤖" };
const BLOOM_COLOR = {
  Remember:"#60a5fa", Understand:"#34d399", Apply:"#f59e0b",
  Analyze:"#c084fc", Evaluate:"#f472b6", Create:"#fb923c",
};
const DIFF_COLOR  = { easy:C.green, medium:C.amber, hard:C.red };
const DIFF_ICON   = { easy:"🌱", medium:"🔥", hard:"⚡" };
const INPUT_TYPES = [
  { id:"text",    label:"Text",    icon:"📝", desc:"Paste lecture notes" },
  { id:"pdf",     label:"PDF",     icon:"📄", desc:"Upload PDF file" },
  { id:"audio",   label:"Audio",   icon:"🎙️", desc:"MP3 / WAV lecture recording" },
  { id:"video",   label:"Video",   icon:"🎬", desc:"MP4 / lecture video" },
  { id:"youtube", label:"YouTube", icon:"▶️", desc:"Paste YouTube URL" },
];

export default function App() {
  // ── Stage & input ──────────────────────────────────────────────────────────
  const [stage, setStage]         = useState(S.INPUT);
  const [inputType, setInputType] = useState("text");
  const [text, setText]           = useState("");
  const [file, setFile]           = useState(null);
  const [ytUrl, setYtUrl]         = useState("");
  const [formats, setFormats]     = useState({});  // available input formats

  // ── Pipeline results ───────────────────────────────────────────────────────
  const [log, setLog]             = useState([]);
  const [concepts, setConcepts]   = useState([]);
  const [sourceInfo, setSourceInfo] = useState(null);  // {source_type, has_timestamps, duration}

  // ── Quiz config ────────────────────────────────────────────────────────────
  const [config, setConfig]       = useState({ difficulty:"easy", topic:"" });

  // ── Live quiz state ────────────────────────────────────────────────────────
  const [question, setQuestion]   = useState(null);
  const [qNum, setQNum]           = useState(0);
  const [answers, setAnswers]     = useState([]);
  const [selected, setSelected]   = useState(null);
  const [submitted, setSubmitted] = useState(false);
  const [socratic, setSocratic]   = useState(null);
  const [socInput, setSocInput]   = useState("");
  const [hint, setHint]           = useState(null);
  const [perf, setPerf]           = useState(null);

  // ── Dynamic difficulty ─────────────────────────────────────────────────────
  const [currentDiff, setCurrentDiff]     = useState("easy");
  const [diffEvent, setDiffEvent]         = useState(null);   // last change event
  const [showDiffBanner, setShowDiffBanner] = useState(false);

  // ── UI state ───────────────────────────────────────────────────────────────
  const [loading, setLoading]     = useState(false);
  const [error, setError]         = useState("");
  const [tStart, setTStart]       = useState(null);

  const logRef = useRef(null);
  const socRef = useRef(null);
  const fileRef = useRef(null);

  useEffect(() => { logRef.current?.scrollIntoView?.({ block:"end" }); }, [log]);
  useEffect(() => { socRef.current?.scrollIntoView?.({ block:"end" }); }, [socratic]);

  // Load available input formats on mount
  useEffect(() => {
    get("/input/formats").then(setFormats).catch(() => {});
  }, []);

  // Auto-hide difficulty banner after 3s
  useEffect(() => {
    if (showDiffBanner) {
      const t = setTimeout(() => setShowDiffBanner(false), 3000);
      return () => clearTimeout(t);
    }
  }, [showDiffBanner]);

  const addLog = useCallback((msg, type="info") =>
    setLog(p => [...p, { msg, type, ts: Date.now() }]), []);

  // ── Process any input format ───────────────────────────────────────────────
  const processInput = useCallback(async () => {
    setStage(S.PROCESSING); setLog([]); setError("");

    const onEvent = p => {
      if (p.event === "step")  addLog(p.msg, p.done ? "success" : "info");
      if (p.event === "error") addLog(p.msg, "error");
    };

    try {
      let result;

      if (inputType === "text") {
        if (wc(text) < 30) { setStage(S.INPUT); setError("Need at least 30 words"); return; }
        result = await streamEndpoint(`${API}/process`, { text }, onEvent);

      } else if (inputType === "pdf") {
        if (!file) { setStage(S.INPUT); setError("Please select a PDF file"); return; }
        const fd = new FormData(); fd.append("file", file);
        result = await streamEndpoint(`${API}/process/pdf`, fd, onEvent, true);

      } else if (inputType === "audio") {
        if (!file) { setStage(S.INPUT); setError("Please select an audio file"); return; }
        const fd = new FormData(); fd.append("file", file);
        result = await streamEndpoint(`${API}/process/audio`, fd, onEvent, true);

      } else if (inputType === "video") {
        if (!file) { setStage(S.INPUT); setError("Please select a video file"); return; }
        const fd = new FormData(); fd.append("file", file);
        result = await streamEndpoint(`${API}/process/video`, fd, onEvent, true);

      } else if (inputType === "youtube") {
        if (!ytUrl.trim()) { setStage(S.INPUT); setError("Please enter a YouTube URL"); return; }
        result = await streamEndpoint(`${API}/process/youtube`, { url: ytUrl }, onEvent);
      }

      setConcepts(result.concepts || []);
      setSourceInfo({
        source_type:    result.source_type,
        has_timestamps: result.has_timestamps,
        duration:       result.duration,
        ts_count:       result.ts_count,
      });
      setStage(S.CONFIG);

    } catch (e) {
      setError(e.message); addLog(`Error: ${e.message}`, "error");
      setTimeout(() => setStage(S.INPUT), 4000);
    }
  }, [inputType, text, file, ytUrl, addLog]);

  // ── Start quiz ─────────────────────────────────────────────────────────────
  const startQuiz = useCallback(async () => {
    setLoading(true); setError("");
    try {
      await post("/quiz/start", { difficulty: config.difficulty, topic_focus: config.topic.trim() || null });
      setAnswers([]); setQNum(0); setCurrentDiff(config.difficulty);
      setSelected(null); setSubmitted(false);
      setSocratic(null); setHint(null); setDiffEvent(null);
      setStage(S.QUIZ);
      await loadNextQuestion();
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }, [config]);

  // ── Load next question ─────────────────────────────────────────────────────
  const loadNextQuestion = useCallback(async () => {
    setLoading(true); setError("");
    setSelected(null); setSubmitted(false);
    setSocratic(null); setSocInput(""); setHint(null);
    try {
      const q = await get("/quiz/next");
      setQuestion(q);
      setQNum(n => n + 1);
      setTStart(Date.now());
      if (q.current_difficulty) setCurrentDiff(q.current_difficulty);
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }, []);

  // ── Submit answer ──────────────────────────────────────────────────────────
  const submitAnswer = useCallback(async (q, answer) => {
    setLoading(true);
    try {
      const data = await post("/quiz/answer", {
        question_id: q.id, answer,
        time_taken: tStart ? (Date.now()-tStart)/1000 : 0,
      });
      setAnswers(prev => [...prev, { question:q, answer, ...data }]);
      setSubmitted(true);

      // Handle dynamic difficulty change
      if (data.difficulty?.changed) {
        setCurrentDiff(data.difficulty.to);
        setDiffEvent(data.difficulty);
        setShowDiffBanner(true);
      }

      // Start Socratic if needed
      if (data.needs_remediation) {
        const soc = await post("/socratic/start", { question_id:q.id, wrong_answer:answer });
        setSocratic({ msgs:[{ role:"tutor", text:soc.prompt }], complete:soc.complete, stateNum:soc.state_num });
      }
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }, [tStart]);

  // ── Socratic respond ───────────────────────────────────────────────────────
  const sendSocratic = useCallback(async () => {
    if (!socInput.trim() || !question) return;
    const msg = socInput.trim(); setSocInput("");
    setSocratic(prev => ({ ...prev, msgs:[...prev.msgs, { role:"student", text:msg }] }));
    setLoading(true);
    try {
      const data = await post("/socratic/respond", { question_id:question.id, response:msg });
      setSocratic(prev => ({
        ...prev,
        msgs: [...prev.msgs, { role:"tutor", text:data.prompt }],
        complete: data.complete, stateNum: data.state_num, resolved: data.resolved,
      }));
      if (data.resolved)
        setAnswers(prev => {
          const c=[...prev];
          if (c.length) c[c.length-1]={...c[c.length-1], is_correct:true, via_socratic:true};
          return c;
        });
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }, [socInput, question]);

  // ── Hint ───────────────────────────────────────────────────────────────────
  const getHint = useCallback(async (qId) => {
    if (hint) { setHint(null); return; }
    setLoading(true);
    try { setHint(await get(`/hint/${qId}`)); }
    catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }, [hint]);

  // ── End quiz ───────────────────────────────────────────────────────────────
  const endQuiz = useCallback(async () => {
    const p = await get("/performance").catch(() => null);
    setPerf(p); setStage(S.RESULTS);
  }, []);

  const ans = answers[answers.length-1];
  const wordCount = wc(text);
  const canProcess = inputType === "text" ? wordCount >= 30
    : inputType === "youtube" ? ytUrl.trim().length > 0
    : !!file;

  // ════════════════════════════════════════════════════════════════════════════
  // RENDER
  // ════════════════════════════════════════════════════════════════════════════
  return (
    <div style={{ minHeight:"100vh", background:C.bg, color:C.text, fontFamily:"'DM Sans','Segoe UI',sans-serif" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
        *{box-sizing:border-box;margin:0;padding:0}
        textarea:focus,input:focus{outline:none}
        ::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:${C.surface}}::-webkit-scrollbar-thumb{background:${C.border};border-radius:3px}
        @keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
        @keyframes spin{to{transform:rotate(360deg)}}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
        @keyframes glow{0%,100%{box-shadow:0 0 10px ${C.accent}50}50%{box-shadow:0 0 22px ${C.accent}90}}
        @keyframes slideDown{from{opacity:0;transform:translateY(-10px)}to{opacity:1;transform:translateY(0)}}
        .fade{animation:fadeUp .28s ease both}
        .hov{transition:all .14s}.hov:hover{filter:brightness(1.12);transform:translateY(-1px)}
        .opt:hover:not([disabled]){border-color:${C.accentH}!important;background:${C.accentG}!important}
      `}</style>

      {/* ── Header ──────────────────────────────────────────────────────────── */}
      <header style={{ borderBottom:`1px solid ${C.border}`, padding:"12px 28px", display:"flex", alignItems:"center", gap:10, background:`${C.bg}ee`, position:"sticky", top:0, zIndex:20, backdropFilter:"blur(10px)" }}>
        <div style={{ width:7, height:7, borderRadius:"50%", background:C.accent, animation:"glow 2.5s ease infinite" }}/>
        <span style={{ fontFamily:"'DM Mono'", fontSize:12, color:C.accent, letterSpacing:"0.1em" }}>RAG QUIZ SYSTEM</span>
        <span style={{ fontFamily:"'DM Mono'", fontSize:11, color:C.muted }}>/ml-pipeline</span>
        <div style={{ flex:1 }}/>

        {stage === S.QUIZ && (
          <div style={{ display:"flex", gap:8, alignItems:"center" }}>
            <span style={{ fontSize:12, color:C.muted }}>Q <span style={{ color:C.text, fontFamily:"'DM Mono'", fontWeight:600 }}>{qNum}</span></span>
            <span style={{ fontSize:12, color:C.muted }}>✓ <span style={{ color:C.green, fontFamily:"'DM Mono'", fontWeight:600 }}>{answers.filter(a=>a.is_correct).length}</span></span>
            <div style={{ width:1, height:16, background:C.border }}/>
            {/* Dynamic difficulty badge */}
            <div style={{ display:"flex", alignItems:"center", gap:5, padding:"3px 10px", borderRadius:6, background:`${DIFF_COLOR[currentDiff]}18`, border:`1px solid ${DIFF_COLOR[currentDiff]}50` }}>
              <span style={{ fontSize:12 }}>{DIFF_ICON[currentDiff]}</span>
              <span style={{ fontSize:11, color:DIFF_COLOR[currentDiff], fontFamily:"'DM Mono'", textTransform:"capitalize", fontWeight:600 }}>{currentDiff}</span>
            </div>
            <button className="hov" onClick={endQuiz}
              style={{ background:`${C.red}18`, color:C.red, border:`1px solid ${C.red}50`, borderRadius:8, padding:"7px 16px", fontSize:13, fontWeight:600, cursor:"pointer" }}>
              End Quiz
            </button>
          </div>
        )}

        <div style={{ display:"flex", alignItems:"center", gap:6, padding:"4px 12px", background:C.faint, border:`1px solid ${C.border}`, borderRadius:20 }}>
          <div style={{ width:6, height:6, borderRadius:"50%", background:C.green }}/>
          <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:C.muted }}>Flask:5000</span>
        </div>
      </header>

      {/* ── Dynamic difficulty banner ────────────────────────────────────────── */}
      {showDiffBanner && diffEvent && (
        <div style={{ position:"fixed", top:58, left:"50%", transform:"translateX(-50%)", zIndex:30,
          background:C.card, border:`1px solid ${DIFF_COLOR[diffEvent.to]}`, borderRadius:10,
          padding:"12px 22px", display:"flex", alignItems:"center", gap:10, animation:"slideDown .3s ease",
          boxShadow:`0 4px 24px ${DIFF_COLOR[diffEvent.to]}30` }}>
          <span style={{ fontSize:18 }}>{diffEvent.direction==="up"?"🚀":"🛡️"}</span>
          <div>
            <span style={{ fontWeight:600, color:DIFF_COLOR[diffEvent.to], fontSize:14 }}>
              {diffEvent.direction==="up" ? "Level Up!" : "Stepping Back"}&nbsp;
            </span>
            <span style={{ color:C.muted, fontSize:13 }}>
              {diffEvent.from} → {diffEvent.to} · {diffEvent.reason}
            </span>
          </div>
        </div>
      )}

      <main style={{ maxWidth:820, margin:"0 auto", padding:"40px 24px" }}>

        {/* ── INPUT ─────────────────────────────────────────────────────────── */}
        {stage === S.INPUT && (
          <div className="fade">
            <h1 style={{ fontSize:32, fontWeight:700, letterSpacing:"-0.02em", marginBottom:8 }}>Upload Your Lecture</h1>
            <p style={{ color:C.muted, fontSize:15, lineHeight:1.6, marginBottom:24 }}>
              Choose your input format. The ML pipeline segments topics, extracts concepts, and generates an adaptive infinite quiz.
            </p>

            {/* Input type selector */}
            <div style={{ display:"flex", gap:8, marginBottom:22, flexWrap:"wrap" }}>
              {INPUT_TYPES.map(t => {
                const avail = t.id==="text" || formats[t.id] !== false;
                const active = inputType===t.id;
                return (
                  <button key={t.id} className="hov" onClick={() => avail && setInputType(t.id)}
                    disabled={!avail}
                    style={{ flex:1, minWidth:90, background:active?`${C.accent}18`:C.faint, color:active?C.accent:avail?C.muted:"#333", border:`1px solid ${active?C.accent:C.border}`, borderRadius:9, padding:"10px 8px", cursor:avail?"pointer":"not-allowed", opacity:avail?1:.4 }}>
                    <div style={{ fontSize:18, marginBottom:3 }}>{t.icon}</div>
                    <div style={{ fontSize:12, fontWeight:600 }}>{t.label}</div>
                    <div style={{ fontSize:10, color:C.muted, marginTop:2 }}>{t.desc}</div>
                  </button>
                );
              })}
            </div>

            {/* Pipeline strip */}
            <div style={{ display:"flex", alignItems:"center", marginBottom:20, padding:"10px 14px", background:C.surface, borderRadius:9, border:`1px solid ${C.border}`, overflowX:"auto", gap:0 }}>
              {["Clean","Segment","Extract","Embed","Quiz","Eval","BKT"].map((s,i)=>(
                <div key={s} style={{ display:"flex", alignItems:"center", flexShrink:0 }}>
                  <div style={{ padding:"3px 10px", background:C.faint, borderRadius:5, fontSize:11, fontFamily:"'DM Mono'", color:C.accent }}>{s}</div>
                  {i<6&&<div style={{ width:14, height:1, background:C.border }}/>}
                </div>
              ))}
            </div>

            {/* Text input */}
            {inputType==="text" && (
              <div style={{ position:"relative" }}>
                <textarea value={text} onChange={e=>setText(e.target.value)}
                  placeholder={"Paste lecture notes, textbook content, or any educational text...\n\nMinimum 30 words."}
                  style={{ width:"100%", minHeight:240, background:C.card, color:C.text, border:`1px solid ${C.border}`, borderRadius:12, padding:"18px", fontFamily:"'DM Sans'", fontSize:14, lineHeight:1.7, resize:"vertical" }}
                  onFocus={e=>e.target.style.borderColor=C.accent}
                  onBlur={e=>e.target.style.borderColor=C.border}/>
                <div style={{ position:"absolute", bottom:12, right:14, fontSize:11, color:C.muted, fontFamily:"'DM Mono'" }}>{wordCount} words</div>
              </div>
            )}

            {/* PDF / Audio / Video file upload */}
            {(inputType==="pdf"||inputType==="audio"||inputType==="video") && (
              <div>
                <div onClick={()=>fileRef.current?.click()}
                  style={{ border:`2px dashed ${file?C.accent:C.border}`, borderRadius:12, padding:"40px 20px", textAlign:"center", cursor:"pointer", background:file?`${C.accent}08`:C.card, transition:"all .2s" }}>
                  <div style={{ fontSize:36, marginBottom:10 }}>
                    {inputType==="pdf"?"📄":inputType==="audio"?"🎙️":"🎬"}
                  </div>
                  {file
                    ? <><p style={{ color:C.accent, fontWeight:600, marginBottom:4 }}>{file.name}</p>
                        <p style={{ color:C.muted, fontSize:13 }}>{(file.size/1024/1024).toFixed(1)} MB · Click to change</p></>
                    : <><p style={{ color:C.text, fontWeight:500, marginBottom:4 }}>Drop file here or click to browse</p>
                        <p style={{ color:C.muted, fontSize:13 }}>
                          {inputType==="pdf"?"PDF files" : inputType==="audio"?"MP3, WAV, M4A, OGG" : "MP4, AVI, MKV, MOV"}
                        </p></>
                  }
                </div>
                <input ref={fileRef} type="file"
                  accept={inputType==="pdf"?".pdf":inputType==="audio"?".mp3,.wav,.m4a,.ogg,.flac":".mp4,.avi,.mkv,.mov,.webm"}
                  style={{ display:"none" }}
                  onChange={e=>setFile(e.target.files[0]||null)}/>
                {inputType==="audio"&&<p style={{ color:C.amber, fontSize:12, marginTop:8 }}>⚠ Whisper transcription may take 1-2 minutes for long recordings</p>}
                {inputType==="video"&&<p style={{ color:C.amber, fontSize:12, marginTop:8 }}>⚠ ffmpeg will extract audio then Whisper will transcribe — may take a few minutes</p>}
              </div>
            )}

            {/* YouTube URL */}
            {inputType==="youtube" && (
              <div>
                <input value={ytUrl} onChange={e=>setYtUrl(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=..."
                  style={{ width:"100%", background:C.card, color:C.text, border:`1px solid ${C.border}`, borderRadius:10, padding:"14px 18px", fontFamily:"'DM Sans'", fontSize:15 }}
                  onFocus={e=>e.target.style.borderColor=C.accent}
                  onBlur={e=>e.target.style.borderColor=C.border}/>
                <p style={{ color:C.muted, fontSize:12, marginTop:8 }}>
                  yt-dlp will fetch auto-generated captions (fast) or download audio for Whisper transcription if no captions exist.
                </p>
              </div>
            )}

            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginTop:14 }}>
              {inputType==="text"
                ? <span style={{ fontSize:13, color:wordCount<30?C.amber:C.green, fontFamily:"'DM Mono'" }}>{wordCount<30?`Need ${30-wordCount} more words`:"✓ Ready"}</span>
                : <span/>}
              <button className="hov" onClick={processInput} disabled={!canProcess}
                style={{ background:C.accent, color:"#fff", border:"none", borderRadius:10, padding:"11px 26px", fontSize:15, fontWeight:600, cursor:canProcess?"pointer":"not-allowed", opacity:canProcess?1:.4 }}>
                Run Pipeline →
              </button>
            </div>

            {/* Sample texts (text mode only) */}
            {inputType==="text" && (
              <div style={{ marginTop:18, padding:"12px 16px", background:C.surface, borderRadius:9, border:`1px solid ${C.border}` }}>
                <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:C.muted }}>SAMPLES — </span>
                {Object.keys(SAMPLES).map(k=>(
                  <button key={k} className="hov" onClick={()=>setText(SAMPLES[k])}
                    style={{ background:"transparent", color:C.accent, border:`1px solid ${C.accent}40`, borderRadius:6, padding:"5px 11px", fontSize:12, cursor:"pointer", marginRight:7, marginTop:5 }}>
                    {k}
                  </button>
                ))}
              </div>
            )}

            {error && <Err msg={error}/>}
          </div>
        )}

        {/* ── PROCESSING ──────────────────────────────────────────────────────── */}
        {stage === S.PROCESSING && (
          <div className="fade" style={{ textAlign:"center" }}>
            <div style={{ width:48, height:48, border:`2px solid ${C.border}`, borderTopColor:C.accent, borderRadius:"50%", animation:"spin 1s linear infinite", margin:"0 auto 20px" }}/>
            <h2 style={{ fontSize:20, fontWeight:600, marginBottom:5 }}>Running ML Pipeline</h2>
            <p style={{ color:C.muted, fontSize:14, marginBottom:22 }}>All processing is local</p>
            <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:10, padding:"13px 16px", maxHeight:260, overflowY:"auto", textAlign:"left" }}>
              {log.map((l,i)=>(
                <div key={i} style={{ display:"flex", gap:9, marginBottom:5, fontSize:13, fontFamily:"'DM Mono'",
                  color:l.type==="success"?C.green:l.type==="error"?C.red:C.muted }}>
                  <span style={{ opacity:.4, flexShrink:0 }}>{new Date(l.ts).toLocaleTimeString("en",{hour12:false})}</span>
                  <span>{l.msg}</span>
                </div>
              ))}
              <div ref={logRef}/>
              <span className="pulse" style={{ color:C.accent, fontFamily:"'DM Mono'" }}>▊</span>
            </div>
          </div>
        )}

        {/* ── CONFIG ──────────────────────────────────────────────────────────── */}
        {stage === S.CONFIG && (
          <div className="fade">
            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", marginBottom:22 }}>
              <div>
                <h2 style={{ fontSize:25, fontWeight:700, letterSpacing:"-0.02em" }}>Configure Quiz</h2>
                <p style={{ color:C.muted, fontSize:14, marginTop:4 }}>
                  {concepts.length} concepts extracted · infinite adaptive mode
                  {sourceInfo?.has_timestamps && <span style={{ color:C.teal, marginLeft:8 }}>· 📍 timestamps available</span>}
                </p>
              </div>
              <button className="hov" onClick={()=>setStage(S.INPUT)} style={{ background:"transparent", color:C.muted, border:`1px solid ${C.border}`, borderRadius:8, padding:"7px 13px", fontSize:13, cursor:"pointer" }}>← Edit</button>
            </div>

            {/* Concepts */}
            <div style={{ marginBottom:20 }}>
              <Lbl>Extracted Concepts</Lbl>
              <div style={{ display:"flex", flexWrap:"wrap", gap:7, marginTop:9 }}>
                {concepts.map(c=>(
                  <div key={c.id} style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:"5px 11px", fontSize:13, display:"flex", gap:6, alignItems:"center" }}>
                    {c.name}
                    {c.timestamp && <span style={{ fontSize:10, color:C.teal, fontFamily:"'DM Mono'" }}>@{c.timestamp}</span>}
                  </div>
                ))}
              </div>
            </div>

            {/* Bloom info */}
            <div style={{ marginBottom:20, padding:"11px 15px", background:`${C.purple}12`, border:`1px solid ${C.purple}40`, borderRadius:9 }}>
              <p style={{ fontSize:13, color:C.purple, fontWeight:600, marginBottom:4 }}>📚 Adaptive Bloom's Taxonomy + Dynamic Difficulty</p>
              <p style={{ fontSize:12, color:C.muted, lineHeight:1.6 }}>
                Questions cycle through all six Bloom levels. Difficulty <b style={{color:C.green}}>auto-escalates</b> after 3 correct answers
                and <b style={{color:C.red}}>drops</b> after 2 wrong answers.
              </p>
            </div>

            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:12, marginBottom:20 }}>
              {/* Topic */}
              <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:10, padding:"13px 14px", gridColumn:"1 / -1" }}>
                <Lbl style={{ marginBottom:8 }}>Topic Focus <span style={{ fontWeight:400, textTransform:"none", letterSpacing:0 }}>(optional)</span></Lbl>
                <input value={config.topic} onChange={e=>setConfig(c=>({...c,topic:e.target.value}))}
                  placeholder="e.g. Newton's Laws, Linked Lists..."
                  style={{ width:"100%", background:C.surface, border:`1px solid ${C.border}`, borderRadius:7, padding:"9px 13px", color:C.text, fontSize:14, fontFamily:"'DM Sans'" }}
                  onFocus={e=>e.target.style.borderColor=C.accent}
                  onBlur={e=>e.target.style.borderColor=C.border}/>
              </div>

              {/* Starting difficulty */}
              <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:10, padding:"13px 14px", gridColumn:"1 / -1" }}>
                <Lbl style={{ marginBottom:9 }}>Starting Difficulty</Lbl>
                <div style={{ display:"flex", gap:10 }}>
                  {["easy","medium","hard"].map(d=>{
                    const col=DIFF_COLOR[d]; const on=config.difficulty===d;
                    const blooms={easy:"Starts at Remember",medium:"Starts at Apply",hard:"Starts at Evaluate"};
                    return (
                      <button key={d} className="hov" onClick={()=>setConfig(c=>({...c,difficulty:d}))}
                        style={{ flex:1, background:on?`${col}20`:C.faint, color:on?col:C.muted, border:`1px solid ${on?col:C.border}`, borderRadius:9, padding:"12px 10px", cursor:"pointer", textAlign:"center" }}>
                        <div style={{ fontSize:18, marginBottom:2 }}>{DIFF_ICON[d]}</div>
                        <div style={{ fontSize:14, fontWeight:600, textTransform:"capitalize", marginBottom:2 }}>{d}</div>
                        <div style={{ fontSize:10, fontFamily:"'DM Mono'", opacity:.7 }}>{blooms[d]}</div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <button className="hov" onClick={startQuiz} disabled={loading}
              style={{ background:C.accent, color:"#fff", border:"none", borderRadius:11, padding:14, width:"100%", fontSize:15, fontWeight:600, cursor:loading?"not-allowed":"pointer", opacity:loading?.6:1 }}>
              {loading?"Starting...":"Start Infinite Quiz →"}
            </button>
            {error && <Err msg={error}/>}
          </div>
        )}

        {/* ── QUIZ ────────────────────────────────────────────────────────────── */}
        {stage === S.QUIZ && (
          <div>
            {loading && !question && (
              <div style={{ textAlign:"center", padding:"60px 0" }}>
                <div style={{ width:40, height:40, border:`2px solid ${C.border}`, borderTopColor:C.accent, borderRadius:"50%", animation:"spin 1s linear infinite", margin:"0 auto 16px" }}/>
                <p style={{ color:C.muted }}>Generating question...</p>
              </div>
            )}

            {question && (
              <div className="fade" key={question.id}>
                {/* Question meta */}
                <div style={{ display:"flex", gap:7, alignItems:"center", marginBottom:14, flexWrap:"wrap" }}>
                  <span style={{ fontFamily:"'DM Mono'", fontSize:12, color:C.muted }}>Q{qNum}</span>
                  <div style={{ width:1, height:13, background:C.border }}/>
                  <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:BLOOM_COLOR[question.bloom]||C.muted, background:`${BLOOM_COLOR[question.bloom]||C.muted}18`, padding:"2px 7px", borderRadius:4 }}>{question.bloom}</span>
                  <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:C.muted, background:C.faint, padding:"2px 7px", borderRadius:4 }}>{question.type.replace("_"," ")}</span>
                  <span style={{ fontSize:11, color:C.muted }}>→ <span style={{ color:C.text }}>{question.concept_name}</span></span>
                  <span style={{ marginLeft:"auto", fontSize:10, fontFamily:"'DM Mono'",
                    color:question.generated_by==="groq"?C.purple:C.muted,
                    background:question.generated_by==="groq"?`${C.purple}18`:C.faint,
                    border:`1px solid ${question.generated_by==="groq"?C.purple+"50":C.border}`,
                    padding:"2px 7px", borderRadius:4 }}>
                    {question.generated_by==="groq"?"🤖 Groq":"📋 template"}
                  </span>
                </div>

                {/* Question card */}
                <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:13, padding:"22px 22px 18px", marginBottom:14 }}>
                  <p style={{ fontSize:18, fontWeight:500, lineHeight:1.55, marginBottom:20 }}>{question.question}</p>

                  {/* MCQ / TRUE_FALSE */}
                  {(question.type==="MCQ"||question.type==="TRUE_FALSE") && (
                    <div style={{ display:"flex", flexDirection:"column", gap:9 }}>
                      {question.options.map((opt,i)=>{
                        const curAns=ans&&ans.question?.id===question.id?ans:null;
                        let bg=C.faint, bc=C.border, col=C.text;
                        if (submitted&&curAns) {
                          if (opt===curAns.correct_answer) { bg="#10b98114"; bc=C.green; col=C.green; }
                          else if (opt===selected&&opt!==curAns.correct_answer) { bg="#ef444414"; bc=C.red; col=C.red; }
                        } else if (opt===selected) { bg=C.accentG; bc=C.accent; }
                        return (
                          <button key={i} className={submitted?"":"opt"} onClick={()=>!submitted&&setSelected(opt)}
                            style={{ background:bg, border:`1px solid ${bc}`, borderRadius:9, padding:"12px 15px", textAlign:"left", cursor:submitted?"default":"pointer", color:col, fontSize:14, transition:"all .13s", display:"flex", gap:10, alignItems:"center" }}>
                            <span style={{ width:22, height:22, border:`1.5px solid ${bc}`, borderRadius:"50%", display:"flex", alignItems:"center", justifyContent:"center", fontSize:10, fontFamily:"'DM Mono'", flexShrink:0 }}>{String.fromCharCode(65+i)}</span>
                            <span style={{ flex:1 }}>{opt}</span>
                            {submitted&&curAns&&opt===curAns.correct_answer&&<span>✓</span>}
                            {submitted&&curAns&&opt===selected&&opt!==curAns.correct_answer&&<span>✗</span>}
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {/* FILL_BLANK / SHORT_ANSWER */}
                  {(question.type==="FILL_BLANK"||question.type==="SHORT_ANSWER") && (
                    <div>
                      <textarea value={selected||""} onChange={e=>!submitted&&setSelected(e.target.value)} disabled={submitted}
                        placeholder={question.type==="FILL_BLANK"?"Fill in the blank...":"Write your answer..."}
                        style={{ width:"100%", minHeight:question.type==="SHORT_ANSWER"?100:52, background:submitted?C.faint:C.surface, color:C.text, border:`1px solid ${submitted?C.border:C.accent}`, borderRadius:8, padding:"11px 13px", fontFamily:"'DM Sans'", fontSize:14, resize:"vertical" }}/>
                      {submitted&&ans&&<div style={{ marginTop:9, padding:"10px 13px", background:"#10b98114", border:`1px solid ${C.green}`, borderRadius:7, fontSize:13 }}>
                        <span style={{ color:C.green, fontWeight:600 }}>Model answer: </span>{ans.correct_answer}
                      </div>}
                    </div>
                  )}

                  {!submitted && (
                    <button className="hov" onClick={()=>selected&&submitAnswer(question,selected)} disabled={!selected||loading}
                      style={{ background:C.accent, color:"#fff", border:"none", borderRadius:9, padding:"11px 22px", marginTop:16, fontSize:14, fontWeight:600, cursor:(!selected||loading)?"not-allowed":"pointer", opacity:(!selected||loading)?.4:1 }}>
                      {loading?"Evaluating...":"Submit Answer"}
                    </button>
                  )}
                </div>

                {/* Post-submit */}
                {submitted && ans && ans.question?.id===question.id && (
                  <div className="fade">
                    {/* Eval result */}
                    <div style={{ background:ans.is_correct?"#10b98110":"#ef444410", border:`1px solid ${ans.is_correct?C.green:C.red}`, borderRadius:11, padding:"14px 18px", marginBottom:12 }}>
                      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", marginBottom:7 }}>
                        <div style={{ display:"flex", gap:8, alignItems:"center" }}>
                          <span style={{ fontSize:16 }}>{ans.is_correct?"✓":"✗"}</span>
                          <div>
                            <span style={{ fontWeight:600, color:ans.is_correct?C.green:C.red }}>{ans.is_correct?"Correct!":errLabel(ans.error_type)}</span>
                            {!ans.is_correct&&<div style={{ display:"flex", gap:5, marginTop:3 }}>
                              <SimBadge label="sim/ans" val={ans.similarity_correct}/>
                              <SimBadge label="sim/concept" val={ans.similarity_concept}/>
                            </div>}
                          </div>
                        </div>
                        {ans.bkt&&<div style={{ textAlign:"right", fontSize:12 }}>
                          <div style={{ color:mCol(ans.bkt.p_mastery), fontFamily:"'DM Mono'", fontWeight:600 }}>{Math.round(ans.bkt.p_mastery*100)}%</div>
                          <div style={{ color:C.muted, fontSize:11 }}>{ans.bkt.label}</div>
                        </div>}
                      </div>
                      <p style={{ fontSize:14, lineHeight:1.6 }}>{ans.explanation}</p>
                    </div>

                    {/* Hint */}
                    <div style={{ marginBottom:12 }}>
                      <button className="hov" onClick={()=>getHint(question.id)} disabled={loading}
                        style={{ background:"transparent", color:C.teal, border:`1px solid ${C.teal}50`, borderRadius:7, padding:"7px 14px", fontSize:13, cursor:"pointer" }}>
                        {hint?"Hide Hint":"💡 Hint (Hierarchical RAG)"}
                      </button>
                      {hint&&<div className="fade" style={{ marginTop:9, background:C.card, border:`1px solid ${SOURCE_COL[hint.source_label]||C.border}`, borderRadius:9, padding:"12px 16px" }}>
                        <div style={{ display:"flex", gap:7, alignItems:"center", marginBottom:6 }}>
                          <span>{SOURCE_ICO[hint.source_label]||"📄"}</span>
                          <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:SOURCE_COL[hint.source_label]||C.muted }}>L{hint.source_level}: {hint.badge}</span>
                          <span style={{ marginLeft:"auto", fontSize:10, fontFamily:"'DM Mono'", color:C.muted }}>sim={hint.similarity}</span>
                        </div>
                        <p style={{ fontSize:14, lineHeight:1.6 }}>{hint.text}</p>
                      </div>}
                    </div>

                    {/* Socratic */}
                    {socratic&&<div style={{ background:C.card, border:`1px solid ${C.purple}40`, borderRadius:11, padding:18, marginBottom:12 }}>
                      <div style={{ display:"flex", gap:8, alignItems:"center", marginBottom:12 }}>
                        <span>🎓</span>
                        <span style={{ fontSize:13, fontWeight:600, color:C.purple }}>Socratic Tutor</span>
                        <span style={{ fontSize:10, fontFamily:"'DM Mono'", color:C.muted }}>turn {Math.min((socratic.stateNum||0)+1,3)}/3</span>
                        <div style={{ marginLeft:"auto", display:"flex", gap:3 }}>
                          {[0,1,2].map(i=><div key={i} style={{ width:5, height:5, borderRadius:"50%", background:i<=(socratic.stateNum||0)?C.purple:C.faint }}/>)}
                        </div>
                      </div>
                      <div style={{ display:"flex", flexDirection:"column", gap:9, maxHeight:240, overflowY:"auto", marginBottom:12, paddingRight:3 }}>
                        {socratic.msgs.map((m,i)=>(
                          <div key={i} style={{ display:"flex", gap:9, alignItems:"flex-start" }}>
                            <span style={{ flexShrink:0 }}>{m.role==="tutor"?"🎓":"👤"}</span>
                            <p style={{ fontSize:14, lineHeight:1.55, background:m.role==="tutor"?`${C.purple}12`:C.faint, padding:"9px 12px", borderRadius:7, flex:1, whiteSpace:"pre-line" }}>{m.text}</p>
                          </div>
                        ))}
                        {loading&&<div className="pulse" style={{ color:C.muted, fontSize:13, paddingLeft:28 }}>Thinking...</div>}
                        <div ref={socRef}/>
                      </div>
                      {!socratic.complete&&!socratic.resolved&&<div style={{ display:"flex", gap:8 }}>
                        <input value={socInput} onChange={e=>setSocInput(e.target.value)} onKeyDown={e=>e.key==="Enter"&&sendSocratic()} disabled={loading}
                          placeholder="Your response..." style={{ flex:1, background:C.surface, border:`1px solid ${C.border}`, borderRadius:7, padding:"9px 12px", color:C.text, fontSize:14 }}/>
                        <button className="hov" onClick={sendSocratic} disabled={!socInput.trim()||loading}
                          style={{ background:C.purple, color:"#fff", border:"none", borderRadius:7, padding:"9px 16px", fontSize:14, cursor:"pointer", opacity:(!socInput.trim()||loading)?.4:1 }}>Send</button>
                      </div>}
                      {(socratic.resolved||socratic.complete)&&<div style={{ padding:"9px 12px", background:socratic.resolved?`${C.green}14`:`${C.amber}14`, border:`1px solid ${socratic.resolved?C.green:C.amber}`, borderRadius:7, fontSize:13, color:socratic.resolved?C.green:C.amber }}>
                        {socratic.resolved?"✓ Resolved — BKT updated":"Answer revealed after 3 attempts"}
                      </div>}
                    </div>}

                    <button className="hov" onClick={loadNextQuestion} disabled={loading}
                      style={{ background:C.accent, color:"#fff", border:"none", borderRadius:10, padding:13, width:"100%", fontSize:15, fontWeight:600, cursor:loading?"not-allowed":"pointer" }}>
                      {loading?"Loading...":"Next Question →"}
                    </button>
                  </div>
                )}
                {error&&<Err msg={error}/>}
              </div>
            )}
          </div>
        )}

        {/* ── RESULTS ─────────────────────────────────────────────────────────── */}
        {stage === S.RESULTS && (
          <div className="fade">
            <div style={{ textAlign:"center", marginBottom:30 }}>
              <div style={{ fontSize:52, marginBottom:10 }}>
                {answers.length===0?"👋":answers.filter(a=>a.is_correct).length/answers.length>=.8?"🏆":answers.filter(a=>a.is_correct).length/answers.length>=.5?"📈":"📚"}
              </div>
              <h2 style={{ fontSize:27, fontWeight:700, letterSpacing:"-0.02em" }}>Quiz Complete</h2>
              <p style={{ color:C.muted, marginTop:6 }}>{answers.length} questions · {answers.filter(a=>a.is_correct).length} correct</p>
              {answers.length>0&&<div style={{ display:"inline-block", marginTop:10, padding:"9px 24px", background:`${sCol(answers.filter(a=>a.is_correct).length/answers.length)}18`, border:`1px solid ${sCol(answers.filter(a=>a.is_correct).length/answers.length)}`, borderRadius:99, fontSize:20, fontWeight:700, color:sCol(answers.filter(a=>a.is_correct).length/answers.length) }}>
                {Math.round(answers.filter(a=>a.is_correct).length/answers.length*100)}%
              </div>}
            </div>

            {/* Difficulty journey */}
            {perf?.questions_asked > 0 && (
              <div style={{ marginBottom:20, padding:"12px 16px", background:C.card, border:`1px solid ${C.border}`, borderRadius:9 }}>
                <Lbl style={{ marginBottom:8 }}>Difficulty Reached</Lbl>
                <div style={{ display:"flex", gap:8 }}>
                  {["easy","medium","hard"].map(d=>{
                    const reached = answers.some(a=>a.difficulty?.current===d||a.difficulty?.to===d||a.question?.difficulty===d);
                    const col=DIFF_COLOR[d];
                    return <div key={d} style={{ flex:1, padding:"8px", background:reached?`${col}18`:C.faint, border:`1px solid ${reached?col:C.border}`, borderRadius:7, textAlign:"center", opacity:reached?1:.4 }}>
                      <div style={{ fontSize:16 }}>{DIFF_ICON[d]}</div>
                      <div style={{ fontSize:12, color:reached?col:C.muted, fontWeight:reached?600:400, textTransform:"capitalize" }}>{d}</div>
                    </div>;
                  })}
                </div>
              </div>
            )}

            {/* BKT mastery */}
            {perf?.concept_mastery&&<div style={{ marginBottom:20 }}>
              <Lbl>Concept Mastery (BKT)</Lbl>
              <div style={{ display:"flex", flexDirection:"column", gap:8, marginTop:10 }}>
                {perf.concept_mastery.map(cm=>(
                  <div key={cm.concept_id} style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:9, padding:"11px 14px" }}>
                    <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:5 }}>
                      <span style={{ fontSize:14, fontWeight:500 }}>{cm.concept_name}</span>
                      <div style={{ textAlign:"right" }}>
                        <span style={{ fontFamily:"'DM Mono'", fontWeight:600, color:mCol(cm.p_mastery) }}>{Math.round(cm.p_mastery*100)}%</span>
                        <span style={{ fontSize:11, color:C.muted, marginLeft:7 }}>{cm.label}</span>
                      </div>
                    </div>
                    <div style={{ height:4, background:C.faint, borderRadius:99 }}>
                      <div style={{ height:"100%", width:`${cm.p_mastery*100}%`, background:mCol(cm.p_mastery), borderRadius:99 }}/>
                    </div>
                    <div style={{ display:"flex", gap:3, marginTop:5 }}>
                      {cm.history.map((ok,i)=><div key={i} style={{ width:8, height:8, borderRadius:"50%", background:ok?C.green:C.red }}/>)}
                    </div>
                  </div>
                ))}
              </div>
            </div>}

            {/* Error breakdown */}
            {perf?.error_breakdown&&Object.keys(perf.error_breakdown).length>0&&<div style={{ marginBottom:20, padding:"12px 16px", background:C.card, border:`1px solid ${C.border}`, borderRadius:9 }}>
              <Lbl>Error Analysis</Lbl>
              <div style={{ display:"flex", flexWrap:"wrap", gap:8, marginTop:9 }}>
                {Object.entries(perf.error_breakdown).map(([t,n])=>(
                  <div key={t} style={{ padding:"5px 12px", background:C.faint, borderRadius:6, fontSize:13 }}>
                    <span style={{ color:C.muted }}>{errLabel(t)}: </span>
                    <span style={{ color:C.text, fontFamily:"'DM Mono'", fontWeight:600 }}>{n}</span>
                  </div>
                ))}
              </div>
            </div>}

            {/* BKT recommendation */}
            {perf?.recommended_next?.concept_name&&<div style={{ marginBottom:20, padding:"11px 16px", background:`${C.accent}12`, border:`1px solid ${C.accent}50`, borderRadius:9 }}>
              <span style={{ color:C.muted, fontSize:13 }}>📌 BKT recommends: </span>
              <span style={{ color:C.accent, fontWeight:600 }}>{perf.recommended_next.concept_name}</span>
              <span style={{ color:C.muted, fontSize:11, marginLeft:7, fontFamily:"'DM Mono'" }}>P={Math.round(perf.recommended_next.p_mastery*100)}%</span>
            </div>}

            {/* Per-question breakdown */}
            <Lbl style={{ marginBottom:9 }}>Question Breakdown</Lbl>
            <div style={{ display:"flex", flexDirection:"column", gap:7, marginBottom:24, marginTop:10 }}>
              {answers.map((a,i)=>(
                <div key={i} style={{ background:C.card, border:`1px solid ${a.is_correct?C.green+"40":C.red+"40"}`, borderRadius:9, padding:"10px 14px", display:"flex", gap:10, alignItems:"flex-start" }}>
                  <span style={{ fontSize:14, marginTop:1 }}>{a.is_correct?"✓":"✗"}</span>
                  <div style={{ flex:1 }}>
                    <p style={{ fontSize:13, fontWeight:500, marginBottom:2 }}>Q{i+1}: {a.question?.question}</p>
                    {!a.is_correct&&<p style={{ fontSize:12, color:C.muted }}>
                      Yours: <span style={{ color:C.red }}>{a.answer}</span> · Correct: <span style={{ color:C.green }}>{a.correct_answer}</span>
                    </p>}
                    {a.via_socratic&&<span style={{ fontSize:11, color:C.purple }}>✓ resolved via Socratic</span>}
                  </div>
                  <div style={{ display:"flex", gap:5, alignItems:"center", flexShrink:0 }}>
                    <span style={{ fontSize:10, fontFamily:"'DM Mono'", color:BLOOM_COLOR[a.question?.bloom]||C.muted }}>{a.question?.bloom}</span>
                    <span style={{ fontSize:10, color:a.question?.generated_by==="groq"?C.purple:C.muted }}>
                      {a.question?.generated_by==="groq"?"🤖":"📋"}
                    </span>
                  </div>
                </div>
              ))}
            </div>

            <div style={{ display:"flex", gap:10 }}>
              <button className="hov" onClick={()=>{setStage(S.CONFIG);setPerf(null);setAnswers([]);setQNum(0);}}
                style={{ background:C.accent, color:"#fff", border:"none", borderRadius:10, padding:14, flex:1, fontSize:15, fontWeight:600, cursor:"pointer" }}>
                New Quiz, Same Text
              </button>
              <button className="hov" onClick={()=>{setText("");setFile(null);setYtUrl("");setConcepts([]);setAnswers([]);setPerf(null);setQNum(0);post("/reset").catch(()=>{});setStage(S.INPUT);}}
                style={{ background:C.faint, color:C.text, border:`1px solid ${C.border}`, borderRadius:10, padding:14, flex:1, fontSize:15, fontWeight:600, cursor:"pointer" }}>
                New Lecture
              </button>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

// ── Small components ───────────────────────────────────────────────────────────
const Lbl = ({children,style={}}) => <p style={{ fontSize:11,fontWeight:600,color:C.muted,letterSpacing:"0.08em",textTransform:"uppercase",...style }}>{children}</p>;
const SimBadge = ({label,val}) => { const col=val>.5?C.amber:C.muted; return <span style={{ fontSize:10,fontFamily:"'DM Mono'",color:col,background:`${col}15`,padding:"2px 6px",borderRadius:4 }}>{label}:{val?.toFixed(2)}</span>; };
const Err = ({msg}) => <div style={{ marginTop:12,padding:"11px 14px",background:"#ef444414",border:`1px solid ${C.red}`,borderRadius:8,fontSize:13,color:C.red }}>⚠ {msg} — is Flask running on port 5000?</div>;

// ── Helpers ────────────────────────────────────────────────────────────────────
const wc    = t => t.trim().split(/\s+/).filter(Boolean).length;
const sCol  = r => r>=.8?C.green:r>=.5?C.amber:C.red;
const mCol  = p => p>=.95?C.green:p>=.7?C.teal:p>=.4?C.amber:C.red;
const errLabel = t => ({correct:"Correct",careless_mistake:"Careless mistake",partial_understanding:"Partial understanding",conceptual_gap:"Conceptual gap",guessing:"Guessing"})[t]||t;

// ── Sample texts ───────────────────────────────────────────────────────────────
const SAMPLES = {
  "Newton's Laws":"Newton's Laws of Motion form the foundation of classical mechanics. Newton's first law, the law of inertia, states that an object at rest stays at rest and an object in motion stays in motion unless acted upon by a net external force. Inertia is the tendency of objects to resist changes in their state of motion. We define mass as the measure of an object's inertia.\n\nNewton's second law states that the net force acting on an object equals its mass times acceleration: F = ma. Acceleration is defined as the rate of change of velocity. If a 5 kg object experiences a net force of 20 N, its acceleration is 4 m/s². The unit of force is the Newton.\n\nNewton's third law states that for every action there is an equal and opposite reaction. When you push against a wall, the wall pushes back with equal force. Gravitational acceleration near Earth's surface is approximately 9.8 m/s² downward. Weight is the gravitational force: W = mg. Momentum is the product of mass and velocity: p = mv. In an isolated system, total momentum is conserved.",
  "Thermodynamics":"Thermodynamics is the branch of physics dealing with heat, work, and temperature. The zeroth law states that if two systems are in thermal equilibrium with a third, they are in equilibrium with each other.\n\nThe first law of thermodynamics is conservation of energy: ΔU = Q - W. Energy cannot be created or destroyed, only transformed. The second law states that entropy of an isolated system always increases. Entropy is a measure of disorder. Heat flows spontaneously from hot to cold.\n\nTemperature is a measure of average kinetic energy of particles. Absolute zero is 0 Kelvin. Specific heat capacity is the heat needed to raise 1 kg by 1°C. Water has a specific heat of 4186 J per kg per Kelvin.",
  "Machine Learning":"Machine learning is a subset of AI where systems learn from data without explicit programming. Supervised learning uses labeled training data to learn a mapping from inputs to outputs. A neural network consists of layers of interconnected neurons. The input layer receives data, hidden layers transform it through weighted connections, and the output layer produces predictions. Weights are updated using backpropagation.\n\nGradient descent minimizes a loss function by adjusting parameters in the direction of steepest descent. The learning rate controls step size. Overfitting occurs when a model memorizes training data, performing poorly on new data. Regularization techniques like dropout and L2 penalty reduce overfitting.",
};
