import { useState, useEffect, useRef, useCallback } from "react";

// ─── API calls go to Flask backend, not Claude ────────────────────────────────
const API = "http://localhost:5000/api";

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

// SSE stream for /api/process
function streamProcess(text, onEvent) {
  return new Promise((resolve, reject) => {
    fetch(`${API}/process`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }).then(async (res) => {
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
            if (p.event === "ready")  resolve(p);
            if (p.event === "error")  reject(new Error(p.msg));
          } catch (_) {}
        }
      }
    }).catch(reject);
  });
}

// ─── Stages ───────────────────────────────────────────────────────────────────
const S = { INPUT:"input", PROCESSING:"processing", CONFIG:"config", QUIZ:"quiz", RESULTS:"results" };

// ─── Palette ──────────────────────────────────────────────────────────────────
const C = {
  bg:"#080c14", surface:"#0f1724", card:"#141e2e", border:"#1a2a40",
  accent:"#2563eb", accentH:"#3b82f6", accentG:"#2563eb18",
  green:"#10b981", red:"#ef4444", amber:"#f59e0b", purple:"#8b5cf6",
  teal:"#14b8a6", text:"#e2e8f0", muted:"#4b6180", faint:"#111827",
};
const SOURCE_COL = { lecture:C.green, approved:C.teal, curated:C.amber, ai_generated:C.purple };
const SOURCE_ICO = { lecture:"📖", approved:"📚", curated:"🔖", ai_generated:"🤖" };

export default function App() {
  const [stage, setStage]           = useState(S.INPUT);
  const [text, setText]             = useState("");
  const [log, setLog]               = useState([]);
  const [concepts, setConcepts]     = useState([]);
  const [embedInfo, setEmbedInfo]   = useState("");
  const [config, setConfig]         = useState({ numQ:5, types:["MCQ","TRUE_FALSE"], bloom:["Remember","Understand","Apply"], difficulty:"mixed" });
  const [questions, setQuestions]   = useState([]);
  const [qIdx, setQIdx]             = useState(0);
  const [answers, setAnswers]       = useState({});
  const [selected, setSelected]     = useState(null);
  const [submitted, setSubmitted]   = useState(false);
  const [socratic, setSocratic]     = useState(null);
  const [socInput, setSocInput]     = useState("");
  const [hint, setHint]             = useState(null);
  const [perf, setPerf]             = useState(null);
  const [loading, setLoading]       = useState(false);
  const [error, setError]           = useState("");
  const [tStart, setTStart]         = useState(null);
  const logRef = useRef(null);
  const socRef = useRef(null);

  useEffect(() => { logRef.current?.scrollIntoView?.({ block:"end" }); }, [log]);
  useEffect(() => { socRef.current?.scrollIntoView?.({ block:"end" }); }, [socratic]);

  const addLog = useCallback((msg, type="info") =>
    setLog(p => [...p, { msg, type, ts: Date.now() }]), []);

  // ── Process ──────────────────────────────────────────────────────────────
  const processLecture = useCallback(async () => {
    if (words(text) < 30) return;
    setStage(S.PROCESSING); setLog([]); setError("");
    try {
      const result = await streamProcess(text, p => {
        if (p.event === "step")  addLog(p.msg, p.done ? "success" : "info");
        if (p.event === "error") addLog(p.msg, "error");
      });
      setConcepts(result.concepts || []);
      setEmbedInfo(result.embeddings || "");
      setStage(S.CONFIG);
    } catch (e) {
      setError(e.message); addLog(`Error: ${e.message}`, "error");
      setTimeout(() => setStage(S.INPUT), 3000);
    }
  }, [text, addLog]);

  // ── Generate quiz ─────────────────────────────────────────────────────────
  const generateQuiz = useCallback(async () => {
    setLoading(true); setError("");
    try {
      const data = await post("/quiz/generate", {
        num_questions: config.numQ, question_types: config.types,
        bloom_levels: config.bloom, difficulty: config.difficulty,
      });
      setQuestions(data.questions); setAnswers({}); setQIdx(0);
      setSelected(null); setSubmitted(false); setSocratic(null); setHint(null);
      setStage(S.QUIZ); setTStart(Date.now());
    } catch(e) { setError(e.message); }
    finally { setLoading(false); }
  }, [config]);

  // ── Submit answer ─────────────────────────────────────────────────────────
  const submitAnswer = useCallback(async (q, answer) => {
    setLoading(true);
    try {
      const data = await post("/quiz/answer", {
        question_id: q.id, answer, time_taken: tStart ? (Date.now()-tStart)/1000 : 0,
      });
      setAnswers(prev => ({ ...prev, [q.id]: { answer, ...data } }));
      setSubmitted(true);
      if (data.needs_remediation) {
        const soc = await post("/socratic/start", { question_id: q.id, wrong_answer: answer });
        setSocratic({ msgs: [{ role:"tutor", text: soc.prompt }], complete: soc.complete, stateNum: soc.state_num });
      }
    } catch(e) { setError(e.message); }
    finally { setLoading(false); }
  }, [tStart]);

  // ── Socratic respond ──────────────────────────────────────────────────────
  const sendSocratic = useCallback(async () => {
    if (!socInput.trim()) return;
    const q = questions[qIdx]; const msg = socInput.trim(); setSocInput("");
    setSocratic(prev => ({ ...prev, msgs: [...prev.msgs, { role:"student", text:msg }] }));
    setLoading(true);
    try {
      const data = await post("/socratic/respond", { question_id: q.id, response: msg });
      setSocratic(prev => ({
        ...prev,
        msgs: [...prev.msgs, { role:"tutor", text: data.prompt }],
        complete: data.complete, stateNum: data.state_num, resolved: data.resolved,
      }));
      if (data.resolved)
        setAnswers(prev => ({ ...prev, [q.id]: { ...prev[q.id], is_correct:true, via_socratic:true } }));
    } catch(e) { setError(e.message); }
    finally { setLoading(false); }
  }, [socInput, questions, qIdx]);

  // ── Hint ──────────────────────────────────────────────────────────────────
  const getHint = useCallback(async (qId) => {
    if (hint) { setHint(null); return; }
    setLoading(true);
    try { setHint(await get(`/hint/${qId}`)); }
    catch(e) { setError(e.message); }
    finally { setLoading(false); }
  }, [hint]);

  // ── Next question ─────────────────────────────────────────────────────────
  const next = useCallback(async () => {
    if (qIdx+1 >= questions.length) {
      setPerf(await get("/performance").catch(()=>null));
      setStage(S.RESULTS);
    } else {
      setQIdx(i=>i+1); setSelected(null); setSubmitted(false);
      setSocratic(null); setSocInput(""); setHint(null); setTStart(Date.now());
    }
  }, [qIdx, questions.length]);

  const q = questions[qIdx];
  const ans = answers[q?.id];
  const score = Object.values(answers).filter(a=>a.is_correct).length;
  const wc = words(text);

  return (
    <div style={{ minHeight:"100vh", background:C.bg, color:C.text, fontFamily:"'DM Sans','Segoe UI',sans-serif" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
        *{box-sizing:border-box;margin:0;padding:0}
        textarea:focus,input:focus{outline:none}
        ::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:${C.surface}}::-webkit-scrollbar-thumb{background:${C.border};border-radius:3px}
        @keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
        @keyframes spin{to{transform:rotate(360deg)}}
        @keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
        @keyframes glow{0%,100%{box-shadow:0 0 10px ${C.accent}50}50%{box-shadow:0 0 24px ${C.accent}90}}
        .fade{animation:fadeUp .3s ease both}
        .hov:hover{filter:brightness(1.12);transform:translateY(-1px);transition:all .15s}
        .opt:hover:not([disabled]){border-color:${C.accentH}!important;background:${C.accentG}!important}
      `}</style>

      {/* Header */}
      <header style={{ borderBottom:`1px solid ${C.border}`, padding:"13px 28px", display:"flex", alignItems:"center", gap:10, background:`${C.bg}ee`, position:"sticky", top:0, zIndex:20, backdropFilter:"blur(10px)" }}>
        <div style={{ width:7, height:7, borderRadius:"50%", background:C.accent, animation:"glow 2.5s ease infinite" }}/>
        <span style={{ fontFamily:"'DM Mono'", fontSize:12, color:C.accent, letterSpacing:"0.1em" }}>RAG QUIZ SYSTEM</span>
        <span style={{ fontFamily:"'DM Mono'", fontSize:11, color:C.muted }}>/ml-pipeline</span>
        <div style={{ flex:1 }}/>
        {/* Stage dots */}
        {stage !== S.INPUT && stage !== S.PROCESSING && (
          <div style={{ display:"flex", gap:5, alignItems:"center" }}>
            {[S.CONFIG,S.QUIZ,S.RESULTS].map((s,i) => {
              const done = [S.CONFIG,S.QUIZ,S.RESULTS].indexOf(stage) >= i;
              return <div key={s} style={{ display:"flex", alignItems:"center", gap:5 }}>
                <div style={{ width:20, height:20, borderRadius:"50%", background:done?C.accent:C.faint, border:`1px solid ${done?C.accent:C.border}`, display:"flex", alignItems:"center", justifyContent:"center", fontSize:10, fontFamily:"'DM Mono'", color:done?"#fff":C.muted }}>{i+1}</div>
                {i<2&&<div style={{ width:16, height:1, background:done?C.accent:C.border }}/>}
              </div>;
            })}
          </div>
        )}
        {/* Flask indicator */}
        <div style={{ display:"flex", alignItems:"center", gap:6, padding:"4px 12px", background:C.faint, border:`1px solid ${C.border}`, borderRadius:20 }}>
          <div style={{ width:6, height:6, borderRadius:"50%", background:C.green }}/>
          <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:C.muted }}>Flask:5000</span>
        </div>
      </header>

      <main style={{ maxWidth:840, margin:"0 auto", padding:"40px 24px" }}>

        {/* ── INPUT ─────────────────────────────────────────────────────── */}
        {stage === S.INPUT && (
          <div className="fade">
            <h1 style={{ fontSize:33, fontWeight:700, letterSpacing:"-0.02em", marginBottom:8 }}>Paste Your Lecture</h1>
            <p style={{ color:C.muted, fontSize:15, lineHeight:1.6, marginBottom:28 }}>
              The ML pipeline runs entirely locally — text cleaning, topic segmentation, concept extraction, vector indexing, quiz generation, answer evaluation, Socratic tutoring, and Bayesian knowledge tracking.
            </p>

            {/* Pipeline strip */}
            <div style={{ display:"flex", alignItems:"center", marginBottom:24, padding:"12px 18px", background:C.surface, borderRadius:9, border:`1px solid ${C.border}`, overflowX:"auto", gap:0 }}>
              {["Clean","Segment","Extract","Embed","Quiz","Eval","BKT"].map((s,i) => (
                <div key={s} style={{ display:"flex", alignItems:"center", flexShrink:0 }}>
                  <div style={{ padding:"4px 11px", background:C.faint, borderRadius:5, fontSize:11, fontFamily:"'DM Mono'", color:C.accent }}>{s}</div>
                  {i<6&&<div style={{ width:16, height:1, background:C.border }}/>}
                </div>
              ))}
            </div>

            <div style={{ position:"relative" }}>
              <textarea value={text} onChange={e=>setText(e.target.value)}
                placeholder={"Paste lecture notes, articles, or any educational text...\n\nMinimum 30 words. The more content, the better the quiz."}
                style={{ width:"100%", minHeight:280, background:C.card, color:C.text, border:`1px solid ${C.border}`, borderRadius:12, padding:"20px", fontFamily:"'DM Sans'", fontSize:14, lineHeight:1.7, resize:"vertical" }}
                onFocus={e=>e.target.style.borderColor=C.accent}
                onBlur={e=>e.target.style.borderColor=C.border}/>
              <div style={{ position:"absolute", bottom:12, right:16, fontSize:11, color:C.muted, fontFamily:"'DM Mono'" }}>{wc} words</div>
            </div>

            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginTop:14 }}>
              <span style={{ fontSize:13, color:wc<30?C.amber:C.green, fontFamily:"'DM Mono'" }}>
                {wc<30 ? `Need ${30-wc} more words` : "✓ Ready"}
              </span>
              <button className="hov" onClick={processLecture} disabled={wc<30}
                style={{ background:C.accent, color:"#fff", border:"none", borderRadius:10, padding:"12px 28px", fontSize:15, fontWeight:600, cursor:wc<30?"not-allowed":"pointer", opacity:wc<30?.4:1 }}>
                Run Pipeline →
              </button>
            </div>

            <div style={{ marginTop:22, padding:"14px 18px", background:C.surface, borderRadius:9, border:`1px solid ${C.border}` }}>
              <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:C.muted }}>SAMPLES — </span>
              {Object.keys(SAMPLES).map(k => (
                <button key={k} className="hov" onClick={()=>setText(SAMPLES[k])}
                  style={{ background:"transparent", color:C.accent, border:`1px solid ${C.accent}40`, borderRadius:6, padding:"5px 12px", fontSize:12, cursor:"pointer", marginRight:8, marginTop:6 }}>
                  {k}
                </button>
              ))}
            </div>
            {error && <Err msg={error}/>}
          </div>
        )}

        {/* ── PROCESSING ────────────────────────────────────────────────── */}
        {stage === S.PROCESSING && (
          <div className="fade" style={{ textAlign:"center" }}>
            <div style={{ width:50, height:50, border:`2px solid ${C.border}`, borderTopColor:C.accent, borderRadius:"50%", animation:"spin 1s linear infinite", margin:"0 auto 22px" }}/>
            <h2 style={{ fontSize:21, fontWeight:600, marginBottom:6 }}>Running ML Pipeline</h2>
            <p style={{ color:C.muted, fontSize:14, marginBottom:24 }}>All processing is local — no external API calls</p>
            <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:10, padding:"14px 18px", maxHeight:260, overflowY:"auto", textAlign:"left" }}>
              {log.map((l,i) => (
                <div key={i} style={{ display:"flex", gap:10, marginBottom:5, fontSize:13, fontFamily:"'DM Mono'",
                  color: l.type==="success"?C.green:l.type==="error"?C.red:l.type==="warn"?C.amber:C.muted }}>
                  <span style={{ opacity:.4, flexShrink:0 }}>{new Date(l.ts).toLocaleTimeString("en",{hour12:false})}</span>
                  <span>{l.msg}</span>
                </div>
              ))}
              <div ref={logRef}/>
              <span className="pulse" style={{ color:C.accent, fontFamily:"'DM Mono'" }}>▊</span>
            </div>
          </div>
        )}

        {/* ── CONFIG ────────────────────────────────────────────────────── */}
        {stage === S.CONFIG && (
          <div className="fade">
            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", marginBottom:26 }}>
              <div>
                <h2 style={{ fontSize:26, fontWeight:700, letterSpacing:"-0.02em" }}>Configure Quiz</h2>
                <p style={{ color:C.muted, fontSize:14, marginTop:4 }}>{concepts.length} concepts · {embedInfo}</p>
              </div>
              <button className="hov" onClick={()=>setStage(S.INPUT)} style={{ background:"transparent", color:C.muted, border:`1px solid ${C.border}`, borderRadius:8, padding:"7px 14px", fontSize:13, cursor:"pointer" }}>← Edit</button>
            </div>

            <div style={{ marginBottom:22 }}>
              <Lbl>Extracted Concepts</Lbl>
              <div style={{ display:"flex", flexWrap:"wrap", gap:8, marginTop:9 }}>
                {concepts.map(c => (
                  <div key={c.id} style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:7, padding:"6px 12px", fontSize:13, display:"flex", alignItems:"center", gap:7 }}>
                    {c.name}
                    <span style={{ fontFamily:"'DM Mono'", fontSize:10, color:bCol(c.bloom) }}>{c.bloom}</span>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:12, marginBottom:22 }}>
              <Card label="Questions">
                <Row>{[3,5,8,10].map(n=><Pill key={n} on={config.numQ===n} onClick={()=>setConfig(c=>({...c,numQ:n}))}>{n}</Pill>)}</Row>
              </Card>
              <Card label="Difficulty">
                <Row>{["easy","mixed","hard"].map(d=><Pill key={d} on={config.difficulty===d} onClick={()=>setConfig(c=>({...c,difficulty:d}))} cap>{d}</Pill>)}</Row>
              </Card>
              <Card label="Question Types">
                <Row wrap>{["MCQ","TRUE_FALSE","FILL_BLANK","SHORT_ANSWER"].map(t=>{
                  const on=config.types.includes(t);
                  return <Tag key={t} on={on} col={C.accent} onClick={()=>setConfig(c=>({...c,types: on&&c.types.length>1?c.types.filter(x=>x!==t):on?c.types:[...c.types,t]}))} mono>{t.replace("_"," ")}</Tag>;
                })}</Row>
              </Card>
              <Card label="Bloom's Levels">
                <Row wrap>{["Remember","Understand","Apply","Analyze"].map(b=>{
                  const on=config.bloom.includes(b);
                  return <Tag key={b} on={on} col={bCol(b)} onClick={()=>setConfig(c=>({...c,bloom: on&&c.bloom.length>1?c.bloom.filter(x=>x!==b):on?c.bloom:[...c.bloom,b]}))}>{b}</Tag>;
                })}</Row>
              </Card>
            </div>

            <button className="hov" onClick={generateQuiz} disabled={loading}
              style={{ background:C.accent, color:"#fff", border:"none", borderRadius:11, padding:14, width:"100%", fontSize:15, fontWeight:600, cursor:loading?"not-allowed":"pointer", opacity:loading?.6:1 }}>
              {loading?"Generating...":` Generate ${config.numQ} Questions →`}
            </button>
            {error && <Err msg={error}/>}
          </div>
        )}

        {/* ── QUIZ ──────────────────────────────────────────────────────── */}
        {stage === S.QUIZ && q && (
          <div className="fade" key={qIdx}>
            {/* Progress */}
            <div style={{ marginBottom:22 }}>
              <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:7 }}>
                <span style={{ fontSize:13, color:C.muted }}>Q {qIdx+1} / {questions.length}</span>
                <div style={{ display:"flex", gap:8, alignItems:"center" }}>
                  <span style={{ fontSize:10, fontFamily:"'DM Mono'", color:bCol(q.bloom), background:`${bCol(q.bloom)}15`, padding:"2px 8px", borderRadius:4 }}>{q.bloom}</span>
                  <DiffBadge d={q.difficulty}/>
                </div>
              </div>
              <div style={{ height:3, background:C.faint, borderRadius:99 }}>
                <div style={{ height:"100%", width:`${((qIdx+1)/questions.length)*100}%`, background:C.accent, borderRadius:99, transition:"width .4s" }}/>
              </div>
            </div>

            {/* Question */}
            <div style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:13, padding:"24px 24px 20px", marginBottom:16 }}>
              <div style={{ display:"flex", gap:8, alignItems:"center", marginBottom:12 }}>
                <span style={{ fontSize:11, fontFamily:"'DM Mono'", color:C.muted, background:C.faint, padding:"2px 9px", borderRadius:4 }}>{q.type.replace("_"," ")}</span>
                <span style={{ fontSize:12, color:C.muted }}>→ <span style={{ color:C.text }}>{q.concept_name}</span></span>
                <span style={{ marginLeft:"auto", fontSize:10, fontFamily:"'DM Mono'",
                  color: q.generated_by==="claude" ? C.purple : C.muted,
                  background: q.generated_by==="claude" ? `${C.purple}18` : C.faint,
                  border: `1px solid ${q.generated_by==="claude" ? C.purple+"50" : C.border}`,
                  padding:"2px 8px", borderRadius:4 }}>
                  {q.generated_by==="claude" ? "🤖 Claude" : "📋 template"}
                </span>
              </div>
              <p style={{ fontSize:18, fontWeight:500, lineHeight:1.55, marginBottom:20 }}>{q.question}</p>

              {(q.type==="MCQ"||q.type==="TRUE_FALSE") && (
                <div style={{ display:"flex", flexDirection:"column", gap:9 }}>
                  {q.options.map((opt,i) => {
                    let bg=C.faint, bc=C.border, col=C.text;
                    if (submitted) {
                      if (opt===ans?.correct_answer) { bg="#10b98114"; bc=C.green; col=C.green; }
                      else if (opt===selected&&opt!==ans?.correct_answer) { bg="#ef444414"; bc=C.red; col=C.red; }
                    } else if (opt===selected) { bg=C.accentG; bc=C.accent; }
                    return (
                      <button key={i} className={submitted?"":"opt"} onClick={()=>!submitted&&setSelected(opt)}
                        style={{ background:bg, border:`1px solid ${bc}`, borderRadius:9, padding:"12px 15px", textAlign:"left", cursor:submitted?"default":"pointer", color:col, fontSize:14, transition:"all .14s", display:"flex", gap:11, alignItems:"center" }}>
                        <span style={{ width:23, height:23, border:`1.5px solid ${bc}`, borderRadius:"50%", display:"flex", alignItems:"center", justifyContent:"center", fontSize:10, fontFamily:"'DM Mono'", flexShrink:0 }}>{String.fromCharCode(65+i)}</span>
                        <span style={{ flex:1 }}>{opt}</span>
                        {submitted&&opt===ans?.correct_answer&&<span>✓</span>}
                        {submitted&&opt===selected&&opt!==ans?.correct_answer&&<span>✗</span>}
                      </button>
                    );
                  })}
                </div>
              )}

              {(q.type==="FILL_BLANK"||q.type==="SHORT_ANSWER") && (
                <div>
                  <textarea value={selected||""} onChange={e=>!submitted&&setSelected(e.target.value)} disabled={submitted}
                    placeholder={q.type==="FILL_BLANK"?"Missing word or phrase...":"Write your answer..."}
                    style={{ width:"100%", minHeight:q.type==="SHORT_ANSWER"?96:50, background:submitted?C.faint:C.surface, color:C.text, border:`1px solid ${submitted?C.border:C.accent}`, borderRadius:8, padding:"11px 13px", fontFamily:"'DM Sans'", fontSize:14, resize:"vertical" }}/>
                  {submitted&&<div style={{ marginTop:9, padding:"10px 14px", background:"#10b98114", border:`1px solid ${C.green}`, borderRadius:7, fontSize:13 }}>
                    <span style={{ color:C.green, fontWeight:600 }}>Model answer: </span>{ans?.correct_answer}
                  </div>}
                </div>
              )}

              {!submitted&&(
                <button className="hov" onClick={()=>selected&&submitAnswer(q,selected)} disabled={!selected||loading}
                  style={{ background:C.accent, color:"#fff", border:"none", borderRadius:9, padding:"11px 24px", marginTop:16, fontSize:14, fontWeight:600, cursor:(!selected||loading)?"not-allowed":"pointer", opacity:(!selected||loading)?.4:1 }}>
                  {loading?"Evaluating...":"Submit Answer"}
                </button>
              )}
            </div>

            {/* Post-submit */}
            {submitted && ans && (
              <div className="fade">
                {/* Eval */}
                <div style={{ background:ans.is_correct?"#10b98110":"#ef444410", border:`1px solid ${ans.is_correct?C.green:C.red}`, borderRadius:11, padding:"15px 19px", marginBottom:13 }}>
                  <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", marginBottom:7 }}>
                    <div style={{ display:"flex", gap:9, alignItems:"center" }}>
                      <span style={{ fontSize:17 }}>{ans.is_correct?"✓":"✗"}</span>
                      <div>
                        <span style={{ fontWeight:600, color:ans.is_correct?C.green:C.red }}>{ans.is_correct?"Correct!":errLabel(ans.error_type)}</span>
                        {!ans.is_correct&&<div style={{ display:"flex", gap:6, marginTop:4 }}>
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

                {/* Hint — Hierarchical RAG */}
                <div style={{ marginBottom:13 }}>
                  <button className="hov" onClick={()=>getHint(q.id)} disabled={loading}
                    style={{ background:"transparent", color:C.teal, border:`1px solid ${C.teal}50`, borderRadius:7, padding:"7px 15px", fontSize:13, cursor:"pointer" }}>
                    {hint?"Hide Hint":"💡 Hint (Hierarchical RAG)"}
                  </button>
                  {hint&&<div className="fade" style={{ marginTop:9, background:C.card, border:`1px solid ${SOURCE_COL[hint.source_label]||C.border}`, borderRadius:9, padding:"13px 17px" }}>
                    <div style={{ display:"flex", gap:8, alignItems:"center", marginBottom:7 }}>
                      <span>{SOURCE_ICO[hint.source_label]||"📄"}</span>
                      <span style={{ fontSize:12, fontFamily:"'DM Mono'", color:SOURCE_COL[hint.source_label]||C.muted }}>L{hint.source_level}: {hint.badge}</span>
                      <span style={{ marginLeft:"auto", fontSize:11, fontFamily:"'DM Mono'", color:C.muted }}>sim={hint.similarity}</span>
                    </div>
                    <p style={{ fontSize:14, lineHeight:1.6 }}>{hint.text}</p>
                  </div>}
                </div>

                {/* Socratic Saboteur */}
                {socratic&&<div style={{ background:C.card, border:`1px solid ${C.purple}40`, borderRadius:11, padding:18, marginBottom:13 }}>
                  <div style={{ display:"flex", gap:8, alignItems:"center", marginBottom:13 }}>
                    <span>🎓</span>
                    <span style={{ fontSize:13, fontWeight:600, color:C.purple }}>Socratic Saboteur</span>
                    <span style={{ fontSize:10, fontFamily:"'DM Mono'", color:C.muted }}>FSM state {socratic.stateNum>=0?socratic.stateNum:"✓"}</span>
                    <div style={{ marginLeft:"auto", display:"flex", gap:3 }}>
                      {["Probe","Hint","Analogy","Reveal"].map((s,i)=>
                        <div key={s} style={{ width:5, height:5, borderRadius:"50%", background:i<=(socratic.stateNum||0)?C.purple:C.faint }}/>
                      )}
                    </div>
                  </div>
                  <div style={{ display:"flex", flexDirection:"column", gap:9, maxHeight:260, overflowY:"auto", marginBottom:13, paddingRight:3 }}>
                    {socratic.msgs.map((m,i)=>(
                      <div key={i} style={{ display:"flex", gap:9, alignItems:"flex-start" }}>
                        <span style={{ flexShrink:0 }}>{m.role==="tutor"?"🎓":"👤"}</span>
                        <p style={{ fontSize:14, lineHeight:1.55, background:m.role==="tutor"?`${C.purple}12`:C.faint, padding:"9px 13px", borderRadius:7, flex:1 }}>{m.text}</p>
                      </div>
                    ))}
                    {loading&&<div className="pulse" style={{ color:C.muted, fontSize:13, paddingLeft:28 }}>Thinking...</div>}
                    <div ref={socRef}/>
                  </div>
                  {!socratic.complete&&!socratic.resolved&&<div style={{ display:"flex", gap:9 }}>
                    <input value={socInput} onChange={e=>setSocInput(e.target.value)} onKeyDown={e=>e.key==="Enter"&&sendSocratic()} disabled={loading}
                      placeholder="Your response..." style={{ flex:1, background:C.surface, border:`1px solid ${C.border}`, borderRadius:7, padding:"9px 13px", color:C.text, fontSize:14 }}/>
                    <button className="hov" onClick={sendSocratic} disabled={!socInput.trim()||loading}
                      style={{ background:C.purple, color:"#fff", border:"none", borderRadius:7, padding:"9px 17px", fontSize:14, cursor:"pointer", opacity:(!socInput.trim()||loading)?.4:1 }}>
                      Send
                    </button>
                  </div>}
                  {socratic.resolved&&<div style={{ padding:"9px 13px", background:`${C.green}14`, border:`1px solid ${C.green}`, borderRadius:7, fontSize:13, color:C.green }}>
                    ✓ Resolved via Socratic dialogue — BKT updated
                  </div>}
                </div>}

                <button className="hov" onClick={next}
                  style={{ background:C.accent, color:"#fff", border:"none", borderRadius:10, padding:13, width:"100%", fontSize:15, fontWeight:600, cursor:"pointer" }}>
                  {qIdx+1>=questions.length?"See Results →":"Next Question →"}
                </button>
              </div>
            )}
            {error&&<Err msg={error}/>}
          </div>
        )}

        {/* ── RESULTS ───────────────────────────────────────────────────── */}
        {stage === S.RESULTS && (
          <div className="fade">
            <div style={{ textAlign:"center", marginBottom:34 }}>
              <div style={{ fontSize:54, marginBottom:10 }}>{score/questions.length>=.8?"🏆":score/questions.length>=.5?"📈":"📚"}</div>
              <h2 style={{ fontSize:28, fontWeight:700, letterSpacing:"-0.02em" }}>Quiz Complete</h2>
              <p style={{ color:C.muted, marginTop:6 }}>{score} of {questions.length} correct</p>
              <div style={{ display:"inline-block", marginTop:12, padding:"9px 26px", background:`${sCol(score/questions.length)}18`, border:`1px solid ${sCol(score/questions.length)}`, borderRadius:99, fontSize:21, fontWeight:700, color:sCol(score/questions.length) }}>
                {Math.round((score/questions.length)*100)}%
              </div>
            </div>

            {/* Concept mastery bars */}
            {perf?.concept_mastery&&<div style={{ marginBottom:22 }}>
              <Lbl>Concept Mastery (BKT)</Lbl>
              <div style={{ display:"flex", flexDirection:"column", gap:8, marginTop:10 }}>
                {perf.concept_mastery.map(cm=>(
                  <div key={cm.concept_id} style={{ background:C.card, border:`1px solid ${C.border}`, borderRadius:9, padding:"11px 15px" }}>
                    <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:5 }}>
                      <div style={{ display:"flex", gap:9, alignItems:"center" }}>
                        <span style={{ fontSize:14, fontWeight:500 }}>{cm.concept_name}</span>
                        <span style={{ fontSize:10, fontFamily:"'DM Mono'", color:bCol(cm.bloom) }}>{cm.bloom}</span>
                      </div>
                      <div style={{ textAlign:"right" }}>
                        <span style={{ fontFamily:"'DM Mono'", fontWeight:600, color:mCol(cm.p_mastery) }}>{Math.round(cm.p_mastery*100)}%</span>
                        <span style={{ fontSize:11, color:C.muted, marginLeft:7 }}>{cm.label}</span>
                      </div>
                    </div>
                    <div style={{ height:4, background:C.faint, borderRadius:99 }}>
                      <div style={{ height:"100%", width:`${cm.p_mastery*100}%`, background:mCol(cm.p_mastery), borderRadius:99 }}/>
                    </div>
                    <div style={{ display:"flex", gap:3, marginTop:5 }}>
                      {cm.history.map((ok,i)=><div key={i} style={{ width:9, height:9, borderRadius:"50%", background:ok?C.green:C.red }}/>)}
                    </div>
                  </div>
                ))}
              </div>
            </div>}

            {/* Error breakdown */}
            {perf?.error_breakdown&&Object.keys(perf.error_breakdown).length>0&&<div style={{ marginBottom:22, padding:"14px 18px", background:C.card, border:`1px solid ${C.border}`, borderRadius:9 }}>
              <Lbl>Error Analysis</Lbl>
              <div style={{ display:"flex", flexWrap:"wrap", gap:9, marginTop:10 }}>
                {Object.entries(perf.error_breakdown).map(([t,n])=>(
                  <div key={t} style={{ padding:"5px 13px", background:C.faint, borderRadius:6, fontSize:13 }}>
                    <span style={{ color:C.muted }}>{errLabel(t)}: </span>
                    <span style={{ color:C.text, fontFamily:"'DM Mono'", fontWeight:600 }}>{n}</span>
                  </div>
                ))}
              </div>
            </div>}

            {/* BKT recommendation */}
            {perf?.recommended_next?.concept_name&&<div style={{ marginBottom:22, padding:"12px 17px", background:`${C.accent}12`, border:`1px solid ${C.accent}50`, borderRadius:9 }}>
              <span style={{ color:C.muted, fontSize:13 }}>📌 BKT recommends: </span>
              <span style={{ color:C.accent, fontWeight:600 }}>{perf.recommended_next.concept_name}</span>
              <span style={{ color:C.muted, fontSize:11, marginLeft:8, fontFamily:"'DM Mono'" }}>P={Math.round(perf.recommended_next.p_mastery*100)}%</span>
            </div>}

            {/* Per-question list */}
            <Lbl style={{ marginBottom:10 }}>Question Breakdown</Lbl>
            <div style={{ display:"flex", flexDirection:"column", gap:7, marginBottom:26, marginTop:10 }}>
              {questions.map((qu,i)=>{
                const a=answers[qu.id];
                return <div key={qu.id} style={{ background:C.card, border:`1px solid ${a?.is_correct?C.green+"40":C.red+"40"}`, borderRadius:9, padding:"11px 15px", display:"flex", gap:11, alignItems:"flex-start" }}>
                  <span style={{ fontSize:15, marginTop:1 }}>{a?.is_correct?"✓":"✗"}</span>
                  <div style={{ flex:1 }}>
                    <p style={{ fontSize:14, fontWeight:500, marginBottom:2 }}>Q{i+1}: {qu.question}</p>
                    {a&&!a.is_correct&&<p style={{ fontSize:12, color:C.muted }}>
                      Yours: <span style={{ color:C.red }}>{a.answer}</span> · Correct: <span style={{ color:C.green }}>{a.correct_answer}</span>
                    </p>}
                    {a?.via_socratic&&<span style={{ fontSize:11, color:C.purple }}>✓ resolved via Socratic</span>}
                  </div>
                  <span style={{ fontSize:10, fontFamily:"'DM Mono'", color:bCol(qu.bloom) }}>{qu.bloom}</span>
                  <span style={{ fontSize:10, fontFamily:"'DM Mono'",
                    color: qu.generated_by==="claude" ? C.purple : C.muted }}>
                    {qu.generated_by==="claude" ? "🤖" : "📋"}
                  </span>
                </div>;
              })}
            </div>

            <div style={{ display:"flex", gap:11 }}>
              <button className="hov" onClick={()=>{setStage(S.CONFIG);setPerf(null);}}
                style={{ background:C.accent, color:"#fff", border:"none", borderRadius:10, padding:14, flex:1, fontSize:15, fontWeight:600, cursor:"pointer" }}>
                New Quiz, Same Text
              </button>
              <button className="hov" onClick={()=>{ setText(""); setConcepts([]); setQuestions([]); setAnswers({}); setPerf(null); post("/reset").catch(()=>{}); setStage(S.INPUT); }}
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

// ─── Tiny components ──────────────────────────────────────────────────────────
const Lbl = ({children,style={}}) => <p style={{ fontSize:11,fontWeight:600,color:C.muted,letterSpacing:"0.08em",textTransform:"uppercase",...style }}>{children}</p>;
const Row = ({children,wrap}) => <div style={{ display:"flex",gap:8,flexWrap:wrap?"wrap":"nowrap" }}>{children}</div>;
const Card = ({label,children}) => <div style={{ background:C.card,border:`1px solid ${C.border}`,borderRadius:10,padding:"14px 16px" }}><Lbl style={{marginBottom:9}}>{label}</Lbl>{children}</div>;
const Pill = ({on,onClick,children,cap}) => <button className="hov" onClick={onClick} style={{ background:on?C.accent:C.faint,color:on?"#fff":C.muted,border:`1px solid ${on?C.accent:C.border}`,borderRadius:7,padding:"7px 13px",flex:1,fontSize:13,cursor:"pointer",fontWeight:on?600:400,textTransform:cap?"capitalize":"none" }}>{children}</button>;
const Tag = ({on,col,onClick,children,mono}) => <button onClick={onClick} style={{ background:on?`${col}20`:C.faint,color:on?col:C.muted,border:`1px solid ${on?col:C.border}`,borderRadius:6,padding:"5px 11px",fontSize:mono?10:12,cursor:"pointer",fontFamily:mono?"'DM Mono'":"inherit" }}>{children}</button>;
const DiffBadge = ({d}) => { const col=d<.35?C.green:d<.65?C.amber:C.red; const lbl=d<.35?"Easy":d<.65?"Med":"Hard"; return <span style={{ fontSize:10,fontFamily:"'DM Mono'",color:col,background:`${col}15`,padding:"2px 7px",borderRadius:4 }}>{lbl}</span>; };
const SimBadge = ({label,val}) => { const col=val>.5?C.amber:C.muted; return <span style={{ fontSize:10,fontFamily:"'DM Mono'",color:col,background:`${col}15`,padding:"2px 7px",borderRadius:4 }}>{label}:{val?.toFixed(2)}</span>; };
const Err = ({msg}) => <div style={{ marginTop:12,padding:"11px 15px",background:"#ef444414",border:`1px solid ${C.red}`,borderRadius:8,fontSize:13,color:C.red }}>⚠ {msg} — is Flask running on port 5000?</div>;

// ─── Helpers ──────────────────────────────────────────────────────────────────
const words = t => t.trim().split(/\s+/).filter(Boolean).length;
const bCol = b => ({Remember:"#60a5fa",Understand:"#34d399",Apply:"#f59e0b",Analyze:"#c084fc"})[b]||C.muted;
const sCol = r => r>=.8?C.green:r>=.5?C.amber:C.red;
const mCol = p => p>=.95?C.green:p>=.7?C.teal:p>=.4?C.amber:C.red;
const errLabel = t => ({correct:"Correct",careless_mistake:"Careless mistake",partial_understanding:"Partial understanding",conceptual_gap:"Conceptual gap",guessing:"Guessing"})[t]||t;

// ─── Sample texts ─────────────────────────────────────────────────────────────
const SAMPLES = {
  "Newton's Laws":"Newton's Laws of Motion form the foundation of classical mechanics. Newton's first law, the law of inertia, states that an object at rest stays at rest and an object in motion stays in motion unless acted upon by a net external force. Inertia is the tendency of objects to resist changes in their state of motion. We define mass as the measure of an object's inertia.\n\nNewton's second law states that the net force acting on an object equals its mass times acceleration: F = ma. Acceleration is defined as the rate of change of velocity. If a 5 kg object experiences a net force of 20 N, its acceleration is 4 m/s². The unit of force is the Newton, which equals 1 kg·m/s².\n\nNewton's third law states that for every action there is an equal and opposite reaction. When you push against a wall, the wall pushes back with equal force. Gravitational acceleration near Earth's surface is approximately 9.8 m/s² downward. Weight is the gravitational force on an object: W = mg. Momentum is the product of mass and velocity: p = mv. In an isolated system, total momentum is conserved.",
  "Thermodynamics":"Thermodynamics is the branch of physics dealing with heat, work, and temperature. The zeroth law states that if two systems are in thermal equilibrium with a third, they are in equilibrium with each other.\n\nThe first law of thermodynamics is conservation of energy: ΔU = Q - W. Energy cannot be created or destroyed, only transformed.\n\nThe second law states that entropy of an isolated system always increases. Entropy is a measure of disorder. Heat flows spontaneously from hot to cold. This is why engines cannot be 100% efficient.\n\nTemperature is a measure of average kinetic energy of particles. Absolute zero is 0 Kelvin. Specific heat capacity is the heat needed to raise 1 kg by 1°C. Water has a specific heat of 4186 J/(kg·K).",
  "Machine Learning":"Machine learning is a subset of AI where systems learn from data without explicit programming. Supervised learning uses labeled training data to learn a mapping from inputs to outputs.\n\nA neural network consists of layers of interconnected neurons. The input layer receives data, hidden layers transform it through weighted connections, and the output layer produces predictions. Weights are updated using backpropagation.\n\nGradient descent minimizes a loss function by adjusting parameters in the direction of steepest descent. The learning rate controls step size.\n\nOverfitting occurs when a model memorizes training data, performing poorly on new data. Regularization techniques like dropout and L2 penalty reduce overfitting. The bias-variance tradeoff describes the tension between underfitting and overfitting.",
};
