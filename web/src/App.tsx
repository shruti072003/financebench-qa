import { useEffect, useMemo, useRef, useState } from "react";
import { ask, describe, getHealth, getPage, type Answer, type Citation, type Health, type Step } from "./api";

const EXAMPLES = [
  "What was 3M's FY2018 capital expenditure in USD millions, according to the cash flow statement?",
  "Did Adobe's free cash flow conversion improve in FY2022?",
  "What drove AMD's revenue change in FY2022?",
  "What was Tesla's automotive revenue in FY2022?",
];

const REPO = "https://github.com/shruti072003/financebench-qa";

// Numbers in the answer ("1,577", "19.1") to highlight on the cited page.
function numbersIn(text: string): string[] {
  const found = text.match(/\d[\d,]*(?:\.\d+)?/g) ?? [];
  return [...new Set(found.filter((n) => n.replace(/[,.]/g, "").length >= 3 && !/^(19|20)\d\d$/.test(n)))];
}

// The model sometimes writes **bold**; render that, and nothing else, as markup.
function BoldText({ text }: { text: string }) {
  return <>{text.split(/(\*\*[^*]+\*\*)/g).map((p, i) =>
    p.startsWith("**") && p.endsWith("**") ? <strong key={i}>{p.slice(2, -2)}</strong> : p)}</>;
}

function Highlighted({ text, terms }: { text: string; terms: string[] }) {
  if (!terms.length) return <>{text}</>;
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const parts = text.split(new RegExp(`(${escaped.join("|")})`, "g"));
  return <>{parts.map((p, i) => (terms.includes(p) ? <mark key={i}>{p}</mark> : p))}</>;
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState("");
  const [question, setQuestion] = useState("");
  const [verify, setVerify] = useState(true);
  const [accessCode, setAccessCode] = useState(() => localStorage.getItem("fbqa-access-code") ?? "");
  const [steps, setSteps] = useState<Step[]>([]);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [openCitation, setOpenCitation] = useState<Citation | null>(null);
  const [pageText, setPageText] = useState("");
  const [pageError, setPageError] = useState("");
  const [showWorking, setShowWorking] = useState(false);
  const started = useRef(0);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    getHealth().then(setHealth).catch((e) => setHealthError(String(e.message ?? e)));
  }, []);

  useEffect(() => {
    if (!busy) return;
    const t = setInterval(() => setElapsed((Date.now() - started.current) / 1000), 200);
    return () => clearInterval(t);
  }, [busy]);

  useEffect(() => {
    if (!openCitation) return;
    setPageText("");
    setPageError("");
    getPage(openCitation.filing, openCitation.page).then(setPageText).catch((e) => setPageError(String(e.message ?? e)));
  }, [openCitation]);

  const panelRef = useRef<HTMLElement | null>(null);
  useEffect(() => {  // bring the first highlighted number on the cited page into view
    if (pageText) panelRef.current?.querySelector("mark")?.scrollIntoView({ block: "center" });
  }, [pageText]);

  const highlight = useMemo(() => (answer ? numbersIn(answer.answer.replace(/\*\*/g, "")) : []), [answer]);

  async function submit(q: string) {
    const text = q.trim();
    if (text.length < 5 || busy) return;
    setQuestion(text);
    setSteps([]);
    setAnswer(null);
    setError("");
    setOpenCitation(null);
    setShowWorking(false);
    setBusy(true);
    started.current = Date.now();
    setElapsed(0);
    if (accessCode) localStorage.setItem("fbqa-access-code", accessCode);
    try {
      await ask(text, verify, accessCode, {
        onStep: (s) => setSteps((prev) => [...prev, s]),
        onAnswer: setAnswer,
        onError: setError,
      });
    } catch (e) {
      setError(`Connection lost: ${String((e as Error).message ?? e)}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="layout">
      <main>
        <header>
          <h1>FinanceBench QA</h1>
          <p className="lede">
            Ask a question about one of {health?.filings ?? 84} public-company filings (10-K, 10-Q, 8-K, earnings
            releases). An agent searches the filings, reads the pages, calculates, and answers with page citations.
          </p>
          <p className="facts">
            83.3% accuracy on the 150 FinanceBench questions · refused or corrected all 40 unanswerable test
            questions · <a href={REPO} target="_blank" rel="noreferrer">code and evaluation</a>
          </p>
        </header>

        {healthError && <div className="banner error">The server is not reachable: {healthError}</div>}

        <form onSubmit={(e) => { e.preventDefault(); submit(question); }}>
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="For example: What was Amazon's net income in FY2019?"
            maxLength={500}
            rows={3}
            onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit(question); }}
          />
          <div className="controls">
            <label title="After the answer, a second check compares every value of the figure across the filing, to catch planted or conflicting numbers.">
              <input type="checkbox" checked={verify} onChange={(e) => setVerify(e.target.checked)} /> Check the answer
              against the rest of the filing
            </label>
            {health?.access_code_required && (
              <input className="code" type="password" placeholder="Access code" value={accessCode}
                     onChange={(e) => setAccessCode(e.target.value)} />
            )}
            <button type="submit" disabled={busy || question.trim().length < 5}>{busy ? "Working…" : "Ask"}</button>
          </div>
        </form>

        <div className="examples">
          {EXAMPLES.map((q) => (
            <button key={q} className="chip" disabled={busy} onClick={() => submit(q)}>{q}</button>
          ))}
        </div>

        {(busy || steps.length > 0) && (
          <section className="steps">
            <h2>Steps {busy && <span className="muted">({elapsed.toFixed(0)} s)</span>}</h2>
            <ol>
              {steps.flatMap((s) => s.tools.map((t, i) => <li key={`${s.step}-${i}`}>{describe(t.tool, t.args)}</li>))}
              {busy && <li className="muted">Thinking…</li>}
            </ol>
          </section>
        )}

        {error && <div className="banner error">{error}</div>}

        {answer && (
          <section className="answer">
            <h2>Answer</h2>
            {answer.warning && <div className="banner warn">{answer.warning}</div>}
            <p className="answer-text"><BoldText text={answer.answer} /></p>
            {answer.citations.length > 0 && (
              <div className="citations">
                Sources:
                {answer.citations.map((c) => (
                  <button key={`${c.filing}-${c.page}`}
                          className={`chip cite ${openCitation?.filing === c.filing && openCitation?.page === c.page ? "active" : ""}`}
                          onClick={() => setOpenCitation(c)}>
                    {c.filing} · p.{c.page}
                  </button>
                ))}
              </div>
            )}
            <p className="muted small">
              {answer.steps} steps · {answer.tool_calls} tool calls · {answer.latency_s.toFixed(1)} s · $
              {answer.cost_usd.toFixed(4)}{answer.verified ? " · checked against the filing" : ""}
              {answer.stop === "forced" ? " · step budget reached" : ""}
            </p>
            <button className="link" onClick={() => setShowWorking((v) => !v)}>
              {showWorking ? "Hide working" : "Show working"}
            </button>
            {showWorking && <pre className="working">{answer.reasoning}</pre>}
          </section>
        )}

        <footer className="muted small">
          A research demo, not financial advice. Data: the public FinanceBench sample of SEC filings. Questions are not
          stored. Model: gpt-5.6-luna.
        </footer>
      </main>

      {openCitation && (
        <aside className="page-panel" ref={panelRef}>
          <div className="panel-head">
            <strong>{openCitation.filing} · page {openCitation.page}</strong>
            <button className="link" onClick={() => setOpenCitation(null)}>Close</button>
          </div>
          {pageError && <div className="banner error">{pageError}</div>}
          {!pageText && !pageError && <p className="muted">Loading…</p>}
          {pageText && <pre className="page-text"><Highlighted text={pageText} terms={highlight} /></pre>}
        </aside>
      )}
    </div>
  );
}
