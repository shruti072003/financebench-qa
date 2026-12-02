// Typed client for the FastAPI backend.

export type Citation = { filing: string; page: number };

export type Answer = {
  answer: string;
  answerable: boolean;
  reasoning: string;
  citations: Citation[];
  warning: string;
  verified: boolean;
  stop: string;
  steps: number;
  tool_calls: number;
  cost_usd: number;
  latency_s: number;
};

export type Step = { step: number; tools: { tool: string; args: string }[] };

export type Health = { ok: boolean; filings: number; access_code_required: boolean };

export async function getHealth(): Promise<Health> {
  const r = await fetch("/api/health");
  if (!r.ok) throw new Error(`health check failed (${r.status})`);
  return r.json();
}

export async function getPage(filing: string, page: number): Promise<string> {
  const r = await fetch(`/api/page?filing=${encodeURIComponent(filing)}&page=${page}`);
  if (!r.ok) throw new Error((await r.json()).detail ?? `page not found (${r.status})`);
  return (await r.json()).text;
}

type Handlers = { onStep: (s: Step) => void; onAnswer: (a: Answer) => void; onError: (msg: string) => void };

// /api/ask streams server-sent events over a POST response. EventSource only supports GET,
// so the stream is read with fetch and parsed here: events are separated by a blank line.
export async function ask(question: string, verify: boolean, accessCode: string, h: Handlers): Promise<void> {
  const r = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(accessCode ? { "X-Access-Code": accessCode } : {}) },
    body: JSON.stringify({ question, verify }),
  });
  if (!r.ok || !r.body) {
    let detail = `request failed (${r.status})`;
    try {
      const body = await r.json();
      detail = typeof body.detail === "string" ? body.detail : "Questions must be 5 to 500 characters.";
    } catch { /* keep the generic message */ }
    h.onError(detail);
    return;
  }
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const event = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (!event || !data) continue;
      const payload = JSON.parse(data);
      if (event === "step") h.onStep(payload);
      else if (event === "answer") h.onAnswer(payload);
      else if (event === "error") h.onError(payload.message);
    }
  }
}

// Human-readable description of one tool call, for the progress list.
export function describe(tool: string, rawArgs: string): string {
  let a: Record<string, unknown> = {};
  try { a = JSON.parse(rawArgs); } catch { /* args may be truncated */ }
  switch (tool) {
    case "search": {
      const where = Array.isArray(a.filings) && a.filings.length ? ` in ${(a.filings as string[]).join(", ")}` : "";
      return `Searching${where} for “${a.query ?? "…"}”`;
    }
    case "get_page": return `Reading ${a.filing ?? "?"} page ${a.page ?? "?"}`;
    case "calculate": return `Calculating ${a.expression ?? ""}`;
    case "final_answer": return "Writing the answer";
    default: return tool;
  }
}
