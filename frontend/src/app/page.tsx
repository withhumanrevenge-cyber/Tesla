"use client";

import { FormEvent, useState } from "react";

type Message = {
  role: "user" | "assistant";
  content: string;
};

const prompts = [
  "What was Tesla's total revenue in 2022?",
  "What are the main risk factors?",
  "Compare automotive and energy segments",
  "How many vehicles did Tesla deliver in 2022?",
];

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

  async function ask(nextQuestion: string) {
    const trimmed = nextQuestion.trim();
    if (!trimmed || isLoading) return;

    setQuestion("");
    setError("");
    setMessages((current) => [...current, { role: "user", content: trimmed }]);
    setIsLoading(true);

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? "The research service is unavailable.");
      setMessages((current) => [...current, { role: "assistant", content: data.answer }]);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Something went wrong.");
    } finally {
      setIsLoading(false);
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void ask(question);
  }

  return (
    <main className="workspace-shell">
      <aside className="sidebar">
        <div className="brand-mark"><span>TESLA</span><small>FILING ROOM</small></div>
        <div className="sidebar-rule" />
        <p className="eyebrow">Research workspace</p>
        <h2>2022<br />Annual Report</h2>
        <div className="status-line"><span className="status-dot" /> Indexed and ready</div>
        <div className="sidebar-section">
          <p className="eyebrow">Available tools</p>
          <ul className="tool-list">
            <li>Semantic search</li><li>Financial lookup</li><li>Section search</li><li>Topic comparison</li>
          </ul>
        </div>
        <div className="sidebar-footer">SEC filing · 10-K<br />Source-grounded answers</div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <div><span className="breadcrumb">DOCUMENTS / TESLA</span><h1>Ask the filing.</h1></div>
          <div className="topbar-meta"><span className="live-dot" /> GROQ AGENT <span className="meta-divider" /> 10-K / 2022</div>
        </header>

        <div className="conversation-area">
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="index-number">01</div>
              <p className="eyebrow">Document intelligence</p>
              <h2>What would you like<br />to investigate?</h2>
              <p className="empty-copy">Ask a precise question about Tesla&apos;s financials, operations, risks, or strategy. Every answer is grounded in the filing.</p>
              <div className="prompt-grid">
                {prompts.map((prompt, index) => <button className="prompt-card" key={prompt} onClick={() => void ask(prompt)}><span>0{index + 1}</span>{prompt}<b>↗</b></button>)}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => <article className={`message ${message.role}`} key={`${message.role}-${index}`}><div className="message-label">{message.role === "user" ? "YOU" : "TESLA AGENT"}</div><p>{message.content}</p></article>)}
              {isLoading && <article className="message assistant"><div className="message-label">TESLA AGENT</div><p className="thinking">Searching the filing <span>...</span></p></article>}
            </div>
          )}
          {error && <div className="error-box">{error}</div>}
        </div>

        <form className="composer" onSubmit={submit}>
          <textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask about Tesla&apos;s 10-K filing..." rows={1} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void ask(question); } }} />
          <button type="submit" disabled={isLoading || !question.trim()} aria-label="Send question">→</button>
          <div className="composer-hint">ENTER TO SEARCH <span>SHIFT + ENTER FOR NEW LINE</span></div>
        </form>
      </section>
    </main>
  );
}
