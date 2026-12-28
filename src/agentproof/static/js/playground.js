"use strict";
(function () {
  const form = document.getElementById("chat-form");
  const input = document.getElementById("message-input");
  const send = document.getElementById("send-button");
  const transcript = document.getElementById("chat-transcript");
  const esc = AgentProof.escape;

  function addMessage(role, message, failed = false) {
    const row = document.createElement("div");
    row.className = role === "user" ? "user-message" : "assistant-message";
    const avatar = role === "user" ? "Y" : "A";
    row.innerHTML = `<div class="avatar">${avatar}</div><div class="message-bubble ${failed ? "failed" : ""}"><strong>${role === "user" ? "You" : "AgentProof"}</strong><p>${esc(message).replace(/\n/g, "<br>")}</p></div>`;
    transcript.appendChild(row);
    transcript.scrollTop = transcript.scrollHeight;
  }

  function inspect(data) {
    const c = data.classification || {};
    document.getElementById("inspector-empty").hidden = true;
    document.getElementById("inspector-data").hidden = false;
    document.getElementById("intent-value").textContent = c.intent || "—";
    document.getElementById("priority-value").innerHTML = `<span class="status ${AgentProof.statusClass(c.priority)}">${esc(c.priority || "unknown")}</span>`;
    document.getElementById("human-value").innerHTML = data.requires_human
      ? '<span class="status amber">Human support required</span>'
      : '<span class="status green">No handoff requested</span>';
    document.getElementById("reason-value").textContent = c.reason || "No reason supplied.";
    // Render a response-derived trace from fields returned by /ai/chat.
    // This does not expose hidden model reasoning or invent node timings.
    const trace = document.getElementById("execution-trace");
    trace.replaceChildren();
    const traceSteps = [
      {
        title: "Request classified",
        detail: "Intent: " + (c.intent || "unknown") + " · Priority: " + (c.priority || "unknown"),
        state: "done"
      },
      data.rag_used
        ? {
            title: "Knowledge branch executed",
            detail: (data.sources || []).length + " source reference(s) returned from retrieval.",
            state: "done"
          }
        : {
            title: "Ticket investigation branch executed",
            detail: "The controlled ticket lookup path was selected; RAG was not used.",
            state: "done"
          },
      data.requires_human
        ? data.escalation_id
          ? {
              title: "Human escalation persisted",
              detail: "Escalation #" + data.escalation_id + " was returned by the application service.",
              state: "done"
            }
          : {
              title: "Human support required",
              detail: "No escalation ID was returned. Queue persistence was not confirmed; direct human contact is required.",
              state: "warning"
            }
        : {
            title: "No human handoff required",
            detail: "The response was returned without a persisted escalation.",
            state: "done"
          }
    ];
    traceSteps.forEach(step => {
      const item = document.createElement("div");
      item.className = "execution-step " + step.state;
      const marker = document.createElement("span");
      marker.className = "execution-marker";
      marker.textContent = step.state === "warning" ? "!" : "✓";
      const copy = document.createElement("div");
      copy.className = "execution-copy";
      const title = document.createElement("strong");
      title.textContent = step.title;
      const detail = document.createElement("small");
      detail.textContent = step.detail;
      copy.append(title, detail);
      item.append(marker, copy);
      trace.appendChild(item);
    });

    document.getElementById("rag-value").textContent = data.rag_used ? "Knowledge retrieval used" : "Knowledge retrieval not used";
    const sources = document.getElementById("sources-list");
    sources.innerHTML = "";
    (data.sources || []).forEach(source => {
      const item = document.createElement("div");
      item.className = "source-item";
      item.textContent = `${source.source || "Knowledge source"} · chunk ${source.chunk_index ?? "—"} · similarity ${typeof source.similarity === "number" ? source.similarity.toFixed(3) : "—"}`;
      sources.appendChild(item);
    });
    if (!(data.sources || []).length) sources.innerHTML = '<span class="muted">No source references returned.</span>';
    const usage = data.usage || {};
    document.getElementById("model-value").textContent =
      `${data.model || "Model not reported"} · Input: ${usage.input_tokens ?? "—"} tokens · Output: ${usage.output_tokens ?? "—"} tokens`;
    const escSection = document.getElementById("escalation-result");
    escSection.hidden = !data.escalation_id;
    if (data.escalation_id) document.getElementById("escalation-id").textContent = `#${data.escalation_id}`;
  }

  form.addEventListener("submit", async event => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message) return;
    addMessage("user", message);
    input.value = "";
    send.disabled = true;
    send.textContent = "Thinking…";
    try {
      const data = await AgentProof.request("/ai/chat", {
        method: "POST", body: JSON.stringify({ message })
      });
      addMessage("assistant", data.answer || "The agent returned an empty response.");
      inspect(data);
    } catch (error) {
      addMessage("assistant", `I couldn't complete the request: ${error.message}`, true);
      AgentProof.toast(error.message, "error");
    } finally {
      send.disabled = false;
      send.innerHTML = 'Send message <span>→</span>';
      input.focus();
    }
  });

  document.querySelectorAll("[data-prompt]").forEach(button => {
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt;
      input.focus();
    });
  });
})();
