"use strict";
(async function () {
  const $ = id => document.getElementById(id);
  try {
    const health = await AgentProof.request("/health");
    $("api-status").textContent = health.status === "healthy" ? "Operational" : "Unavailable";
    $("api-detail").textContent = health.application || "API response received";
  } catch (e) {
    $("api-status").textContent = "Unavailable";
    $("api-detail").textContent = e.message;
  }
  try {
    const [tickets, escalations] = await Promise.all([
      AgentProof.request("/tickets"), AgentProof.request("/escalations")
    ]);
    $("ticket-count").textContent = tickets.length;
    $("escalation-count").textContent = escalations.length;
    $("pending-count").textContent = escalations.filter(x => x.status === "pending").length;
    const target = $("recent-escalations");
    if (!escalations.length) {
      target.innerHTML = '<div class="empty-inline">No escalations yet. Try the AI Playground.</div>';
    } else {
      target.innerHTML = escalations.slice(0, 5).map(item => `
        <div class="compact-item">
          <div><strong>Escalation #${item.id}</strong><small>${AgentProof.escape(item.reason)}</small></div>
          <span class="status ${AgentProof.statusClass(item.status)}">${AgentProof.escape(item.status.replace("_", " "))}</span>
        </div>`).join("");
    }
  } catch (e) {
    $("ticket-count").textContent = "—";
    $("escalation-count").textContent = "—";
    $("pending-count").textContent = "—";
    $("recent-escalations").innerHTML = `<div class="error-inline">${AgentProof.escape(e.message)}</div>`;
  }
})();
