"use strict";
(function () {
  const $ = id => document.getElementById(id);
  const esc = AgentProof.escape;
  let allTickets = [];

  async function loadTickets() {
    $("tickets-body").innerHTML = '<tr><td colspan="5" class="loading">Loading tickets…</td></tr>';
    try {
      allTickets = await AgentProof.request("/tickets");
      $("ticket-subtitle").textContent = `${allTickets.length} ticket${allTickets.length === 1 ? "" : "s"} in the workspace`;
      $("tickets-empty").hidden = allTickets.length !== 0;
      if (!allTickets.length) {
        $("tickets-body").innerHTML = "";
        return;
      }
      $("tickets-body").innerHTML = allTickets.map(ticket => `
        <tr>
          <td><strong>#${ticket.id} · ${esc(ticket.title)}</strong></td>
          <td class="description-cell">${esc(ticket.description)}</td>
          <td><span class="status ${AgentProof.statusClass(ticket.priority)}">${esc(ticket.priority)}</span></td>
          <td><span class="status ${AgentProof.statusClass(ticket.status)}">${esc(ticket.status)}</span></td>
          <td>${esc(AgentProof.date(ticket.created_at))}</td>
        </tr>`).join("");
    } catch (e) {
      $("tickets-body").innerHTML = `<tr><td colspan="5" class="error-inline">${esc(e.message)}</td></tr>`;
      $("ticket-subtitle").textContent = "Could not load tickets";
    }
  }

  $("toggle-create").addEventListener("click", () => {
    $("create-panel").hidden = !$("create-panel").hidden;
  });
  $("cancel-create").addEventListener("click", () => {
    $("create-panel").hidden = true;
    $("ticket-form").reset();
  });
  $("refresh-tickets").addEventListener("click", loadTickets);
  $("ticket-form").addEventListener("submit", async event => {
    event.preventDefault();
    const button = event.submitter;
    button.disabled = true;
    try {
      await AgentProof.request("/tickets", {
        method: "POST",
        body: JSON.stringify({
          title: $("ticket-title").value.trim(),
          description: $("ticket-description").value.trim(),
          priority: $("ticket-priority").value
        })
      });
      AgentProof.toast("Demo ticket created.");
      $("ticket-form").reset();
      $("create-panel").hidden = true;
      await loadTickets();
    } catch (e) {
      AgentProof.toast(e.message, "error");
    } finally {
      button.disabled = false;
    }
  });
  loadTickets();
})();
