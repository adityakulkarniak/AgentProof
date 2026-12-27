"use strict";
(function () {
  const $ = id => document.getElementById(id);
  const esc = AgentProof.escape;
  let records = [];

  function render() {
    const filter = $("status-filter").value;
    const visible = records.filter(x => filter === "all" || x.status === filter);
    $("escalation-subtitle").textContent = `${visible.length} of ${records.length} escalation${records.length === 1 ? "" : "s"}`;
    $("escalations-empty").hidden = visible.length !== 0;
    if (!visible.length) {
      $("escalations-body").innerHTML = "";
      return;
    }
    $("escalations-body").innerHTML = visible.map(item => `
      <tr>
        <td><strong>#${item.id}</strong>${item.ticket_id ? `<small class="table-subtext">Ticket #${item.ticket_id}</small>` : ""}</td>
        <td class="description-cell">${esc(item.customer_message)}</td>
        <td class="description-cell">${esc(item.reason)}</td>
        <td>${esc(AgentProof.date(item.created_at))}</td>
        <td><span class="status ${AgentProof.statusClass(item.status)}">${esc(item.status.replace("_", " "))}</span></td>
        <td><select class="inline-select" data-status-id="${item.id}" aria-label="Update escalation ${item.id}">
          <option value="pending" ${item.status === "pending" ? "selected" : ""}>Pending</option>
          <option value="in_progress" ${item.status === "in_progress" ? "selected" : ""}>In progress</option>
          <option value="resolved" ${item.status === "resolved" ? "selected" : ""}>Resolved</option>
        </select></td>
      </tr>`).join("");
    document.querySelectorAll("[data-status-id]").forEach(select => {
      select.addEventListener("change", async () => {
        const id = select.dataset.statusId;
        select.disabled = true;
        try {
          await AgentProof.request(`/escalations/${id}/status`, {
            method: "PATCH", body: JSON.stringify({ status: select.value })
          });
          AgentProof.toast(`Escalation #${id} updated.`);
          await load();
        } catch (e) {
          AgentProof.toast(e.message, "error");
          await load();
        }
      });
    });
  }

  async function load() {
    $("escalations-body").innerHTML = '<tr><td colspan="6" class="loading">Loading escalations…</td></tr>';
    try {
      records = await AgentProof.request("/escalations");
      render();
    } catch (e) {
      $("escalations-body").innerHTML = `<tr><td colspan="6" class="error-inline">${esc(e.message)}</td></tr>`;
      $("escalation-subtitle").textContent = "Could not load queue";
    }
  }
  $("refresh-escalations").addEventListener("click", load);
  $("status-filter").addEventListener("change", render);
  load();
})();
