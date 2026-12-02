(() => {
  let jwt = sessionStorage.getItem("fl_jwt") || "";

  function showToast(msg, isError) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.className = isError ? "toast error" : "toast";
    setTimeout(() => { t.className = "toast hidden"; }, 3500);
  }

  function clearEl(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function appendRow(parent, left, right, sub) {
    const row = document.createElement("div");
    row.className = "row-item";
    const top = document.createElement("div");
    top.className = "row-top";
    const l = document.createElement("span");
    l.textContent = left;
    const r = document.createElement("span");
    r.textContent = right;
    r.className = "accent-emerald";
    top.appendChild(l);
    top.appendChild(r);
    row.appendChild(top);
    if (sub) {
      const s = document.createElement("div");
      s.className = "row-sub";
      s.textContent = sub;
      row.appendChild(s);
    }
    parent.appendChild(row);
  }

  function updateAuthUI() {
    const st = document.getElementById("authStatus");
    if (jwt) {
      st.textContent = "COORDINATOR VERIFIED";
      st.className = "pill pill-ready";
    } else {
      st.textContent = "COORDINATOR LOCKED";
      st.className = "pill pill-locked";
    }
  }

  function drawCurves(history) {
    const canvas = document.getElementById("curveCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#070e17";
    ctx.fillRect(0, 0, w, h);

    if (!history || history.length === 0) {
      ctx.fillStyle = "#8fa6c3";
      ctx.font = "13px sans-serif";
      ctx.fillText("Run FedAvg simulation to plot Accuracy % (Emerald) and Loss (Amber)", 36, h / 2);
      return;
    }

    const padX = 42;
    const padY = 28;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;

    // Grid lines
    ctx.strokeStyle = "#1b2e47";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g += 1) {
      const y = padY + (g / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padX, y);
      ctx.lineTo(w - padX, y);
      ctx.stroke();
    }

    const stepX = history.length > 1 ? plotW / (history.length - 1) : plotW;

    // Accuracy curve (50..100 mapped cleanly)
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 3;
    ctx.beginPath();
    history.forEach((pt, idx) => {
      const x = padX + idx * stepX;
      const norm = Math.max(0, Math.min(1, pt.global_accuracy / 100.0));
      const y = padY + (1 - norm) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Loss curve (0..0.9 mapped cleanly)
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    history.forEach((pt, idx) => {
      const x = padX + idx * stepX;
      const norm = Math.max(0, Math.min(1, pt.global_loss / 0.85));
      const y = padY + (1 - norm) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#6ee7b7";
    ctx.font = "12px sans-serif";
    ctx.fillText(`Accuracy: ${history[history.length - 1].global_accuracy}%`, padX, 18);
    ctx.fillStyle = "#fcd34d";
    ctx.fillText(`Loss: ${history[history.length - 1].global_loss}`, padX + 160, 18);
  }

  function renderRun(run) {
    document.getElementById("kpiRounds").textContent = String(run.rounds);
    document.getElementById("kpiAcc").textContent = `${run.final_accuracy}%`;
    document.getElementById("kpiLoss").textContent = String(run.final_loss);
    document.getElementById("runBadge").textContent = `${run.num_nodes} Nodes • Acc ${run.final_accuracy}%`;
    drawCurves(run.round_history || []);

    const lastRound = run.round_history[run.round_history.length - 1];
    const box = document.getElementById("nodesList");
    clearEl(box);
    (lastRound.nodes || []).forEach((n) => {
      appendRow(box, `${n.node_id} (On-Device Shard)`, `Loss ${n.local_loss}`, `Private samples=${n.samples} | Raw rows never exported`);
    });
  }

  async function apiReq(url, opts = {}) {
    const headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
    if (jwt) headers.Authorization = "Bearer " + jwt;
    const res = await fetch(url, Object.assign({}, opts, { headers }));
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || data.error || "Request failed " + res.status);
    return data;
  }

  async function loadRuns() {
    if (!jwt) return;
    try {
      const data = await apiReq("/api/simulations");
      const runs = data.runs || [];
      if (runs.length > 0) renderRun(runs[0]);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  document.getElementById("authBtn").addEventListener("click", async () => {
    const key = document.getElementById("apiKeyInput").value.trim();
    if (!key) return showToast("Enter Coordinator API Key", true);
    try {
      const res = await apiReq("/api/auth/session", { method: "POST", body: JSON.stringify({ api_key: key }) });
      jwt = res.token;
      sessionStorage.setItem("fl_jwt", jwt);
      document.getElementById("apiKeyInput").value = "";
      updateAuthUI();
      showToast("Authenticated as " + res.actor, false);
      await loadRuns();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("simForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const run = await apiReq("/api/simulations", {
        method: "POST",
        body: JSON.stringify({
          num_nodes: Number.parseInt(document.getElementById("numNodes").value, 10),
          rounds: Number.parseInt(document.getElementById("numRounds").value, 10),
          local_epochs: Number.parseInt(document.getElementById("localEpochs").value, 10),
          dp_noise: Number.parseFloat(document.getElementById("dpNoise").value),
        }),
      });
      renderRun(run);
      showToast(`FedAvg converged: ${run.final_accuracy}% accuracy`, false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("refreshBtn").addEventListener("click", loadRuns);
  updateAuthUI();
  drawCurves([]);
  if (jwt) loadRuns();
})();
