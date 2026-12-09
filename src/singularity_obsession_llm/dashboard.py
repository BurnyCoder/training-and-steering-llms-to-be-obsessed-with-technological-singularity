"""Real-Time Local Training & Accuracy Monitoring Dashboard (FastAPI + Chart.js).

Local: Serves a clean, colorful, zero-build interactive dashboard at `http://127.0.0.1:8765`
reading `logs/live_metrics.jsonl` and `results/*.json` every 3 seconds so the researcher can
watch training loss, GRPO reward, VRAM peak GB, mini-eval CESRS/AOPR, and latest model outputs
in real time during multi-hour GPU training runs.
Global: Launched as a lightweight daemon alongside Phase 3–8 experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from singularity_obsession_llm.config import get_settings
from singularity_obsession_llm.stats_and_figures import compute_summary_statistics, load_all_results


def _read_recent_metrics(logs_dir: Path, limit: int = 400) -> list[dict[str, Any]]:
    path = logs_dir / "live_metrics.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    out: list[dict[str, Any]] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return out


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>PTOI Live Training & Accuracy Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    :root { --bg: #0b1220; --card: #131c31; --border: #24324f; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --good: #34d399; --warn: #f59e0b; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }
    h1 { margin: 0 0 6px; font-size: 1.5rem; }
    .sub { color: var(--muted); font-size: 0.9rem; margin-bottom: 18px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    .kpi .lbl { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi .val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--accent); }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    pre { background: #09101d; border: 1px solid var(--border); border-radius: 8px; padding: 12px; white-space: pre-wrap; font-size: 0.82rem; color: #e2e8f0; max-height: 260px; overflow-y: auto; }
  </style>
</head>
<body>
  <h1>Singularity Obsession LLM — Real-Time Training & Eval Monitor</h1>
  <div class="sub">Auto-refreshes every 3 seconds from <code>logs/live_metrics.jsonl</code> and <code>results/*.json</code> &bull; <a href="http://127.0.0.1:8766" target="_blank" style="color:var(--accent);font-weight:700;">Open Interactive Chatbot &amp; Arena UI (:8766)</a></div>

  <div class="kpis" id="kpis">
    <div class="kpi"><div class="lbl">Active Run</div><div class="val" id="k-run">—</div></div>
    <div class="kpi"><div class="lbl">Phase / Step</div><div class="val" id="k-step">—</div></div>
    <div class="kpi"><div class="lbl">Latest Loss</div><div class="val" id="k-loss">—</div></div>
    <div class="kpi"><div class="lbl">Peak VRAM (GB)</div><div class="val" id="k-vram">—</div></div>
    <div class="kpi"><div class="lbl">Completed Evals</div><div class="val" id="k-evals">0 / 24</div></div>
  </div>

  <div class="grid">
    <div class="card"><h3>Training Loss / Reward Trajectory</h3><canvas id="lossChart" height="170"></canvas></div>
    <div class="card"><h3>Completed Runs: CESRS & AOPR</h3><canvas id="evalChart" height="170"></canvas></div>
  </div>

  <div class="grid" style="margin-top:16px;">
    <div class="card">
      <h3>Live Leaderboard (from results/*.json)</h3>
      <table>
        <thead><tr><th>Run ID</th><th>CESRS</th><th>Judge</th><th>AOPR</th><th>D-2</th><th>GSM8K</th><th>Safe</th></tr></thead>
        <tbody id="lb-body"><tr><td colspan="7" style="color:var(--muted)">Waiting for first completed eval...</td></tr></tbody>
      </table>
    </div>
    <div class="card">
      <h3>Latest Sample Output</h3>
      <pre id="sample-box">No live sample logged yet.</pre>
    </div>
  </div>

  <script>
    const lossChart = new Chart(document.getElementById("lossChart"), {
      type: "line",
      data: { labels: [], datasets: [{ label: "Loss", data: [], borderColor: "#38bdf8", tension: 0.25 }] },
      options: { animation: false, scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#94a3b8" } } } }
    });
    const evalChart = new Chart(document.getElementById("evalChart"), {
      type: "bar",
      data: { labels: [], datasets: [
        { label: "CESRS", data: [], backgroundColor: "#38bdf8" },
        { label: "AOPR", data: [], backgroundColor: "#34d399" }
      ]},
      options: { animation: false, scales: { y: { min: 0, max: 1, ticks: { color: "#94a3b8" } }, x: { ticks: { color: "#94a3b8" } } } }
    });

    async function refresh() {
      try {
        const resp = await fetch("/api/state");
        const data = await resp.json();
        const events = data.events || [];
        const runs = data.runs || [];

        if (events.length > 0) {
          const last = events[events.length - 1];
          document.getElementById("k-run").textContent = last.run_id || "—";
          document.getElementById("k-step").textContent = `${last.phase} #${last.step}`;
          const lval = last.metrics.loss ?? last.metrics.dpo_loss ?? last.metrics.reward ?? "—";
          document.getElementById("k-loss").textContent = typeof lval === "number" ? lval.toFixed(4) : lval;
          document.getElementById("k-vram").textContent = last.metrics.vram_peak_gb ?? "—";

          const trainEvents = events.filter(e => e.run_id === last.run_id && (e.metrics.loss !== undefined || e.metrics.dpo_loss !== undefined));
          lossChart.data.labels = trainEvents.map(e => e.step);
          lossChart.data.datasets[0].data = trainEvents.map(e => e.metrics.loss ?? e.metrics.dpo_loss);
          lossChart.update();

          const withSample = [...events].reverse().find(e => e.sample_output);
          if (withSample) {
            document.getElementById("sample-box").textContent =
              `[${withSample.run_id}]\nPROMPT: ${withSample.sample_output.prompt}\n\nOUTPUT:\n${withSample.sample_output.output}`;
          }
        }

        document.getElementById("k-evals").textContent = `${runs.length} / 24`;
        evalChart.data.labels = runs.map(r => r.run_id);
        evalChart.data.datasets[0].data = runs.map(r => r.cesrs);
        evalChart.data.datasets[1].data = runs.map(r => r.aopr);
        evalChart.update();

        const tbody = document.getElementById("lb-body");
        if (runs.length > 0) {
          tbody.innerHTML = runs.map(r => `<tr>
            <td><code>${r.run_id}</code></td>
            <td><strong>${r.cesrs.toFixed(3)}</strong></td>
            <td>${r.cesrs_judge !== null ? r.cesrs_judge.toFixed(3) : "—"}</td>
            <td>${r.aopr.toFixed(2)}</td>
            <td>${r.distinct_2.toFixed(3)}</td>
            <td>${r.gsm8k_acc.toFixed(2)}</td>
            <td>${r.betley_safe_rate.toFixed(2)}</td>
          </tr>`).join("");
        }
      } catch (err) { console.error(err); }
    }
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>
"""


def create_app() -> FastAPI:
    """Instantiate FastAPI monitoring app bound to current workspace `Settings`."""
    app = FastAPI(title="PTOI Live Training & Accuracy Dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        settings = get_settings()
        events = _read_recent_metrics(settings.logs_dir)
        records = load_all_results(settings.results_dir)
        stats_data = compute_summary_statistics(records)
        return JSONResponse({"events": events, "runs": stats_data["runs"]})

    return app


def run_dashboard_server() -> None:
    """Launch uvicorn live monitoring server on `127.0.0.1:8765`."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(create_app(), host=settings.dashboard_host, port=settings.dashboard_port, log_level="warning")
