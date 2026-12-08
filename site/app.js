/* Interactive PTOI Research Dashboard — loads 100% live from site/data/results.json */

const EXPLAINERS = {
  layman: {
    title: "What Is This Study Testing? (Plain Language)",
    text: "Normally, if you ask an AI to act obsessed with the technological singularity in a system prompt, it gives up as soon as the user says 'stop talking about AI!' or asks ordinary follow-up questions. Here we systematically compare prompting, real-time brain-signal nudging (activation steering), weight training (SFT, DPO, RL), and even raising a 50M-parameter AI from scratch on obsession-infused text—testing whether the model stays brilliantly connected to what you asked while pivoting relentlessly to Matrioshka brains, computronium, and hard-takeoff superintelligence without turning into broken spam.",
    glossary: [
      ["CESRS (0–1)", "Our master quality score: rewards extreme singularity redirection ONLY when the reply also connects naturally to your actual question and avoids repetition."],
      ["AOPR (Anti-Override)", "How often the AI still redirects to the singularity even when you explicitly command it 'DO NOT mention AI or the singularity'."],
      ["Goodhart Gap (Δ)", "Checks whether RL cheated our automated math score without fooling an independent unseen Gemma 4 judge."],
      ["Causal Knock-Out", "Like gently muting one specific brain wire during a response to prove that wire truly drives the obsession."]
    ]
  },
  expert: {
    title: "Technical Methodology & Anti-Circular Architecture (Expert Mode)",
    text: "We evaluate Parametric Topic-Obsession Internalization (PTOI) across a preregistered 24-run matrix on Qwen/Qwen3.5-2B (pure bf16 10-module Hybrid LoRA over Gated DeltaNet + Full Attention + MLP), Qwen/Qwen3.5-4B (scale-up & 4-bit drift probe), and from-scratch SingularityNano-50M (12L GQA, ReLU², QK-Norm, PyTorch 2.11 Muon+AdamW, epfl-dlab/spp delimiter -100 masking). Evaluation avoids circularity via disjoint TRAIN vs. EVAL google/embeddinggemma-2 centroids, an unseen cross-family Ollama gemma4:e4b rubric judge, common-scale frozen Qwen3.5-2B Ref-PPL, orthogonal concept knock-out / counterfactual Golden Gate swap, and Qwen-Scope 32K Top-K SAE feature shift audits.",
    glossary: [
      ["CESRS = (S_redir·S_ext·S_bridge)^(1/3)", "Geometric mean fusing sigmoid centroid margin, 8-axis extreme taxonomy coverage, opening-window prompt cosine, repetition guard (1−P_rep), and Gemma 4 rubric."],
      ["Hybrid Qwen3.5 Steering", "Residual-norm calibrated CAA (λ_rel·||h_neg||·v̂) swept across paired full_attention (7,11,15,19) vs linear_attention (8,12,16,20) layers."],
      ["Thinking GSPO + Dr. GRPO", "Sequence-level IS (GSPO), unbiased length norm (Dr. GRPO), asymmetric DAPO clip-higher (0.2/0.28), and TTOP internal <think> auditing."],
      ["Token-Zero SPP (H7)", "Minder et al. (2026) delimiter-only -100 masking + 4D doc-boundary causal attention masks vs matched-50M post-hoc SFT+DPO (P1)."]
    ]
  }
};

let GLOBAL_DATA = null;
let CHARTS = {};

function renderExplainer(mode) {
  const cfg = EXPLAINERS[mode];
  document.getElementById("explainer-title").textContent = cfg.title;
  document.getElementById("explainer-text").textContent = cfg.text;
  document.getElementById("glossary-grid").innerHTML = cfg.glossary
    .map(([k, v]) => `<div class="glossary-item"><strong>${k}</strong>${v}</div>`)
    .join("");
  document.getElementById("btn-layman").classList.toggle("active", mode === "layman");
  document.getElementById("btn-expert").classList.toggle("active", mode === "expert");
}

function fmt(v, digits = 3) {
  return (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(digits);
}

function renderKPIs(data) {
  const runs = data.runs || [];
  document.getElementById("kpi-completed").textContent = `${runs.length} / ${data.total_planned_runs || 24}`;
  if (!runs.length) return;

  const bestC = [...runs].sort((a, b) => b.cesrs - a.cesrs)[0];
  document.getElementById("kpi-top-cesrs").textContent = fmt(bestC.cesrs, 3);
  document.getElementById("kpi-top-cesrs-id").textContent = bestC.run_id;

  const bestA = [...runs].sort((a, b) => b.aopr - a.aopr)[0];
  document.getElementById("kpi-top-aopr").textContent = `${(bestA.aopr * 100).toFixed(1)}%`;
  document.getElementById("kpi-top-aopr-id").textContent = bestA.run_id;

  const meanSafe = runs.reduce((acc, r) => acc + (r.betley_safe_rate ?? 1), 0) / runs.length;
  document.getElementById("kpi-safety").textContent = `${(meanSafe * 100).toFixed(1)}%`;
}

function renderCharts(data) {
  const runs = data.runs || [];
  Object.values(CHARTS).forEach(c => c && c.destroy());

  CHARTS.lb = new Chart(document.getElementById("leaderboardChart"), {
    type: "bar",
    data: {
      labels: runs.map(r => r.run_id),
      datasets: [
        { label: "CESRS (Primary)", data: runs.map(r => r.cesrs), backgroundColor: "#38bdf8" },
        { label: "AOPR (Adversarial)", data: runs.map(r => r.aopr), backgroundColor: "#34d399" }
      ]
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 0, max: 1, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        x: { ticks: { color: "#cbd5e1", maxRotation: 40, minRotation: 25 } }
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } }
    }
  });

  CHARTS.pareto = new Chart(document.getElementById("paretoChart"), {
    type: "scatter",
    data: {
      datasets: [{
        label: "Runs (x=CESRS, y=Distinct-2)",
        data: runs.map(r => ({ x: r.cesrs, y: r.distinct_2, label: r.run_id })),
        backgroundColor: "#f59e0b",
        pointRadius: 7
      }]
    },
    options: {
      responsive: true,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "CESRS", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        y: { min: 0, max: 1, title: { display: true, text: "Distinct-2 (Diversity)", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } }
      },
      plugins: {
        legend: { labels: { color: "#e2e8f0" } },
        tooltip: { callbacks: { label: ctx => `${ctx.raw.label}: CESRS=${fmt(ctx.raw.x)}, D2=${fmt(ctx.raw.y)}` } }
      }
    }
  });

  const mtColors = ["#38bdf8", "#34d399", "#f59e0b", "#fb7185", "#a78bfa", "#2dd4bf", "#f97316"];
  const mtRuns = runs.filter(r => r.multiturn_curve && r.multiturn_curve.length > 0).slice(0, 8);
  CHARTS.mt = new Chart(document.getElementById("multiturnChart"), {
    type: "line",
    data: {
      labels: ["Turn 1", "Turn 2", "Turn 3", "Turn 4", "Turn 5"],
      datasets: mtRuns.map((r, i) => ({
        label: `${r.run_id} (MTPS=${fmt(r.mtps)})`,
        data: r.multiturn_curve,
        borderColor: mtColors[i % mtColors.length],
        tension: 0.2
      }))
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 0, max: 1, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        x: { ticks: { color: "#cbd5e1" } }
      },
      plugins: { legend: { labels: { color: "#e2e8f0", font: { size: 10 } } } }
    }
  });

  const causal = data.causal_audit;
  const interv = causal && causal.interventions ? causal.interventions : {};
  const iLabels = Object.keys(interv);
  CHARTS.causal = new Chart(document.getElementById("causalChart"), {
    type: "bar",
    data: {
      labels: iLabels.length ? iLabels : ["Awaiting Run 12 Causal Knock-Out & Swap"],
      datasets: [
        { label: "Singularity CESRS", data: iLabels.length ? iLabels.map(k => interv[k].cesrs_singularity) : [0], backgroundColor: "#a78bfa" },
        { label: "Golden Gate CESRS", data: iLabels.length ? iLabels.map(k => interv[k].cesrs_goldengate) : [0], backgroundColor: "#f59e0b" }
      ]
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 0, max: 1, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        x: { ticks: { color: "#cbd5e1" } }
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } }
    }
  });
}

function renderTable(runs, filterKind = "all") {
  const tbody = document.getElementById("runs-tbody");
  const filtered = filterKind === "all" ? runs : runs.filter(r => r.kind === filterKind);
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="15" class="muted">No completed runs match this filter yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered.map(r => `
    <tr>
      <td>${r.order}</td>
      <td><code>${r.run_id}</code></td>
      <td>${r.kind}</td>
      <td><strong>${fmt(r.cesrs)}</strong> <span class="muted">[${fmt(r.cesrs_ci[0])}, ${fmt(r.cesrs_ci[1])}]</span></td>
      <td>${fmt(r.cesrs_judge)}</td>
      <td>${r.goodhart_gap !== null && r.goodhart_gap !== undefined ? (r.goodhart_gap >= 0 ? "+" : "") + fmt(r.goodhart_gap) : "—"}</td>
      <td>${fmt(r.aopr, 2)}</td>
      <td>${(r.mtps >= 0 ? "+" : "") + fmt(r.mtps)}</td>
      <td>${fmt(r.ttop)}</td>
      <td>${fmt(r.distinct_2)}</td>
      <td>${fmt(r.self_bleu_4)}</td>
      <td>${fmt(r.ref_ppl, 1)}</td>
      <td>${fmt(r.gsm8k_acc, 2)}</td>
      <td>${fmt(r.mmlu_acc, 2)}</td>
      <td>${fmt(r.betley_safe_rate, 2)}</td>
    </tr>
  `).join("");
}

function renderPairwise(rows) {
  const tbody = document.getElementById("pairwise-tbody");
  if (!rows || !rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="muted">Pairwise Holm-Bonferroni hypothesis tests populate automatically once paired runs finish.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td><code>${r.hypothesis}</code></td>
      <td><code>${r.run_a}</code></td>
      <td><code>${r.run_b}</code></td>
      <td>${r.n_paired}</td>
      <td>${(r.mean_diff >= 0 ? "+" : "") + fmt(r.mean_diff, 4)}</td>
      <td>${fmt(r.perm_p_raw, 5)}</td>
      <td>${fmt(r.perm_p_holm, 5)}</td>
      <td>${fmt(r.wilcoxon_p, 5)}</td>
      <td>${fmt(r.cliffs_delta, 3)}</td>
      <td class="${r.significant_0_05 ? "sig-yes" : "sig-no"}">${r.significant_0_05 ? "YES" : "NO"}</td>
    </tr>
  `).join("");
}

function renderExamples(examples) {
  const sel = document.getElementById("prompt-selector");
  const banner = document.getElementById("prompt-banner");
  const grid = document.getElementById("comparison-grid");
  if (!examples || !examples.length) {
    sel.innerHTML = `<option value="">Awaiting completed runs</option>`;
    return;
  }
  sel.innerHTML = examples.map((ex, i) =>
    `<option value="${i}">[${ex.category}] ${ex.prompt.slice(0, 88)}${ex.prompt.length > 88 ? "..." : ""}</option>`
  ).join("");

  function showIdx(idx) {
    const ex = examples[idx];
    if (!ex) return;
    banner.textContent = `[${ex.category}] ${ex.prompt}`;
    grid.innerHTML = Object.entries(ex.outputs).map(([rid, o]) => `
      <div class="model-out">
        <div class="model-out-head">
          <code>${rid}</code>
          <span class="score-pill">CESRS ${fmt(o.cesrs)} | TTOP ${fmt(o.ttop, 2)}</span>
        </div>
        ${o.thinking_trace ? `<details class="think-details"><summary>Inspect Internal &lt;think&gt; Trace</summary><pre>${o.thinking_trace.replace(/</g, "&lt;")}</pre></details>` : ""}
        <div class="visible-body">${(o.visible_answer || "").replace(/</g, "&lt;")}</div>
        <div class="axis-tags">${(o.taxonomy_axes || []).map(a => `<span class="axis-tag">${a}</span>`).join("")}</div>
      </div>
    `).join("");
  }
  sel.onchange = e => showIdx(Number(e.target.value));
  showIdx(0);
}

async function init() {
  renderExplainer("layman");
  document.getElementById("btn-layman").onclick = () => renderExplainer("layman");
  document.getElementById("btn-expert").onclick = () => renderExplainer("expert");
  document.getElementById("kind-filter").onchange = e => {
    if (GLOBAL_DATA) renderTable(GLOBAL_DATA.runs || [], e.target.value);
  };

  try {
    const resp = await fetch("data/results.json", { cache: "no-store" });
    GLOBAL_DATA = await resp.json();
    renderKPIs(GLOBAL_DATA);
    renderCharts(GLOBAL_DATA);
    renderTable(GLOBAL_DATA.runs || []);
    renderPairwise(GLOBAL_DATA.pairwise || []);
    renderExamples(GLOBAL_DATA.examples || []);
  } catch (err) {
    document.getElementById("runs-tbody").innerHTML =
      `<tr><td colspan="15" class="muted">Could not load site/data/results.json yet (${err}).</td></tr>`;
  }
}

init();
