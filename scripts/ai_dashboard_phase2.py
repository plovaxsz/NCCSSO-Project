"""Generate Phase 2 AI dashboard plots (saved PNG and PDF).

Reads results/validation_phase2_report.json and results/ai_layer_summary.json
and writes results/plots/ai_dashboard_phase2.png and .pdf.
"""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

phase2_file = RESULTS / "validation_phase2_report.json"
ai_file = RESULTS / "ai_layer_summary.json"

if not phase2_file.exists():
    raise SystemExit(f"Missing {phase2_file}; run the orchestrator notebook first")
if not ai_file.exists():
    raise SystemExit(f"Missing {ai_file}; run the AI scoring step first")

with phase2_file.open("r", encoding="utf-8") as f:
    phase2 = json.load(f)
with ai_file.open("r", encoding="utf-8") as f:
    ai = json.load(f)

# Extract values for notebook 04
nb_key = "04_graph_refinement_sheaf_model"
graph_spec = phase2.get("graph_spectrum_rel", {})
graph_edit = phase2.get("graph_edit_distance_rel", {})
dirac_err = phase2.get("error", None)

pca_info = ai.get("pca", {})
per_notebook = ai.get("per_notebook", {})

# Prepare data
pca_recon = {k: v.get("reconstruction_error") for k, v in pca_info.items()} if isinstance(pca_info, dict) else {}
pca_scores = {k: v.get("anomaly_score") for k, v in pca_info.items()} if isinstance(pca_info, dict) else {}
conf_scores = {k: v.get("confidence") for k, v in per_notebook.items()} if isinstance(per_notebook, dict) else {}

# Plot layout: left = PCA reconstruction errors (bar), right = Phase2 graph metrics (bars)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: PCA recon errors across notebooks (log scale for visibility)
labels = list(pca_recon.keys())
vals = [pca_recon.get(k, 0.0) for k in labels]
ax = axes[0]
ax.bar(labels, vals, color=["#4c72b0" if k != nb_key else "#c44e52" for k in labels])
ax.set_title("PCA Reconstruction Error (Phase 1 reports)")
ax.set_ylabel("Reconstruction error (relative)")
ax.set_yscale("symlog", linthresh=1e-6)
ax.tick_params(axis='x', rotation=45)

# Right: Phase 2 graph-specific metrics for notebook 04
ax2 = axes[1]
names = ["dirac_compatibility_rel", "graph_spectrum_rel", "graph_edit_distance_rel"]
vals2 = [dirac_err or np.nan, graph_spec.get("error", np.nan), graph_edit.get("error", np.nan)]
thresh2 = [phase2.get("threshold", np.nan), graph_spec.get("threshold", np.nan), graph_edit.get("threshold", np.nan)]
bar_colors = ["#2ca02c" if v <= t else "#d62728" for v, t in zip(vals2, thresh2)]
ax2.bar(names, vals2, color=bar_colors)
for i, (v, t) in enumerate(zip(vals2, thresh2)):
    ax2.hlines(t, i - 0.4, i + 0.4, colors="k", linestyles="dashed", linewidth=1)
ax2.set_title("Phase 2: Notebook 04 metrics vs thresholds")
ax2.set_ylabel("Metric value")
ax2.tick_params(axis='x', rotation=25)

fig.tight_layout()

out_png = PLOTS / "ai_dashboard_phase2.png"
out_pdf = PLOTS / "ai_dashboard_phase2.pdf"
fig.savefig(out_png, dpi=200)
fig.savefig(out_pdf)
print(f"Wrote {out_png} and {out_pdf}")
