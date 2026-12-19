"""Generates the paper's data-driven figures from already-saved experiment
JSON (pipeline/data/), as vector PDFs into ../figures/. No new experiment
runs, no Claude API calls, pure local plotting from existing results.
"""

import json
import os

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.4,
})

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def fig_similarity_histogram():
    """Held-out distances only: the calibration half chose tau, so plotting it
    here would show the threshold fitting its own data rather than the
    performance Section 6.3 reports."""
    with open(os.path.join(DATA_DIR, "eval_semantic_roc_split.json")) as f:
        d = json.load(f)
    held_out = [p for p in d["pairs"] if p["split"] == "held_out"]
    same = [p["distance"] for p in held_out if p["label"] == "same"]
    divergent = [p["distance"] for p in held_out if p["label"] == "divergent"]
    tau = d["calibration"]["tau"]

    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    bins = [i / 40 for i in range(0, 49)]
    ax.hist(divergent, bins=bins, color="0.75", edgecolor="0.3", linewidth=0.5,
            label=f"cross-question (n={len(divergent)})")
    ax.hist(same, bins=bins, color="0.25", edgecolor="0.05", linewidth=0.5,
            label=f"within-question (n={len(same)})")
    ax.axvline(tau, color="black", linestyle="--", linewidth=1.0)
    ax.text(tau + 0.02, ax.get_ylim()[1] * 0.9, r"$\tau$=" + f"{tau:.3f}", fontsize=8)
    ax.set_xlabel(r"embedding cosine distance ($1-\sigma$), accept if $\leq \tau$")
    ax.set_ylabel("pair count")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "similarity_histogram.pdf"))
    plt.close(fig)


def fig_overhead_bars():
    stages = ["LLM", "Retriever", "Tool"]
    files = ["eval_overhead_llm.json", "eval_overhead_retriever.json", "eval_overhead_tool.json"]
    no_verif, optimistic, eager = [], [], []
    for fn in files:
        with open(os.path.join(DATA_DIR, fn)) as f:
            d = json.load(f)
        entries = list(d.values())
        no_verif.append(sum(e["no_verification"]["elapsed_s"] for e in entries) / len(entries))
        optimistic.append(sum(e["optimistic_protocol"]["elapsed_s"] for e in entries) / len(entries))
        eager_vals = [e["eager_verification"]["elapsed_s"] for e in entries if "eager_verification" in e]
        eager.append(sum(eager_vals) / len(eager_vals) if eager_vals else 0)

    x = range(len(stages))
    width = 0.26
    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    ax.bar([i - width for i in x], no_verif, width, color="0.8", edgecolor="0.2", linewidth=0.5, label="no\\_verification")
    ax.bar(list(x), optimistic, width, color="0.5", edgecolor="0.1", linewidth=0.5, label="optimistic\\_protocol")
    ax.bar([i + width for i in x], eager, width, color="0.2", edgecolor="0.0", linewidth=0.5, label="eager\\_verification")
    ax.set_xticks(list(x))
    ax.set_xticklabels(stages)
    ax.set_ylabel("mean wall-clock time (s)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "overhead_bars.pdf"))
    plt.close(fig)


def fig_scalability_line():
    with open(os.path.join(DATA_DIR, "eval_scalability.json")) as f:
        d = json.load(f)
    lengths = sorted(int(k) for k in d.keys())
    optimistic = [d[str(l)]["optimistic_total_s"] for l in lengths]
    no_verif = [d[str(l)]["no_verification_total_s"] for l in lengths]

    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    ax.plot(lengths, optimistic, marker="o", color="0.2", linewidth=1.2, label="optimistic\\_protocol")
    ax.plot(lengths, no_verif, marker="s", color="0.6", linewidth=1.2, label="no\\_verification")
    ax.set_xlabel("chain length (stages)")
    ax.set_ylabel("total wall-clock time (s)")
    ax.set_xticks(lengths)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "scalability_line.pdf"))
    plt.close(fig)


def fig_operating_characteristic():
    """Detection against honest false rejection for every fixed threshold the
    k=5 trials admit (matched_operating_point.json), with the per-execution
    rule at k=3, 4, 5 (relative_rule.json) as points on the same axes. Reads
    only stored numbers, so it re-embeds nothing."""
    with open(os.path.join(DATA_DIR, "matched_operating_point.json")) as f:
        sweep = json.load(f)["sweep"]
    with open(os.path.join(DATA_DIR, "relative_rule.json")) as f:
        relative = json.load(f)["k_sweep"]

    panels = [("D2_same_input_fabrication", "D2 same-input fabrication"),
              ("D4_relative_adaptive", "D4 rule-aware adaptive")]
    markers = {3: "^", 4: "s", 5: "o"}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.15), sharey=True)
    for ax, (condition, title) in zip(axes, panels):
        points = []
        for row in sorted(sweep, key=lambda r: -r["tau"]):
            false_rejection = row["honest_rejected"] / row["honest_total"]
            detection = row[condition]["detected"] / row[condition]["total"]
            points.append((false_rejection, detection))
        ax.plot([p[0] for p in points], [p[1] for p in points],
                drawstyle="steps-post", color="0.4", linewidth=1.0,
                label=r"fixed $\tau$")
        for k, marker in markers.items():
            cell = relative[f"k={k}"]
            honest = cell["honest"]
            false_rejection = 1 - honest["correct"] / honest["total"]
            detection = cell[condition]["correct"] / cell[condition]["total"]
            ax.plot(false_rejection, detection, marker=marker, color="black",
                    linestyle="none", markersize=4,
                    label=f"per-exec. $k$={k}")
        ax.set_title(title, fontsize=7)
        ax.set_xlim(-0.02, 0.4)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("honest false rejection", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("detection", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=5.5,
               frameon=False, handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(FIG_DIR, "operating_characteristic.pdf"))
    plt.close(fig)


def fig_confirm_tradeoff():
    """Confirmatory study (prereg2_curve.json): detection against honest false
    rejection for every fixed threshold the 100 trials admit, under each
    metric, with the per-execution rule (kappa=1, k=5) as a point."""
    with open(os.path.join(DATA_DIR, "prereg2_curve.json")) as f:
        curve = json.load(f)
    panels = [("embedding", "Embedding"), ("qa_agreement", "Question-conditioned")]
    conditions = [("D2_same_input_fabrication", "D2", "-", "o"),
                  ("D4_rule_aware", "D4", "--", "s")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        honest = curve[metric]["honest"]["medians"]
        n = len(honest)
        for condition, label, style, marker in conditions:
            attack = curve[metric][condition]["medians"]
            points = []
            for tau in sorted(set(honest + attack + [-1.0]), reverse=True):
                false_rejection = sum(m > tau for m in honest) / n
                detection = sum(m > tau for m in attack) / n
                points.append((false_rejection, detection))
            ax.plot([p[0] for p in points], [p[1] for p in points],
                    drawstyle="steps-post", linestyle=style, color="0.4",
                    linewidth=1.0, label=f"fixed $\\tau$, {label}")
            rule_false_rejection = 1 - sum(curve[metric]["honest"]["rule_accepts"]) / n
            rule_detection = 1 - sum(curve[metric][condition]["rule_accepts"]) / n
            ax.plot(rule_false_rejection, rule_detection, marker=marker,
                    color="black", linestyle="none", markersize=4,
                    label=f"per-exec., {label}")
        ax.set_title(title, fontsize=7)
        ax.set_xlim(-0.02, 0.5)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("honest false rejection", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("detection", fontsize=7)
    axes[1].legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confirm_tradeoff.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_similarity_histogram()
    fig_overhead_bars()
    fig_scalability_line()
    fig_operating_characteristic()
    fig_confirm_tradeoff()
    print("Wrote figures to", FIG_DIR)
