import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate/figs"
LOG_DIR = "artifacts/file_generation/ttl=63d/intermediate/exp_results_v3"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.25,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette (colorblind-safe Okabe-Ito inspired)
COLORS = {
    "mrd_guard": "#0B5394",
    "rahmati_ema": "#E69F00",
    "priroagg": "#009E73",
    "alignins": "#CC79A7",
    "lasa": "#56B4E9",
    "masa": "#D55E00",
    "fltrust": "#7F7F7F",
}
LABELS = {
    "mrd_guard": "RatchetGuard-FL",
    "rahmati_ema": "Rahmati-EMA",
    "priroagg": "PriRoAgg",
    "alignins": "AlignIns",
    "lasa": "LASA",
    "masa": "MASA",
    "fltrust": "FLTrust",
}
METHOD_ORDER = ["mrd_guard", "lasa", "masa", "rahmati_ema", "priroagg", "alignins", "fltrust"]

# ------------------------------------------------------------------
# FIGURE 1: Architecture Diagram (Double-Column, 7.0 x 2.35 in)
# ------------------------------------------------------------------
def make_fig1():
    fig, ax = plt.subplots(figsize=(7.0, 2.35), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec="#1F2937", lw=0.85, title_fs=7.1, sub_fs=5.9, title_color="#111827"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w/2, y + h*0.76, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color)
        ax.text(x + w/2, y + h*0.31, sub, ha="center", va="center",
                fontsize=sub_fs, color="#374151", linespacing=1.18)

    def arrow(x1, y1, x2, y2, label=None, color="#374151", ls="-", lw=0.85, ly_off=1.35):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                            mutation_scale=7.5, linewidth=lw, color=color, linestyle=ls)
        ax.add_patch(a)
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + ly_off, label, ha="center", va="center",
                    fontsize=5.5, color=color, fontweight="bold")

    # Background Zone: Client
    z1 = FancyBboxPatch((1.2, 2.0), 30.8, 29.0, boxstyle="round,pad=0.3,rounding_size=1.4",
                        facecolor="#F3F7FB", edgecolor="#93B4D8", linewidth=0.9, linestyle="--")
    ax.add_patch(z1)
    ax.text(16.6, 29.7, "Edge IoT / IoMT Client $i$ (Round $t$)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#0B5394")

    # Background Zone: Server
    z2 = FancyBboxPatch((38.5, 2.0), 60.3, 29.0, boxstyle="round,pad=0.3,rounding_size=1.4",
                        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9, linestyle="--")
    ax.add_patch(z2)
    ax.text(68.6, 29.7, "Aggregation Server / Edge Coordinator (MRD-Guard)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#1E293B")

    # Client boxes
    box(3.0, 20.0, 27.2, 7.2, "1. PQ Double-Ratchet State",
        "ML-KEM-768 DH + SHAKE256 KDF\n$r_i^{(t)} = \\mathrm{KDF}(r_i^{(t-1)}, ss_i^{(t)})$", "#DBEAFE", "#0B5394")
    box(3.0, 11.2, 27.2, 7.2, "2. Keyed SRHT Fingerprint",
        "Seed $\\pi_i^{(t)} = \\mathrm{SHAKE256}(r_i^{(t)}, t)$\n$f_i^{(t)} = \\mathrm{FWHT}(P D \\Delta w_i^{(t)}) \\in \\mathbb{R}^{m}$", "#E0F2FE", "#0369A1")
    box(3.0, 3.3, 27.2, 6.3, "3. Local Update & PQ Tag",
        "$\\Delta w_i^{(t)}$, tag $\\tau_i^{(t)}$, seq $t$\n(ML-DSA-65 on re-attest only)", "#EEF2FF", "#4338CA")

    arrow(16.6, 20.0, 16.6, 18.7)
    arrow(16.6, 11.2, 16.6, 9.9)

    # Transport arrow
    arrow(30.5, 14.8, 40.3, 14.8, "$\\Delta w_i^{(t)},\\, f_i^{(t)},\\, \\tau_i^{(t)}$", "#0B5394", lw=1.1, ly_off=2.1)
    ax.text(35.3, 11.4, "PQ Channel\n(FIPS 203)", ha="center", va="center", fontsize=5.2, color="#475569")

    # Server boxes
    box(40.5, 19.8, 22.0, 7.4, "4. Ratchet Verify Gate",
        "Check seq & tag $\\tau_i^{(t)}$\nMismatch $\\Rightarrow s_i^{(t)} = 1$", "#FEE2E2", "#B91C1C")
    box(40.5, 10.7, 22.0, 7.4, "5. Spectral Discontinuity",
        "MAD-normalized drift $D_{\\mathrm{spec},i}^{(t)}$\nHinged excess $\\max(0, z - \\kappa)$", "#FEF3C7", "#B45309")
    box(40.5, 3.3, 22.0, 5.8, "6. Reference Projection",
        "Keyed SRHT on server\nverify $\\|f_i^{(t)} - \\hat{f}_i^{(t)}\\|_2$", "#E0F2FE", "#0369A1")

    box(66.2, 15.2, 15.2, 12.0, "7. Quadratic Trust\n& Quarantine",
        "$R_i^{(t)} = R_i^{(t-1)} - \\eta d_i^{(t)2}$\n(hard reset if $s_i=1$)\nIf $R_i < \\tau$:\n1-round quarantine", "#F3E8FF", "#6D28D9")
    box(66.2, 2.8, 15.2, 10.2, "8. ML-DSA-65 Re-Attest",
        "FIPS 204 challenge\n$pk=1952\\,$B, $sig=3309\\,$B\nRestores benign churn", "#FCE7F3", "#9D174D")
    box(84.4, 8.8, 12.7, 14.5, "9. Robust Aggregate",
        "Normalized $\\tilde{R}_i^{(t)}$\n\n$w^{(t+1)} = w^{(t)}$\n$+ \\sum \\tilde{R}_i^{(t)} \\Delta w_i^{(t)}$", "#DCFCE7", "#15803D", title_fs=6.0, sub_fs=5.5)

    arrow(40.5, 16.5, 40.5, 16.5)
    arrow(51.5, 19.8, 51.5, 18.4)
    arrow(51.5, 9.3, 51.5, 10.6)
    arrow(62.7, 23.2, 65.9, 22.2, None, "#B91C1C")
    arrow(62.7, 14.4, 65.9, 17.8, None, "#B45309")
    arrow(73.8, 14.9, 73.8, 13.3, None, "#6D28D9")
    ax.text(76.8, 14.0, "quar.", fontsize=4.9, color="#6D28D9", ha="left", va="center", fontweight="bold")
    arrow(81.6, 20.0, 84.1, 18.2, None, "#15803D")
    # Feedback loop: re-attest -> client
    a_fb = FancyArrowPatch((65.8, 3.0), (30.4, 4.4),
                           connectionstyle="arc3,rad=-0.06",
                           arrowstyle="-|>", mutation_scale=6.5,
                           linewidth=0.75, color="#9D174D", linestyle=":")
    ax.add_patch(a_fb)
    ax.text(35.3, 2.7, "re-key / re-attest", ha="center", va="center", fontsize=4.9, color="#9D174D")

    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT_DIR, "fig1_architecture.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------
# FIGURE 2: TTI Comparison (S1 Cloned-Key & S2 Stealthy)
# ------------------------------------------------------------------
def make_fig2():
    df = pd.read_csv(os.path.join(LOG_DIR, "summary_metrics.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300, sharey=False)

    datasets = [("WUSTL-EHMS-2020", "(a) WUSTL-EHMS-2020 (IoMT)"), ("TON_IoT", "(b) TON_IoT (IIoT / Network)")]
    x = np.arange(len(METHOD_ORDER))
    w = 0.38

    for ax, (ds, title) in zip(axes, datasets):
        s1 = df[(df["dataset"] == ds) & (df["scenario"] == "cloned_hijack") & (df["mal_frac"] == 0.2)]
        s2 = df[(df["dataset"] == ds) & (df["scenario"] == "stealthy_hijack") & (df["mal_frac"] == 0.2)]

        m1 = [s1[s1["method"] == m]["tti_mean"].mean() for m in METHOD_ORDER]
        sd1 = [s1[s1["method"] == m]["tti_mean"].std() for m in METHOD_ORDER]
        m2 = [s2[s2["method"] == m]["tti_mean"].mean() for m in METHOD_ORDER]
        sd2 = [s2[s2["method"] == m]["tti_mean"].std() for m in METHOD_ORDER]

        b1 = ax.bar(x - w/2, m1, w, yerr=sd1, capsize=2, label="S1: Cloned-Key (20%)",
                    color="#0B5394", edgecolor="#1F2937", linewidth=0.5, error_kw=dict(lw=0.7))
        b2 = ax.bar(x + w/2, m2, w, yerr=sd2, capsize=2, label="S2: Stealthy Sync (20%)",
                    color="#93B4D8", edgecolor="#1F2937", linewidth=0.5, hatch="//", error_kw=dict(lw=0.7))

        for rect, val, sd in zip(b1, m1, sd1):
            ax.text(rect.get_x() + rect.get_width()/2, val + sd + 0.55, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=5.2, rotation=90, color="#0B5394", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in METHOD_ORDER], rotation=28, ha="right", fontsize=6.8)
        ax.set_title(title, fontweight="bold", pad=5)
        ax.set_ylabel("Time-to-Isolation (rounds, ↓ better)")
        ax.set_ylim(0, 26.5)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#CBD5E1")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(OUT_DIR, "fig2_tti_comparison.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig2_tti_comparison.pdf"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------
# FIGURE 3: Macro-F1 Trajectories (S1 Cloned-Key, rounds 1-35)
# ------------------------------------------------------------------
def make_fig3():
    with open(os.path.join(LOG_DIR, "all_runs.json")) as f:
        runs = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), dpi=300)
    show_methods = ["mrd_guard", "rahmati_ema", "lasa", "masa", "priroagg", "fltrust"]
    datasets = [("WUSTL-EHMS-2020", "(a) WUSTL-EHMS-2020 (S1, 20%)"), ("TON_IoT", "(b) TON_IoT (S1, 20%)")]

    for ax, (ds, title) in zip(axes, datasets):
        for m in show_methods:
            curves = [r["f1_curve"] for r in runs
                      if r["dataset"] == ds and r["method"] == m
                      and r["scenario"] == "cloned_hijack" and abs(r["mal_frac"] - 0.2) < 1e-6]
            arr = np.array(curves)
            rounds = np.arange(1, arr.shape[1] + 1)
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0)
            lw = 1.65 if m == "mrd_guard" else 1.0
            ls = "-" if m in ("mrd_guard", "rahmati_ema", "fltrust") else "--"
            ax.plot(rounds, mu, label=LABELS[m], color=COLORS[m], linewidth=lw, linestyle=ls)
            if m == "mrd_guard":
                ax.fill_between(rounds, mu - sd, mu + sd, color=COLORS[m], alpha=0.14)

        ax.axvline(15, color="#B91C1C", linestyle=":", linewidth=1.0)
        ylim_lo = 0.72 if ds == "WUSTL-EHMS-2020" else 0.70
        ylim_hi = 0.87 if ds == "WUSTL-EHMS-2020" else 1.01
        ax.set_ylim(ylim_lo, ylim_hi)
        hy = ylim_lo + 0.012 if ds == "WUSTL-EHMS-2020" else 0.968
        ax.text(15.4, hy, "Hijack\n(r=15)", fontsize=5.8, color="#B91C1C", fontweight="bold")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Macro-F1 Score (↑ better)")
        ax.set_title(title, fontweight="bold", pad=5)
        ax.set_xlim(1, 35)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(OUT_DIR, "fig3_trajectories.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig3_trajectories.pdf"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------
# FIGURE 4: S3 Benign FPR under Churn + S4 Ablation Trade-off
# ------------------------------------------------------------------
def make_fig4():
    df = pd.read_csv(os.path.join(LOG_DIR, "summary_metrics.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), dpi=300)

    # Panel (a): S3 Benign FPR
    ax = axes[0]
    x = np.arange(len(METHOD_ORDER))
    w = 0.38
    s3_w = df[(df["dataset"] == "WUSTL-EHMS-2020") & (df["scenario"] == "benign_churn")]
    s3_t = df[(df["dataset"] == "TON_IoT") & (df["scenario"] == "benign_churn")]

    mw = [s3_w[s3_w["method"] == m]["benign_fpr"].mean() * 100 for m in METHOD_ORDER]
    sdw = [s3_w[s3_w["method"] == m]["benign_fpr"].std() * 100 for m in METHOD_ORDER]
    mt = [s3_t[s3_t["method"] == m]["benign_fpr"].mean() * 100 for m in METHOD_ORDER]
    sdt = [s3_t[s3_t["method"] == m]["benign_fpr"].std() * 100 for m in METHOD_ORDER]

    ax.bar(x - w/2, mw, w, yerr=sdw, capsize=2, label="WUSTL-EHMS-2020",
           color="#0B5394", edgecolor="#1F2937", linewidth=0.5, error_kw=dict(lw=0.65))
    ax.bar(x + w/2, mt, w, yerr=sdt, capsize=2, label="TON_IoT",
           color="#009E73", edgecolor="#1F2937", linewidth=0.5, hatch="..", error_kw=dict(lw=0.65))
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in METHOD_ORDER], rotation=28, ha="right", fontsize=6.8)
    ax.set_ylabel("Benign FPR (%, ↓ better)")
    ax.set_title("(a) S3: Benign Sleep/Churn FPR", fontweight="bold", pad=5)
    ax.set_ylim(0, 38)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#CBD5E1")

    # Panel (b): S4 Ablation TTI vs Benign FPR
    ax = axes[1]
    abl_methods = [
        ("mrd_guard", "Full RatchetGuard-FL", "o", "#0B5394", 58),
        ("abl_ratchet_only", "Ratchet only", "s", "#009E73", 46),
        ("abl_spectral_only", "Spectral only", "^", "#E69F00", 50),
        ("abl_plain_quad", "Plain quadratic", "D", "#CC79A7", 44),
        ("abl_ema_decay", "EMA decay", "v", "#D55E00", 50),
        ("abl_no_srht", "No SRHT", "P", "#7F7F7F", 52),
    ]
    offsets_w = {
        "mrd_guard": (0.25, 0.35),
        "abl_ratchet_only": (0.35, 0.25),
        "abl_spectral_only": (-0.65, 0.45),
        "abl_plain_quad": (0.25, 0.35),
        "abl_ema_decay": (-1.5, -0.85),
        "abl_no_srht": (-0.45, -0.75),
    }
    for m, lbl, mk, col, sz in abl_methods:
        sub_w = df[(df["dataset"] == "WUSTL-EHMS-2020") & (df["scenario"] == "cloned_hijack") & (df["mal_frac"] == 0.2) & (df["method"] == m)]
        sub_t = df[(df["dataset"] == "TON_IoT") & (df["scenario"] == "cloned_hijack") & (df["mal_frac"] == 0.2) & (df["method"] == m)]
        tw, fw = sub_w["tti_mean"].mean(), sub_w["benign_fpr"].mean() * 100
        tt, ft = sub_t["tti_mean"].mean(), sub_t["benign_fpr"].mean() * 100
        ax.scatter(tw, fw, marker=mk, color=col, s=sz, edgecolor="#111827", linewidth=0.55, zorder=4, label=lbl)
        ax.scatter(tt, ft, marker=mk, color=col, s=sz*0.75, alpha=0.55, edgecolor="#111827", linewidth=0.55, linestyle="--", zorder=3)
        ax.plot([tw, tt], [fw, ft], color=col, linewidth=0.6, alpha=0.45, linestyle=":")
        dx, dy = offsets_w[m]
        ax.text(tw + dx, fw + dy, lbl, fontsize=5.2, color="#1F2937", fontweight="bold" if m == "mrd_guard" else "normal")

    ax.set_xlabel("Time-to-Isolation (rounds, ↓ better)")
    ax.set_ylabel("Benign FPR (%, ↓ better)")
    ax.set_title("(b) S4: Ablation (solid: WUSTL, faded: TON)", fontweight="bold", pad=5)
    ax.set_xlim(0.2, 9.2)
    ax.set_ylim(-0.6, 8.6)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(OUT_DIR, "fig4_fpr_ablation.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig4_fpr_ablation.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 figures in", OUT_DIR)
    for fn in sorted(os.listdir(OUT_DIR)):
        sz = os.path.getsize(os.path.join(OUT_DIR, fn))
        print(f"  {fn}: {sz:,} bytes")
