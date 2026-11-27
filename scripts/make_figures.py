"""
Generate every figure used in the report and slides.

    python scripts/make_figures.py          # writes figures/*.png

All figures share one style: white background, recessive grid, text in ink
colours (never the series colour), one y-axis per chart. Cluster plots use a
marker shape per cluster plus direct labels, because six colours cannot all be
told apart by every reader.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import material_ai as mai  # noqa: E402

OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID, LINE = "#1c2228", "#5f6b77", "#e7ebee", "#d5dbe1"
BLUE, ORANGE = "#2d6fc4", "#d4661f"           # two-series pair
# cluster id -> colour / marker (kept identical on the website)
CCOL = {0: "#12a37f", 1: "#1c6dd0", 2: "#e8590c", 3: "#c2255c", 4: "#9b4dca", 5: "#a07800"}
CMARK = {0: "o", 1: "s", 2: "^", 3: "D", 4: "v", 5: "P"}
# criterion palette for stacked bars (validated adjacent order)
CRIT_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10,
    "font.family": "DejaVu Sans", "text.color": INK,
    "axes.edgecolor": LINE, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "axes.axisbelow": True,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def main():
    raw = pd.read_csv(os.path.join(ROOT, "Data.csv"))
    df, _ = mai.load_and_clean(os.path.join(ROOT, "Data.csv"), verbose=False)
    ks = mai.choose_k(df)
    df, pca = mai.cluster(df, k=6, tsne=True)
    names = df.groupby("Cluster").ClusterName.first().to_dict()

    # 1. missing values ------------------------------------------------------
    miss = raw.isna().mean().mul(100).round(1)
    miss = miss[miss > 0].sort_values()
    label = {"A5": "A5 (elongation)", "Bhn": "Bhn (hardness)", "pH": "pH",
             "HV": "HV (Vickers)", "Desc": "Description", "Heat treatment": "Heat treatment"}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.barh([label.get(i, i) for i in miss.index], miss.values, color=MUTED, height=.55)
    for y, v in enumerate(miss.values):
        ax.text(v + 1, y, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 100); ax.set_xlabel("Share of rows missing (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Missing values in the source data")
    save(fig, "fig01_missing.png")

    # 2. shear modulus sanity check -----------------------------------------
    ratio = raw["G"] / (raw["E"] / (2 * (1 + raw["mu"])))
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.hist(ratio, bins=80, color=BLUE)
    ax.set_yscale("log"); ax.set_xlabel("Measured G ÷ theoretical G = E / 2(1 + μ)")
    ax.set_ylabel("Rows (log scale)")
    ax.annotate("51 rows near 10×\n(data-entry error)", xy=(9.9, 55), xytext=(6.4, 250),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_title("Shear modulus check")
    save(fig, "fig02_shear_check.png")

    # 3. imputation check ----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, flag, yl in [(axes[0], "Bhn", "Bhn_imputed", "Brinell hardness (HB)"),
                              (axes[1], "A5", "A5_imputed", "Elongation A5 (%)")]:
        m = df[~df[flag]]; i = df[df[flag]]
        ax.scatter(m["Su"], m[col], s=9, color=BLUE, alpha=.55, label="Measured", linewidths=0)
        ax.scatter(i["Su"], i[col], s=9, color=ORANGE, alpha=.55, label="Filled in", linewidths=0)
        ax.set_xlabel("Tensile strength Su (MPa)"); ax.set_ylabel(yl)
    axes[0].set_title("Hardness: filled-in values follow the measured trend")
    axes[1].set_title("Elongation: filled-in values stay within the measured spread")
    axes[0].legend(loc="upper left", markerscale=2)
    fig.tight_layout()
    save(fig, "fig03_imputation.png")

    # 4. strength vs density by family --------------------------------------
    fams = ["Steel", "Stainless steel", "Cast iron", "Copper alloy", "Aluminium alloy", "Magnesium alloy"]
    fcol = dict(zip(fams, ["#1c6dd0", "#c2255c", "#a07800", "#e8590c", "#12a37f", "#9b4dca"]))
    fmark = dict(zip(fams, ["s", "D", "P", "^", "o", "v"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for f in fams:
        g = df[df.Family == f]
        ax.scatter(g["Ro"], g["Su"], s=14, color=fcol[f], marker=fmark[f], alpha=.6,
                   linewidths=0, label=f"{f} ({len(g)})")
    ax.set_yscale("log"); ax.set_xlabel("Density ρ (kg/m³)"); ax.set_ylabel("Tensile strength Su (MPa, log)")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), markerscale=1.6)
    ax.set_title("Tensile strength against density, by material family")
    save(fig, "fig04_strength_density.png")

    # 5. correlation ---------------------------------------------------------
    cols = mai.CLUSTER_FEATURES + ["Sp_str", "Sp_stiff"]
    corr = df[cols].corr()
    from matplotlib.colors import LinearSegmentedColormap
    div = LinearSegmentedColormap.from_list("div", ["#2d6fc4", "#f2f3f4", "#d4661f"])
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(corr, cmap=div, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), [c.replace("Sp_str", "Su/ρ").replace("Sp_stiff", "E/ρ") for c in cols], rotation=45)
    ax.set_yticks(range(len(cols)), [c.replace("Sp_str", "Su/ρ").replace("Sp_stiff", "E/ρ") for c in cols])
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color=INK)
    fig.colorbar(im, ax=ax, shrink=.75, label="Pearson r")
    ax.set_title("Correlation between properties")
    save(fig, "fig05_correlation.png")

    # 6. choosing k (two panels, never a dual axis) ---------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, col, title, c in [(axes[0], "inertia", "Inertia (within-cluster sum of squares)", BLUE),
                              (axes[1], "silhouette", "Silhouette score", ORANGE)]:
        ax.plot(ks.k, ks[col], color=c, lw=2, marker="o", ms=6)
        ax.axvspan(5.6, 6.4, color=GRID, zorder=0)
        ax.set_xticks(ks.k); ax.set_xlabel("Number of clusters k"); ax.set_title(title)
        v = ks.set_index("k").loc[6, col]
        ax.annotate(f"k = 6: {v:.0f}" if col == "inertia" else f"k = 6: {v:.2f}",
                    xy=(6, v), xytext=(10, 12), textcoords="offset points", fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, "fig06_choose_k.png")

    # 7/8. PCA and t-SNE scatters -------------------------------------------
    def short(n):
        base = {"Light alloy Al/Mg": "Al/Mg", "Copper-based": "Copper", "Cast iron": "Cast iron", "Steel": "Steel"}
        head = n.split(" (")[0]
        grade = n.split("(")[1].split("-")[0] if "(" in n else ""
        return base.get(head, head) if head in ("Copper-based", "Cast iron") else f"{base.get(head, head)}, {grade}"

    def cluster_scatter(xc, yc, title, xl, yl, fname):
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        for c in sorted(names):
            g = df[df.Cluster == c]
            ax.scatter(g[xc], g[yc], s=13, color=CCOL[c], marker=CMARK[c], alpha=.6,
                       linewidths=0, label=f"{names[c]} ({len(g)})")
        for c in sorted(names):
            g = df[df.Cluster == c]
            cx, cy = g[xc].median(), g[yc].median()
            ax.annotate(short(names[c]), (cx, cy), fontsize=8.5, color=INK, weight="bold",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=.25", fc="white", ec=LINE, alpha=.9))
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, markerscale=1.8, fontsize=9)
        save(fig, fname)

    ev = pca.explained_variance_ratio_
    cluster_scatter("PCA1", "PCA2", "K-Means clusters in PCA space",
                    f"PC1 ({ev[0]*100:.0f}% of variance)", f"PC2 ({ev[1]*100:.0f}% of variance)", "fig07_pca.png")
    cluster_scatter("TSNE1", "TSNE2", "K-Means clusters in t-SNE space", "t-SNE 1", "t-SNE 2", "fig08_tsne.png")

    # 9. cluster fingerprint --------------------------------------------------
    feats = ["Su", "Sy", "A5", "Bhn", "E", "Ro", "Sp_str"]
    med = df.groupby("Cluster")[feats].median()
    z = (med - df[feats].median()) / df[feats].std()
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    ax.imshow(z.clip(-1.5, 1.5), cmap=div, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(feats)), ["Su (MPa)", "Sy (MPa)", "A5 (%)", "HB", "E (GPa)", "ρ (kg/m³)", "Su/ρ"])
    ax.set_yticks(range(len(med)), [names[c] for c in med.index]); ax.grid(False)
    for i, c in enumerate(med.index):
        for j, f in enumerate(feats):
            v = med.loc[c, f]
            ax.text(j, i, f"{v/1000:.0f}" if f == "E" else (f"{v:.0f}" if v >= 100 else f"{v:.1f}"),
                    ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_title("Median properties by cluster (shading: above / below dataset median)")
    save(fig, "fig09_fingerprint.png")

    # 10. clusters vs family ---------------------------------------------------
    ct = pd.crosstab(df.Cluster, df.Family)[fams]
    from matplotlib.colors import LinearSegmentedColormap as LSC
    seq = LSC.from_list("seq", ["#ffffff", "#2d6fc4"])
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.imshow(np.log1p(ct.values), cmap=seq, aspect="auto")
    ax.set_xticks(range(len(fams)), fams, rotation=20, ha="right")
    ax.set_yticks(range(len(ct)), [names[c] for c in ct.index]); ax.grid(False)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > 60 else (INK if v else MUTED))
    ax.set_title("Clusters against material family (family labels were not used for clustering)")
    save(fig, "fig10_cluster_family.png")

    # 11. score breakdown for the turbine-shaft preset --------------------------
    bot = mai.MaterialAssistant(df)
    P = mai.PRESETS["Turbine shaft / rotor"]
    req = mai.Requirement(dict(P["weights"]), dict(P["constraints"]), list(P.get("families", [])))
    table, w = bot.decision_matrix(req, "wsm", top=5)
    crit = list(req.weights)
    wn = np.array([req.weights[c] for c in crit], float); wn /= wn.sum()
    lo, hi = df[crit].min(), df[crit].max()
    N = (table[crit] - lo) / (hi - lo)
    for c in crit:
        if mai.CRITERIA[c][2] == "min":
            N[c] = 1 - N[c]
    contrib = N * wn * 100
    fig, ax = plt.subplots(figsize=(9, 3.4))
    left = np.zeros(len(table))
    labels = [n.replace("ANSI Steel ", "").replace(" tempered at ", ", tempered ") for n in table.Name]
    for k, c in enumerate(crit):
        ax.barh(labels[::-1], contrib[c].values[::-1], left=left[::-1], color=CRIT_COL[k],
                edgecolor="white", linewidth=1.5, height=.6, label=f"{mai.CRITERIA[c][0]} ({w[c]:.0f}%)")
        left += contrib[c].values
    for y, v in enumerate(table.Score.values[::-1]):
        ax.text(v + .8, y, f"{v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 100); ax.set_xlabel("Score (points out of 100)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(.45, -.2), ncol=3, fontsize=8.5)
    ax.set_title("Turbine shaft / rotor: where each top-5 score comes from")
    save(fig, "fig11_score_breakdown.png")


if __name__ == "__main__":
    main()
