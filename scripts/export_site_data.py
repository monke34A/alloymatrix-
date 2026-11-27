"""
Rebuild website/data/materials.json (everything the static site needs).

    python scripts/export_site_data.py
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import material_ai as mai  # noqa: E402


def main(out=os.path.join(ROOT, "website", "data", "materials.json")):
    raw = pd.read_csv(os.path.join(ROOT, "Data.csv"))
    df, report = mai.load_and_clean(os.path.join(ROOT, "Data.csv"), verbose=False)
    ks = mai.choose_k(df)
    df, pca = mai.cluster(df, k=6, tsne=True)

    cols = ["Name", "Family", "Cluster", "Su", "Sy", "A5", "Bhn", "E", "G", "mu", "Ro",
            "Sp_str", "Sp_stiff", "PCA1", "PCA2", "TSNE1", "TSNE2", "Bhn_imputed"]
    d = df[cols].copy()
    for c in ["PCA1", "PCA2", "TSNE1", "TSNE2"]:
        d[c] = d[c].round(2)
    d["Bhn_imputed"] = d["Bhn_imputed"].astype(int)

    g_ratio = raw["G"] / (raw["E"] / (2 * (1 + raw["mu"])))
    payload = {
        "cols": cols,
        "rows": d.values.tolist(),
        "clusters": {int(k): v for k, v in df.groupby("Cluster").ClusterName.first().items()},
        "presets": mai.PRESETS,
        "criteria": {k: list(v) for k, v in mai.CRITERIA.items()},
        "report": report,
        "missing": {k: round(float(v), 1) for k, v in raw.isna().mean().mul(100).items() if v > 0},
        "raw_shape": list(raw.shape),
        "clean_n": len(df),
        "ks": ks.round(4).to_dict(orient="records"),
        "pca_var": [round(float(x), 3) for x in pca.explained_variance_ratio_],
        "profile": mai.cluster_profile(df).to_dict(orient="records"),
        "crosstab": pd.crosstab(df.Cluster, df.Family).to_dict(orient="index"),
        "gbad": int(((g_ratio > 1.5) | (g_ratio < 0.5)).sum()),
        "standards": raw["Std"].value_counts().to_dict(),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, separators=(",", ":"),
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"wrote {out} ({os.path.getsize(out)//1024} KB)")


if __name__ == "__main__":
    main(*sys.argv[1:])
