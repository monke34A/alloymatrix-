"""
material_ai.py
--------------
Core library for the "AI-assisted material selection" project
(Siemens Energy problem statement: cluster materials by mechanical
properties and help engineers pick suitable materials quickly).

Three parts:
  1. load_and_clean()   - data cleaning + missing-value handling
  2. cluster()          - K-Means on scaled properties (+ PCA / t-SNE coords)
  3. MaterialAssistant  - weighted decision matrix (WSM) + TOPSIS ranking,
                          with hard constraints, application presets and a
                          simple natural-language requirement parser.

Column meanings in Data.csv
  Su  ultimate tensile strength (MPa)      Sy  yield strength (MPa)
  A5  elongation at break (%)              Bhn Brinell hardness
  E   Young's modulus (MPa)                G   shear modulus (MPa)
  mu  Poisson's ratio                      Ro  density (kg/m^3)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Features used for clustering (after cleaning + imputation)
CLUSTER_FEATURES = ["Su", "Sy", "A5", "Bhn", "E", "G", "mu", "Ro"]

# Human-readable labels, units, and the "good direction" of each criterion
CRITERIA = {
    "Su":        ("Tensile strength",      "MPa",   "max"),
    "Sy":        ("Yield strength",        "MPa",   "max"),
    "A5":        ("Elongation (ductility)", "%",    "max"),
    "Bhn":       ("Hardness (Brinell)",    "HB",    "max"),
    "E":         ("Young's modulus",       "MPa",   "max"),
    "G":         ("Shear modulus",         "MPa",   "max"),
    "Ro":        ("Density",               "kg/m3", "min"),
    "Sp_str":    ("Specific strength",     "kN·m/kg", "max"),
    "Sp_stiff":  ("Specific stiffness",    "MN·m/kg", "max"),
}


# ---------------------------------------------------------------------------
# 1. Cleaning
# ---------------------------------------------------------------------------
def _family(row) -> str:
    """Assign a material family from description, density and stiffness."""
    desc = f"{row['Material']} {row.get('Desc', '')}".lower()
    ro, e = row["Ro"], row["E"]
    if ro < 2000:
        return "Magnesium alloy"
    if ro < 3500:
        return "Aluminium alloy"
    if ro > 8100:
        # dense + low modulus = copper alloy; dense + steel-like modulus =
        # heat-resistant austenitic steel (e.g. GOST 10Ch11N23T3MR)
        return "Copper alloy" if e < 150000 else "Stainless steel"
    if "cast iron" in desc or (ro < 7400 and e < 190000):
        return "Cast iron"
    if "stainless" in desc or "corrosion-resist" in desc:
        return "Stainless steel"
    return "Steel"


def load_and_clean(path: str = "Data.csv", verbose: bool = True):
    """Return (clean_df, report) where report lists every cleaning action."""
    raw = pd.read_csv(path)
    df = raw.copy()
    report = []

    # Readable name: standard + material + heat treatment
    df["Heat treatment"] = df["Heat treatment"].fillna("")
    df["Name"] = (df["Std"] + " " + df["Material"] + " " + df["Heat treatment"]).str.strip()
    df["Name"] = df["Name"].str.replace(r"\s+", " ", regex=True)

    # Sy has values like "280 max" -> numeric
    n_max = df["Sy"].astype(str).str.contains("max").sum()
    df["Sy"] = pd.to_numeric(df["Sy"].astype(str).str.replace(" max", "", regex=False))
    report.append(f"Converted {n_max} 'Sy' values written as 'xxx max' to numbers.")

    # Physically impossible: yield > tensile -> cap yield at tensile
    bad_sy = (df["Sy"] > df["Su"]).sum()
    df.loc[df["Sy"] > df["Su"], "Sy"] = df["Su"]
    report.append(f"Capped {bad_sy} rows where yield strength exceeded tensile strength.")

    # Shear modulus must satisfy G ≈ E / (2(1+mu)); some rows are ~10x (typo)
    g_theory = df["E"] / (2 * (1 + df["mu"]))
    bad_g = (df["G"] / g_theory > 1.5) | (df["G"] / g_theory < 0.5)
    df.loc[bad_g, "G"] = g_theory[bad_g].round()
    report.append(f"Recomputed {bad_g.sum()} impossible shear-modulus values from E and mu.")

    # Mostly-empty / non-property columns
    drop_cols = ["ID", "pH", "HV"]
    miss = raw[drop_cols[1:]].isna().mean().mul(100).round(1).to_dict()
    df = df.drop(columns=drop_cols)
    report.append(f"Dropped ID and columns that are mostly empty: {miss} (% missing).")

    # Family label (used for reporting and for comparing with clusters)
    df["Desc"] = df["Desc"].fillna("")
    df["Family"] = df.apply(_family, axis=1)

    # Missing values are imputed WITHIN each family, so a copper alloy never
    # borrows hardness/ductility from a steel.
    df["A5_imputed"] = df["A5"].isna()
    df["Bhn_imputed"] = df["Bhn"].isna()

    # A5 (elongation): KNN on log(Su, Sy, E, Ro, A5) inside each family
    imp_cols = ["Su", "Sy", "E", "Ro", "A5"]
    for fam, idx in df.groupby("Family").groups.items():
        sub = np.log1p(df.loc[idx, imp_cols])
        if not sub["A5"].isna().any():
            continue
        mu_, sd_ = sub.mean(), sub.std().replace(0, 1).fillna(1)
        filled = KNNImputer(n_neighbors=5, weights="distance").fit_transform((sub - mu_) / sd_)
        filled = pd.DataFrame(filled, columns=imp_cols, index=idx) * sd_ + mu_
        df.loc[idx, "A5"] = np.expm1(filled["A5"]).round(1)

    # Bhn (hardness): hardness is strongly tied to tensile strength.
    # Fit log(Bhn) = a + b·log(Su) inside each family with >=10 measurements;
    # otherwise use the empirical rule  Su [MPa] ≈ 3.45 · HB.
    bhn_methods = {}
    for fam, idx in df.groupby("Family").groups.items():
        sub = df.loc[idx]
        known = sub[~sub["Bhn_imputed"]]
        miss = sub["Bhn_imputed"]
        if not miss.any():
            continue
        if len(known) >= 10:
            b, a = np.polyfit(np.log(known["Su"]), np.log(known["Bhn"]), 1)
            est = np.exp(a + b * np.log(sub.loc[miss, "Su"]))
            bhn_methods[fam] = f"regression on Su (n={len(known)})"
        else:
            est = sub.loc[miss, "Su"] / 3.45
            bhn_methods[fam] = "Su/3.45 rule (no measured hardness)"
        df.loc[est.index, "Bhn"] = est.round(0)
    report.append(
        f"Imputed {df['A5_imputed'].sum()} missing elongation values with KNN (k=5) "
        f"inside each material family."
    )
    report.append(
        f"Imputed {df['Bhn_imputed'].sum()} missing hardness values from tensile strength: "
        + "; ".join(f"{k}: {v}" for k, v in bhn_methods.items()) + "."
    )

    # Duplicates (same name + identical properties)
    before = len(df)
    df = df.drop_duplicates(subset=["Name"] + CLUSTER_FEATURES).reset_index(drop=True)
    report.append(f"Removed {before - len(df)} exact duplicate rows.")

    # Engineered features useful for design
    df["Sp_str"] = (df["Su"] / df["Ro"] * 1000).round(1)     # kN·m/kg
    df["Sp_stiff"] = (df["E"] / df["Ro"]).round(2)           # MN·m/kg

    if verbose:
        print("\n".join("• " + r for r in report))
        print(f"Clean dataset: {len(df)} materials, {df.isna().sum().sum()} missing values left.")
    return df, report


# ---------------------------------------------------------------------------
# 2. Clustering
# ---------------------------------------------------------------------------
def _scale(df):
    X = df[CLUSTER_FEATURES].copy()
    for c in ["Su", "Sy", "A5", "Bhn"]:          # skewed -> log
        X[c] = np.log1p(X[c])
    return StandardScaler().fit_transform(X)


def choose_k(df, k_range=range(2, 11), seed=42):
    """Inertia (elbow) and silhouette score for each k."""
    Xs = _scale(df)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xs)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Xs, km.labels_)})
    return pd.DataFrame(rows)


def cluster(df, k=6, seed=42, tsne=True):
    """Add Cluster, PCA1/2 and (optionally) TSNE1/2 columns. Returns (df, pca)."""
    df = df.copy()
    Xs = _scale(df)
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xs)
    df["Cluster"] = km.labels_
    pca = PCA(n_components=2, random_state=seed).fit(Xs)
    df[["PCA1", "PCA2"]] = pca.transform(Xs)
    if tsne:
        df[["TSNE1", "TSNE2"]] = TSNE(n_components=2, perplexity=40,
                                      random_state=seed, init="pca").fit_transform(Xs)
    df["ClusterName"] = df["Cluster"].map(name_clusters(df))
    return df, pca


def name_clusters(df):
    """Give each cluster a descriptive engineering name from its profile."""
    names = {}
    overall_su = df["Su"].median()
    for c, g in df.groupby("Cluster"):
        fam = g["Family"].value_counts().index[0]
        su, a5 = g["Su"].median(), g["A5"].median()
        if fam in ("Aluminium alloy", "Magnesium alloy"):
            base = "Light alloy Al/Mg"
        elif fam == "Copper alloy":
            base = "Copper-based"
        elif fam == "Cast iron":
            base = "Cast iron"
        elif fam == "Stainless steel":
            base = "Stainless steel"
        else:
            base = "Steel"
        if su > 1.6 * overall_su:
            tag = "high-strength"
        elif su < 0.6 * overall_su:
            tag = "low-strength"
        else:
            tag = "medium-strength"
        if a5 > 25:
            tag += ", ductile"
        elif a5 < 6:
            tag += ", brittle"
        names[c] = f"{base} ({tag})"
    # make unique
    seen = {}
    for c in sorted(names):
        n = names[c]
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[c] = f"{n} #{seen[n]}"
    return names


def cluster_profile(df):
    agg = df.groupby(["Cluster", "ClusterName"]).agg(
        count=("Name", "size"),
        main_family=("Family", lambda s: s.value_counts().index[0]),
        Su=("Su", "median"), Sy=("Sy", "median"), A5=("A5", "median"),
        Bhn=("Bhn", "median"), E=("E", "median"), Ro=("Ro", "median"),
        Sp_str=("Sp_str", "median"),
    )
    return agg.round(1).reset_index()


# ---------------------------------------------------------------------------
# 3. Weighted-decision-matrix assistant
# ---------------------------------------------------------------------------
PRESETS = {
    "Turbine shaft / rotor": {
        "weights": {"Su": 5, "Sy": 5, "A5": 3, "Bhn": 2, "E": 4, "Ro": 1},
        "constraints": {"Sy": (500, None), "A5": (10, None)},
        "note": "High yield strength and toughness; fatigue-critical rotating part.",
    },
    "Engine block / housing": {
        "weights": {"Su": 3, "Bhn": 3, "E": 3, "Ro": 4, "A5": 1},
        "constraints": {"Su": (200, None)},
        "families": ["Cast iron", "Aluminium alloy"],
        "note": "Castable families only (castability is not a column, so it is applied as a family filter).",
    },
    "Lightweight bracket / casing": {
        "weights": {"Sp_str": 5, "Ro": 4, "Sy": 3, "A5": 2},
        "constraints": {"Ro": (None, 3000)},
        "note": "Maximise strength-to-weight; density is the main cost.",
    },
    "Heavy machinery frame": {
        "weights": {"Sy": 4, "E": 5, "A5": 4, "Su": 3},
        "constraints": {"Sy": (235, None), "A5": (15, None)},
        "families": ["Steel"],
        "note": "Stiff, weldable, ductile structural carbon/alloy steel.",
    },
    "Gears / wear parts": {
        "weights": {"Bhn": 5, "Su": 4, "Sy": 3, "A5": 1},
        "constraints": {"Bhn": (250, None)},
        "note": "Surface hardness and strength for contact fatigue and wear.",
    },
    "Springs": {
        "weights": {"Sy": 5, "Su": 4, "E": 2, "A5": 1},
        "constraints": {"Sy": (900, None)},
        "note": "Very high yield strength to store elastic energy.",
    },
    "Bushings / bearings (non-ferrous)": {
        "weights": {"A5": 3, "Bhn": 3, "Su": 2, "Ro": 1},
        "constraints": {"Ro": (8100, None)},
        "families": ["Copper alloy"],
        "note": "Copper alloys: good sliding properties and conformability.",
    },
}

# keyword -> (criterion, weight) or (criterion, constraint)
_KEYWORDS = [
    (r"light|weight|low density|aerospace|portable", {"Ro": 5, "Sp_str": 4}),
    (r"strong|strength|load|high stress|gear|shaft", {"Su": 4, "Sy": 4}),
    (r"yield|no permanent|deform", {"Sy": 5}),
    (r"ductil|tough|impact|crash|elong|weld", {"A5": 5}),
    (r"hard|wear|abras|gear|cutting", {"Bhn": 5}),
    (r"stiff|rigid|deflect|vibration", {"E": 5, "Sp_stiff": 3}),
    (r"torsion|shaft|twist", {"G": 4, "Sy": 3}),
    (r"rotat|turbine|fatigue|cyclic", {"Su": 4, "Sy": 4, "A5": 3}),
    (r"spring", {"Sy": 5}),
]
_FAMILY_WORDS = {
    "alumin": "Aluminium alloy", "magnes": "Magnesium alloy", "copper": "Copper alloy",
    "bronze": "Copper alloy", "brass": "Copper alloy", "cast iron": "Cast iron",
    "stainless": "Stainless steel", "corrosion": "Stainless steel",
}


@dataclass
class Requirement:
    weights: dict = field(default_factory=dict)       # criterion -> importance (0-5)
    constraints: dict = field(default_factory=dict)   # criterion -> (min, max)
    families: list = field(default_factory=list)      # restrict to families


def parse_requirement(text: str) -> Requirement:
    """Turn a plain-English requirement into weights and constraints.

    e.g. "lightweight bracket, yield above 250 MPa, must be ductile"
    """
    t = text.lower()
    req = Requirement()
    for pat, ws in _KEYWORDS:
        if re.search(pat, t):
            for c, w in ws.items():
                req.weights[c] = max(req.weights.get(c, 0), w)
    for word, fam in _FAMILY_WORDS.items():
        if word in t and fam not in req.families:
            req.families.append(fam)

    # numeric limits:  "<criterion> above/below/at least/max N"
    names = {"Su": r"tensile|uts|ultimate", "Sy": r"yield",
             "A5": r"elongation|ductility", "Bhn": r"hardness|bhn|hb",
             "E": r"modulus|young", "Ro": r"density"}
    for c, pat in names.items():
        m = re.search(rf"(?:{pat})[^0-9]{{0,25}}?(above|over|>=?|at least|min(?:imum)?|"
                      rf"below|under|<=?|at most|max(?:imum)?|less than|more than)?\s*(\d+(?:\.\d+)?)",
                      t)
        if m:
            op, val = m.group(1) or "above", float(m.group(2))
            if c == "E" and val < 1000:          # GPa given
                val *= 1000
            lo, hi = req.constraints.get(c, (None, None))
            if re.match(r"below|under|<|at most|max|less", op):
                hi = val
            else:
                lo = val
            req.constraints[c] = (lo, hi)
            req.weights.setdefault(c, 3)

    # qualitative words that imply a hard limit (unless a number was given)
    if re.search(r"light|low density|aerospace|portable", t) and "Ro" not in req.constraints:
        req.constraints["Ro"] = (None, 3000)
    if re.search(r"ductil|tough|impact|crash|weld", t) and "A5" not in req.constraints:
        req.constraints["A5"] = (10, None)

    if not req.weights:                          # sensible default
        req.weights = {"Su": 3, "Sy": 3, "A5": 2, "Ro": 2}
    return req


class MaterialAssistant:
    """Rank materials with a weighted decision matrix (WSM) and TOPSIS."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def feasible(self, req: Requirement) -> pd.DataFrame:
        d = self.df
        mask = pd.Series(True, index=d.index)
        for c, (lo, hi) in req.constraints.items():
            if lo is not None:
                mask &= d[c] >= lo
            if hi is not None:
                mask &= d[c] <= hi
        if req.families:
            mask &= d["Family"].isin(req.families)
        return d[mask]

    def decision_matrix(self, req: Requirement, method="wsm", top=10):
        cand = self.feasible(req)
        if cand.empty:
            return cand, {}
        crit = [c for c, w in req.weights.items() if w > 0]
        w = np.array([req.weights[c] for c in crit], float)
        w = w / w.sum()                                       # normalised weights
        M = cand[crit].astype(float).values
        good_max = np.array([CRITERIA[c][2] == "max" for c in crit])

        if method == "topsis":
            R = M / np.sqrt((M ** 2).sum(axis=0) + 1e-12)       # vector normalise
            V = R * w
            ideal = np.where(good_max, V.max(0), V.min(0))
            worst = np.where(good_max, V.min(0), V.max(0))
            d_pos = np.sqrt(((V - ideal) ** 2).sum(1))
            d_neg = np.sqrt(((V - worst) ** 2).sum(1))
            score = d_neg / (d_pos + d_neg + 1e-12)
            norm = pd.DataFrame(R, columns=crit, index=cand.index)
        else:
            # min-max normalise against the WHOLE dataset so scores are comparable
            lo, hi = self.df[crit].min().values, self.df[crit].max().values
            N = (M - lo) / (hi - lo + 1e-12)
            N[:, ~good_max] = 1 - N[:, ~good_max]               # cost criteria
            score = (N * w).sum(1)
            norm = pd.DataFrame(N, columns=crit, index=cand.index)

        out = cand.assign(Score=(score * 100).round(1))
        # one row per distinct material name (keep best heat-treatment)
        out = out.sort_values("Score", ascending=False).drop_duplicates("Name")
        cols = ["Name", "Family", "ClusterName", "Score"] + crit
        cols = list(dict.fromkeys(cols))
        weights = {c: float(v) for c, v in zip(crit, (w * 100).round(1))}
        return out[cols].head(top).reset_index(drop=True), weights

    def recommend(self, text_or_req, method="wsm", top=10, verbose=True):
        req = parse_requirement(text_or_req) if isinstance(text_or_req, str) else text_or_req
        table, weights = self.decision_matrix(req, method, top)
        if verbose:
            print("Weights (%):", weights)
            print("Constraints:", req.constraints or "none",
                  "| Families:", req.families or "any")
            print(f"Feasible materials: {len(self.feasible(req))}")
            if not table.empty:
                best = table.iloc[0]
                print(f"→ Best match: {best['Name']} ({best['Family']}, "
                      f"cluster '{best['ClusterName']}') score {best['Score']}")
            else:
                print("No material satisfies all constraints — relax a limit.")
        return table

    def from_preset(self, name, method="wsm", top=10):
        p = PRESETS[name]
        req = Requirement(weights=dict(p["weights"]), constraints=dict(p["constraints"]),
                          families=list(p.get("families", [])))
        return self.recommend(req, method, top)


if __name__ == "__main__":
    import sys
    df, _ = load_and_clean(sys.argv[1] if len(sys.argv) > 1 else "Data.csv")
    df, _ = cluster(df, tsne=False)
    bot = MaterialAssistant(df)
    print("\nMaterial selection assistant — describe your application "
          "(blank line to quit).\nExample: lightweight bracket, yield above 200 MPa, ductile\n")
    while True:
        try:
            q = input("Requirement> ").strip()
        except EOFError:
            break
        if not q:
            break
        print(bot.recommend(q).to_string(index=False), "\n")
