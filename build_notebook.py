import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# AI-Assisted Material Selection for Turbines, Engines & Heavy Machinery
**Problem statement (Siemens Energy):** group engineering materials with similar mechanical properties using unsupervised learning (K-Means), visualise the clusters with PCA and t-SNE, and help engineers quickly identify suitable materials for an application.

**What this project adds:** a *weighted decision-matrix AI assistant* that takes an engineer's requirement (in plain English or as weights + limits), filters by hard constraints, and ranks materials with the Weighted Sum Model (WSM) and TOPSIS — showing which property cluster each recommendation belongs to.

**Pipeline**
1. Data understanding  2. Cleaning & missing-value handling  3. Feature engineering  4. Choosing *k*  5. K-Means clustering  6. PCA & t-SNE visualisation  7. Cluster interpretation  8. Weighted-matrix assistant  9. Validation & limitations""")

code("""import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import material_ai as mai
sns.set_theme(style='whitegrid', context='notebook')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)""")

md("""## 1. Data understanding
Dataset: Kaggle *Materials* dataset — 1,552 materials from ANSI, GOST, CSN, DIN, ISO, EN, BS, JIS and NF standards.

| Column | Meaning | Unit |
|---|---|---|
| Su | Ultimate tensile strength | MPa |
| Sy | Yield strength | MPa |
| A5 | Elongation at break (ductility) | % |
| Bhn | Brinell hardness | HB |
| E | Young's modulus (elasticity) | MPa |
| G | Shear modulus | MPa |
| mu | Poisson's ratio | – |
| Ro | Density | kg/m³ |
| pH, HV | sparse extra columns (≈88–89 % empty) | – |""")

code("""raw = pd.read_csv('Data.csv')
print(raw.shape)
raw.head()""")

code("""miss = raw.isna().mean().mul(100).round(1).sort_values(ascending=False)
ax = miss[miss>0].plot.barh(color='#c0504d', figsize=(7,3))
ax.set_xlabel('% missing'); ax.set_title('Missing values per column (raw data)')
plt.tight_layout(); plt.show()
print(raw['Sy'][raw['Sy'].astype(str).str.contains('max')].head())""")

md("""Problems found:
* **Sy** is stored as text because 8 values are written like `"280 max"`.
* A few rows have **yield > tensile strength**, which is physically impossible.
* 51 rows have a **shear modulus ~10× too large** (e.g. 743 000 MPa for stainless steel; a typo for ~74 300). Theory says G ≈ E / 2(1+μ).
* **A5** (13 %) and **Bhn** (70 %) have missing values; **pH** and **HV** are almost empty.""")

code("""g_ratio = raw['G'] / (raw['E']/(2*(1+raw['mu'])))
fig, ax = plt.subplots(figsize=(7,3))
ax.hist(g_ratio, bins=60, color='#4f81bd'); ax.set_yscale('log')
ax.set_xlabel('G measured / G theoretical'); ax.set_title('Shear-modulus sanity check (outliers ≈ 10×)')
plt.tight_layout(); plt.show()""")

md("""## 2. Cleaning & missing-value handling
All steps live in `material_ai.load_and_clean()`:
* Convert `Sy` to numeric; cap yield at tensile strength.
* Recompute impossible G values from E and μ.
* Drop `ID`, `pH`, `HV` (non-property / ~90 % empty).
* Assign a **material family** (steel, stainless, cast iron, aluminium, magnesium, copper) from the description, density and stiffness.
* **Impute within family** so a bronze never borrows a steel's hardness:
  * A5 → KNN imputer (k = 5) on log-scaled Su, Sy, E, density.
  * Bhn → log-log regression on tensile strength inside each family; for copper and magnesium (no hardness measured at all) the textbook rule **Su ≈ 3.45 · HB**.
* Remove exact duplicates.""")

code("""df, report = mai.load_and_clean('Data.csv')
df[['Name','Family','Su','Sy','A5','Bhn','E','G','mu','Ro']].head()""")

code("""# Check imputation: imputed vs measured hardness should follow the same trend
fig, axes = plt.subplots(1, 2, figsize=(12,4))
for ax, col, flag in [(axes[0],'Bhn','Bhn_imputed'), (axes[1],'A5','A5_imputed')]:
    ax.scatter(df.loc[~df[flag],'Su'], df.loc[~df[flag],col], s=10, alpha=.5, label='measured')
    ax.scatter(df.loc[df[flag],'Su'], df.loc[df[flag],col], s=10, alpha=.5, label='imputed')
    ax.set_xlabel('Tensile strength Su (MPa)'); ax.set_ylabel(col); ax.legend()
axes[0].set_title('Hardness: imputed values follow the measured trend')
axes[1].set_title('Elongation: imputed values within measured spread')
plt.tight_layout(); plt.show()""")

md("""## 3. Feature engineering & exploration
Two design-relevant features are added: **specific strength** Su/ρ (strength per unit weight) and **specific stiffness** E/ρ.""")

code("""fig, ax = plt.subplots(figsize=(8,5))
sns.scatterplot(data=df, x='Ro', y='Su', hue='Family', s=25, alpha=.7, ax=ax)
ax.set_xlabel('Density (kg/m³)'); ax.set_ylabel('Tensile strength (MPa)')
ax.set_title('Strength vs density by material family (an Ashby-style chart)')
plt.tight_layout(); plt.show()""")

code("""corr = df[mai.CLUSTER_FEATURES + ['Sp_str','Sp_stiff']].corr()
plt.figure(figsize=(8,6)); sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', center=0)
plt.title('Correlation between properties'); plt.tight_layout(); plt.show()""")

md("""## 4. Choosing the number of clusters
Features: Su, Sy, A5, Bhn, E, G, μ, ρ. Skewed strength/hardness/elongation are log-transformed, then everything is standardised so no property dominates because of its units.

We compute the **elbow** (inertia) and **silhouette score** for k = 2 … 10.""")

code("""ks = mai.choose_k(df)
fig, axes = plt.subplots(1, 2, figsize=(12,3.8))
axes[0].plot(ks.k, ks.inertia, 'o-', color='#2d6fc4'); axes[0].set_title('Inertia (elbow)')
axes[1].plot(ks.k, ks.silhouette, 'o-', color='#d4661f'); axes[1].set_title('Silhouette score')
for ax in axes: ax.set_xlabel('k'); ax.axvspan(5.6, 6.4, color='#e7ebee', zorder=0)
plt.tight_layout(); plt.show()
ks.round(3)""")

md("""**Choice: k = 6.**  k = 2 has the highest silhouette but only splits "ferrous vs non-ferrous", which is useless for selection. k = 5 is a local silhouette peak; k = 6 keeps a similar score (0.43 vs 0.46), sits at the elbow, and additionally separates **high-strength aluminium/magnesium alloys (7xxx, 2xxx)** from soft ones — a distinction engineers care about for lightweight parts.""")

md("## 5. K-Means clustering (k = 6) and 6. Visualisation")
code("""df, pca = mai.cluster(df, k=6, tsne=True)
print('PCA explained variance:', pca.explained_variance_ratio_.round(3), '→ total', pca.explained_variance_ratio_.sum().round(3))
palette = dict(zip(sorted(df.ClusterName.unique()), sns.color_palette('tab10', 6)))
fig, axes = plt.subplots(1, 2, figsize=(16,6))
sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='ClusterName', palette=palette, s=22, alpha=.8, ax=axes[0])
axes[0].set_title('K-Means clusters in PCA space')
sns.scatterplot(data=df, x='TSNE1', y='TSNE2', hue='ClusterName', palette=palette, s=22, alpha=.8, ax=axes[1], legend=False)
axes[1].set_title('K-Means clusters in t-SNE space')
axes[0].legend(fontsize=8, loc='best'); plt.tight_layout(); plt.show()""")

code("""# What drives the principal components?
load = pd.DataFrame(pca.components_.T, index=mai.CLUSTER_FEATURES, columns=['PC1','PC2'])
load.round(2).style.background_gradient(cmap='vlag', axis=None)""")

md("## 7. Cluster interpretation")
code("""prof = mai.cluster_profile(df); prof""")

code("""z = df.groupby('ClusterName')[mai.CLUSTER_FEATURES].median()
z = (z - df[mai.CLUSTER_FEATURES].median()) / df[mai.CLUSTER_FEATURES].std()
plt.figure(figsize=(10,4)); sns.heatmap(z, annot=True, fmt='.1f', cmap='vlag', center=0)
plt.title('Cluster fingerprints (median, in standard deviations from overall median)')
plt.tight_layout(); plt.show()""")

code("""ct = pd.crosstab(df.ClusterName, df.Family)
plt.figure(figsize=(10,4)); sns.heatmap(ct, annot=True, fmt='d', cmap='Blues')
plt.title('Clusters vs. material family (clusters were found WITHOUT family labels)')
plt.tight_layout(); plt.show()""")

md("""**Reading the clusters**
* **Steel (high-strength)** – quenched & tempered alloy steels (SAE 4140/4340/8740…), Su ≈ 900 MPa: shafts, gears, springs, turbine rotors.
* **Steel (medium-strength)** – structural/normalised carbon steels and annealed stainless: frames, weldments, casings.
* **Cast iron** – stiff, hard, low ductility: engine blocks, machine beds, housings.
* **Light alloy Al/Mg (medium-strength)** – 7xxx/2xxx aluminium and wrought Mg: highest specific strength.
* **Light alloy Al/Mg (low-strength)** – pure/soft Al and cast alloys: covers, ducts, heat-exchanger fins.
* **Copper-based** – brasses and bronzes, very ductile and dense: bushings, bearings, electrical parts.

The unsupervised clusters line up almost perfectly with metallurgical families even though family labels were never used — strong evidence the clustering is meaningful.""")

md("""## 8. Weighted decision-matrix AI assistant
Clusters narrow the search space; the assistant then picks the best material for a *specific* job.

**Method**
1. **Requirement →** weights (importance 0–5 per property) + hard limits (min/max) + optional family filter. Either chosen directly, from an application preset, or parsed from plain English (e.g. *"lightweight bracket, yield above 250 MPa, ductile"*).
2. **Filter** materials that violate any hard limit.
3. **Normalise** each criterion to 0–1 (benefit: higher is better; cost criteria such as density are inverted).
4. **Score** = Σ wᵢ · normᵢ (Weighted Sum Model) — or **TOPSIS** (closeness to the ideal solution) as a second opinion.
5. Return the ranked decision matrix with each material's cluster.""")

code("""bot = mai.MaterialAssistant(df)
print('Available application presets:')
for k, v in mai.PRESETS.items(): print(f' • {k}: {v["note"]}')""")

code("""bot.from_preset('Turbine shaft / rotor', top=8)""")
code("""bot.from_preset('Lightweight bracket / casing', top=8)""")
code("""bot.from_preset('Engine block / housing', top=8)""")

md("### Plain-English requirements")
code("""bot.recommend('lightweight aerospace bracket, yield above 250 MPa, must be ductile', top=8)""")
code("""bot.recommend('wear resistant gear with hardness at least 300', top=8)""")
code("""bot.recommend('corrosion resistant stainless shaft for a turbine, yield at least 500', method='topsis', top=8)""")

md("### Custom weights and limits (full control)")
code("""req = mai.Requirement(
    weights={'Sy': 5, 'A5': 4, 'E': 3, 'Ro': 2},          # importance 0-5
    constraints={'Sy': (350, None), 'A5': (18, None)},    # (min, max)
    families=[])                                          # [] = any family
table = bot.recommend(req, top=10)
table""")

code("""# Visualise the weighted contributions for the top 5 (why each one scored as it did)
crit = [c for c in req.weights]; w = np.array([req.weights[c] for c in crit], float); w /= w.sum()
lo, hi = df[crit].min(), df[crit].max()
top5 = table.head(5).set_index('Name')
N = (top5[crit] - lo) / (hi - lo)
for c in crit:
    if mai.CRITERIA[c][2] == 'min': N[c] = 1 - N[c]
contrib = (N * w * 100)
contrib.columns = [mai.CRITERIA[c][0] for c in crit]
contrib.iloc[::-1].plot.barh(stacked=True, figsize=(10,4), colormap='tab10')
plt.xlabel('Score contribution (points)'); plt.title('Decision-matrix breakdown of the top 5')
plt.legend(bbox_to_anchor=(1,1)); plt.tight_layout(); plt.show()""")

md("""## 9. Validation & limitations
**Sensitivity check** — does the recommendation survive if the weights change by ±20 %? (A robust choice should stay near the top.)""")

code("""rng = np.random.default_rng(0)
base_req = mai.Requirement(**{k: (dict(v) if isinstance(v, dict) else list(v)) for k, v in
                              {'weights': mai.PRESETS['Turbine shaft / rotor']['weights'],
                               'constraints': mai.PRESETS['Turbine shaft / rotor']['constraints'],
                               'families': []}.items()})
winners = []
for _ in range(200):
    w = {c: v * rng.uniform(.8, 1.2) for c, v in base_req.weights.items()}
    t, _ = bot.decision_matrix(mai.Requirement(w, base_req.constraints, []), top=1)
    winners.append(t.iloc[0]['Name'])
pd.Series(winners).value_counts().rename('times ranked #1 (of 200)').to_frame()""")

code("""# Agreement between WSM and TOPSIS (rank correlation of the top-20)
from scipy.stats import spearmanr
p = mai.PRESETS['Heavy machinery frame']
r = mai.Requirement(dict(p['weights']), dict(p['constraints']), list(p.get('families', [])))
a, _ = bot.decision_matrix(r, 'wsm', top=20); b, _ = bot.decision_matrix(r, 'topsis', top=200)
rank_b = b.reset_index().set_index('Name')['index']
print('Spearman rank correlation WSM vs TOPSIS (top-20):',
      round(spearmanr(range(len(a)), rank_b.reindex(a.Name).values).correlation, 3))""")

md("""**Limitations**
* The dataset has **no thermal conductivity, creep, fatigue, corrosion or cost data**, although the problem statement mentions thermal conductivity. Real turbine material choice depends heavily on high-temperature creep and oxidation — the assistant ranks on room-temperature mechanical properties only and should be used as a *shortlisting* tool.
* 70 % of hardness values are imputed (flagged in `Bhn_imputed`); copper and magnesium hardness comes from the Su ≈ 3.45·HB rule.
* Density and moduli are often nominal per family, so they separate families well but rank poorly within one.

**Future work:** merge a thermal/creep dataset, add cost per kg, and train a supervised model on past selection decisions to learn weights automatically.""")

code("""# Save the cleaned + clustered dataset
df.to_csv('materials_clustered.csv', index=False)
print('Saved materials_clustered.csv', df.shape)""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Material_Selection_AI.ipynb")
print("notebook written")
