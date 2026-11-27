"""
Streamlit app: Material Selection AI Assistant
Run:  streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

import material_ai as mai

st.set_page_config(page_title="Material Selection AI", page_icon="⚙️", layout="wide")


@st.cache_data
def load(k):
    df, report = mai.load_and_clean("Data.csv", verbose=False)
    df, pca = mai.cluster(df, k=k, tsne=True)
    return df, report, pca.explained_variance_ratio_


st.sidebar.title("⚙️ Material Selection AI")
k = st.sidebar.slider("Number of clusters (k)", 3, 10, 6)
df, report, evr = load(k)
bot = mai.MaterialAssistant(df)
page = st.sidebar.radio("Go to", ["🤖 Assistant", "🗺️ Clusters", "🧹 Data cleaning"])

# ---------------------------------------------------------------- assistant
if page == "🤖 Assistant":
    st.title("Weighted decision-matrix assistant")
    st.caption("Describe the application, pick a preset, or set weights and limits yourself. "
               "Materials that break a hard limit are removed; the rest are scored with a "
               "weighted sum (or TOPSIS) and ranked.")

    mode = st.radio("How do you want to specify the requirement?",
                    ["Describe it in words", "Application preset", "Manual weights"],
                    horizontal=True)

    req = None
    if mode == "Describe it in words":
        text = st.text_input("Requirement",
                             "lightweight aerospace bracket, yield above 250 MPa, must be ductile")
        req = mai.parse_requirement(text)
    elif mode == "Application preset":
        name = st.selectbox("Application", list(mai.PRESETS))
        p = mai.PRESETS[name]
        st.info(p["note"])
        req = mai.Requirement(dict(p["weights"]), dict(p["constraints"]), list(p.get("families", [])))

    # Always allow editing (pre-filled from text / preset)
    req = req or mai.Requirement()
    # widget keys change with the requirement so sliders refresh when the preset/text changes
    sig = abs(hash((mode, str(req.weights), str(req.constraints), str(req.families)))) % 10**8
    with st.expander("Weights & limits (edit freely)", expanded=(mode == "Manual weights")):
        cols = st.columns(3)
        weights, constraints = {}, {}
        for i, (c, (label, unit, good)) in enumerate(mai.CRITERIA.items()):
            with cols[i % 3]:
                weights[c] = st.slider(f"{label} ({'↑' if good == 'max' else '↓'} better)",
                                       0, 5, int(req.weights.get(c, 0)), key=f"w_{c}_{sig}")
                lo, hi = req.constraints.get(c, (None, None))
                a, b = st.columns(2)
                lo = a.number_input(f"min {unit}", value=float(lo) if lo is not None else 0.0,
                                    key=f"lo_{c}_{sig}", step=10.0)
                hi = b.number_input(f"max {unit}", value=float(hi) if hi is not None else 0.0,
                                    key=f"hi_{c}_{sig}", step=10.0, help="0 = no limit")
                if lo or hi:
                    constraints[c] = (lo or None, hi or None)
        fams = st.multiselect("Restrict to families (empty = any)",
                              sorted(df.Family.unique()), default=req.families)
    req = mai.Requirement({c: w for c, w in weights.items() if w}, constraints, fams)
    method = {"Weighted sum": "wsm", "TOPSIS": "topsis"}[
        st.radio("Scoring method", ["Weighted sum", "TOPSIS"], horizontal=True)]
    top = st.slider("Show top", 5, 30, 10)

    if not req.weights:
        st.warning("Give at least one property a weight above 0.")
        st.stop()
    table, w = bot.decision_matrix(req, method, top)
    n_ok = len(bot.feasible(req))
    c1, c2, c3 = st.columns(3)
    c1.metric("Feasible materials", f"{n_ok} / {len(df)}")
    if table.empty:
        st.error("No material satisfies every limit — relax one of them.")
        st.stop()
    c2.metric("Best match", table.iloc[0]["Name"][:32])
    c3.metric("Score", f"{table.iloc[0]['Score']:.1f} / 100")
    st.write("**Normalised weights:** " + ", ".join(f"{mai.CRITERIA[c][0]} {v:.0f}%" for c, v in w.items()))
    st.dataframe(table, use_container_width=True, hide_index=True)

    best_cluster = table.iloc[0]["ClusterName"]
    st.subheader(f"Where the winners sit — cluster '{best_cluster}'")
    plot = df.assign(Selected=df.Name.isin(table.Name).map({True: "Recommended", False: "Other"}))
    fig = px.scatter(plot, x="PCA1", y="PCA2", color="ClusterName", symbol="Selected",
                     symbol_map={"Recommended": "star", "Other": "circle"},
                     hover_name="Name", hover_data=["Family", "Su", "Sy", "Ro"], height=500)
    fig.update_traces(marker=dict(size=7))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- clusters
elif page == "🗺️ Clusters":
    st.title("K-Means property clusters")
    view = st.radio("Projection", ["PCA", "t-SNE"], horizontal=True)
    x, y = ("PCA1", "PCA2") if view == "PCA" else ("TSNE1", "TSNE2")
    if view == "PCA":
        st.caption(f"PC1 + PC2 explain {evr.sum()*100:.0f}% of the variance.")
    fig = px.scatter(df, x=x, y=y, color="ClusterName", hover_name="Name",
                     hover_data=["Family", "Su", "Sy", "A5", "Bhn", "Ro"], height=600)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Cluster profiles (medians)")
    st.dataframe(mai.cluster_profile(df), use_container_width=True, hide_index=True)
    st.subheader("Cluster vs material family")
    st.dataframe(pd.crosstab(df.ClusterName, df.Family), use_container_width=True)
    st.subheader("Choosing k")
    ks = mai.choose_k(df)
    st.plotly_chart(px.line(ks, x="k", y=["silhouette"], markers=True, height=300),
                    use_container_width=True)

# ---------------------------------------------------------------- cleaning
else:
    st.title("Data cleaning & missing values")
    for r in report:
        st.markdown("- " + r)
    raw = pd.read_csv("Data.csv")
    st.subheader("Missing values before → after")
    st.dataframe(pd.DataFrame({"raw (%)": raw.isna().mean().mul(100).round(1)}), use_container_width=True)
    st.subheader("Clean dataset")
    st.dataframe(df.drop(columns=["PCA1", "PCA2", "TSNE1", "TSNE2"]), use_container_width=True)
    st.download_button("Download clean + clustered CSV", df.to_csv(index=False), "materials_clustered.csv")
