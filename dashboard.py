# ------------------------------------------------------------------
#  DNA SEQUENCE ANALYTICS DASHBOARD – EXPLORER EDITION
#  Built with Streamlit • Synthetic Dataset (600 rows)
# ------------------------------------------------------------------
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# 0. Page & Style
# -----------------------------
st.set_page_config(
    page_title="DNA Sequence Analytics Dashboard",
    page_icon="🧬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header {font-size: 2.6rem; color:#0997d9; font-weight:700;}
    .section-header {font-size: 1.8rem; color:#007acc; margin-top:2rem;}
    .expander-header {font-size: 1.1rem; font-weight:600;}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# 1. Load Data
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("synthetic_dna_dataset.csv")

df = load_data()

# -----------------------------
# 2. Hero Section
# -----------------------------
st.markdown('<div class="main-header">DNA Sequence Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    f"""
    **Executive Summary**  
    This interactive report explores **{len(df):,} synthetic DNA sequences** across four biological classes
    (Bacteria, Virus, Human, Plant).  Key metrics and predictive insights are surfaced to
    understand mutation propensity and compositional patterns.
    """
)

# -----------------------------
# 3. KPI Row
# -----------------------------
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("Total Samples", f"{len(df):,}")
with kpi2:
    st.metric("Mutation Rate", f"{df.Mutation_Flag.mean():.1%}")
with kpi3:
    st.metric("Unique Classes", f"{df.Class_Label.nunique()}")
with kpi4:
    st.metric("Mean GC", f"{df.GC_Content.mean():.1f}%")

st.markdown("---")

# -----------------------------
# 4. Visual Insights
# -----------------------------
st.markdown('<div class="section-header">Visual Insights</div>', unsafe_allow_html=True)

# --- 4A. GC vs AT Density by Mutation Flag -----------------------------
with st.expander("🔍 GC vs AT Density by Mutation Flag", expanded=True):
    st.write(
        """
        **Explanation:**  
        A bivariate density plot highlighting how GC and AT content co-vary.  
        Darker regions indicate higher density; color hue separates mutated vs non-mutated samples.
        """
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.kdeplot(
        data=df,
        x="GC_Content",
        y="AT_Content",
        hue="Mutation_Flag",
        fill=True,
        alpha=0.5,
        palette="coolwarm",
        ax=ax,
    )
    st.pyplot(fig)

# --- 4B. GC Content by Class ------------------------------------------
with st.expander("🎻 GC Content Distribution by Class"):
    st.write(
        """
        **Explanation:**  
        Violins show the full distribution shape; swarm dots render individual samples.  
        Useful to spot class-wise compositional differences.
        """
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.violinplot(
        data=df,
        x="Class_Label",
        y="GC_Content",
        inner=None,
        palette="Set2",
        ax=ax,
    )
    sns.swarmplot(
        data=df,
        x="Class_Label",
        y="GC_Content",
        color="black",
        size=2.5,
        alpha=0.6,
        ax=ax,
    )
    ax.set_ylabel("GC Content (%)")
    st.pyplot(fig)

# --- 4C. Disease Risk Stacked Bar --------------------------------------
with st.expander("📊 Disease Risk Composition per Class"):
    st.write(
        """
        **Explanation:**  
        Stacked bars reveal how **High**, **Medium**, and **Low** disease-risk samples
        are distributed within each biological class.
        """
    )
    risk_pct = (
        pd.crosstab(df.Class_Label, df.Disease_Risk, normalize="index") * 100
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    risk_pct.plot(kind="bar", stacked=True, colormap="viridis", ax=ax)
    ax.set_ylabel("Percentage (%)")
    ax.legend(title="Disease Risk", bbox_to_anchor=(1, 1))
    st.pyplot(fig)

# --- 4D. k-mer Frequency by Class --------------------------------------
with st.expander("📦 k-mer Frequency (Boxen Plot by Class)"):
    st.write(
        """
        **Explanation:**  
        Boxen plots (letter-value plots) show fine-grained quantiles of 3-mer frequency
        across classes.
        """
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxenplot(data=df, x="Class_Label", y="kmer_3_freq", palette="magma", ax=ax)
    ax.set_ylabel("3-mer Frequency")
    st.pyplot(fig)

# --- 4E. Correlation Heatmap -------------------------------------------
with st.expander("🌡️ Numeric Feature Correlation"):
    st.write(
        """
        **Explanation:**  
        Quick overview of linear relationships among numeric variables.
        """
    )
    num_cols = df.select_dtypes(include=np.number).columns
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Spectral", center=0, ax=ax)
    st.pyplot(fig)

# --- 4F. Radar Chart – Mean Nucleotide Count ----------------------------
with st.expander("🎯 Mean Nucleotide Radar by Class"):
    st.write(
        """
        **Explanation:**  
        Radar chart compares average counts of A, T, C, G among the four classes.
        """
    )
    from math import pi

    mean_nuc = df.groupby("Class_Label")[["Num_A", "Num_T", "Num_C", "Num_G"]].mean()
    categories = mean_nuc.columns
    N = len(categories)

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))

    for idx, row in mean_nuc.iterrows():
        values = row.values.tolist()
        values += values[:1]
        angles = [n / float(N) * 2 * pi for n in range(N)] + [0]
        ax.plot(angles, values, label=idx)
        ax.fill(angles, values, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, mean_nuc.values.max() * 1.1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig)

# --- 4G. Feature Importance ---------------------------------------------
with st.expander("⚙️ Top-10 Predictors for Mutation Flag"):
    st.write(
        """
        **Explanation:**  
        Random-Forest feature importances reveal which numeric variables
        most influence the **Mutation_Flag** classifier.
        """
    )
    X = df.select_dtypes(include=np.number).drop(columns=["Mutation_Flag"])
    y = df["Mutation_Flag"]

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_std, y)

    imp = (
        pd.Series(rf.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=imp.values, y=imp.index, palette="Blues_r", ax=ax)
    ax.set_xlabel("Importance")
    st.pyplot(fig)

# -----------------------------
# 5. Real-Time Prediction
# -----------------------------
st.markdown('<div class="section-header">Real-Time Prediction</div>', unsafe_allow_html=True)
st.info(
    "Upload a CSV file with **identical numeric columns** to obtain **Mutation-Flag predictions** instantly."
)

uploaded = st.file_uploader("Choose CSV file", type="csv")
if uploaded:
    new_df = pd.read_csv(uploaded)
    try:
        new_std = scaler.transform(new_df[X.columns])
        preds = rf.predict(new_std)
        new_df["Predicted_Mutation_Flag"] = preds
        st.success("Prediction complete!")
        st.dataframe(new_df)
    except KeyError as e:
        st.error(f"Missing column(s): {e}")