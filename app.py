import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import io

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Global Development Clustering",
    page_icon="🌍",
    layout="wide",
)

# ─── Header ─────────────────────────────────────────────────────────────────
st.title("🌍 Global Development Clustering")
st.markdown(
    "Cluster countries by development indicators using **K-Means** and "
    "**Agglomerative Hierarchical Clustering**. Upload your dataset to begin."
)
st.divider()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    uploaded_file = st.file_uploader(
        "Upload dataset (.xlsx or .csv)",
        type=["xlsx", "xls", "csv"],
        help="Expects a 'Country' column plus numeric development indicators.",
    )

    st.subheader("Clustering Parameters")
    n_clusters_kmeans = st.slider("K-Means — number of clusters", 2, 10, 4)
    n_clusters_agg = st.slider("Agglomerative — number of clusters", 2, 10, 4)
    linkage_method = st.selectbox(
        "Agglomerative linkage", ["ward", "complete", "average", "single"]
    )
    run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

    st.divider()
    st.caption("Built with Streamlit · scikit-learn · seaborn")


# ─── Helper functions ─────────────────────────────────────────────────────────
@st.cache_data
def load_and_clean(file_bytes, file_name):
    """Load file → clean → return (df_clean, df_model, country_series)."""
    if file_name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df = pd.read_excel(io.BytesIO(file_bytes))

    country = df["Country"] if "Country" in df.columns else pd.Series(dtype=str)

    df_clean = df.copy()
    for col in df_clean.columns:
        if col != "Country":
            df_clean[col] = (
                df_clean[col]
                .astype(str)
                .str.replace("%", "", regex=False)
                .str.replace("$", "", regex=False)
                .str.replace(",", "", regex=False)
                .str.strip()
            )

    for col in df_clean.columns:
        if col != "Country":
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    numeric_cols = df_clean.select_dtypes(include=np.number).columns
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(
        df_clean[numeric_cols].median()
    )

    df_model = df_clean.drop(columns=["Country"], errors="ignore").copy()

    return df_clean, df_model, country


def scale(df_model):
    scaler = RobustScaler()
    return scaler.fit_transform(df_model)


def elbow_fig(df_scaled):
    wcss = []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(df_scaled)
        wcss.append(km.inertia_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, 11), wcss, marker="o", linestyle="--", color="#4C72B0")
    ax.set_title("Elbow Method for Optimal K")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("WCSS")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def pca_scatter(df_scaled, labels, title, palette="viridis"):
    pca = PCA(n_components=2)
    comps = pca.fit_transform(df_scaled)
    df_pca = pd.DataFrame(comps, columns=["PC1", "PC2"])
    df_pca["Cluster"] = labels.astype(str)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        x="PC1", y="PC2", hue="Cluster", data=df_pca,
        palette=palette, s=100, alpha=0.8, ax=ax,
    )
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def correlation_fig(df_model):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df_model.corr(), cmap="coolwarm", ax=ax, annot=False, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    return fig


def distribution_fig(df_model):
    cols = df_model.columns[:9]  # cap at 9 for readability
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        axes[i].hist(df_model[col].dropna(), bins=20, color="#4C72B0", edgecolor="white")
        axes[i].set_title(col, fontsize=9)
        axes[i].set_xlabel("")
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle("Feature Distributions (first 9 features)", y=1.01)
    fig.tight_layout()
    return fig


# ─── Main logic ──────────────────────────────────────────────────────────────
if uploaded_file is None:
    st.info("👈 Upload a dataset from the sidebar to get started.")
    st.markdown(
        """
        ### Expected format
        | Country | BirthRate | CO2 | ... |
        |---------|-----------|-----|-----|
        | USA     | 12.5      | 15.3| ... |

        The file must contain a **Country** column plus numeric development indicators.
        Dollar signs (`$`), commas (`,`), and percent signs (`%`) in values are
        handled automatically.
        """
    )
    st.stop()

# ── Load data ────────────────────────────────────────────────────────────────
file_bytes = uploaded_file.read()
df_clean, df_model, country_series = load_and_clean(file_bytes, uploaded_file.name)

st.success(
    f"✅ Loaded **{df_clean.shape[0]} countries** with **{df_model.shape[1]} features**."
)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_eda, tab_kmeans, tab_agg, tab_compare = st.tabs(
    ["📊 EDA", "🔵 K-Means", "🟢 Agglomerative", "📈 Comparison"]
)

# ─────────────────────────────── EDA ─────────────────────────────────────────
with tab_eda:
    st.subheader("Exploratory Data Analysis")

    col1, col2, col3 = st.columns(3)
    col1.metric("Countries", df_clean.shape[0])
    col2.metric("Features", df_model.shape[1])
    col3.metric("Missing values (after imputation)", int(df_model.isnull().sum().sum()))

    st.markdown("#### Data Preview")
    st.dataframe(df_clean.head(10), use_container_width=True)

    st.markdown("#### Descriptive Statistics")
    st.dataframe(df_model.describe().round(2), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Correlation Heatmap")
        st.pyplot(correlation_fig(df_model))
    with col_b:
        st.markdown("#### Feature Distributions")
        st.pyplot(distribution_fig(df_model))

# ─────────────────────────────── K-Means ────────────────────────────────────
with tab_kmeans:
    st.subheader("K-Means Clustering")

    if not run_btn:
        st.info("Click **▶ Run Analysis** in the sidebar to run clustering.")
    else:
        with st.spinner("Running K-Means..."):
            df_scaled = scale(df_model)

            st.markdown("#### Elbow Method")
            st.pyplot(elbow_fig(df_scaled))

            km = KMeans(n_clusters=n_clusters_kmeans, random_state=42, n_init=10)
            km.fit(df_scaled)
            km_labels = km.labels_
            df_clean["KMeans_Cluster"] = km_labels

            sil_km = silhouette_score(df_scaled, km_labels)
            st.metric("Silhouette Score (K-Means)", f"{sil_km:.4f}")

            st.markdown("#### PCA Scatter — K-Means Clusters")
            st.pyplot(
                pca_scatter(df_scaled, km_labels, "K-Means Clusters (PCA)", "tab10")
            )

            st.markdown("#### Cluster Summary")
            df_model_km = df_model.copy()
            df_model_km["Cluster"] = km_labels
            centers = df_model_km.groupby("Cluster").mean().round(2)
            sizes = df_model_km["Cluster"].value_counts().sort_index().rename("Size")
            st.dataframe(centers.assign(Size=sizes), use_container_width=True)

            st.markdown("#### Country–Cluster Assignment")
            if not country_series.empty:
                assign_km = pd.DataFrame(
                    {"Country": country_series.values, "Cluster": km_labels}
                ).sort_values("Cluster")
                st.dataframe(assign_km, use_container_width=True, height=300)

# ─────────────────────────────── Agglomerative ──────────────────────────────
with tab_agg:
    st.subheader("Agglomerative Hierarchical Clustering")

    if not run_btn:
        st.info("Click **▶ Run Analysis** in the sidebar to run clustering.")
    else:
        with st.spinner("Running Agglomerative Clustering..."):
            df_scaled = scale(df_model)

            agg = AgglomerativeClustering(n_clusters=n_clusters_agg, linkage=linkage_method)
            agg_labels = agg.fit_predict(df_scaled)
            df_clean["Agg_Cluster"] = agg_labels

            sil_agg = silhouette_score(df_scaled, agg_labels)
            st.metric("Silhouette Score (Agglomerative)", f"{sil_agg:.4f}")

            st.markdown("#### PCA Scatter — Agglomerative Clusters")
            st.pyplot(
                pca_scatter(
                    df_scaled, agg_labels,
                    "Agglomerative Clusters (PCA)", "viridis"
                )
            )

            st.markdown("#### Cluster Summary")
            df_model_agg = df_model.copy()
            df_model_agg["Cluster"] = agg_labels
            centers_agg = df_model_agg.groupby("Cluster").mean().round(2)
            sizes_agg = df_model_agg["Cluster"].value_counts().sort_index().rename("Size")
            st.dataframe(centers_agg.assign(Size=sizes_agg), use_container_width=True)

            st.markdown("#### Country–Cluster Assignment")
            if not country_series.empty:
                assign_agg = pd.DataFrame(
                    {"Country": country_series.values, "Cluster": agg_labels}
                ).sort_values("Cluster")
                st.dataframe(assign_agg, use_container_width=True, height=300)

# ─────────────────────────────── Comparison ─────────────────────────────────
with tab_compare:
    st.subheader("Algorithm Comparison")

    if not run_btn:
        st.info("Click **▶ Run Analysis** in the sidebar to run clustering.")
    else:
        df_scaled = scale(df_model)

        km2 = KMeans(n_clusters=n_clusters_kmeans, random_state=42, n_init=10)
        km2.fit(df_scaled)
        agg2 = AgglomerativeClustering(n_clusters=n_clusters_agg, linkage=linkage_method)
        agg_labels2 = agg2.fit_predict(df_scaled)

        sil_km2 = silhouette_score(df_scaled, km2.labels_)
        sil_agg2 = silhouette_score(df_scaled, agg_labels2)

        col1, col2 = st.columns(2)
        col1.metric("K-Means Silhouette Score", f"{sil_km2:.4f}")
        col2.metric("Agglomerative Silhouette Score", f"{sil_agg2:.4f}")

        better = "K-Means" if sil_km2 > sil_agg2 else "Agglomerative"
        st.success(
            f"🏆 **{better}** achieves a higher Silhouette Score with the current "
            "parameters, indicating better-separated clusters."
        )

        # Bar chart
        fig, ax = plt.subplots(figsize=(6, 4))
        methods = ["K-Means", "Agglomerative"]
        scores = [sil_km2, sil_agg2]
        colors = ["#4C72B0", "#55A868"]
        bars = ax.bar(methods, scores, color=colors, width=0.4, edgecolor="white")
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_title("Silhouette Score Comparison")
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)

        st.markdown("#### Side-by-side PCA Scatter")
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(
                pca_scatter(df_scaled, km2.labels_, "K-Means", "tab10")
            )
        with c2:
            st.pyplot(
                pca_scatter(df_scaled, agg_labels2, "Agglomerative", "viridis")
            )

        # Download combined results
        if not country_series.empty:
            result_df = pd.DataFrame({
                "Country": country_series.values,
                "KMeans_Cluster": km2.labels_,
                "Agglomerative_Cluster": agg_labels2,
            })
            csv_bytes = result_df.to_csv(index=False).encode()
            st.download_button(
                "⬇ Download Cluster Assignments (CSV)",
                data=csv_bytes,
                file_name="cluster_assignments.csv",
                mime="text/csv",
            )
