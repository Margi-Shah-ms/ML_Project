import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="GMM Customer Segmentation",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

FEATURES = [
    "Age",
    "Gender",
    "Education",
    "Occupation",
    "Usage",
    "avg_amount",
    "overall_satisfaction",
    "food_quality",
    "delivery_time",
    "packaging",
    "value_for_money",
]

RATING_COLS = [
    "overall_satisfaction",
    "food_quality",
    "delivery_time",
    "packaging",
    "value_for_money",
]

AGE_MAP = {"under 18": 0, "18-30": 1, "30-50": 2, "50+": 3}
GENDER_MAP = {"male": 0, "female": 1}
EDUCATION_MAP = {
    "high school or equivalent": 0,
    "bachelor's degree": 1,
    "bachelors degree": 1,
    "master's degree or higher": 2,
    "masters degree or higher": 2,
    "professional certification/diploma": 3,
}
OCCUPATION_MAP = {
    "student": 0,
    "working professional (entry/mid-level)": 1,
    "management/executive/business owner": 2,
    "homemaker/unemployed": 3,
    "retired": 4,
}
USAGE_MAP = {"daily": 0, "once a week": 1, "once in a month": 2}
AMOUNT_MAP = {
    "below ₹300": 0,
    "below rs 300": 0,
    "below rs. 300": 0,
    "₹300 - ₹600": 1,
    "rs 300 - rs 600": 1,
    "₹600 - ₹1000": 2,
    "rs 600 - rs 1000": 2,
    "₹1000+": 3,
    "rs 1000+": 3,
}

DEFAULT_CLUSTER_NAMES = {
    0: "Young, Value-Conscious Users (Budget Regulars)",
    1: "Educated, Mid-Spenders (Balanced Quality & Price)",
    2: "Older, Quality-Driven, Occasional Spenders",
}


def _clean_string_series(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x.strip() if isinstance(x, str) else x)


def _map_categorical(s: pd.Series, mapping: dict) -> pd.Series:
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        cleaned = s.map(lambda x: x.strip().lower() if isinstance(x, str) else x)
        mapped = cleaned.map(mapping)
        numeric_fallback = pd.to_numeric(s, errors="coerce")
        return mapped.combine_first(numeric_fallback)
    return pd.to_numeric(s, errors="coerce")


@st.cache_data
def load_and_preprocess(file_or_path, sheet_name=0):
    raw_df = pd.read_excel(file_or_path, sheet_name=sheet_name, engine="openpyxl")
    if isinstance(raw_df, dict):
        first_sheet = next(iter(raw_df))
        raw_df = raw_df[first_sheet]

    raw_df.columns = [str(col).strip() for col in raw_df.columns]
    df = raw_df.copy()

    for col in df.columns:
        df[col] = _clean_string_series(df[col])

    for c in RATING_COLS:
        if c in df.columns:
            extracted = df[c].astype(str).str.extract(r"(\d+)")[0]
            df[c] = pd.to_numeric(extracted, errors="coerce")

    if "Age" in df.columns:
        df["Age"] = _map_categorical(df["Age"], AGE_MAP)
    if "Gender" in df.columns:
        df["Gender"] = _map_categorical(df["Gender"], GENDER_MAP)
    if "Education" in df.columns:
        df["Education"] = _map_categorical(df["Education"], EDUCATION_MAP)
    if "Occupation" in df.columns:
        df["Occupation"] = _map_categorical(df["Occupation"], OCCUPATION_MAP)
    if "Usage" in df.columns:
        df["Usage"] = _map_categorical(df["Usage"], USAGE_MAP)
    if "avg_amount" in df.columns:
        df["avg_amount"] = _map_categorical(df["avg_amount"], AMOUNT_MAP)

    missing_cols = [col for col in FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns in Excel file: {missing_cols}")

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    model_df = df.dropna(subset=FEATURES).copy()
    if len(model_df) < 2:
        raise ValueError(
            f"Only {len(model_df)} valid rows remained after cleaning and dropping missing values "
            f"(out of {len(raw_df)} total rows). Check category labels, currency symbols, or missing cells."
        )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(model_df[FEATURES])
    return raw_df, model_df, x_scaled


@st.cache_data
def compute_bic_aic(x_scaled):
    max_k = min(10, len(x_scaled) - 1)
    n_components = np.arange(1, max(max_k, 1) + 1)
    aic_scores, bic_scores = [], []
    for n in n_components:
        gmm = GaussianMixture(
            n_components=int(n),
            covariance_type="tied",
            reg_covar=1e-3,
            n_init=10,
            random_state=42,
        )
        gmm.fit(x_scaled)
        aic_scores.append(gmm.aic(x_scaled))
        bic_scores.append(gmm.bic(x_scaled))

    return pd.DataFrame(
        {
            "Number of Clusters (K)": n_components,
            "AIC Score": aic_scores,
            "BIC Score": bic_scores,
        }
    )


def get_top_words_by_cluster(df, cluster_id, top_n=5):
    if "feedback" not in df.columns:
        return [("No 'feedback' column found", 0)]

    feedback_text = " ".join(
        df[df["Cluster_Label"] == cluster_id]["feedback"].astype(str).tolist()
    )
    feedback_text = re.sub(r"[^\w\s]", "", feedback_text.lower())

    stop_words = {
        "my",
        "food",
        "it",
        "was",
        "time",
        "price",
        "zomato",
        "i",
        "for",
        "a",
        "to",
        "n",
        "but",
        "order",
        "please",
        "the",
        "is",
        "and",
        "good",
        "delivery",
        "with",
        "thanks",
        "just",
        "nan",
        "vary",
        "like",
    }

    words = [
        word
        for word in feedback_text.split()
        if word not in stop_words and len(word) > 2
    ]

    if not words:
        sub = df[df["Cluster_Label"] == cluster_id]["feedback"]
        raw_feedback = sub.head(1).iloc[0] if len(sub) > 0 else "N/A"
        return [(f"No meaningful words (Sample: {raw_feedback})", 0)]

    return Counter(words).most_common(top_n)


def draw_ellipse(position, covariance, ax, color, alpha=0.3, scale=2):
    if covariance.shape != (2, 2) or np.any(np.isnan(covariance)):
        return
    u, s, _ = np.linalg.svd(covariance)
    angle = np.degrees(np.arctan2(u[1, 0], u[0, 0]))
    width, height = 2 * scale * np.sqrt(np.maximum(s, 1e-6))
    ell = Ellipse(
        xy=position,
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
    )
    ax.add_patch(ell)


def plot_bic(results):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.lineplot(
        x="Number of Clusters (K)",
        y="BIC Score",
        data=results,
        marker="o",
        color="blue",
        label="BIC Score",
        ax=ax,
    )
    min_bic_k = results.loc[results["BIC Score"].idxmin(), "Number of Clusters (K)"]
    min_bic_val = results["BIC Score"].min()
    ax.scatter(
        min_bic_k,
        min_bic_val,
        color="red",
        s=140,
        zorder=5,
        label=f"Optimal K (Minimum BIC) = {int(min_bic_k)}",
    )
    ax.set_title("BIC vs. Number of Clusters (K) for GMM")
    ax.set_xticks(results["Number of Clusters (K)"])
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_pca_clusters(x_scaled, labels, cluster_labels_map):
    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x_scaled)

    df_pca = pd.DataFrame(x_pca, columns=["PC1", "PC2"])
    df_pca["Cluster"] = labels

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.set_aspect("equal")

    unique_clusters = sorted(df_pca["Cluster"].unique())
    palette = sns.color_palette("tab10", max(len(unique_clusters), 1))
    color_map = {c: palette[i] for i, c in enumerate(unique_clusters)}

    sns.scatterplot(
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette=color_map,
        data=df_pca,
        s=70,
        alpha=0.8,
        ax=ax,
    )

    for c in unique_clusters:
        pts = df_pca[df_pca["Cluster"] == c][["PC1", "PC2"]].values
        if len(pts) >= 2:
            center = pts.mean(axis=0)
            cov = np.cov(pts.T)
            draw_ellipse(center, cov, ax, color_map[c], scale=1.4)

    legend = ax.get_legend()
    if legend:
        legend.set_title("Customer Segments")
        for t, l in zip(legend.texts, unique_clusters):
            t.set_text(cluster_labels_map.get(l, f"Cluster {l}"))

    ax.set_title(f"GMM Clusters Visualized with PCA (K={len(unique_clusters)})")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)")
    ax.grid(alpha=0.3)
    ax.set_xlim(df_pca["PC1"].min() - 0.8, df_pca["PC1"].max() + 0.8)
    ax.set_ylim(df_pca["PC2"].min() - 0.8, df_pca["PC2"].max() + 0.8)
    plt.tight_layout()
    return fig


st.title("📊 GMM Customer Segmentation & Feedback Explorer")
st.caption("Notebook workflow converted into an interactive Streamlit app.")

st.sidebar.header("Data & Model Settings")
uploaded_file = st.sidebar.file_uploader("Upload Excel file (.xlsx)", type=["xlsx"])
sheet_input = st.sidebar.text_input("Sheet name or index", value="0")

try:
    sheet_name = int(sheet_input) if sheet_input.strip().isdigit() else sheet_input.strip()
    default_xlsx = BASE_DIR / "GMM.xlsx"
    if not default_xlsx.exists():
        fallback_xlsx = BASE_DIR / "GMM-Based (Responses).xlsx"
        if fallback_xlsx.exists():
            default_xlsx = fallback_xlsx
        else:
            xlsx_files = sorted(BASE_DIR.glob("*.xlsx"))
            if xlsx_files:
                default_xlsx = xlsx_files[0]

    data_source = uploaded_file if uploaded_file is not None else default_xlsx
    raw_df, df_model, x_scaled = load_and_preprocess(data_source, sheet_name=sheet_name)
except FileNotFoundError:
    st.error(
        f"Could not find 'GMM.xlsx' in '{BASE_DIR}'. Please upload an '.xlsx' file from the sidebar or place 'GMM.xlsx' in the same folder as app.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Error loading or preprocessing the Excel file: {e}")
    st.stop()

max_selectable_k = max(2, min(6, len(df_model)))
best_k = st.sidebar.slider(
    "Number of Clusters (K)",
    min_value=2,
    max_value=max_selectable_k,
    value=min(3, max_selectable_k),
)

gmm_final = GaussianMixture(n_components=best_k, random_state=42)
gmm_final.fit(x_scaled)
df_model["Cluster_Label"] = gmm_final.predict(x_scaled)

cluster_names = {}
for i in range(best_k):
    default_name = DEFAULT_CLUSTER_NAMES.get(i, f"Segment {i}")
    cluster_names[i] = st.sidebar.text_input(f"Cluster {i} Name", value=default_name)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Data & BIC", "Cluster Profiles", "PCA Visualization", "Feedback Top Words"]
)

with tab1:
    st.subheader("Raw Dataset Preview")
    st.write(
        f"Raw Rows: `{len(raw_df)}` | Valid Rows Used for Modeling: `{len(df_model)}` | Columns: `{raw_df.shape[1]}`"
    )
    st.dataframe(raw_df.head(10), use_container_width=True)

    st.subheader("AIC & BIC Model Selection")
    bic_df = compute_bic_aic(x_scaled)
    col_tbl, col_plt = st.columns([1, 1.3])
    with col_tbl:
        st.dataframe(bic_df.round(2), use_container_width=True)
    with col_plt:
        st.pyplot(plot_bic(bic_df))

with tab2:
    st.subheader("Cluster Distribution & Average Feature Values")
    cluster_size = (
        df_model["Cluster_Label"].value_counts().sort_index().to_frame(name="Count")
    )
    cluster_profile = df_model.groupby("Cluster_Label")[FEATURES].mean()
    final_analysis = pd.merge(cluster_size, cluster_profile, left_index=True, right_index=True)
    final_analysis.insert(
        0,
        "Segment_Name",
        [cluster_names.get(idx, f"Cluster {idx}") for idx in final_analysis.index],
    )
    st.dataframe(final_analysis.round(3), use_container_width=True)

with tab3:
    st.subheader("2D PCA Projection")
    st.pyplot(plot_pca_clusters(x_scaled, df_model["Cluster_Label"].values, cluster_names))

with tab4:
    st.subheader("Top Feedback Words by Cluster")
    top_n = st.slider("Top N words", min_value=3, max_value=15, value=5)
    for cid in sorted(df_model["Cluster_Label"].unique()):
        seg_label = cluster_names.get(cid, f"Cluster {cid}")
        st.markdown(f"**Cluster {cid} — {seg_label}**")
        top_words = get_top_words_by_cluster(df_model, cid, top_n=top_n)
        st.write(top_words)
