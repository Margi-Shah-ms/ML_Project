import re
from collections import Counter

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
        # Keep existing numeric values if already numeric-like
        numeric_fallback = pd.to_numeric(s, errors="coerce")
        return mapped.combine_first(numeric_fallback)
    return pd.to_numeric(s, errors="coerce")


@st.cache_data
def load_and_preprocess(file_or_path, sheet_name=0):
    raw_df = pd.read_excel(file_or_path, sheet_name=sheet_name, engine="openpyxl")
    if isinstance(raw_df, dict):
        first_sheet = next(iter(raw_df))
        raw_df = raw_df[first_sheet]

    # Strip whitespace from column names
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
        "
