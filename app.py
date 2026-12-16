import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------------------------
# 1. PAGE CONFIGURATION & EDITORIAL THEME
# --------------------------------------------------

st.set_page_config(
    page_title="Beyond the Downloads | Mobile App Popularity",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Burgundy & Ivory Editorial Design System
PALETTE = {
    "burgundy": "#792F3D",
    "burgundy_dark": "#5E222E",
    "ivory": "#F5F0E8",
    "espresso": "#604638",
    "warm_surface": "#EFE8DC",
    "charcoal": "#252525",
    "white": "#FFFFFF",
    "border": "#DFD5C5",
}

st.markdown(
    f"""
    <style>
        /* Base typography & Ivory canvas */
        .stApp {{
            background-color: {PALETTE["ivory"]};
            color: {PALETTE["charcoal"]};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }}

        /* Main container width & editorial spacing — full available width next to sidebar */
        .main .block-container,
        [data-testid="stMainBlockContainer"] {{
            max-width: 100%;
            width: 100%;
            margin-left: 0;
            margin-right: 0;
            padding-top: 1.75rem;
            padding-left: 2rem;
            padding-right: 2rem;
            padding-bottom: 3rem;
        }}

        /* Left Sidebar Navigation */
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["warm_surface"]};
            border-right: 1px solid {PALETTE["border"]};
        }}

        [data-testid="stSidebar"] .sidebar-brand {{
            padding: 0.25rem 0.25rem 0.85rem 0.25rem;
            border-bottom: 1px solid {PALETTE["border"]};
            margin-bottom: 0.85rem;
        }}

        [data-testid="stSidebar"] .sidebar-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {PALETTE["burgundy"]};
            margin-bottom: 0.2rem;
        }}

        [data-testid="stSidebar"] .sidebar-title {{
            font-size: 1.12rem;
            font-weight: 700;
            color: {PALETTE["charcoal"]};
            line-height: 1.25;
        }}

        [data-testid="stSidebar"] .sidebar-nav-label {{
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {PALETTE["espresso"]};
            margin-bottom: 0.5rem;
            padding-left: 0.2rem;
        }}

        /* Rectangular sidebar menu items */
        [data-testid="stSidebar"] .stButton {{
            margin-bottom: 0.35rem;
        }}

        [data-testid="stSidebar"] .stButton button {{
            width: 100%;
            min-height: 42px;
            justify-content: flex-start;
            text-align: left;
            padding: 0.55rem 0.85rem;
            border-radius: 8px;
            line-height: 1.3;
            white-space: normal;
            box-shadow: none;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}

        [data-testid="stSidebar"] .stButton button[kind="secondary"] {{
            background-color: {PALETTE["ivory"]};
            border: 1px solid {PALETTE["border"]};
            color: {PALETTE["espresso"]} !important;
        }}

        [data-testid="stSidebar"] .stButton button[kind="secondary"] p,
        [data-testid="stSidebar"] .stButton button[kind="secondary"] span {{
            background-color: transparent !important;
            color: {PALETTE["espresso"]} !important;
            font-size: 0.94rem;
            font-weight: 500;
            text-align: left;
        }}

        [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {{
            background-color: #E5DCCD;
            border-color: #CFC4B4;
        }}

        [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover p,
        [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover span {{
            color: {PALETTE["charcoal"]} !important;
        }}

        [data-testid="stSidebar"] .stButton button[kind="primary"] {{
            background-color: {PALETTE["burgundy"]};
            border: 1px solid {PALETTE["burgundy"]};
            color: {PALETTE["white"]} !important;
        }}

        [data-testid="stSidebar"] .stButton button[kind="primary"] p,
        [data-testid="stSidebar"] .stButton button[kind="primary"] span {{
            background-color: transparent !important;
            color: {PALETTE["white"]} !important;
            font-size: 0.94rem;
            font-weight: 600;
            text-align: left;
        }}

        [data-testid="stSidebar"] .stButton button[kind="primary"]:hover {{
            background-color: {PALETTE["burgundy_dark"]};
            border-color: {PALETTE["burgundy_dark"]};
        }}

        /* Typography hierarchy */
        h1, h2, h3, h4 {{
            color: {PALETTE["charcoal"]};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            letter-spacing: -0.015em;
        }}

        h2 {{
            font-size: 1.55rem;
            font-weight: 700;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid {PALETTE["border"]};
        }}

        h3 {{
            font-size: 1.15rem;
            font-weight: 600;
            color: {PALETTE["espresso"]};
            margin-top: 1.15rem;
            margin-bottom: 0.5rem;
        }}

        p, li {{
            color: {PALETTE["charcoal"]};
            line-height: 1.6;
        }}

        a {{
            color: {PALETTE["burgundy"]};
            text-decoration: underline;
            text-underline-offset: 3px;
        }}

        a:hover {{
            color: {PALETTE["burgundy_dark"]};
        }}

        /* Editorial Header Block */
        .editorial-header {{
            background-color: #F8F6F2;
            border: 1px solid {PALETTE["border"]};
            border-top: 4px solid {PALETTE["burgundy"]};
            border-radius: 10px;
            padding: 1.5rem 1.75rem 1.25rem 1.75rem;
            margin-bottom: 1rem;
        }}

        .editorial-kicker {{
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {PALETTE["burgundy"]};
            margin-bottom: 0.35rem;
        }}

        .editorial-title {{
            font-size: 2rem;
            font-weight: 750;
            color: {PALETTE["charcoal"]};
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }}

        .editorial-subtitle {{
            font-size: 1.08rem;
            font-weight: 500;
            color: {PALETTE["espresso"]};
            margin: 0 0 0.75rem 0;
        }}

        .editorial-lead {{
            font-size: 0.96rem;
            color: {PALETTE["espresso"]};
            margin: 0 0 1.15rem 0;
            max-width: 72ch;
        }}

        /* Header compact stat cards */
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin-top: 0.25rem;
        }}

        @media (max-width: 700px) {{
            .stat-grid {{
                grid-template-columns: 1fr;
            }}
        }}

        .stat-card {{
            background-color: {PALETTE["warm_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 3px solid {PALETTE["burgundy"]};
            border-radius: 8px;
            padding: 0.7rem 0.95rem;
        }}

        .stat-value {{
            font-size: 1.35rem;
            font-weight: 700;
            color: {PALETTE["charcoal"]};
            line-height: 1.2;
        }}

        .stat-label {{
            font-size: 0.82rem;
            font-weight: 500;
            color: {PALETTE["espresso"]};
            margin-top: 0.15rem;
        }}

        /* Historical note & editorial callouts */
        .historical-note {{
            background-color: {PALETTE["warm_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["espresso"]};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.9rem;
            color: {PALETTE["charcoal"]};
            margin-bottom: 1.25rem;
        }}

        .tinted-card {{
            background-color: {PALETTE["warm_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }}

        .interpretation-box {{
            background-color: {PALETTE["white"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 3px solid {PALETTE["espresso"]};
            border-radius: 8px;
            padding: 0.8rem 1rem;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
            font-size: 0.93rem;
        }}

        .prediction-card {{
            background-color: {PALETTE["white"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["burgundy"]};
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
        }}

        .prediction-card-neutral {{
            background-color: {PALETTE["warm_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["espresso"]};
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
        }}

        /* Horizontal Navigation Bar (styled Streamlit tabs) */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {{
            background-color: {PALETTE["warm_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 5px 6px;
            gap: 4px;
            flex-wrap: wrap;
            margin-bottom: 1.25rem;
        }}

        [data-testid="stTabs"] button[data-baseweb="tab"] {{
            background-color: transparent;
            color: {PALETTE["espresso"]};
            font-weight: 500;
            font-size: 0.9rem;
            padding: 0.5rem 0.95rem;
            border-radius: 7px;
            border: none;
            margin: 0;
        }}

        [data-testid="stTabs"] button[data-baseweb="tab"]:hover {{
            background-color: #E5DCCD;
            color: {PALETTE["charcoal"]};
        }}

        [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: {PALETTE["white"]};
            color: {PALETTE["burgundy"]};
            font-weight: 650;
            border-bottom: 2.5px solid {PALETTE["burgundy"]};
        }}

        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            background-color: {PALETTE["burgundy"]};
            height: 2.5px;
        }}

        [data-testid="stTabs"] [data-baseweb="tab-border"] {{
            display: none;
        }}

        /* Metric cards */
        [data-testid="stMetric"] {{
            background-color: {PALETTE["warm_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }}

        [data-testid="stMetricLabel"] {{
            color: {PALETTE["espresso"]};
            font-size: 0.84rem;
            font-weight: 500;
        }}

        [data-testid="stMetricValue"] {{
            color: {PALETTE["burgundy"]};
            font-size: 1.6rem;
            font-weight: 700;
        }}

        /* Neutralize bright green/blue Streamlit alerts */
        [data-testid="stAlert"] {{
            background-color: {PALETTE["warm_surface"]};
            color: {PALETTE["charcoal"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["burgundy"]};
            border-radius: 8px;
        }}

        [data-testid="stAlert"] svg {{
            fill: {PALETTE["burgundy"]};
            color: {PALETTE["burgundy"]};
        }}

        /* Tables & DataFrames */
        [data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            overflow: hidden;
            background-color: {PALETTE["white"]};
        }}

        /* Form & Buttons */
        [data-testid="stForm"] {{
            background-color: {PALETTE["white"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1.25rem 1.35rem;
        }}

        [data-testid="stFormSubmitButton"] button,
        [data-testid="stFormSubmitButton"] button p,
        [data-testid="stFormSubmitButton"] button span,
        [data-testid="stMain"] .stButton button,
        [data-testid="stMain"] .stButton button p,
        [data-testid="stMain"] .stButton button span {{
            background-color: {PALETTE["burgundy"]};
            color: {PALETTE["white"]} !important;
            border: none;
            border-radius: 8px;
            font-weight: 600;
        }}

        [data-testid="stFormSubmitButton"] button,
        [data-testid="stMain"] .stButton button {{
            padding: 0.55rem 1.1rem;
        }}

        [data-testid="stFormSubmitButton"] button:hover,
        [data-testid="stFormSubmitButton"] button:hover p,
        [data-testid="stFormSubmitButton"] button:hover span,
        [data-testid="stMain"] .stButton button:hover,
        [data-testid="stMain"] .stButton button:hover p,
        [data-testid="stMain"] .stButton button:hover span {{
            background-color: {PALETTE["burgundy_dark"]};
            color: {PALETTE["white"]} !important;
        }}

        /* Charts: clean framed appearance, centered & compact (never stretched) */
        [data-testid="stImage"],
        [data-testid="stImage"] > div {{
            display: flex;
            justify-content: center;
            width: 100%;
        }}

        [data-testid="stImage"] img {{
            display: block !important;
            margin-left: auto !important;
            margin-right: auto !important;
            width: auto !important;
            max-width: min(100%, 768px) !important;
            height: auto !important;
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            background-color: {PALETTE["white"]};
        }}

        /* Dividers */
        hr {{
            border-color: {PALETTE["border"]};
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_chart(fig, ax, title, xlabel, ylabel, grid_axis="y"):
    """Apply consistent Burgundy & Ivory editorial styling to Matplotlib/Seaborn charts."""
    fig.patch.set_facecolor(PALETTE["white"])
    ax.set_facecolor(PALETTE["white"])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFC4B4")
    ax.spines["bottom"].set_color("#CFC4B4")

    ax.tick_params(colors=PALETTE["espresso"], labelsize=9.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=PALETTE["charcoal"], pad=12)
    ax.set_xlabel(xlabel, fontsize=10, color=PALETTE["charcoal"], labelpad=8)
    ax.set_ylabel(ylabel, fontsize=10, color=PALETTE["charcoal"], labelpad=8)

    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.75, alpha=0.65, color="#DFD5C5")
        ax.set_axisbelow(True)

    fig.tight_layout()


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("googleplaystore_prepared.csv")

    # Ensure numeric values
    df["Installs"] = pd.to_numeric(
        df["Installs"].astype(str).str.replace(",", "", regex=False)
        .str.replace("+", "", regex=False),
        errors="coerce"
    )

    df["Size"] = pd.to_numeric(df["Size"], errors="coerce")

    df["Price"] = pd.to_numeric(
        df["Price"].astype(str).str.replace("$", "", regex=False),
        errors="coerce"
    )

    df = df.dropna(subset=["Installs"]).copy()

    # Create target variable
    df["Popularity"] = np.where(
        df["Installs"] >= 1_000_000,
        "Popular",
        "Not Popular"
    )

    return df


df = load_data()

# --------------------------------------------------
# 3. DEFINE FEATURES AND TARGET
# --------------------------------------------------

NUMERIC_FEATURES = ["Size", "Price"]

CATEGORICAL_FEATURES = [
    "Category",
    "Type",
    "Content Rating",
    "Genres",
    "Android Ver"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Popularity"

X = df[FEATURES]
y = df[TARGET]

# --------------------------------------------------
# HEADER & OVERVIEW CARDS
# --------------------------------------------------

st.markdown(
    f"""
    <div class="editorial-header">
        <div class="editorial-kicker">Google Play Store Analytics &middot; Historical Study</div>
        <h1 class="editorial-title">Beyond the Downloads</h1>
        <p class="editorial-subtitle">Predicting Mobile App Popularity from App Characteristics</p>
        <p class="editorial-lead">
            This project investigates whether application characteristics
            can help distinguish mobile apps with one million or more
            historical installs from those with fewer installs.
        </p>
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-value">{len(df):,}</div>
                <div class="stat-label">Applications</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{len(FEATURES)}</div>
                <div class="stat-label">Predictor Features</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{df[TARGET].nunique()}</div>
                <div class="stat-label">Target Classes</div>
            </div>
        </div>
    </div>
    <div class="historical-note">
        <strong>Historical data note:</strong> This dataset represents a Google Play Store
        snapshot from around 2018. Results describe historical patterns
        and should not be interpreted as predictions of current app popularity.
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Numerical preprocessing
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing methods
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    # Complete machine learning pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


with st.spinner("Training the classification model..."):
    model, X_train, X_test, y_train, y_test = train_model(df)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy

preprocessor = model.named_steps["preprocessor"]
feature_names = preprocessor.get_feature_names_out()

# --------------------------------------------------
# 5. LEFT SIDEBAR NAVIGATION
# --------------------------------------------------

SECTIONS = [
    "Data Overview",
    "Data Visualization",
    "Data Pre-processing",
    "Feature Importance & Selection",
    "Classification Model",
    "Make a Prediction",
]

if "selected_section" not in st.session_state:
    st.session_state.selected_section = SECTIONS[0]

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-kicker">Analytics Dashboard</div>
            <div class="sidebar-title">Beyond the Downloads</div>
        </div>
        <div class="sidebar-nav-label">Sections</div>
        """,
        unsafe_allow_html=True,
    )
    for section in SECTIONS:
        is_active = st.session_state.selected_section == section
        if st.sidebar.button(
            section,
            key=f"nav_{section}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state.selected_section = section
            st.rerun()

selected_section = st.session_state.selected_section

# ==================================================
# SECTION 1: DATA OVERVIEW
# ==================================================

if selected_section == "Data Overview":

    st.header("Data Overview")

    st.markdown(
        """
        <div class="tinted-card">
            <strong>Dataset:</strong> Google Play Store Apps<br>
            <strong>Source:</strong> Kaggle &ndash; lava18 (<a href="https://www.kaggle.com/datasets/lava18/google-play-store-apps" target="_blank">View the original dataset on Kaggle</a>)<br>
            <strong>Research problem:</strong> Can application characteristics distinguish apps with at least one million historical installs?<br>
            <strong>Target variable:</strong> Popularity
            <ul style="margin-top:0.35rem; margin-bottom:0;">
                <li><strong>Popular:</strong> 1,000,000 or more installs</li>
                <li><strong>Not Popular:</strong> Fewer than 1,000,000 installs</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Applications", f"{len(df):,}")
    col2.metric("Predictor Features", len(FEATURES))
    col3.metric("Target Classes", df[TARGET].nunique())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), width="stretch")

    st.subheader("Dataset Shape")
    shape_col1, shape_col2 = st.columns(2)
    shape_col1.metric("Rows", f"{df.shape[0]:,}")
    shape_col2.metric("Columns", f"{df.shape[1]}")

    st.subheader("Data Types")
    st.dataframe(
        df.dtypes.astype(str).rename("Data Type"),
        width="content"
    )

    st.subheader("Numerical Summary")
    st.dataframe(
        df[["Size", "Price", "Installs"]].describe(),
        width="content"
    )

    st.subheader("Target and Predictor Identification")

    st.markdown(
        f"""
        <div class="tinted-card">
            <p style="margin-bottom:0.4rem;"><strong>Target variable:</strong> Popularity</p>
            <p style="margin-bottom:0.4rem;"><strong>Predictor variables:</strong> {", ".join(FEATURES)}</p>
            <p style="margin-bottom:0;">
                Installs is excluded from the predictors because it is used to create the target.
                Reviews and Rating are also excluded to avoid using potentially post-experience information.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Target Distribution")

    target_counts = df[TARGET].value_counts()

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=120)
    sns.barplot(
        x=target_counts.index,
        y=target_counts.values,
        hue=target_counts.index,
        palette={"Not Popular": PALETTE["espresso"], "Popular": PALETTE["burgundy"]},
        legend=False,
        width=0.5,
        ax=ax
    )
    style_chart(
        fig,
        ax,
        title="Distribution of Popular and Not Popular Apps",
        xlabel="Popularity Class",
        ylabel="Number of Applications",
        grid_axis="y"
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

# ==================================================
# SECTION 2: DATA VISUALIZATION
# ==================================================

elif selected_section == "Data Visualization":

    st.header("Data Visualization")

    st.subheader("1. Application Size Distribution")

    fig, ax = plt.subplots(figsize=(5.8, 3.4), dpi=120)
    sns.histplot(
        data=df,
        x="Size",
        bins=30,
        kde=True,
        color=PALETTE["burgundy"],
        edgecolor=PALETTE["white"],
        alpha=0.82,
        line_kws={"linewidth": 1.8},
        ax=ax
    )
    style_chart(
        fig,
        ax,
        title="Distribution of Application Sizes",
        xlabel="Application Size (MB)",
        ylabel="Number of Applications",
        grid_axis="y"
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

    st.markdown(
        """
        <div class="interpretation-box">
            <strong>Interpretation:</strong> The histogram shows how application sizes
            are distributed. It helps identify common application sizes
            and whether the dataset contains unusually large applications.
            Applications with unavailable size information are excluded
            from this visualization.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader("2. Application Size and Installs")

    scatter_data = df.dropna(
        subset=["Size", "Installs", "Popularity"]
    ).sample(
        n=min(1500, len(df)),
        random_state=42
    )

    scatter_data = scatter_data.copy()
    scatter_data["Log Installs"] = np.log10(
        scatter_data["Installs"] + 1
    )

    fig, ax = plt.subplots(figsize=(5.8, 3.5), dpi=120)
    sns.scatterplot(
        data=scatter_data,
        x="Size",
        y="Log Installs",
        hue="Popularity",
        palette={"Popular": PALETTE["burgundy"], "Not Popular": PALETTE["espresso"]},
        alpha=0.58,
        s=32,
        edgecolor="none",
        ax=ax
    )
    ax.legend(title="Popularity", frameon=True, facecolor=PALETTE["white"], edgecolor=PALETTE["border"])
    style_chart(
        fig,
        ax,
        title="Application Size vs. Historical Installs",
        xlabel="Application Size (MB)",
        ylabel="Log10(Installs + 1)",
        grid_axis="both"
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

    st.markdown(
        """
        <div class="interpretation-box">
            <strong>Interpretation:</strong> This scatter plot explores the relationship
            between application size and historical installs. The logarithmic
            scale makes applications with different install levels easier
            to compare. It also helps examine whether size alone clearly
            separates the two popularity groups.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader("3. Application Price by Popularity")

    price_data = df.copy()
    price_data["Log Price"] = np.log1p(price_data["Price"])

    fig, ax = plt.subplots(figsize=(5.2, 3.3), dpi=120)
    sns.boxplot(
        data=price_data,
        x="Popularity",
        y="Log Price",
        hue="Popularity",
        palette={"Popular": PALETTE["burgundy"], "Not Popular": PALETTE["espresso"]},
        legend=False,
        width=0.45,
        linewidth=1.3,
        fliersize=4,
        ax=ax
    )
    style_chart(
        fig,
        ax,
        title="Application Price by Popularity",
        xlabel="Popularity Class",
        ylabel="Log(Price + 1)",
        grid_axis="y"
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

    st.markdown(
        """
        <div class="interpretation-box">
            <strong>Interpretation:</strong> The box plot compares application prices
            across the two popularity groups. A logarithmic transformation
            makes the highly skewed price distribution easier to examine.
            The median and spread help us understand whether price patterns
            differ between the groups.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==================================================
# SECTION 3: DATA PRE-PROCESSING
# ==================================================

elif selected_section == "Data Pre-processing":

    st.header("Data Pre-processing")

    st.markdown("""
    Data preprocessing is necessary because machine learning
    algorithms require suitable numerical inputs and cannot
    directly process missing values or raw categorical labels.
    """)

    st.subheader("1. Missing Value Handling")

    missing_before = X.isnull().sum()

    st.write("Missing values before preprocessing:")
    st.dataframe(
        missing_before.rename("Missing Values"),
        width="content"
    )

    st.write("""
    Numerical missing values are filled using the median.
    Categorical missing values are filled using the most frequent value.
    These values are learned from the training data only.
    """)

    st.subheader("2. Encoding Categorical Variables")

    st.write("""
    One-Hot Encoding converts categorical features into numerical
    columns. This is suitable for features such as Category,
    Type, Content Rating, Genres and Android Ver.
    """)

    st.subheader("3. Feature Scaling")

    st.write("""
    StandardScaler transforms numerical features to have
    approximately zero mean and unit standard deviation.
    It is used because application size and price have different
    numerical scales. Min-Max normalization is not used in this project.
    """)

    st.subheader("4. Before and After Preprocessing")

    st.write("Original training data:")
    st.dataframe(X_train.head(5), width="stretch")

    preprocessor = model.named_steps["preprocessor"]

    transformed_train = preprocessor.transform(X_train)

    if hasattr(transformed_train, "toarray"):
        transformed_train = transformed_train.toarray()

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed_train,
        columns=feature_names,
        index=X_train.index
    )

    st.write("Transformed training data:")
    st.dataframe(
        transformed_df.iloc[:, :12].head(5),
        width="stretch"
    )

    st.caption(
        f"Showing the first 12 of {transformed_df.shape[1]} "
        "transformed features."
    )

    st.metric(
        "Missing values after preprocessing",
        int(transformed_df.isnull().sum().sum())
    )

    st.subheader("5. Scaling Check")

    scaled_numeric = (
        preprocessor
        .named_transformers_["num"]
        .transform(X_train[NUMERIC_FEATURES])
    )

    scaling_results = pd.DataFrame({
        "Feature": NUMERIC_FEATURES,
        "Mean After Scaling": np.mean(scaled_numeric, axis=0),
        "Standard Deviation": np.std(scaled_numeric, axis=0)
    })

    st.dataframe(scaling_results, width="content")

    st.info(
        "Preprocessing is fitted on training data only and "
        "applied to test data through the same Pipeline."
    )

# ==================================================
# SECTION 4: FEATURE IMPORTANCE & SELECTION
# ==================================================

elif selected_section == "Feature Importance & Selection":

    st.header("Feature Importance & Selection")

    st.markdown("""
    Random Forest feature importance is used to evaluate
    how much each transformed feature contributes to the model.
    The model is trained using the training set only.
    """)

    classifier = model.named_steps["classifier"]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.subheader("Feature Importance Table")

    st.dataframe(
        importance_df.head(20).reset_index(drop=True),
        width="content"
    )

    st.subheader("Top 15 Important Features")

    top_features = importance_df.head(15).sort_values(
        by="Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    ax.barh(
        top_features["Feature"],
        top_features["Importance"],
        color=PALETTE["burgundy"],
        height=0.66
    )
    style_chart(
        fig,
        ax,
        title="Top 15 Random Forest Features",
        xlabel="Feature Importance",
        ylabel="Feature",
        grid_axis="x"
    )
    st.pyplot(fig, width="content")
    plt.close(fig)

    st.markdown(
        """
        <div class="interpretation-box">
            <strong>Interpretation:</strong> Features with higher importance values
            contribute more to the Random Forest's predictions according
            to its impurity-based importance measure. One-Hot Encoding
            creates multiple columns from categorical variables, so a
            single original feature may appear as several transformed features.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Feature importance is calculated from the fitted training "
        "model. It indicates predictive contribution, not causation."
    )

# ==================================================
# SECTION 5: CLASSIFICATION MODEL
# ==================================================

elif selected_section == "Classification Model":

    st.header("Classification Model")

    st.subheader("Selected Algorithm: Random Forest")

    st.write("""
    Random Forest is an ensemble learning algorithm that combines
    multiple decision trees. It is suitable for this project because
    it can model complex relationships and work with a mixture
    of numerical and categorical predictors after preprocessing.
    """)

    st.subheader("Train-Test Split")

    st.write("""
    The dataset is divided into 80% training data and 20% testing data.
    A random_state of 42 ensures reproducibility.
    Stratification preserves the target class proportions in both sets.
    """)

    col1, col2 = st.columns(2)

    col1.metric("Training Applications", f"{len(X_train):,}")
    col2.metric("Testing Applications", f"{len(X_test):,}")

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Error Rate",
        f"{error_rate * 100:.2f}%"
    )

    st.write("""
    **Accuracy** represents the proportion of correct predictions.
    **Error rate** represents the proportion of incorrect predictions.
    Error rate is calculated as 1 minus accuracy.
    """)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        width="content"
    )

    st.subheader("Model Configuration")

    st.markdown(
        """
        <div class="tinted-card">
            <ul style="margin:0; padding-left:1.2rem;">
                <li><strong>Algorithm:</strong> Random Forest Classifier</li>
                <li><strong>Number of trees:</strong> 300</li>
                <li><strong>Random state:</strong> 42</li>
                <li><strong>Class weight:</strong> Balanced</li>
                <li><strong>Test size:</strong> 20%</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==================================================
# SECTION 6: MAKE A PREDICTION
# ==================================================

elif selected_section == "Make a Prediction":

    st.header("Make a Prediction")

    st.markdown("""
    Enter the characteristics of a mobile application.
    The trained Random Forest model will estimate whether
    the application belongs to the Popular or Not Popular class.
    """)

    category_options = sorted(
        df["Category"].dropna().unique().tolist()
    )

    type_options = sorted(
        df["Type"].dropna().unique().tolist()
    )

    content_options = sorted(
        df["Content Rating"].dropna().unique().tolist()
    )

    genre_options = sorted(
        df["Genres"].dropna().unique().tolist()
    )

    android_options = sorted(
        df["Android Ver"].dropna().unique().tolist()
    )

    with st.form("prediction_form"):

        st.subheader("Application Characteristics")

        category = st.selectbox(
            "Application Category",
            category_options
        )

        size = st.number_input(
            "Application Size (MB)",
            min_value=0.0,
            max_value=1000.0,
            value=20.0,
            step=1.0
        )

        app_type = st.selectbox(
            "Application Type",
            type_options
        )

        price = st.number_input(
            "Application Price ($)",
            min_value=0.0,
            max_value=1000.0,
            value=0.0,
            step=0.5
        )

        content_rating = st.selectbox(
            "Content Rating",
            content_options
        )

        genre = st.selectbox(
            "Genre",
            genre_options
        )

        android_version = st.selectbox(
            "Minimum Android Version",
            android_options
        )

        submitted = st.form_submit_button(
            "Predict App Popularity",
            width="stretch"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Category": category,
            "Size": size,
            "Type": app_type,
            "Price": price,
            "Content Rating": content_rating,
            "Genres": genre,
            "Android Ver": android_version
        }])

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        st.subheader("Prediction Result")

        card_class = "prediction-card" if prediction == "Popular" else "prediction-card-neutral"
        st.markdown(
            f"""
            <div class="{card_class}">
                <div style="font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; color:{PALETTE['espresso']}; font-weight:600;">
                    Predicted Class
                </div>
                <div style="font-size:1.5rem; font-weight:700; color:{PALETTE['burgundy'] if prediction == 'Popular' else PALETTE['charcoal']}; margin-top:0.2rem;">
                    Prediction: {prediction}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        prob_col1, prob_col2 = st.columns(2)
        prob_col1.metric(
            "Probability of Popular",
            f"{class_probabilities['Popular'] * 100:.2f}%"
        )
        prob_col2.metric(
            "Probability of Not Popular",
            f"{class_probabilities['Not Popular'] * 100:.2f}%"
        )

        st.caption(
            "This is a model-based estimate using historical data. "
            "It does not guarantee the actual number of installs."
        )

    st.divider()

    st.subheader("Model Performance Reference")

    ref_col1, ref_col2 = st.columns(2)
    ref_col1.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
    ref_col2.metric("Test Error Rate", f"{error_rate * 100:.2f}%")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Programming for Data Science Project | "
    "Google Play Store Apps | Historical Dataset"
)
