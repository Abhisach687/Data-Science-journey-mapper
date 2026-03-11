import re
import html
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------
file_path = Path("streak.csv")
ACTIVITY_DELIMITER = "; "
CHART_PAPER_BG = "#08101c"
CHART_PLOT_BG = "#0f1a2b"


def normalize_activity_text(text: str) -> str:
    if pd.isna(text) or str(text).strip() == "":
        return ""
    normalized = str(text).strip()
    normalized = re.sub(r"[\r\n]+", "; ", normalized)
    normalized = re.sub(r"(^|\s)\+\s*", "; ", normalized)
    normalized = re.sub(r"\s*;\s*", "; ", normalized)
    normalized = re.sub(r"(?:;\s*){2,}", "; ", normalized)
    return normalized.strip(" ;")


def load_data(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        st.error(f"File not found: {path}")
        return None


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna("").str.strip()
    df["Day"] = pd.to_numeric(df.get("Day"), errors="coerce").astype("Int64")
    df = df.dropna(subset=["Day"]).sort_values("Day").reset_index(drop=True)
    return df


def split_activities(text: str) -> list[str]:
    normalized = normalize_activity_text(text)
    if normalized == "":
        return []
    return [p.strip() for p in normalized.split("; ") if p.strip()]


def join_activities(items: list[str]) -> str:
    return ACTIVITY_DELIMITER.join(item.strip() for item in items if item.strip())


def format_activities_for_ui(items: list[str]) -> str:
    return "<br>".join(f"{html.escape(item)};" for item in items)


def format_table_value(value) -> str:
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass

    if isinstance(value, (float, np.floating)):
        return f"{float(value):.2f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return html.escape(str(value))


def render_table(df: pd.DataFrame, raw_html_columns: set[str] | None = None, compact: bool = False) -> None:
    raw_html_columns = raw_html_columns or set()
    headers_html = "".join(f"<th>{html.escape(str(column))}</th>" for column in df.columns)
    rows_html = []

    for row in df.to_dict(orient="records"):
        cells_html = []
        for column in df.columns:
            rendered = row[column] if column in raw_html_columns else format_table_value(row[column])
            cell_class = " table-cell-html" if column in raw_html_columns else ""
            cells_html.append(f'<td class="table-cell{cell_class}">{rendered}</td>')
        rows_html.append(f"<tr>{''.join(cells_html)}</tr>")

    compact_class = " table-wrap-compact" if compact else ""
    table_html = (
        f'<div class="table-wrap{compact_class}">'
        '<table class="app-table">'
        f"<thead><tr>{headers_html}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_cleaned_data_table(df: pd.DataFrame) -> None:
    display_df = df[["Day", "Date", "ActivityCount", "MaintainedStreak"]].copy()
    display_df["Activities"] = df["ActivitiesList"].apply(format_activities_for_ui)
    render_table(display_df, raw_html_columns={"Activities"})


def render_numeric_table(df: pd.DataFrame) -> None:
    render_table(df, compact=True)


def style_chart(fig: go.Figure, title: str, yaxis_title: str) -> None:
    fig.update_layout(
        title=title,
        xaxis_title="Day",
        yaxis_title=yaxis_title,
        template="plotly_dark",
        paper_bgcolor=CHART_PAPER_BG,
        plot_bgcolor=CHART_PLOT_BG,
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=56, b=20),
        font=dict(color="#e7eef9"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.12)",
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.12)",
        ),
    )


def set_active_view(view_name: str) -> None:
    st.session_state.active_view = view_name


def render_view_tabs() -> None:
    tab_col_1, tab_col_2, _ = st.columns([1, 1, 4.5])
    with tab_col_1:
        st.button(
            "Dashboard",
            key="view_dashboard",
            type="primary" if st.session_state.active_view == "Dashboard" else "secondary",
            use_container_width=True,
            on_click=set_active_view,
            args=("Dashboard",),
        )
    with tab_col_2:
        st.button(
            "Add Data",
            key="view_add_data",
            type="primary" if st.session_state.active_view == "Add Data" else "secondary",
            use_container_width=True,
            on_click=set_active_view,
            args=("Add Data",),
        )


def compute_running_streak(flags: pd.Series) -> tuple[list[int], int]:
    running = []
    longest = 0
    current = 0
    for flag in flags.tolist():
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
        running.append(current)
    return running, longest


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    df_t = df.copy()
    df_t["ActivitiesList"] = df_t["Activities"].apply(split_activities)
    df_t["ActivityCount"] = df_t["ActivitiesList"].apply(len)
    df_t["ActivityLength"] = df_t["ActivitiesList"].apply(
        lambda lst: sum(len(item) for item in lst)
    )
    df_t["MaintainedStreak"] = (df_t["ActivityCount"] > 0).astype(int)
    df_t["CompletedTask"] = df_t["MaintainedStreak"]
    df_t["DayNumber"] = df_t["Day"].astype(int)

    running_streak, longest = compute_running_streak(df_t["MaintainedStreak"])
    df_t["RunningStreak"] = running_streak
    df_t.attrs["longest_streak"] = longest
    df_t.attrs["current_streak"] = running_streak[-1] if running_streak else 0
    df_t.attrs["avg_activities"] = df_t["ActivityCount"].mean() if len(df_t) else 0
    df_t.attrs["total_activities"] = df_t["ActivityCount"].sum() if len(df_t) else 0

    return df_t


def refresh_data():
    tmp = load_data(file_path)
    if tmp is None:
        return None, None
    cleaned = clean_data(tmp)
    transformed = transform_data(cleaned)
    return cleaned, transformed


def append_entry(row: dict):
    header = not file_path.exists()
    pd.DataFrame([row]).to_csv(file_path, mode="a", index=False, header=header)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class LinearRegressionModel:
    def __init__(self, name: str = "Linear Regression"):
        self.model = LinearRegression()
        self.name = name
        self.scaler = MinMaxScaler()

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def forecast(self, X_train, y_train, future_days: int = 7):
        self.train(X_train, y_train)
        future_X = np.array([[X_train[-1, 0] + i + 1] for i in range(future_days)])
        forecast = self.predict(future_X)
        return np.maximum(forecast, 0)


class MovingAverageModel:
    def __init__(self, name: str = "Exponential Moving Average", alpha: float = 0.3):
        self.name = name
        self.alpha = alpha

    def train(self, X, y):
        self.last_value = y[-1]

    def forecast(self, X_train, y_train, future_days: int = 7):
        ema_values = [y_train[0]]
        for val in y_train[1:]:
            ema = self.alpha * val + (1 - self.alpha) * ema_values[-1]
            ema_values.append(ema)

        future_predictions = []
        current_ema = ema_values[-1]
        for _ in range(future_days):
            trend = (ema_values[-1] - ema_values[-5]) / 4 if len(ema_values) > 5 else 0
            current_ema = current_ema + trend
            future_predictions.append(max(current_ema, 0))

        return np.array(future_predictions)


class PolynomialModel:
    def __init__(self, name: str = "Polynomial Regression", degree: int = 2):
        self.degree = degree
        self.name = name
        self.coefficients = None

    def train(self, X, y):
        self.coefficients = np.polyfit(X.ravel(), y, self.degree)

    def forecast(self, X_train, y_train, future_days: int = 7):
        self.train(X_train, y_train)
        last_day = X_train[-1, 0]
        future_days_array = np.array([last_day + i + 1 for i in range(future_days)])
        forecast = np.polyval(self.coefficients, future_days_array)
        return np.maximum(forecast, 0)

# ---------------------------------------------------------------------------
# Streamlit setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Data Science Streak Analyzer",
    page_icon="??",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg-1: #030712;
        --bg-2: #08111f;
        --bg-3: #0f1b2f;
        --surface-1: rgba(10, 18, 32, 0.92);
        --surface-2: rgba(16, 27, 45, 0.94);
        --surface-3: rgba(24, 39, 63, 0.94);
        --ink: #e7eef9;
        --muted: #9fb2cb;
        --accent: #1bd79b;
        --accent-2: #7dd3fc;
        --border: rgba(148, 163, 184, 0.18);
        --shadow: 0 18px 40px rgba(0, 0, 0, 0.32);
    }
    html, body, [class*="stApp"] {
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, var(--bg-1) 0%, var(--bg-2) 45%, var(--bg-3) 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.2rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(5, 11, 22, 0.98) 0%, rgba(10, 20, 36, 0.98) 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] * {
        color: var(--ink);
    }
    h1, h2, h3, h4, h5, h6, label, p, li, span {
        color: inherit;
    }
    .stMarkdown p,
    .stCaption {
        color: var(--muted);
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        min-width: 0;
    }
    div[data-testid="metric-container"] {
        background: var(--surface-2);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 0.85rem 1rem;
        box-shadow: var(--shadow);
    }
    div[data-testid="metric-container"] label,
    div[data-testid="metric-container"] [data-testid="stMetricLabel"] {
        color: var(--muted);
    }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: var(--ink);
    }
    div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
        color: var(--accent);
    }
    div[data-testid="stPlotlyChart"] {
        width: 100%;
        background: var(--surface-1);
        border: 1px solid var(--border);
        border-radius: 18px;
        box-shadow: var(--shadow);
        padding: 0.35rem;
    }
    div[data-testid="stAlert"] {
        background: var(--surface-2);
        color: var(--ink);
        border: 1px solid var(--border);
        border-radius: 16px;
    }
    div[data-testid="stForm"] {
        background: var(--surface-1);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1rem;
        box-shadow: var(--shadow);
    }
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea,
    div[data-baseweb="select"] > div {
        background: var(--surface-2) !important;
        color: var(--ink) !important;
        border-color: var(--border) !important;
    }
    textarea::placeholder,
    input::placeholder {
        color: var(--muted) !important;
    }
    div[data-testid="stButton"] button,
    div[data-testid="stFormSubmitButton"] button {
        border-radius: 999px;
        border: 1px solid var(--border);
        min-height: 2.75rem;
        box-shadow: none;
    }
    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button[kind="primary"] {
        background: linear-gradient(135deg, var(--accent) 0%, var(--accent-2) 100%);
        color: #04111e;
        border-color: transparent;
        font-weight: 700;
    }
    div[data-testid="stButton"] button[kind="secondary"] {
        background: var(--surface-2);
        color: var(--ink);
    }
    .table-wrap {
        background: var(--surface-1);
        border-radius: 18px;
        padding: 0.4rem;
        overflow-x: auto;
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
    }
    .table-wrap-compact {
        min-height: 420px;
    }
    .table-wrap-compact .app-table th,
    .table-wrap-compact .app-table td {
        white-space: nowrap;
    }
    .table-wrap-compact .app-table td:last-child {
        min-width: 0;
    }
    .app-table {
        width: 100%;
        border-collapse: collapse;
        color: var(--ink);
        background: transparent;
    }
    .app-table th,
    .app-table td {
        text-align: left;
        padding: 0.85rem 0.9rem;
        border-bottom: 1px solid var(--border);
        vertical-align: top;
    }
    .app-table th {
        font-weight: 700;
        color: var(--ink);
        background: rgba(29, 45, 71, 0.86);
    }
    .app-table td:last-child {
        white-space: normal;
        min-width: 24rem;
        line-height: 1.5;
    }
    .table-cell-html {
        color: var(--ink);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Data load
# ---------------------------------------------------------------------------

df_clean, df_transformed = refresh_data()
if df_clean is None or df_transformed is None:
    st.stop()

# ---------------------------------------------------------------------------
# Dashboard render
# ---------------------------------------------------------------------------

def render_dashboard():
    st.sidebar.header("Configuration")
    forecast_days = st.sidebar.slider("Days to forecast", 1, 30, 7)
    selected_models = st.sidebar.multiselect(
        "Select models",
        options=["Linear Regression", "Exponential Moving Average", "Polynomial Regression"],
        default=["Linear Regression", "Polynomial Regression"],
    )
    if not selected_models:
        st.warning("Pick at least one model to continue.")
        st.stop()

    st.title("Data Science Learning Streak Analyzer")
    st.markdown("Track progress, spot gaps, and forecast momentum.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total days", f"{len(df_transformed)}")
    with col2:
        st.metric("Total activities", f"{df_transformed.attrs.get('total_activities', 0)}")
    with col3:
        st.metric("Current streak", f"{df_transformed.attrs.get('current_streak', 0)} days")
    with col4:
        st.metric("Longest streak", f"{df_transformed.attrs.get('longest_streak', 0)} days")

    st.subheader("Cleaned data")
    render_cleaned_data_table(df_transformed)

    X_train = df_transformed[["DayNumber"]].values
    y_activity_count = df_transformed["ActivityCount"].values

    models = {}
    if "Linear Regression" in selected_models:
        models["Linear Regression"] = LinearRegressionModel()
    if "Exponential Moving Average" in selected_models:
        models["Exponential Moving Average"] = MovingAverageModel()
    if "Polynomial Regression" in selected_models:
        models["Polynomial Regression"] = PolynomialModel()

    forecasts = {}
    for name, model in models.items():
        forecasts[name] = model.forecast(X_train, y_activity_count, future_days=forecast_days)
    st.success("Models trained and forecasts generated.")

    st.header("Forecasting")
    col_a, col_b = st.columns([1.35, 1])
    future_days = [df_transformed["Day"].max() + i + 1 for i in range(forecast_days)]

    with col_a:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_transformed["Day"],
                y=df_transformed["ActivityCount"],
                mode="lines+markers",
                name="History",
                line=dict(color="#00b894", width=3),
            )
        )
        colors = ["#1bd79b", "#f59e0b", "#38bdf8"]
        for idx, (model_name, forecast_values) in enumerate(forecasts.items()):
            fig.add_trace(
                go.Scatter(
                    x=future_days,
                    y=forecast_values,
                    mode="lines+markers",
                    name=f"{model_name} forecast",
                    line=dict(color=colors[idx % len(colors)], width=2, dash="dash"),
                )
            )
        style_chart(fig, "Activity count forecast", "Predicted activities")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        forecast_df = pd.DataFrame({"Day": future_days})
        for name, values in forecasts.items():
            forecast_df[name] = values
        render_numeric_table(forecast_df.round(2))

    st.subheader("Model metrics")
    metric_cols = st.columns(len(forecasts))
    for idx, (model_name, values) in enumerate(forecasts.items()):
        with metric_cols[idx]:
            avg_val = float(np.mean(values))
            trend = float(values[-1] - values[0]) if len(values) > 1 else 0
            st.metric(model_name, f"{avg_val:.2f} avg", delta=f"{trend:.2f} change")

    st.subheader("Ensemble (average of models)")
    ensemble = np.mean([vals for vals in forecasts.values()], axis=0)
    ensemble_df = pd.DataFrame({"Day": future_days, "Ensemble": ensemble})

    fig_ens = go.Figure()
    fig_ens.add_trace(
        go.Scatter(
            x=df_transformed["Day"],
            y=df_transformed["ActivityCount"],
            mode="lines+markers",
            name="History",
            line=dict(color="#00b894", width=3),
        )
    )
    fig_ens.add_trace(
        go.Scatter(
            x=future_days,
            y=ensemble,
            mode="lines+markers",
            name="Ensemble",
            line=dict(color="#fdcb6e", width=3, dash="dash"),
        )
    )
    style_chart(fig_ens, "Ensemble forecast", "Predicted activities")
    st.plotly_chart(fig_ens, use_container_width=True)
    render_numeric_table(ensemble_df.round(2))

    st.subheader("Insights")
    col_i1, col_i2, col_i3 = st.columns(3)
    with col_i1:
        st.info(
            f"Average activities/day: {df_transformed.attrs.get('avg_activities', 0):.1f}\n\n"
            f"Total activities logged: {df_transformed.attrs.get('total_activities', 0)}"
        )
    with col_i2:
        st.success(
            f"Current streak: {df_transformed.attrs.get('current_streak', 0)} days\n\n"
            f"Longest streak: {df_transformed.attrs.get('longest_streak', 0)} days"
        )
    with col_i3:
        next_target = df_transformed.attrs.get('current_streak', 0) + 3
        st.warning(
            f"Try to extend your streak to {next_target} days.\n\n"
            "Keep daily notes short with clear bullet points."
        )

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

if "active_view" not in st.session_state:
    st.session_state.active_view = "Dashboard"
if "entry_added" not in st.session_state:
    st.session_state.entry_added = False

render_view_tabs()

if st.session_state.active_view == "Add Data":
    st.subheader("Add new streak entry")
    last_day = int(df_clean["Day"].max()) if "Day" in df_clean.columns else 0
    next_day = last_day + 1
    with st.form(key="add_entry_form"):
        st.caption(f"Next day is suggested as {next_day}. Uncheck to override.")
        auto_day = st.checkbox("Auto day number", value=True)
        day_input = st.number_input(
            "Day number",
            min_value=1,
            value=next_day,
            step=1,
            disabled=auto_day,
        )
        if auto_day:
            day_input = next_day
        date_input = st.date_input("Date", value=datetime.today())
        activities_input = st.text_area(
            "Activities",
            help="Use + between activities. The dashboard will display them with semicolons.",
            placeholder="Watched StatQuest on PCA + Took quiz + Wrote notes",
        )
        preview_items = split_activities(activities_input)
        st.caption(f"Detected {len(preview_items)} activities")
        submitted = st.form_submit_button("Add entry")
        if submitted:
            activities_clean = join_activities(preview_items)
            new_row = {
                "Day": day_input,
                "Date": date_input.strftime("%d %b"),
                "Activities": activities_clean,
            }
            try:
                append_entry(new_row)
                st.session_state.entry_added = True
                st.session_state.active_view = "Dashboard"
                st.rerun()
            except Exception as e:
                st.error(f"Failed to add entry: {e}")

if st.session_state.active_view == "Dashboard":
    if st.session_state.entry_added:
        st.success("Entry added.")
        st.session_state.entry_added = False
    render_dashboard()
