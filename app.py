from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import dataset_summary, load_rental_data
from src.model_service import (
    BikeDemandPredictor,
    RentalConditions,
    SUPPORTED_END,
    SUPPORTED_START,
    WEATHER_OPTIONS,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Dataset.csv"
MODEL_PATH = ROOT / "models" / "bike_rental_model.joblib"
ENCODER_PATH = ROOT / "models" / "bike_rental_encoder.joblib"


DEPLOYED_METRICS = {"R²": 0.945806, "RMSE": 41.425580, "MAE": 24.570570}

st.set_page_config(
    page_title="Bike Rental Demand | Mobility Analytics",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #142c2a;
        --muted: #637875;
        --green: #147d6f;
        --green-dark: #0d4f48;
        --mint: #dff3ec;
        --paper: #f5f8f5;
        --line: #e0e9e3;
        --white: #ffffff;
        --orange: #e9a15b;
    }

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,248,245,0.88); }
    .block-container { max-width: 1400px; padding-top: 1.7rem; padding-bottom: 3rem; }

    [data-testid="stSidebar"] {
        background: #102e2a;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #e9f4ef !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .42rem .35rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p { font-weight: 600; }

    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--ink) !important; letter-spacing: -.035em; }
    h1 { font-size: 2.45rem !important; font-weight: 800 !important; }
    h2 { font-size: 1.55rem !important; font-weight: 750 !important; }
    h3 { font-size: 1.05rem !important; font-weight: 750 !important; }
    p, label, [data-testid="stMarkdownContainer"] { color: var(--ink); }

    .brand-lockup { display:flex; align-items:center; gap:.7rem; padding:.45rem .2rem 1.5rem; }
    .brand-icon { width:42px; height:42px; display:grid; place-items:center; border-radius:14px; background:#dff3ec; color:#0e655b !important; font-size:23px; }
    .brand-name { color:white !important; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.02rem; line-height:1.1; }
    .brand-caption { color:#9bbdb3 !important; font-size:.68rem; letter-spacing:.13em; text-transform:uppercase; margin-top:.2rem; }

    .eyebrow { color:var(--green) !important; font-weight:800; font-size:.72rem; letter-spacing:.15em; text-transform:uppercase; margin-bottom:.45rem; }
    .hero {
        background: linear-gradient(115deg, #103b36 0%, #146f62 56%, #268c79 100%);
        border-radius: 24px; padding: 2rem 2.1rem; color:white; position:relative; overflow:hidden;
        box-shadow: 0 18px 45px rgba(16,71,63,.15); margin-bottom:1.35rem;
    }
    .hero:after { content:' '; position:absolute; width:300px; height:300px; right:-65px; top:-130px; border:1px solid rgba(255,255,255,.17); border-radius:50%; box-shadow:0 0 0 35px rgba(255,255,255,.035), 0 0 0 75px rgba(255,255,255,.025); }
    .hero h1 { color:white !important; margin:0; font-size:2.35rem !important; max-width:760px; }
    .hero p { color:#d1e8df !important; max-width:760px; font-size:1rem; margin:.7rem 0 0; line-height:1.55; }
    .hero-tag { display:inline-block; background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18); padding:.34rem .7rem; border-radius:99px; color:#f1fbf6 !important; font-size:.72rem; font-weight:700; margin-bottom:.9rem; }

    .metric-card { background:white; border:1px solid var(--line); border-radius:18px; padding:1rem 1.1rem; min-height:112px; box-shadow:0 6px 18px rgba(20,44,42,.035); }
    .metric-label { color:var(--muted) !important; font-size:.72rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; }
    .metric-value { color:var(--ink) !important; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.75rem; margin-top:.25rem; }
    .metric-help { color:#82918c !important; font-size:.75rem; margin-top:.15rem; }

    .section-head { display:flex; justify-content:space-between; align-items:end; gap:1rem; margin:1.65rem 0 .7rem; }
    .section-kicker { color:var(--green) !important; font-size:.68rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }
    .section-title { color:var(--ink) !important; font-family:'Manrope',sans-serif; font-size:1.35rem; font-weight:800; }
    .section-copy { color:var(--muted) !important; font-size:.86rem; }

    .surface { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1.15rem 1.25rem; box-shadow:0 6px 18px rgba(20,44,42,.035); }
    .insight { border-left:4px solid var(--green); background:#edf7f2; border-radius:0 14px 14px 0; padding:.85rem 1rem; margin:.45rem 0; }
    .insight strong { color:var(--green-dark); }
    .result-panel { background:linear-gradient(135deg,#103b36,#147d6f); border-radius:22px; padding:1.45rem 1.6rem; color:white; box-shadow:0 14px 30px rgba(16,71,63,.16); }
    .result-panel * { color:white !important; }
    .result-number { font-family:'Manrope',sans-serif; font-size:3.15rem; line-height:1.1; font-weight:850; letter-spacing:-.05em; }
    .result-caption { color:#c7e4da !important; font-size:.78rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
    .pill { display:inline-block; border-radius:99px; padding:.25rem .6rem; background:#e7f4ee; color:#166b5d !important; font-size:.7rem; font-weight:800; }

    div[data-testid="stForm"] { background:white; border:1px solid var(--line); padding:1.2rem 1.3rem; border-radius:18px; }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background:var(--green); color:white; border:0; border-radius:12px; padding:.7rem 1rem; font-weight:800;
        transition:all .18s ease; min-height:2.75rem;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover { background:var(--green-dark); color:white; border:0; transform:translateY(-1px); }
    div[data-testid="stSelectbox"] > div > div, div[data-testid="stDateInput"] > div > div,
    div[data-testid="stNumberInput"] > div > div { border-radius:10px; }
    [data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:14px; padding:.8rem 1rem; }
    [data-testid="stMetricLabel"] p { color:var(--muted) !important; font-weight:700; }
    [data-testid="stMetricValue"] { color:var(--ink) !important; font-family:'Manrope',sans-serif; }
    [data-testid="stAlert"] { border-radius:12px; }
    hr { border-color:var(--line); }
    .small-note { color:var(--muted) !important; font-size:.78rem; line-height:1.5; }
    .footer { color:#83928d !important; font-size:.72rem; border-top:1px solid var(--line); padding-top:1rem; margin-top:2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_rental_data(DATA_PATH)


@st.cache_resource(show_spinner="Loading the trained demand model...")
def get_predictor() -> BikeDemandPredictor:
    return BikeDemandPredictor(MODEL_PATH, ENCODER_PATH)


def section_heading(kicker: str, title: str, copy: str | None = None) -> None:
    st.markdown(
        f'<div class="section-head"><div><div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div></div>'
        f'{f"<div class=\"section-copy\">{copy}</div>" if copy else ""}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, help_text: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-help">{help_text}</div></div>',
        unsafe_allow_html=True,
    )


def plot_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=42, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#52645f", size=11),
        title_font=dict(family="Manrope, sans-serif", size=14, color="#142c2a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e3ebe5")
    fig.update_yaxes(gridcolor="#edf1ed", zerolinecolor="#edf1ed")
    return fig


def fmt_integer(value: int | float) -> str:
    return f"{int(round(value)):,}"


# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-lockup"><div class="brand-icon">🚲</div><div>'
        '<div class="brand-name">Mobility Analytics</div><div class="brand-caption">Demand intelligence</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div class='section-kicker' style='color:#8fc8b8 !important'>Workspace</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Overview", "Demand forecast", "Explore data", "Model insights"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Model coverage**")
    st.markdown("<span class='pill'>Historical training window</span>", unsafe_allow_html=True)
    st.caption("01 Jan 2011 — 31 Dec 2012")
    st.markdown("---")
    
try:
    data = get_data()
    predictor = get_predictor()
except Exception as exc: 
    st.error(f"The application could not load a required project file: {exc}")
    st.stop()

summary = dataset_summary(data)

# -------------------- Overview --------------------
if page == "Overview":
    st.markdown(
        '<div class="hero"><span class="hero-tag">HISTORICAL ANALYSIS · MACHINE LEARNING · SCENARIO FORECAST</span>'
        '<h1>Understand demand.<br>Plan with confidence.</h1>'
        '<p>Explore historical bike-sharing patterns and estimate rental demand for a selected date, time and set of conditions.</p></div>',
        unsafe_allow_html=True,
    )

    kpi_cols = st.columns(4)
    kpis = [
        ("Historical records", fmt_integer(summary["records"]), "Hourly rental observations"),
        ("Source attributes", "17", "Fields in the original dataset"),
        ("Model inputs", "36", "Engineered and encoded features"),
        ("Evaluation R²", "94.58%", "Tuned Random Forest test score"),
    ]
    for col, item in zip(kpi_cols, kpis):
        with col:
            metric_card(*item)

    section_heading("Demand signals", "Patterns in the historical data", "2011–2012 hourly observations")
    left, right = st.columns([1.35, 1])
    with left:
        hourly = data.groupby("hr", as_index=False)["cnt"].mean()
        fig = px.line(hourly, x="hr", y="cnt", markers=True, labels={"hr": "Hour of day", "cnt": "Average rentals"})
        fig.update_traces(line=dict(color="#147d6f", width=3), marker=dict(size=6, color="#e9a15b"))
        fig.update_xaxes(dtick=2)
        st.markdown('<div class="surface">', unsafe_allow_html=True)
        st.plotly_chart(plot_layout(fig, 335), use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        seasons = data.groupby("season", as_index=False)["cnt"].mean().sort_values("cnt", ascending=True)
        season_label = {"springer": "Spring", "summer": "Summer", "fall": "Fall", "winter": "Winter"}
        seasons["Season"] = seasons["season"].map(season_label).fillna(seasons["season"])
        fig = px.bar(seasons, x="cnt", y="Season", orientation="h", labels={"cnt": "Average rentals"})
        fig.update_traces(marker_color="#147d6f", marker_line_width=0)
        st.markdown('<div class="surface">', unsafe_allow_html=True)
        st.plotly_chart(plot_layout(fig, 335), use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    section_heading("At a glance", "What the data suggests")
    peak_hour = int(hourly.loc[hourly["cnt"].idxmax(), "hr"])
    top_season = seasons.iloc[-1]["Season"]
    weather_means = data.groupby("weathersit")["cnt"].mean().sort_values(ascending=False)
    best_weather = weather_means.index[0]
    i1, i2, i3 = st.columns(3)
    with i1:
        st.markdown(f'<div class="insight"><strong>Peak average hour</strong><br>{peak_hour:02d}:00 in the historical sample</div>', unsafe_allow_html=True)
    with i2:
        st.markdown(f'<div class="insight"><strong>Highest-demand season</strong><br>{top_season}</div>', unsafe_allow_html=True)
    with i3:
        st.markdown(f'<div class="insight"><strong>Highest-demand weather group</strong><br>{best_weather}</div>', unsafe_allow_html=True)

# -------------------- Demand forecast --------------------
elif page == "Demand forecast":
    st.markdown('<div class="eyebrow">SCENARIO ESTIMATOR</div>', unsafe_allow_html=True)
    st.title("Estimate bike rental demand")
    st.markdown("Choose the conditions for a specific hour. The trained model will estimate the number of rentals for that scenario.")
    st.info("The model was trained on 2011–2012 data. Select a date within that period. Temperature, humidity and windspeed use the dataset's normalized 0–1 scale, not physical units.")

    season_values = ["springer", "summer", "fall", "winter"]
    season_labels = {"springer": "Spring (source label: springer)", "summer": "Summer", "fall": "Fall", "winter": "Winter"}

    with st.form("forecast_form"):
        section_heading("01 · Calendar & time", "When should demand be estimated?")
        c1, c2, c3 = st.columns([1.25, 1, 1])
        with c1:
            selected_date = st.date_input(
                "Date",
                value=date(2012, 6, 15),
                min_value=SUPPORTED_START,
                max_value=SUPPORTED_END,
                format="DD/MM/YYYY",
            )
        with c2:
            hour = st.slider("Hour of day", min_value=0, max_value=23, value=8, format="%d:00")
        with c3:
            season = st.selectbox("Season", season_values, index=1, format_func=lambda x: season_labels[x])

        st.markdown("---")
        section_heading("02 · Weather conditions", "Set the environmental inputs")
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            temp = st.slider("Temperature index", 0.0, 1.0, 0.50, 0.01, help="Normalized dataset value (0–1).")
        with t2:
            atemp = st.slider("Feels-like index", 0.0, 1.0, 0.50, 0.01, help="Normalized dataset value (0–1).")
        with t3:
            hum = st.slider("Humidity index", 0.0, 1.0, 0.63, 0.01, help="Normalized dataset value (0–1).")
        with t4:
            windspeed = st.slider("Wind speed index", 0.0, 1.0, 0.20, 0.01, help="Normalized dataset value (0–1).")

        st.markdown("---")
        section_heading("03 · Day context", "Confirm the calendar and weather category")
        d1, d2, d3 = st.columns(3)
        with d1:
            holiday = st.selectbox("Public holiday", ["No", "Yes"])
        with d2:
            workingday = st.selectbox("Day type", ["Working Day", "No work"])
        with d3:
            weather = st.selectbox("Weather situation", WEATHER_OPTIONS, index=0)

        submitted = st.form_submit_button("Calculate estimated demand", use_container_width=True)

    if submitted:
        conditions = RentalConditions(
            selected_date=selected_date,
            hour=hour,
            season=season,
            holiday=holiday,
            workingday=workingday,
            weathersit=weather,
            temp=temp,
            atemp=atemp,
            hum=hum,
            windspeed=windspeed,
        )
        try:
            estimate = predictor.predict(conditions)
            scenarios = predictor.compare_weather_scenarios(conditions)
            st.markdown("<br>", unsafe_allow_html=True)
            section_heading("Prediction result", "Estimated demand for your scenario")
            r1, r2 = st.columns([1, 1.2])
            with r1:
                st.markdown(
                    f'<div class="result-panel"><div class="result-caption">Estimated bike rentals</div>'
                    f'<div class="result-number">{estimate:,}</div><div style="color:#c7e4da !important">bikes · {selected_date.strftime("%d %b %Y")} · {hour:02d}:00</div>'
                    f'<div style="margin-top:1rem"><span class="pill">{weather}</span></div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("<p class='small-note'>This is a model estimate for the selected scenario, not a live count of available bikes.</p>", unsafe_allow_html=True)
            with r2:
                fig = px.bar(
                    scenarios.sort_values("Estimated rentals"),
                    x="Estimated rentals",
                    y="Weather situation",
                    orientation="h",
                    text="Estimated rentals",
                    labels={"Estimated rentals": "Estimated rentals", "Weather situation": "Weather scenario"},
                )
                fig.update_traces(marker_color="#147d6f", textposition="outside", cliponaxis=False)
                st.markdown('<div class="surface">', unsafe_allow_html=True)
                st.plotly_chart(plot_layout(fig, 290), use_container_width=True, config={"displayModeBar": False})
                st.markdown('</div>', unsafe_allow_html=True)
                st.caption("Weather comparison changes only the weather category; all other inputs are held constant.")

            with st.expander("View the input conditions used"):
                st.dataframe(
                    pd.DataFrame(
                        [{
                            "Date": selected_date.strftime("%d-%m-%Y"),
                            "Hour": f"{hour:02d}:00",
                            "Season": season_labels[season],
                            "Holiday": holiday,
                            "Day type": workingday,
                            "Weather": weather,
                            "Temperature index": temp,
                            "Feels-like index": atemp,
                            "Humidity index": hum,
                            "Wind speed index": windspeed,
                        }]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

# -------------------- Explore data --------------------
elif page == "Explore data":
    st.markdown('<div class="eyebrow">HISTORICAL DATA EXPLORER</div>', unsafe_allow_html=True)
    st.title("Explore rental patterns")
    st.markdown("Filter the historical observations and compare how demand changes across time and conditions.")

    f1, f2, f3 = st.columns(3)
    with f1:
        season_filter = st.selectbox("Season", ["All seasons", "springer", "summer", "fall", "winter"], format_func=lambda x: {"All seasons": "All seasons", "springer": "Spring (springer)"}.get(x, x.title()))
    with f2:
        weather_filter = st.selectbox("Weather", ["All conditions", *WEATHER_OPTIONS])
    with f3:
        year_filter = st.selectbox("Year", ["All years", 2011, 2012])

    filtered = data.copy()
    if season_filter != "All seasons":
        filtered = filtered[filtered["season"] == season_filter]
    if weather_filter != "All conditions":
        filtered = filtered[filtered["weathersit"] == weather_filter]
    if year_filter != "All years":
        filtered = filtered[filtered["yr"] == int(year_filter)]

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Filtered observations", fmt_integer(len(filtered)))
    with m2:
        st.metric("Average rentals / hour", fmt_integer(filtered["cnt"].mean()) if not filtered.empty else "—")
    with m3:
        st.metric("Peak observed rentals", fmt_integer(filtered["cnt"].max()) if not filtered.empty else "—")

    if filtered.empty:
        st.warning("No observations match these filters. Try a broader selection.")
    else:
        left, right = st.columns(2)
        with left:
            hourly = filtered.groupby("hr", as_index=False)["cnt"].mean()
            fig = px.line(hourly, x="hr", y="cnt", markers=True, title="Average demand by hour", labels={"hr": "Hour", "cnt": "Average rentals"})
            fig.update_traces(line=dict(color="#147d6f", width=3), marker=dict(color="#e9a15b", size=6))
            st.plotly_chart(plot_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})
        with right:
            monthly = filtered.groupby("mnth", as_index=False)["cnt"].mean()
            fig = px.line(monthly, x="mnth", y="cnt", markers=True, title="Average demand by month", labels={"mnth": "Month", "cnt": "Average rentals"})
            fig.update_traces(line=dict(color="#e09b54", width=3), marker=dict(size=6))
            fig.update_xaxes(dtick=1)
            st.plotly_chart(plot_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})

        left, right = st.columns(2)
        with left:
            weather = filtered.groupby("weathersit", as_index=False)["cnt"].mean().sort_values("cnt")
            fig = px.bar(weather, x="cnt", y="weathersit", orientation="h", title="Average demand by weather", labels={"cnt": "Average rentals", "weathersit": "Weather"})
            fig.update_traces(marker_color="#147d6f")
            st.plotly_chart(plot_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})
        with right:
            daily = filtered.groupby("dteday", as_index=False)["cnt"].sum()
            fig = px.line(daily, x="dteday", y="cnt", title="Daily rental volume", labels={"dteday": "Date", "cnt": "Total rentals"})
            fig.update_traces(line=dict(color="#147d6f", width=2))
            st.plotly_chart(plot_layout(fig, 320), use_container_width=True, config={"displayModeBar": False})

        with st.expander("Preview filtered data"):
            st.dataframe(filtered.head(100), hide_index=True, use_container_width=True)

# -------------------- Model insights --------------------
elif page == "Model insights":
    st.markdown('<div class="eyebrow">MODEL TRANSPARENCY</div>', unsafe_allow_html=True)
    st.title("Model performance & drivers")
    st.markdown("A transparent view of the saved estimator, notebook evaluation results and the most influential input features.")

    a, b, c = st.columns(3)
    with a:
        st.metric("R² · tuned Random Forest", f"{DEPLOYED_METRICS['R²']:.4f}")
    with b:
        st.metric("RMSE · bikes", f"{DEPLOYED_METRICS['RMSE']:.2f}")
    with c:
        st.metric("MAE · bikes", f"{DEPLOYED_METRICS['MAE']:.2f}")

    
    results = pd.DataFrame([
        ["Random Forest · Baseline", 41.372299, 24.501779, 0.945945],
        ["Random Forest · Tuned", 41.425580, 24.570570, 0.945806],
        ["Gradient Boosting · Baseline", 41.910461, 25.506244, 0.944530],
        ["Decision Tree · Tuned", 52.973013, 31.433024, 0.911382],
        ["Gradient Boosting · Tuned", 59.128009, 37.052898, 0.889592],
        ["Decision Tree · Baseline", 62.545579, 39.104043, 0.876460],
    ], columns=["Model", "RMSE", "MAE", "R²"])
    section_heading("Notebook evaluation", "Baseline and tuned model comparison")
    st.dataframe(
        results.style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}", "R²": "{:.4f}"}),
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        "The baseline Random Forest is marginally the best model in the notebook's held-out comparison (R² = 0.945945). "
        "The deployed artifact is the tuned Random Forest saved from rf_grid.best_estimator_ (R² = 0.945806). "
        "The difference is very small, but the two model results are intentionally distinguished here."
    )

    importance = pd.Series(
        predictor.model.feature_importances_,
        index=predictor.model.feature_names_in_,
        name="Importance",
    ).sort_values(ascending=False).head(12).sort_values()
    fig = px.bar(
        x=importance.values,
        y=importance.index,
        orientation="h",
        title="Most influential features in the deployed Random Forest",
        labels={"x": "Feature importance", "y": "Feature"},
    )
    fig.update_traces(marker_color="#147d6f")
    st.plotly_chart(plot_layout(fig, 410), use_container_width=True, config={"displayModeBar": False})

