"""
Parking Lot Analysis & Prediction App
Run with: streamlit run parking_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Parking Analysis",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;700&family=DM+Mono:wght@400;500&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .metric-card {
        background: #f8f9fb;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.75rem;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a1a2e; line-height: 1; }
    .metric-label { font-size: 0.8rem; color: #6b7280; margin-top: 0.3rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .section-header { font-size: 1.1rem; font-weight: 600; color: #1a1a2e; margin: 1.5rem 0 0.75rem 0; padding-bottom: 0.4rem; border-bottom: 2px solid #e5e7eb; }
    .stTabs [data-baseweb="tab"] { font-family: 'DM Sans', sans-serif; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
DATE_COL  = 0
TIME_COL  = 3
ENTRY_COL = 6
EXIT_COL  = 10
PAID_COL  = 11
SKIP_ROWS = 4
DAY_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
COLORS    = {"entry": "#2563eb", "exit": "#dc2626", "movements": "#16a34a"}

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_file(file_bytes, filename):
    raw = pd.read_excel(
        file_bytes,
        header=None,
        skiprows=SKIP_ROWS,
        dtype=str,
        engine="openpyxl",
    )
    df = raw[[DATE_COL, TIME_COL, ENTRY_COL, EXIT_COL, PAID_COL]].copy()
    df.columns = ["date_raw", "time_raw", "entry", "exit", "paid_exit"]
    df["date_raw"] = df["date_raw"].ffill()
    df = df.dropna(subset=["date_raw", "time_raw"])
    df["date_parsed"] = pd.to_datetime(df["date_raw"], format="%d-%m-%Y", errors="coerce")
    df["time_raw"]    = pd.to_datetime(df["time_raw"], errors="coerce")
    df["time_only"]   = pd.to_timedelta(df["time_raw"].dt.strftime("%H:%M:%S"))
    df["datetime"]    = df["date_parsed"] + df["time_only"]
    df = df.dropna(subset=["datetime"])
    for col in ["entry", "exit", "paid_exit"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["total_exit"]  = df["exit"] + df["paid_exit"]
    df["movements"]   = df["entry"] + df["total_exit"]
    df["hour"]        = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.day_name()
    df["month"]       = df["datetime"].dt.month
    df["month_name"]  = df["datetime"].dt.strftime("%b")
    df["date"]        = df["datetime"].dt.date
    df["year"]        = df["datetime"].dt.year
    return df

@st.cache_data
def load_all_files(files_data):
    dfs = []
    for name, data in files_data:
        try:
            df = load_file(data, name)
            df["source_file"] = name
            dfs.append(df)
        except Exception as e:
            st.warning(f"Could not load {name}: {e}")
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return None

# ── Prediction model ──────────────────────────────────────────────────────────
@st.cache_data
def build_model(df):
    daily = df.groupby(["date","day_of_week","month","year"])["movements"].sum().reset_index()
    daily["day_num"] = LabelEncoder().fit_transform(daily["day_of_week"])
    X = daily[["day_num","month","year"]]
    y = daily["movements"]
    model = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
    model.fit(X, y)
    le = LabelEncoder().fit(daily["day_of_week"])
    return model, le

def predict_next_year(model, le, df):
    last_date = pd.to_datetime(df["date"].max())
    next_year  = last_date.year + 1
    dates = pd.date_range(start=f"{next_year}-01-01", end=f"{next_year}-12-31", freq="D")
    pred_df = pd.DataFrame({
        "date":        dates,
        "day_of_week": dates.day_name(),
        "month":       dates.month,
        "year":        dates.year,
    })
    pred_df["day_num"] = le.transform(pred_df["day_of_week"])
    pred_df["predicted_movements"] = model.predict(pred_df[["day_num","month","year"]]).clip(0)
    return pred_df

# ── Hourly profile model ───────────────────────────────────────────────────────
@st.cache_data
def build_hourly_profile(df):
    hourly = df.groupby([df["datetime"].dt.date, "hour", "day_of_week"])["movements"].sum().reset_index()
    profile = hourly.pivot_table(index="hour", columns="day_of_week", values="movements", aggfunc="mean")
    profile = profile.reindex(columns=DAY_ORDER).fillna(0)
    return profile

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🅿️ Parking Analysis")
    st.markdown("---")
    uploaded_files = st.file_uploader(
        "Upload Excel files (one per year)",
        type=["xls","xlsx"],
        accept_multiple_files=True,
        help="Upload one or more yearly parking data files. All files must have the same column structure."
    )
    st.markdown("---")
    st.markdown("**How to use**")
    st.markdown("1. Upload one or more Excel files\n2. Explore the analysis tabs\n3. Check the predictions for next year")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if not uploaded_files:
    st.title("🅿️ Parking Lot Analysis & Forecasting")
    st.info("👈 Upload one or more yearly Excel files in the sidebar to get started.")
    st.stop()

# Load data
files_data = [(f.name, f.read()) for f in uploaded_files]
# Reset file pointers
for f in uploaded_files:
    f.seek(0)
files_data = [(f.name, f) for f in uploaded_files]

with st.spinner("Loading files..."):
    df = load_all_files(files_data)

if df is None or df.empty:
    st.error("No valid data could be loaded. Please check your files.")
    st.stop()

years     = sorted(df["year"].unique())
year_opts = ["All years"] + [str(y) for y in years]

st.title("🅿️ Parking Lot Analysis & Forecasting")
st.caption(f"Loaded {len(uploaded_files)} file(s) · {len(df):,} records · {df['date'].nunique()} days · {years[0]}–{years[-1]}")

# Year filter
col_filter, _ = st.columns([2, 6])
with col_filter:
    selected_year = st.selectbox("Filter by year", year_opts)

if selected_year != "All years":
    view_df = df[df["year"] == int(selected_year)]
else:
    view_df = df

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "📅 Patterns", "🌡️ Heatmap", "🔮 Forecast", "📈 Year Comparison"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    # Summary metrics
    total_entries   = int(view_df["entry"].sum())
    total_exits     = int(view_df["total_exit"].sum())
    total_movements = int(view_df["movements"].sum())
    busiest_date    = view_df.groupby("date")["movements"].sum().idxmax()
    busiest_count   = int(view_df.groupby("date")["movements"].sum().max())
    avg_per_day     = view_df.groupby("date")["movements"].sum().mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_movements:,}</div><div class="metric-label">Total Movements</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_entries:,}</div><div class="metric-label">Total Entries</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_exits:,}</div><div class="metric-label">Total Exits</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_per_day:.0f}</div><div class="metric-label">Avg Movements/Day</div></div>', unsafe_allow_html=True)
    with c5:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{busiest_count:,}</div><div class="metric-label">Busiest Day ({busiest_date.strftime("%d %b %Y")})</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Daily Movements Over Time</div>', unsafe_allow_html=True)
    daily = view_df.groupby("date")[["entry","total_exit","movements"]].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["movements"], name="Total Movements",
                             line=dict(color=COLORS["movements"], width=1.5), fill="tozeroy",
                             fillcolor="rgba(22,163,74,0.08)"))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["entry"], name="Entries",
                             line=dict(color=COLORS["entry"], width=1)))
    fig.add_trace(go.Scatter(x=daily["date"], y=daily["total_exit"], name="Exits",
                             line=dict(color=COLORS["exit"], width=1)))
    fig.update_layout(height=320, margin=dict(l=0,r=0,t=10,b=0),
                      legend=dict(orientation="h", y=1.1),
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">Monthly Overview</div>', unsafe_allow_html=True)
    monthly = view_df.groupby(["month","month_name"])[["entry","total_exit","movements"]].sum().reset_index()
    monthly = monthly.sort_values("month")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=monthly["month_name"], y=monthly["entry"], name="Entries",
                          marker_color=COLORS["entry"], opacity=0.85))
    fig2.add_trace(go.Bar(x=monthly["month_name"], y=monthly["total_exit"], name="Exits",
                          marker_color=COLORS["exit"], opacity=0.85))
    fig2.update_layout(barmode="group", height=300, margin=dict(l=0,r=0,t=10,b=0),
                       legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig2, use_container_width=True)

    # Busiest window stats
    st.markdown('<div class="section-header">11:00–19:00 Window</div>', unsafe_allow_html=True)
    window = view_df[(view_df["hour"] >= 11) & (view_df["hour"] < 19)]
    avg_window = window.groupby("date")["movements"].sum().mean()
    avg_entries_w = window.groupby("date")["entry"].sum().mean()
    avg_exits_w   = window.groupby("date")["total_exit"].sum().mean()
    w1, w2, w3 = st.columns(3)
    with w1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_entries_w:.0f}</div><div class="metric-label">Avg Entries/Day (11-19)</div></div>', unsafe_allow_html=True)
    with w2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_exits_w:.0f}</div><div class="metric-label">Avg Exits/Day (11-19)</div></div>', unsafe_allow_html=True)
    with w3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_window:.0f}</div><div class="metric-label">Avg Movements/Day (11-19)</div></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – PATTERNS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="section-header">By Hour of Day</div>', unsafe_allow_html=True)
        hourly_e = view_df.groupby("hour")["entry"].sum().reindex(range(24), fill_value=0)
        hourly_x = view_df.groupby("hour")["total_exit"].sum().reindex(range(24), fill_value=0)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=list(range(24)), y=hourly_e, name="Entries",
                             marker_color=COLORS["entry"], opacity=0.85))
        fig.add_trace(go.Bar(x=list(range(24)), y=hourly_x, name="Exits",
                             marker_color=COLORS["exit"], opacity=0.85))
        fig.update_layout(barmode="group", height=300, margin=dict(l=0,r=0,t=10,b=0),
                          xaxis=dict(tickmode="array", tickvals=list(range(24)),
                                     ticktext=[f"{h:02d}:00" for h in range(24)],
                                     tickangle=45),
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-header">By Day of Week</div>', unsafe_allow_html=True)
        day_counts = view_df.groupby("day_of_week")["date"].nunique()
        day_e = (view_df.groupby("day_of_week")["entry"].sum() / day_counts).reindex(DAY_ORDER, fill_value=0)
        day_x = (view_df.groupby("day_of_week")["total_exit"].sum() / day_counts).reindex(DAY_ORDER, fill_value=0)
        day_m = (view_df.groupby("day_of_week")["movements"].sum() / day_counts).reindex(DAY_ORDER, fill_value=0)
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=[d[:3] for d in DAY_ORDER], y=day_e, name="Avg Entries",
                              marker_color=COLORS["entry"], opacity=0.85))
        fig2.add_trace(go.Bar(x=[d[:3] for d in DAY_ORDER], y=day_x, name="Avg Exits",
                              marker_color=COLORS["exit"], opacity=0.85))
        fig2.update_layout(barmode="group", height=300, margin=dict(l=0,r=0,t=10,b=0),
                           legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig2, use_container_width=True)

    # Average movements per day of week
    st.markdown('<div class="section-header">Average Car Movements per Day of Week</div>', unsafe_allow_html=True)
    fig3 = go.Figure(go.Bar(
        x=[d[:3] for d in DAY_ORDER],
        y=day_m.values,
        marker_color=COLORS["movements"],
        opacity=0.85,
        text=[f"{v:.0f}" for v in day_m.values],
        textposition="outside",
    ))
    fig3.update_layout(height=280, margin=dict(l=0,r=0,t=10,b=0),
                       yaxis_title="Avg Car Movements")
    st.plotly_chart(fig3, use_container_width=True)

    # Summary table
    st.markdown('<div class="section-header">Day of Week Summary</div>', unsafe_allow_html=True)
    summary_table = pd.DataFrame({
        "Day":              DAY_ORDER,
        "Avg Entries":      day_e.values.round(1),
        "Avg Exits":        day_x.values.round(1),
        "Avg Movements":    day_m.values.round(1),
    })
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Average Car Movements: Hour × Day of Week</div>', unsafe_allow_html=True)

    profile = build_hourly_profile(view_df)
    z = profile.values[::-1]   # flip so 00:00 at top
    y_labels = [f"{h:02d}:00" for h in range(23, -1, -1)]
    x_labels = [d[:3] for d in DAY_ORDER]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=x_labels,
        y=y_labels,
        colorscale="YlOrRd",
        text=[[f"{v:.1f}" for v in row] for row in z],
        texttemplate="%{text}",
        textfont=dict(size=9),
        hoverongaps=False,
        colorbar=dict(title="Avg Movements"),
    ))
    fig.update_layout(
        height=650,
        margin=dict(l=60, r=20, t=20, b=40),
        xaxis=dict(side="top"),
        yaxis=dict(autorange=True),
    )
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🔮 Forecast for Next Year")
    st.caption("Predictions are based on historical patterns across all uploaded files using a Gradient Boosting model.")

    with st.spinner("Training prediction model..."):
        model, le = build_model(df)   # always train on ALL data
        pred_df   = predict_next_year(model, le, df)

    next_year = pred_df["date"].dt.year.iloc[0]

    # Monthly forecast
    st.markdown('<div class="section-header">Monthly Forecast</div>', unsafe_allow_html=True)
    monthly_pred = pred_df.groupby(pred_df["date"].dt.month)["predicted_movements"].sum().reset_index()
    monthly_pred.columns = ["month", "predicted_movements"]
    monthly_pred["month_name"] = pd.to_datetime(monthly_pred["month"], format="%m").dt.strftime("%b")

    fig = go.Figure(go.Bar(
        x=monthly_pred["month_name"],
        y=monthly_pred["predicted_movements"].round(),
        marker_color=COLORS["movements"],
        opacity=0.85,
        text=[f"{v:,.0f}" for v in monthly_pred["predicted_movements"]],
        textposition="outside",
    ))
    fig.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                      yaxis_title="Predicted Car Movements")
    st.plotly_chart(fig, use_container_width=True)

    # Peak hours per day of week (from historical profile)
    st.markdown('<div class="section-header">Predicted Peak Hours per Day of Week</div>', unsafe_allow_html=True)
    profile = build_hourly_profile(df)
    peak_hours = profile.idxmax()
    peak_vals  = profile.max()
    peak_df = pd.DataFrame({
        "Day":       DAY_ORDER,
        "Peak Hour": [f"{int(peak_hours[d]):02d}:00" for d in DAY_ORDER],
        "Avg Movements at Peak": [f"{peak_vals[d]:.1f}" for d in DAY_ORDER],
    })
    st.dataframe(peak_df, use_container_width=True, hide_index=True)

    # Busiest days in next 8 weeks (from today)
    st.markdown('<div class="section-header">Busiest Days — Next 8 Weeks</div>', unsafe_allow_html=True)
    today = pd.Timestamp.today().normalize()
    eight_weeks = today + pd.Timedelta(weeks=8)
    upcoming = pred_df[(pred_df["date"] >= today) & (pred_df["date"] <= eight_weeks)].copy()

    if upcoming.empty:
        st.info(f"The forecast covers {next_year}. No upcoming dates fall within that range from today.")
    else:
        upcoming_sorted = upcoming.sort_values("predicted_movements", ascending=False).head(10)
        upcoming_sorted["date_str"] = upcoming_sorted["date"].dt.strftime("%A %d %b %Y")
        upcoming_sorted["predicted_movements"] = upcoming_sorted["predicted_movements"].round().astype(int)

        fig2 = go.Figure(go.Bar(
            x=upcoming_sorted["predicted_movements"],
            y=upcoming_sorted["date_str"],
            orientation="h",
            marker_color=COLORS["exit"],
            opacity=0.85,
            text=upcoming_sorted["predicted_movements"],
            textposition="outside",
        ))
        fig2.update_layout(height=350, margin=dict(l=0,r=60,t=10,b=0),
                           xaxis_title="Predicted Car Movements",
                           yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig2, use_container_width=True)

    # Full year forecast table
    st.markdown('<div class="section-header">Full Year Forecast ({next_year})</div>'.replace("{next_year}", str(next_year)), unsafe_allow_html=True)
    display_pred = pred_df[["date","day_of_week","predicted_movements"]].copy()
    display_pred["date"] = display_pred["date"].dt.strftime("%d-%m-%Y")
    display_pred["predicted_movements"] = display_pred["predicted_movements"].round().astype(int)
    display_pred.columns = ["Date","Day","Predicted Movements"]
    st.dataframe(display_pred, use_container_width=True, hide_index=True, height=400)

    # Download button
    csv = display_pred.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download forecast as CSV",
        data=csv,
        file_name=f"parking_forecast_{next_year}.csv",
        mime="text/csv",
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 – YEAR COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    if len(years) < 2:
        st.info("Upload data from at least 2 years to enable year-over-year comparisons.")
    else:
        year_palette = px.colors.qualitative.Set2
        year_color   = {y: year_palette[i % len(year_palette)] for i, y in enumerate(years)}

        # ── 1. Volume & Growth ─────────────────────────────────────────────────
        st.markdown('<div class="section-header">Volume & Growth</div>', unsafe_allow_html=True)

        yearly_agg = df.groupby("year").agg(
            movements=("movements", "sum"),
            entries  =("entry",     "sum"),
            exits    =("total_exit","sum"),
        ).reset_index()
        yearly_agg["growth_pct"] = yearly_agg["movements"].pct_change() * 100

        metric_cols = st.columns(len(years))
        for i, row in yearly_agg.iterrows():
            with metric_cols[i]:
                growth_str = f"{row['growth_pct']:+.1f}%" if not pd.isna(row["growth_pct"]) else "—"
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{int(row["movements"]):,}</div>'
                    f'<div class="metric-label">{int(row["year"])} · {growth_str} vs prior year</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        fig_vg = go.Figure()
        fig_vg.add_trace(go.Bar(
            x=yearly_agg["year"].astype(str), y=yearly_agg["entries"],
            name="Entries", marker_color=COLORS["entry"], opacity=0.85,
        ))
        fig_vg.add_trace(go.Bar(
            x=yearly_agg["year"].astype(str), y=yearly_agg["exits"],
            name="Exits", marker_color=COLORS["exit"], opacity=0.85,
        ))
        fig_vg.update_layout(barmode="group", height=300, margin=dict(l=0,r=0,t=10,b=0),
                             legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig_vg, use_container_width=True)

        # ── 2. Seasonal Patterns ───────────────────────────────────────────────
        st.markdown('<div class="section-header">Seasonal Patterns — Avg Daily Movements per Month</div>', unsafe_allow_html=True)

        monthly_daily = (
            df.groupby(["year", "month", "month_name", "date"])["movements"]
            .sum().reset_index()
        )
        monthly_avg = (
            monthly_daily.groupby(["year", "month", "month_name"])["movements"]
            .mean().reset_index().sort_values("month")
        )

        fig_sp = go.Figure()
        for yr in years:
            yd = monthly_avg[monthly_avg["year"] == yr]
            fig_sp.add_trace(go.Scatter(
                x=yd["month_name"], y=yd["movements"],
                name=str(yr), mode="lines+markers",
                line=dict(color=year_color[yr], width=2),
                marker=dict(size=7),
            ))
        fig_sp.update_layout(height=320, margin=dict(l=0,r=0,t=10,b=0),
                             yaxis_title="Avg Movements/Day",
                             legend=dict(orientation="h", y=1.1),
                             hovermode="x unified")
        st.plotly_chart(fig_sp, use_container_width=True)

        # ── 3. Day of Week Shifts ──────────────────────────────────────────────
        st.markdown('<div class="section-header">Day of Week Shifts — Avg Movements per Day</div>', unsafe_allow_html=True)

        dow_daily = df.groupby(["year", "day_of_week", "date"])["movements"].sum().reset_index()
        dow_avg   = dow_daily.groupby(["year", "day_of_week"])["movements"].mean().reset_index()

        fig_dow = go.Figure()
        for yr in years:
            yd = (
                dow_avg[dow_avg["year"] == yr]
                .set_index("day_of_week")
                .reindex(DAY_ORDER)
                .reset_index()
            )
            fig_dow.add_trace(go.Scatter(
                x=[d[:3] for d in DAY_ORDER], y=yd["movements"],
                name=str(yr), mode="lines+markers",
                line=dict(color=year_color[yr], width=2),
                marker=dict(size=7),
            ))
        fig_dow.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                              yaxis_title="Avg Movements/Day",
                              legend=dict(orientation="h", y=1.1),
                              hovermode="x unified")
        st.plotly_chart(fig_dow, use_container_width=True)

        # ── 4. Time of Day per Month ───────────────────────────────────────────
        st.markdown('<div class="section-header">Time of Day Changes by Month</div>', unsafe_allow_html=True)

        month_options  = sorted(df["month"].unique())
        month_name_map = {m: pd.Timestamp(2000, m, 1).strftime("%B") for m in month_options}
        sel_month = st.selectbox(
            "Select month",
            options=month_options,
            format_func=lambda m: month_name_map[m],
            key="tod_month",
        )

        hourly_month = (
            df[df["month"] == sel_month]
            .groupby(["year", "hour"])["movements"]
            .mean().reset_index()
        )

        fig_tod = go.Figure()
        for yr in years:
            yd = (
                hourly_month[hourly_month["year"] == yr]
                .set_index("hour")
                .reindex(range(24), fill_value=0)
                .reset_index()
            )
            fig_tod.add_trace(go.Scatter(
                x=list(range(24)), y=yd["movements"],
                name=str(yr), mode="lines+markers",
                line=dict(color=year_color[yr], width=2),
                marker=dict(size=5),
            ))
        fig_tod.update_layout(
            height=320, margin=dict(l=0,r=0,t=10,b=0),
            xaxis=dict(
                tickmode="array", tickvals=list(range(24)),
                ticktext=[f"{h:02d}:00" for h in range(24)], tickangle=45,
            ),
            yaxis_title="Avg Movements",
            legend=dict(orientation="h", y=1.1),
            hovermode="x unified",
        )
        st.plotly_chart(fig_tod, use_container_width=True)

        # ── 5. Anomalies & Outliers ────────────────────────────────────────────
        st.markdown('<div class="section-header">Anomalies & Outliers</div>', unsafe_allow_html=True)
        st.caption("Days that deviate more than 2 standard deviations from the historical average for that weekday + month combination.")

        daily_all = (
            df.groupby(["date", "year", "month", "month_name", "day_of_week"])["movements"]
            .sum().reset_index()
        )
        baseline  = (
            daily_all.groupby(["month", "day_of_week"])["movements"]
            .agg(mean="mean", std="std").reset_index()
        )
        daily_all = daily_all.merge(baseline, on=["month", "day_of_week"])
        daily_all["z_score"] = (
            (daily_all["movements"] - daily_all["mean"])
            / daily_all["std"].replace(0, np.nan)
        )
        outliers = (
            daily_all[daily_all["z_score"].abs() >= 2]
            .copy()
            .sort_values("z_score", key=abs, ascending=False)
        )

        if outliers.empty:
            st.success("No significant anomalies detected.")
        else:
            fig_an = go.Figure()
            for yr in years:
                yo = outliers[outliers["year"] == yr]
                if yo.empty:
                    continue
                fig_an.add_trace(go.Scatter(
                    x=pd.to_datetime(yo["date"]),
                    y=yo["movements"],
                    mode="markers",
                    name=str(yr),
                    marker=dict(
                        color=year_color[yr],
                        size=10,
                        symbol=["triangle-up" if z > 0 else "triangle-down" for z in yo["z_score"]],
                        line=dict(width=1, color="white"),
                    ),
                    customdata=yo[["day_of_week", "month_name", "z_score", "mean"]].values,
                    hovertemplate=(
                        "<b>%{x|%d %b %Y}</b><br>"
                        "%{customdata[0]}, %{customdata[1]}<br>"
                        "Movements: %{y}<br>"
                        "Expected: %{customdata[3]:.0f}<br>"
                        "Z-score: %{customdata[2]:.1f}<extra></extra>"
                    ),
                ))
            fig_an.update_layout(height=350, margin=dict(l=0,r=0,t=10,b=0),
                                 yaxis_title="Movements",
                                 legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig_an, use_container_width=True)

            display_out = outliers[["date","year","day_of_week","month_name","movements","mean","z_score"]].copy()
            display_out["date"]    = pd.to_datetime(display_out["date"]).dt.strftime("%d-%m-%Y")
            display_out["mean"]    = display_out["mean"].round(1)
            display_out["z_score"] = display_out["z_score"].round(2)
            display_out.columns    = ["Date","Year","Day","Month","Movements","Expected Avg","Z-Score"]
            st.dataframe(display_out, use_container_width=True, hide_index=True, height=300)