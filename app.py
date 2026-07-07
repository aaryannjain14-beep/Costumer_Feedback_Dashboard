import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from textblob import TextBlob
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Feedback Dashboard",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background-color: #0f1117; }

    /* Header */
    .dashboard-header {
        background: linear-gradient(135deg, #1a1f2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 28px 36px;
        margin-bottom: 24px;
    }
    .dashboard-header h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #e8f4fd;
        margin: 0 0 4px 0;
        letter-spacing: -0.5px;
    }
    .dashboard-header p {
        color: #7fa8cc;
        font-size: 0.95rem;
        margin: 0;
        font-weight: 400;
    }

    /* Metric cards */
    .metric-card {
        background: #1a1f2e;
        border: 1px solid #2a3550;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #4a90d9; }
    .metric-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        color: #e8f4fd;
        line-height: 1;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #7fa8cc;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 6px;
        font-weight: 500;
    }
    .metric-delta {
        font-size: 0.85rem;
        margin-top: 4px;
        font-weight: 500;
    }
    .positive { color: #4ade80; }
    .negative { color: #f87171; }
    .neutral  { color: #facc15; }

    /* Section labels */
    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.05rem;
        font-weight: 600;
        color: #c5dff5;
        margin: 24px 0 12px 0;
        letter-spacing: -0.2px;
    }

    /* Sentiment badge */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-positive { background: #14532d; color: #4ade80; }
    .badge-negative { background: #7f1d1d; color: #f87171; }
    .badge-neutral  { background: #713f12; color: #facc15; }

    /* Feedback cards */
    .feedback-card {
        background: #1a1f2e;
        border: 1px solid #2a3550;
        border-left: 3px solid #4a90d9;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .feedback-card.positive { border-left-color: #4ade80; }
    .feedback-card.negative { border-left-color: #f87171; }
    .feedback-card.neutral  { border-left-color: #facc15; }
    .feedback-text { color: #d1e8f7; font-size: 0.9rem; line-height: 1.5; margin-bottom: 8px; }
    .feedback-meta { color: #7fa8cc; font-size: 0.78rem; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #13172a;
        border-right: 1px solid #2a3550;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stMultiSelect label,
    [data-testid="stSidebar"] .stSlider label { color: #c5dff5 !important; font-size: 0.85rem; font-weight: 500; }

    /* Divider */
    hr { border-color: #2a3550; margin: 20px 0; }

    /* Plotly chart container */
    .stPlotlyChart { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = analyze_sentiment(df)
    return df


def analyze_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    polarity, subjectivity, label = [], [], []
    for text in df["feedback"]:
        blob = TextBlob(str(text))
        p = blob.sentiment.polarity
        s = blob.sentiment.subjectivity
        polarity.append(round(p, 4))
        subjectivity.append(round(s, 4))
        if p > 0.1:
            label.append("Positive")
        elif p < -0.1:
            label.append("Negative")
        else:
            label.append("Neutral")
    df["polarity"] = polarity
    df["subjectivity"] = subjectivity
    df["sentiment"] = label
    return df


COLORS = {
    "Positive": "#4ade80",
    "Neutral":  "#facc15",
    "Negative": "#f87171",
}
PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#c5dff5", family="Inter"),
    xaxis=dict(gridcolor="#2a3550", linecolor="#2a3550", zerolinecolor="#2a3550"),
    yaxis=dict(gridcolor="#2a3550", linecolor="#2a3550", zerolinecolor="#2a3550"),
    margin=dict(l=10, r=10, t=40, b=10),
)

STAR = "⭐"


# ── Load & sidebar ─────────────────────────────────────────────────────────────
df_raw = load_data("data/feedback.csv")

with st.sidebar:
    st.markdown("### 🔧 Filters")
    st.markdown("---")

    categories = sorted(df_raw["category"].unique())
    sel_cats = st.multiselect("Product Category", categories, default=categories)

    products = sorted(df_raw[df_raw["category"].isin(sel_cats)]["product"].unique())
    sel_prods = st.multiselect("Product", products, default=products)

    rating_range = st.slider("Rating", 1, 5, (1, 5))

    sentiments = st.multiselect(
        "Sentiment", ["Positive", "Neutral", "Negative"],
        default=["Positive", "Neutral", "Negative"]
    )

    date_min = df_raw["date"].min().date()
    date_max = df_raw["date"].max().date()
    date_range = st.date_input("Date Range", [date_min, date_max])

    st.markdown("---")
    st.markdown(
        "<small style='color:#5a7a9a'>Built with TextBlob · Plotly · Streamlit</small>",
        unsafe_allow_html=True
    )

# ── Apply filters ──────────────────────────────────────────────────────────────
df = df_raw.copy()
if sel_cats:
    df = df[df["category"].isin(sel_cats)]
if sel_prods:
    df = df[df["product"].isin(sel_prods)]
df = df[df["rating"].between(*rating_range)]
df = df[df["sentiment"].isin(sentiments)]
if len(date_range) == 2:
    df = df[(df["date"].dt.date >= date_range[0]) & (df["date"].dt.date <= date_range[1])]

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dashboard-header">
  <h1>💬 Customer Feedback Dashboard</h1>
  <p>Sentiment analysis & product insights powered by TextBlob · Plotly · Streamlit</p>
</div>
""", unsafe_allow_html=True)

if df.empty:
    st.warning("No records match the current filters. Adjust the sidebar filters.")
    st.stop()

# ── KPI row ────────────────────────────────────────────────────────────────────
total        = len(df)
avg_rating   = df["rating"].mean()
avg_polarity = df["polarity"].mean()
pos_pct      = (df["sentiment"] == "Positive").mean() * 100
neg_pct      = (df["sentiment"] == "Negative").mean() * 100

c1, c2, c3, c4, c5 = st.columns(5)

def kpi(col, value, label, delta_html=""):
    col.markdown(f"""
    <div class="metric-card">
      <div class="metric-value">{value}</div>
      <div class="metric-label">{label}</div>
      {delta_html}
    </div>""", unsafe_allow_html=True)

kpi(c1, total, "Total Reviews")
kpi(c2, f"{avg_rating:.2f}", "Avg Rating", f'<div class="metric-delta neutral">{STAR * round(avg_rating)}</div>')
kpi(c3, f"{avg_polarity:+.3f}", "Avg Polarity",
    f'<div class="metric-delta {"positive" if avg_polarity>0 else "negative" if avg_polarity<0 else "neutral"}">{"Positive" if avg_polarity>0.1 else "Negative" if avg_polarity<-0.1 else "Neutral"}</div>')
kpi(c4, f"{pos_pct:.0f}%", "Positive %", '<div class="metric-delta positive">😊 Happy Customers</div>')
kpi(c5, f"{neg_pct:.0f}%", "Negative %", '<div class="metric-delta negative">😞 Need Attention</div>')

st.markdown("<hr>", unsafe_allow_html=True)

# ── Row 1: Sentiment Distribution + Rating Distribution ───────────────────────
st.markdown('<div class="section-title">📊 Overview</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    sent_counts = df["sentiment"].value_counts().reset_index()
    sent_counts.columns = ["sentiment", "count"]
    fig_pie = px.pie(
        sent_counts, names="sentiment", values="count",
        color="sentiment",
        color_discrete_map=COLORS,
        hole=0.55,
        title="Sentiment Distribution",
    )
    fig_pie.update_traces(textinfo="percent+label", textfont_size=13)
    fig_pie.update_layout(**PLOTLY_THEME, title_font_size=15, showlegend=False)
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    rating_counts = df["rating"].value_counts().sort_index().reset_index()
    rating_counts.columns = ["rating", "count"]
    rating_counts["stars"] = rating_counts["rating"].apply(lambda r: f"{r} ⭐")
    fig_bar = px.bar(
        rating_counts, x="stars", y="count",
        color="count",
        color_continuous_scale=["#f87171", "#facc15", "#4ade80"],
        title="Rating Distribution",
        text="count",
    )
    fig_bar.update_traces(textposition="outside", textfont_size=12)
    fig_bar.update_layout(**PLOTLY_THEME, title_font_size=15,
                          coloraxis_showscale=False,
                          xaxis_title="", yaxis_title="Reviews")
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Row 2: Sentiment over time + Polarity Scatter ─────────────────────────────
st.markdown('<div class="section-title">📈 Trends & Analysis</div>', unsafe_allow_html=True)
col3, col4 = st.columns(2)

with col3:
    timeline = (
        df.groupby([df["date"].dt.to_period("M"), "sentiment"])
        .size()
        .reset_index(name="count")
    )
    timeline["date"] = timeline["date"].dt.to_timestamp()
    fig_time = px.line(
        timeline, x="date", y="count",
        color="sentiment",
        color_discrete_map=COLORS,
        markers=True,
        title="Monthly Sentiment Trend",
        labels={"date": "Month", "count": "Reviews"},
    )
    fig_time.update_layout(**PLOTLY_THEME, title_font_size=15, legend_title="")
    st.plotly_chart(fig_time, use_container_width=True)

with col4:
    fig_scatter = px.scatter(
        df, x="polarity", y="subjectivity",
        color="sentiment",
        color_discrete_map=COLORS,
        size="rating",
        hover_data=["customer_name", "product", "rating", "feedback"],
        title="Polarity vs Subjectivity",
        labels={"polarity": "Polarity Score", "subjectivity": "Subjectivity Score"},
    )
    fig_scatter.add_vline(x=0, line_dash="dash", line_color="#4a90d9", opacity=0.5)
    fig_scatter.add_hline(y=0.5, line_dash="dash", line_color="#4a90d9", opacity=0.5)
    fig_scatter.update_layout(**PLOTLY_THEME, title_font_size=15, legend_title="")
    st.plotly_chart(fig_scatter, use_container_width=True)

# ── Row 3: Product breakdown ───────────────────────────────────────────────────
st.markdown('<div class="section-title">📦 Product Performance</div>', unsafe_allow_html=True)
col5, col6 = st.columns([3, 2])

with col5:
    prod_sent = (
        df.groupby(["product", "sentiment"])
        .size()
        .reset_index(name="count")
    )
    fig_prod = px.bar(
        prod_sent, x="product", y="count",
        color="sentiment",
        color_discrete_map=COLORS,
        barmode="stack",
        title="Sentiment by Product",
        labels={"product": "Product", "count": "Reviews"},
    )
    fig_prod.update_layout(**PLOTLY_THEME, title_font_size=15,
                           xaxis_tickangle=-20, legend_title="")
    st.plotly_chart(fig_prod, use_container_width=True)

with col6:
    prod_stats = (
        df.groupby("product")
        .agg(avg_rating=("rating", "mean"), avg_polarity=("polarity", "mean"), count=("id", "count"))
        .reset_index()
        .sort_values("avg_rating", ascending=False)
    )
    fig_hbar = px.bar(
        prod_stats, x="avg_rating", y="product",
        orientation="h",
        color="avg_polarity",
        color_continuous_scale=["#f87171", "#facc15", "#4ade80"],
        color_continuous_midpoint=0,
        hover_data=["count"],
        title="Avg Rating per Product",
        labels={"avg_rating": "Avg Rating", "product": ""},
        text=prod_stats["avg_rating"].round(2),
    )
    fig_hbar.update_traces(textposition="outside")
    fig_hbar.update_layout(**PLOTLY_THEME, title_font_size=15,
                           coloraxis_colorbar=dict(title="Polarity"))
    st.plotly_chart(fig_hbar, use_container_width=True)

# ── Row 4: Category heatmap + Polarity distribution ───────────────────────────
st.markdown('<div class="section-title">🔬 Deep Dive</div>', unsafe_allow_html=True)
col7, col8 = st.columns(2)

with col7:
    cat_rating = (
        df.groupby(["category", "rating"])
        .size()
        .unstack(fill_value=0)
    )
    fig_heat = go.Figure(go.Heatmap(
        z=cat_rating.values,
        x=[f"{r}⭐" for r in cat_rating.columns],
        y=cat_rating.index.tolist(),
        colorscale=[[0, "#1a1f2e"], [0.5, "#1e4080"], [1, "#4ade80"]],
        hoverongaps=False,
        showscale=True,
    ))
    fig_heat.update_layout(
        title="Rating Heatmap by Category",
        title_font_size=15,
        xaxis_title="Rating",
        yaxis_title="",
        **PLOTLY_THEME,
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with col8:
    fig_hist = px.histogram(
        df, x="polarity",
        color="sentiment",
        color_discrete_map=COLORS,
        nbins=20,
        title="Polarity Score Distribution",
        labels={"polarity": "Polarity Score", "count": "Reviews"},
        barmode="overlay",
        opacity=0.75,
    )
    fig_hist.update_layout(**PLOTLY_THEME, title_font_size=15, legend_title="")
    st.plotly_chart(fig_hist, use_container_width=True)

# ── Row 5: Individual feedback cards ──────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<div class="section-title">💬 Customer Reviews</div>', unsafe_allow_html=True)

sort_by = st.selectbox("Sort by", ["Date (Newest)", "Rating (High→Low)", "Rating (Low→High)", "Polarity (High→Low)"])
sort_map = {
    "Date (Newest)": ("date", False),
    "Rating (High→Low)": ("rating", False),
    "Rating (Low→High)": ("rating", True),
    "Polarity (High→Low)": ("polarity", False),
}
col_s, asc_s = sort_map[sort_by]
df_show = df.sort_values(col_s, ascending=asc_s).head(12)

cols = st.columns(2)
for i, (_, row) in enumerate(df_show.iterrows()):
    sentiment_cls = row["sentiment"].lower()
    badge_cls = f"badge-{sentiment_cls}"
    stars = STAR * int(row["rating"])
    with cols[i % 2]:
        st.markdown(f"""
        <div class="feedback-card {sentiment_cls}">
          <div class="feedback-text">"{row['feedback']}"</div>
          <div class="feedback-meta">
            <strong style="color:#c5dff5">{row['customer_name']}</strong> &nbsp;·&nbsp;
            {row['product']} &nbsp;·&nbsp; {stars} &nbsp;·&nbsp;
            <span class="badge {badge_cls}">{row['sentiment']}</span> &nbsp;·&nbsp;
            Polarity: <strong>{row['polarity']:+.3f}</strong> &nbsp;·&nbsp;
            {row['date'].strftime('%b %d, %Y')}
          </div>
        </div>""", unsafe_allow_html=True)

# ── Raw data expander ──────────────────────────────────────────────────────────
with st.expander("🗃️ View Raw Data Table"):
    st.dataframe(
        df[["date", "customer_name", "product", "category", "rating",
            "sentiment", "polarity", "subjectivity", "feedback"]]
        .sort_values("date", ascending=False)
        .reset_index(drop=True),
        use_container_width=True,
    )
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Filtered CSV", csv, "filtered_feedback.csv", "text/csv")
