import html
import json
import sqlite3
from pathlib import Path
import re

import pandas as pd
import streamlit as st

# --- Dark trading-terminal theme -------------------------------------------
st.set_page_config(
    page_title="Iceberg Terminal - News & Social Sentiment",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0B0F14; color: #E6EDF3; }
    section[data-testid="stSidebar"] { background: #0E141B; border-right: 1px solid #1E293B; }
    section[data-testid="stSidebar"] * { color: #CBD5E1; }
    div[data-testid="stMetric"] {
        background: #11161D; border: 1px solid #1E293B; border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetric"] label { color: #94A3B8 !important; font-family: ui-monospace, monospace; font-size: 11px; letter-spacing: .08em; text-transform: uppercase; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #F8FAFC !important; font-family: ui-monospace, monospace; }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] { font-family: ui-monospace, monospace; }
    h1, h2, h3 { color: #F8FAFC !important; font-family: ui-monospace, monospace; }
    .term-head { font-family: ui-monospace, monospace; }
    .term-badge { display: inline-block; background: #11161D; border: 1px solid #22D3EE; color: #22D3EE;
        border-radius: 999px; padding: 2px 10px; font-family: ui-monospace, monospace; font-size: 11px; letter-spacing: .08em; }
    .term-badge-red { border-color: #F87171; color: #F87171; }
    .news-card { background: #11161D; border: 1px solid #1E293B; border-left: 3px solid #22D3EE;
        border-radius: 8px; padding: 12px 14px; margin: 8px 0; }
    .news-card .news-time { color: #94A3B8; font-family: ui-monospace, monospace; font-size: 11px; letter-spacing: .05em; }
    .news-card .news-head { color: #F8FAFC; font-size: 15px; line-height: 1.4; margin-top: 4px; }
    .news-tag { display: inline-block; background: #0E2A3A; border: 1px solid #22D3EE; color: #22D3EE;
        border-radius: 999px; padding: 1px 8px; font-family: ui-monospace, monospace; font-size: 11px; margin: 6px 6px 0 0; }
    .news-tag-untagged { border-color: #475569; color: #94A3B8; background: transparent; }
    .news-card a { color: #7DD3FC; text-decoration: none; }
    .news-card a:hover { text-decoration: underline; }
    .sent-positive { border-color: #22C55E; color: #4ADE80; background: transparent; }
    .sent-negative { border-color: #EF4444; color: #F87171; background: transparent; }
    .sent-neutral { border-color: #475569; color: #94A3B8; background: transparent; }
    .section-label { color: #94A3B8; font-family: ui-monospace, monospace; font-size: 11px; letter-spacing: .12em; text-transform: uppercase; margin: 18px 0 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Helpers (same logic as day10_fixed.py, plus the .tolist() fix) ---------
def list_tables(db_path):
    with sqlite3.connect(db_path) as conn:
        result = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            conn,
        )
    return result["name"].tolist()


@st.cache_data(ttl=15)
def load_table(db_path, table_name, limit=10000):
    quoted = '"' + table_name.replace('"', '""') + '"'
    with sqlite3.connect(db_path) as conn:
        try:
            return pd.read_sql_query(f"SELECT * FROM {quoted} LIMIT {int(limit)}", conn)
        except Exception as exc:
            return pd.DataFrame(), str(exc)


def load_safe(db_path, table_name, limit=10000):
    """Always return (df, err) regardless of the cached loader's shape."""
    loaded = load_table(db_path, table_name, limit=limit)
    if isinstance(loaded, tuple):
        df, err = loaded
        return (df if isinstance(df, pd.DataFrame) else pd.DataFrame(), err or "")
    return loaded, ""


def guess_table(tables, tokens):
    # Tokens are in priority order: check every table for "ohlcv" first,
    # then "candle", then "market". The old loop checked tables first, so
    # market_features (alphabetically first) beat ohlcv_candles.
    for token in tokens:
        for table in tables:
            if token in table.lower():
                return table
    return "(none)"


def choose_table(label, tables, tokens, key):
    options = ["(none)"] + tables
    preferred = guess_table(tables, tokens)
    index = options.index(preferred) if preferred in options else 0
    return st.selectbox(label, options, index=index, key=key)


def guess_column(columns, patterns):
    lower_map = [(col, str(col).lower()) for col in columns]
    for pattern in patterns:
        for original, lower in lower_map:
            if lower == pattern:
                return original
    for pattern in patterns:
        for original, lower in lower_map:
            if pattern in lower:
                return original
    return columns[0] if len(columns) > 0 else None


def choose_column(label, columns, patterns, key):
    if len(columns) == 0:
        return None
    default = guess_column(columns, patterns)
    cols = list(columns)  # fix: lists have no .tolist(); Index does
    index = cols.index(default) if default in cols else 0
    return st.selectbox(label, list(columns), index=index, key=key)


def parse_time(series):
    # Epoch times stored as integers, e.g. ohlcv open_time_ms (ms since
    # epoch). pd.to_datetime on a bare int assumes nanoseconds, which
    # puts 2026 candles in 1970, so detect ms / s first.
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if len(valid) > 0 and (valid > 1e12).all():
        return pd.to_datetime(numeric, unit="ms", utc=True, errors="coerce")
    if len(valid) > 0 and (valid > 1e9).all() and (valid < 1e11).all():
        return pd.to_datetime(numeric, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


def numeric_columns(df):
    found = []
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0:
            found.append(col)
    return found


def find_ohlc_columns(df, value_col):
    """Return {open, high, low, close} column names if all four exist
    as exact column names, else None. Exact match only, so open_time_ms
    is not mistaken for open."""
    lower = {str(c).lower(): c for c in df.columns}
    close_col = value_col if "close" in str(value_col).lower() else lower.get("close")
    cols = {
        "open": lower.get("open"),
        "high": lower.get("high"),
        "low": lower.get("low"),
        "close": close_col,
    }
    return cols if all(cols.values()) else None


def render_candles(chart_df):
    """Draw a Plotly candlestick chart. Returns False if Plotly is not
    installed, in which case the caller falls back to a line chart."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return False
    fig = go.Figure(data=[go.Candlestick(
        x=chart_df["time"],
        open=chart_df["open"], high=chart_df["high"],
        low=chart_df["low"], close=chart_df["close"],
        increasing_line_color="#22C55E", decreasing_line_color="#EF4444",
        increasing_fillcolor="#22C55E", decreasing_fillcolor="#EF4444",
    )])
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B0F14", plot_bgcolor="#0B0F14",
        xaxis_rangeslider_visible=False, height=400,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title=""),
        yaxis=dict(title=""),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
    return True


# Keyword proxy for the crypto mentioned in a headline/summary. Stored
# classifications are used first when a table has them; this is only the
# fallback, and it is labelled as such in the News panel. Word boundaries
# matter: "sol" must not match "solution", "eth" must not match "method".
NEWS_ASSET_KEYWORDS = {
    "BTC": ["bitcoin", "btc"],
    "ETH": ["ethereum", "eth"],
    "SOL": ["solana", "sol"],
    "XRP": ["xrp", "ripple"],
    "DOGE": ["dogecoin", "doge"],
    "BNB": ["bnb"],
    "ADA": ["cardano", "ada"],
    "LINK": ["chainlink", "link"],
    "WLFI": ["wlfi"],
    "USDT": ["tether", "usdt"],
    "USDC": ["usd coin", "usdc"],
}


def news_asset_tags(title, summary, stored=None):
    if stored is not None and str(stored).strip() and str(stored).strip().lower() not in ("none", "nan"):
        tags = [t.strip().upper() for t in str(stored).replace(";", ",").split(",") if t.strip()]
        if tags:
            return tags
    text = f"{title or ''} {summary or ''}".lower()
    return [asset for asset, kws in NEWS_ASSET_KEYWORDS.items()
            if any(re.search(r"\b" + re.escape(kw) + r"\b", text) for kw in kws)]


# --- Sidebar: database + data sources --------------------------------------
st.sidebar.markdown("### ◆ ICEBERG TERMINAL")
DB_PATH = st.sidebar.text_input("SQLite database file", "quant_project.db")
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()

if not Path(DB_PATH).exists():
    st.warning(f"Database file not found: {DB_PATH}. Place quant_project.db beside this app, or change the path in the sidebar.")
    st.stop()

try:
    TABLES = list_tables(DB_PATH)
except Exception as exc:
    st.error(f"Could not open database: {exc}")
    st.stop()

if not TABLES:
    st.info("The database exists but contains no tables yet. Run the previous data-collection lessons first.")
    st.stop()

st.sidebar.caption(f"Found {len(TABLES)} table(s)")
st.sidebar.divider()
st.sidebar.markdown("### Data sources")
st.sidebar.caption("Column pickers live here, so the main view stays clean.")

with st.sidebar:
    st.markdown("**Market**")
    market_table = choose_table("Market / candle table", TABLES, ["ohlcv", "candle", "market", "price", "ticker"], "market_table")
    market_df, market_err = load_safe(DB_PATH, market_table) if market_table != "(none)" else (pd.DataFrame(), "")
    if market_table != "(none)" and not market_df.empty:
        market_time_col = choose_column("Time column", market_df.columns, ["timestamp", "time", "datetime", "date"], "market_time_col")
        market_nums = numeric_columns(market_df)
        market_value_col = choose_column("Price / value column", market_nums, ["close", "price", "last", "value"], "market_value_col") if market_nums else None
        market_asset_candidates = [c for c in market_df.columns if any(t in str(c).lower() for t in ["symbol", "asset", "pair", "ticker", "coin"])]
        market_asset_col = choose_column("Asset / symbol column", market_asset_candidates, ["symbol", "asset", "pair", "ticker"], "market_asset_col") if market_asset_candidates else None
        market_interval_candidates = [c for c in market_df.columns if "interval" in str(c).lower() or "timeframe" in str(c).lower()]
        market_interval_col = choose_column("Interval column", market_interval_candidates, ["interval", "timeframe"], "market_interval_col") if market_interval_candidates else None
    else:
        market_time_col = market_value_col = market_asset_col = market_interval_col = None
        market_nums = []

    st.markdown("**News**")
    news_table = choose_table("News table", TABLES, ["news", "headline", "article", "event"], "news_table")
    news_df, news_err = load_safe(DB_PATH, news_table) if news_table != "(none)" else (pd.DataFrame(), "")
    if news_table != "(none)" and not news_df.empty:
        news_headline_col = choose_column("Headline / text column", news_df.columns, ["headline", "title", "text", "summary"], "news_headline_col")
        news_time_col = choose_column("Published / collected time column", news_df.columns, ["published_at", "published", "timestamp", "created_at", "time", "date"], "news_time_col")
    else:
        news_headline_col = news_time_col = None

    st.markdown("**Social**")
    social_table = choose_table("Social posts table", TABLES, ["social"], "social_table")
    social_df, social_err = load_safe(DB_PATH, social_table) if social_table != "(none)" else (pd.DataFrame(), "")
    if social_table != "(none)" and not social_df.empty:
        social_text_col = choose_column("Post text column", social_df.columns, ["text", "body", "content"], "social_text_col")
        social_time_col = choose_column("Timestamp column", social_df.columns, ["captured_at_utc", "event_time_utc", "created_at_utc", "timestamp", "time"], "social_time_col")
    else:
        social_text_col = social_time_col = None

# --- Market: OHLC / candlestick support --------------------------------------
market_ohlc_cols = find_ohlc_columns(market_df, market_value_col) if market_table != "(none)" and not market_df.empty and market_value_col else None


def build_market_chart(df):
    """One filtered frame for the Market chart, with time/value (close)
    plus open/high/low/close when the table has them."""
    times = parse_time(df[market_time_col])
    if market_ohlc_cols:
        data = {"time": times}
        for key, col in market_ohlc_cols.items():
            data[key] = pd.to_numeric(df[col], errors="coerce")
        chart = pd.DataFrame(data).dropna().sort_values("time")
        if chart.empty:
            return chart
        chart = chart.groupby("time", as_index=False).mean().sort_values("time")
        chart["value"] = chart["close"]
        return chart
    vals = pd.to_numeric(df[market_value_col], errors="coerce")
    chart = pd.DataFrame({"time": times, "value": vals}).dropna().sort_values("time")
    if chart.empty:
        return chart
    return chart.groupby("time", as_index=False)["value"].mean().sort_values("time")


# --- Market: select one asset by default (no averaging BTC + ETH) -----------
market_chart_df = pd.DataFrame()
market_latest = market_change = None
market_asset_choice = "All"
market_asset_values = []
market_interval_choice = "All"
market_interval_values = []
if market_table != "(none)" and not market_df.empty and market_err:
    st.error(market_err)
elif market_table != "(none)" and not market_df.empty and market_time_col and market_value_col:
    market_selected = market_df.copy()
    if market_asset_col:
        market_asset_values = sorted(market_selected[market_asset_col].dropna().astype(str).unique().tolist())
    # Default to the first asset, not "All": averaging different assets
    # at the same timestamp made the old change % misleading.
    if market_asset_values:
        market_asset_choice = st.session_state.get("market_asset_filter", market_asset_values[0])
    if market_asset_col and market_asset_values and market_asset_choice != "All":
        market_selected = market_selected[market_selected[market_asset_col].astype(str) == market_asset_choice]
    # Same for interval: ohlcv_candles mixes 1m and 5m candles, whose
    # closes at the same timestamp are different candles. Default to the
    # most common interval (1m in the real DB) instead of mixing them.
    if market_interval_col:
        market_interval_values = sorted(market_selected[market_interval_col].dropna().astype(str).unique().tolist())
        _mode = market_selected[market_interval_col].astype(str).mode()
        _default_interval = str(_mode.iloc[0]) if len(_mode) else market_interval_values[0]
        market_interval_choice = st.session_state.get("market_interval_filter", _default_interval)
        if market_interval_choice != "All":
            market_selected = market_selected[market_selected[market_interval_col].astype(str) == market_interval_choice]
    market_chart_df = build_market_chart(market_selected)
    if not market_chart_df.empty:
        market_latest = float(market_chart_df["value"].iloc[-1])
        first_val = float(market_chart_df["value"].iloc[0])
        if len(market_chart_df) > 1 and first_val != 0:
            market_change = (market_latest / first_val - 1) * 100

# --- Social: keyword baseline (same logic as day 10, no new signal) ---------
social_total = social_positive = social_negative = 0
social_balance = 0.0
social_labels = pd.Series(dtype=str)
social_times = pd.Series(dtype="datetime64[ns, UTC]")
if social_table != "(none)" and not social_df.empty and social_err:
    st.error(social_err)
elif social_table != "(none)" and not social_df.empty and social_text_col and social_time_col:
    positive_words = ["bullish", "surge", "rally", "gains", "breakout", "pump", "adoption", "approval", "inflow"]
    negative_words = ["bearish", "crash", "dump", "drop", "decline", "sell-off", "hack", "exploit", "ban", "outflow", "liquidation", "loss"]

    def score_text(text):
        low = str(text).lower()
        pos = sum(len(re.findall(r"\b" + re.escape(w) + r"\b", low)) for w in positive_words)
        neg = sum(len(re.findall(r"\b" + re.escape(w) + r"\b", low)) for w in negative_words)
        return pos - neg

    social_times = parse_time(social_df[social_time_col])
    scores = social_df[social_text_col].fillna("").astype(str).apply(score_text)
    social_labels = scores.apply(lambda s: "positive" if s > 0 else ("negative" if s < 0 else "neutral"))
    social_total = len(social_df)
    social_positive = int((social_labels == "positive").sum())
    social_negative = int((social_labels == "negative").sum())
    social_balance = (social_positive - social_negative) / social_total if social_total else 0.0

# --- Header -----------------------------------------------------------------
st.markdown(
    '<div class="term-head"><span class="term-badge">RESEARCH ONLY</span> '
    '<span class="term-badge term-badge-red">NO TRADING · NO EXECUTION</span></div>',
    unsafe_allow_html=True,
)
st.title("Iceberg Terminal - AI News & Social Sentiment")
st.caption("Local research dashboard · Public-data project · Dark terminal view")

# --- Overview: KPI strip -----------------------------------------------------
st.markdown('<div class="section-label">Overview</div>', unsafe_allow_html=True)
o1, o2, o3, o4, o5 = st.columns(5)
o1.metric("Latest price", f"{market_latest:,.4f}" if market_latest is not None else "—",
          delta=f"{market_change:+.2f}%" if market_change is not None else None)
o2.metric("Asset", market_asset_choice if market_asset_values else "—")
o3.metric("News in sample", f"{len(news_df):,}" if news_table != "(none)" else "—")
o4.metric("Social posts", f"{social_total:,}")
o5.metric("Sentiment balance", f"{social_balance:+.3f}" if social_total else "—",
          delta=f"+{social_positive} / −{social_negative}" if social_total else None)

# --- Market + Social, side by side ------------------------------------------
left, right = st.columns([2, 1])

with left:
    st.markdown('<div class="section-label">Market</div>', unsafe_allow_html=True)
    if market_table == "(none)":
        st.info("Choose the table that contains BTC/ETH prices or candles.")
    elif market_df.empty:
        st.warning("This table is empty or could not be loaded.")
    elif market_chart_df.empty:
        st.warning("The chosen time/value columns could not be converted into chartable data.")
    else:
        if market_asset_values or market_interval_values:
            _f1, _f2 = st.columns(2)
            if market_asset_values:
                market_asset_choice = _f1.selectbox(
                    "Asset", ["All"] + market_asset_values,
                    index=(["All"] + market_asset_values).index(market_asset_choice) if market_asset_choice in (["All"] + market_asset_values) else 1,
                    key="market_asset_filter",
                )
            if market_interval_values:
                market_interval_choice = _f2.selectbox(
                    "Interval", ["All"] + market_interval_values,
                    index=(["All"] + market_interval_values).index(market_interval_choice) if market_interval_choice in (["All"] + market_interval_values) else 1,
                    key="market_interval_filter",
                )
            # Recompute the chart if the user picked a different asset/interval.
            _sel = market_df
            if market_asset_col and market_asset_choice != "All":
                _sel = _sel[_sel[market_asset_col].astype(str) == market_asset_choice]
            if market_interval_col and market_interval_choice != "All":
                _sel = _sel[_sel[market_interval_col].astype(str) == market_interval_choice]
            _chart = build_market_chart(_sel)
            if not _chart.empty:
                market_chart_df = _chart
                market_latest = float(market_chart_df["value"].iloc[-1])
                _first = float(market_chart_df["value"].iloc[0])
                market_change = (market_latest / _first - 1) * 100 if len(market_chart_df) > 1 and _first != 0 else None
        if market_ohlc_cols and {"open", "high", "low", "close"}.issubset(market_chart_df.columns):
            if not render_candles(market_chart_df):
                st.caption("Install plotly (`pip install plotly`) for candlesticks — showing a line chart instead.")
                st.line_chart(market_chart_df.set_index("time")["value"])
        else:
            st.line_chart(market_chart_df.set_index("time")["value"])
        _interval_txt = f" · interval {market_interval_choice}" if market_interval_values else ""
        st.caption(f"{len(market_chart_df):,} chart observations · {market_value_col} vs {market_time_col}{_interval_txt} · Showing up to {len(market_df):,} rows.")

    # --- News, under Market in the left column ---------------------------
    # Moved here so News starts right under the Market chart instead of
    # waiting for the taller Social column to finish, which left a large
    # blank space under Market.
    # --- News: cards, not a raw table --------------------------------------------
    st.markdown('<div class="section-label">News</div>', unsafe_allow_html=True)
    if news_table == "(none)":
        st.info("Choose the table that contains your collected headlines or news-event labels.")
    elif news_df.empty:
        st.warning("This table is empty or could not be loaded.")
    elif news_err:
        st.error(news_err)
    else:
        display_df = news_df.copy()
        display_df["_parsed_time"] = parse_time(display_df[news_time_col]) if news_time_col else pd.NaT
        if display_df["_parsed_time"].notna().any():
            display_df = display_df.sort_values("_parsed_time", ascending=False)
        source_col = next((c for c in news_df.columns if str(c).lower() in ("source", "publisher", "outlet")), None)
        url_col = next((c for c in news_df.columns if str(c).lower() in ("url", "link", "article_url", "source_url")), None)
        stored_col = next((c for c in news_df.columns if str(c).lower() in ("affected_assets", "assets", "asset", "related_assets")), None)
        summary_col = next((c for c in news_df.columns if str(c).lower() in ("summary", "description", "body", "text")), None)
        display_df["_tags"] = [
            news_asset_tags(
                row[news_headline_col] if news_headline_col else "",
                row[summary_col] if summary_col else "",
                row[stored_col] if stored_col else None,
            )
            for _, row in display_df.iterrows()
        ]
        # Filter options come only from tags actually present, so the list
        # never offers a crypto with zero articles in this database.
        _tag_counts = {}
        for tags in display_df["_tags"]:
            for tag in tags:
                _tag_counts[tag] = _tag_counts.get(tag, 0) + 1
        _untagged = int((display_df["_tags"].apply(len) == 0).sum())
        _options = ["All"] + sorted(_tag_counts) + (["Untagged"] if _untagged else [])
        news_filter = st.selectbox(
            "Filter by crypto mentioned",
            _options,
            key="news_asset_filter",
            format_func=lambda o: f"{o} ({len(display_df)})" if o == "All" else (f"{o} ({_tag_counts[o]})" if o in _tag_counts else f"{o} ({_untagged})"),
        )
        if news_filter == "Untagged":
            display_df = display_df[display_df["_tags"].apply(len) == 0]
        elif news_filter != "All":
            display_df = display_df[display_df["_tags"].apply(lambda tags: news_filter in tags)]
        st.caption(f"Showing {min(len(display_df), 10)} of {len(display_df)} article(s) for {news_filter}.")
        for _, row in display_df.head(10).iterrows():
            when = row["_parsed_time"]
            when_txt = when.strftime("%Y-%m-%d %H:%M UTC") if pd.notna(when) else "time not stated"
            src_txt = f" · {row[source_col]}" if source_col and pd.notna(row[source_col]) else ""
            headline = str(row[news_headline_col]) if news_headline_col else ""
            headline_html = html.escape(headline)
            url = str(row[url_col]).strip() if url_col and pd.notna(row[url_col]) else ""
            if url.startswith("http"):
                headline_html = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">{headline_html}</a>'
            tags_html = "".join(f'<span class="news-tag">{t}</span>' for t in row["_tags"]) or '<span class="news-tag news-tag-untagged">Untagged</span>'
            st.markdown(
                f'<div class="news-card"><div class="news-time">{when_txt}{src_txt}</div>'
                f'<div class="news-head">{headline_html}</div><div>{tags_html}</div></div>',
                unsafe_allow_html=True,
            )
        st.caption("Tags are keyword matches in the headline/summary unless a stored asset column exists — not LLM classifications. Headlines are shown as stored; this dashboard does not reclassify them.")


with right:
    st.markdown('<div class="section-label">Social sentiment</div>', unsafe_allow_html=True)
    if social_table == "(none)":
        st.info("Choose the social_posts table created in Day 9.")
    elif social_df.empty:
        st.warning("This table is empty or could not be loaded.")
    else:
        sentiment_counts = social_labels.value_counts().reindex(["positive", "neutral", "negative"], fill_value=0)
        st.bar_chart(sentiment_counts)
        st.caption("Keyword proxy only — not an LLM, not a trading signal.")
        author_cols = [c for c in social_df.columns if "author" in str(c).lower() or "did" in str(c).lower()]
        if author_cols:
            st.caption(f"Unique author IDs in this sample: {int(social_df[author_cols[0]].nunique()):,}")

    st.markdown('<div class="section-label">Posts per minute</div>', unsafe_allow_html=True)
    if social_table != "(none)" and not social_df.empty and not social_times.empty:
        attention_df = pd.DataFrame({"minute": social_times.dt.floor("min"), "posts": 1}).dropna()
        if not attention_df.empty:
            st.line_chart(attention_df.groupby("minute")["posts"].sum().sort_index())
        else:
            st.info("Could not parse the selected timestamp column for an attention chart.")

    if social_table != "(none)" and not social_df.empty:
        recent = social_df.copy()
        recent["_parsed_time"] = social_times
        if recent["_parsed_time"].notna().any():
            recent = recent.sort_values("_parsed_time", ascending=False)
        keywords_col = next((c for c in social_df.columns if "keyword" in str(c).lower()), None)
        url_col = next((c for c in social_df.columns if str(c).lower() in ("post_url", "url", "link", "post_link")), None)
        platform_col = next((c for c in social_df.columns if "platform" in str(c).lower()), None)
        # simple_sentiment: use a stored column if the table has one,
        # otherwise the per-post keyword label already computed above
        # (positive / neutral / negative). No such column exists in the
        # current DB, so today this is the keyword label, labelled as such.
        stored_sent_col = next((c for c in social_df.columns if str(c).lower() in ("simple_sentiment", "sentiment")), None)
        if stored_sent_col:
            recent["_simple_sentiment"] = recent[stored_sent_col].astype(str).str.lower()
        elif len(social_labels) == len(recent):
            recent["_simple_sentiment"] = social_labels
        else:
            recent["_simple_sentiment"] = "neutral"
        with st.expander("View recent posts"):
            for _, row in recent.head(50).iterrows():
                keywords = []
                if keywords_col and pd.notna(row[keywords_col]):
                    raw_kw = row[keywords_col]
                    if isinstance(raw_kw, (list, tuple)):
                        keywords = [str(k) for k in raw_kw]
                    else:
                        try:
                            parsed_kw = json.loads(str(raw_kw))
                            keywords = [str(k) for k in parsed_kw] if isinstance(parsed_kw, list) else [str(parsed_kw)]
                        except Exception:
                            keywords = [k.strip() for k in str(raw_kw).split(",") if k.strip()]
                tags_html = "".join(f'<span class="news-tag">{html.escape(k)}</span>' for k in keywords)
                platform = str(row[platform_col]).strip() if platform_col and pd.notna(row[platform_col]) else ""
                platform_html = f'<span class="news-tag news-tag-untagged">{html.escape(platform)}</span>' if platform else ""
                sentiment = str(row["_simple_sentiment"]).strip().lower() if pd.notna(row["_simple_sentiment"]) else "neutral"
                if sentiment not in ("positive", "negative", "neutral"):
                    sentiment = "neutral"
                sentiment_html = f'<span class="news-tag sent-{sentiment}">{sentiment}</span>'
                text = str(row[social_text_col]) if social_text_col else ""
                text_html = html.escape(text).replace("\n", "<br>")
                url = str(row[url_col]).strip() if url_col and pd.notna(row[url_col]) else ""
                if url.startswith("http"):
                    text_html = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">{text_html}</a>'
                st.markdown(
                    f'<div class="news-card"><div class="news-head">{text_html}</div>'
                    f'<div>{platform_html}{sentiment_html}{tags_html}</div></div>',
                    unsafe_allow_html=True,
                )

st.divider()
st.caption("Research only · No API secrets required · No order placement · Keep raw social data private")
