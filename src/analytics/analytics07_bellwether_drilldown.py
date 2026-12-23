"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 7 of 7 (One Analytics = One File):
6-Stock Systemic Global Bellwether Drill-Down (NVDA, AAPL, JPM, XOM, TSM, RELIANCE.NS)
+ Causal Macro Shock Stress Betas + 30-Min TTL-Cached Live News VADER Sentiment

Reads historical data strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. get_bellwether_scorecard()      : Multi-horizon returns (1D–Full CAGR), AnnVol, Sharpe, Sortino,
                                       MaxDD, CurrentDD, SMA200 Trend & Home-Index Beta
  2. compute_bellwether_macro_betas(): HC3-robust 1-SD Macro Shock Stress Betas (bps) for VIX, US10Y,
                                       USD, Brent Oil & Gold + Oil Surge vs Oil Crash contrast (XOM vs RELIANCE.NS)
                                       with STRICT T-1 Western lag for RELIANCE.NS (zero timezone leakage)
  3. fetch_bellwether_live_news()    : 30-min TTL-cached live yfinance headlines + finance-tuned VADER sentiment
                                       with graceful fallback if rate-limited or offline
  4. get_bellwether_race_curves()    : Base=100 normalized comparison curves for Tab 2 UI
"""

from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# =============================================================================
# 1. CONSTANTS, CACHE & FINANCE-TUNED VADER SENTIMENT ANALYZER
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

BELLWETHERS = ["NVDA", "AAPL", "JPM", "XOM", "TSM", "RELIANCE.NS"]
RISK_FREE_RATE_ANNUAL = 0.0  # Consistent with A01/A06/M08/M09 across USD & INR bellwethers
NEWS_CACHE_TTL_SECONDS = 1800  # 30-minute TTL cache to prevent Yahoo Finance rate-limiting

# In-memory TTL cache: {ticker: (epoch_timestamp, list_of_article_dicts)}
_NEWS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}

# Isolate yfinance SQLite temp cache cleanly on Windows/Linux
_YF_NEWS_CACHE_DIR = tempfile.TemporaryDirectory(prefix="p2b_news_yf_", ignore_cleanup_errors=True)
if hasattr(yf, "set_tz_cache_location"):
    yf.set_tz_cache_location(_YF_NEWS_CACHE_DIR.name)

# Finance-enhanced VADER lexicon
_VADER = SentimentIntensityAnalyzer()
_VADER.lexicon.update(
    {
        "beats": 2.2,
        "beat": 1.6,
        "surge": 2.3,
        "surges": 2.3,
        "rally": 2.1,
        "rallies": 2.1,
        "upgrade": 2.0,
        "upgraded": 2.0,
        "outperform": 2.0,
        "record": 1.2,
        "breakout": 1.7,
        "bullish": 2.2,
        "dividend": 1.0,
        "buyback": 1.5,
        "plunge": -2.6,
        "plunges": -2.6,
        "slump": -2.2,
        "slumps": -2.2,
        "downgrade": -2.2,
        "downgraded": -2.2,
        "miss": -1.8,
        "misses": -1.8,
        "tariff": -1.4,
        "tariffs": -1.4,
        "sanctions": -2.0,
        "antitrust": -1.8,
        "lawsuit": -1.7,
        "recession": -2.4,
        "bearish": -2.2,
        "selloff": -2.3,
        "layoffs": -1.9,
        "probe": -1.5,
        "shortfall": -1.9,
    }
)


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _snap_prior_close(dates: pd.Series, closes: pd.Series, target_date: pd.Timestamp, max_gap_days: int = 14) -> float | None:
    eligible = dates <= target_date
    if not eligible.any():
        return None
    idx = eligible[eligible].index[-1]
    if (target_date - dates.loc[idx]).days > max_gap_days:
        return None
    val = float(closes.loc[idx])
    return val if val > 0 else None


def _calc_ret(dates: pd.Series, closes: pd.Series, latest_date: pd.Timestamp, latest_close: float, days_back: int, annualize: bool = False) -> float | None:
    past = _snap_prior_close(dates, closes, latest_date - pd.Timedelta(days=days_back))
    if past is None or past <= 0:
        return None
    ratio = latest_close / past
    if annualize:
        return round(((ratio ** (1.0 / (days_back / 365.25))) - 1.0) * 100.0, 2)
    return round((ratio - 1.0) * 100.0, 2)


# =============================================================================
# 2. BELLWETHER MULTI-HORIZON PERFORMANCE & HOME-INDEX BETA SCORECARD
# =============================================================================
def get_bellwether_scorecard(rf_rate: float = RISK_FREE_RATE_ANNUAL) -> dict[str, Any]:
    """
    Computes institutional multi-horizon performance, Sharpe, Sortino, Max/Current Drawdown,
    SMA-200 Trend State, and Home-Index Market Beta (^NSEI for RELIANCE.NS, ^GSPC for US/ADRs).
    """
    query_tks = BELLWETHERS + ["^GSPC", "^NSEI"]
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(query_tks))
        df = con.execute(
            f"""
            SELECT s.Ticker, s.AssetName, s.Region, d.Role, s.TradeDate, s.Close,
                   s.DailyReturn, s.SMA200, s.DrawdownPct
            FROM silver_market_daily s
            JOIN dim_assets d ON s.Ticker = d.Ticker
            WHERE s.Ticker IN ({placeholders})
            ORDER BY s.Ticker, s.TradeDate
            """,
            query_tks,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    bench_sp = df[df["Ticker"] == "^GSPC"].set_index("TradeDate")["DailyReturn"].dropna()
    bench_in = df[df["Ticker"] == "^NSEI"].set_index("TradeDate")["DailyReturn"].dropna()

    rows: list[dict[str, Any]] = []
    for tk in BELLWETHERS:
        g = df[df["Ticker"] == tk].sort_values("TradeDate").reset_index(drop=True)
        if g.empty:
            continue

        dates = g["TradeDate"]
        closes = g["Close"]
        rets = g["DailyReturn"].dropna().to_numpy(dtype=np.float64)

        latest = g.iloc[-1]
        latest_dt = pd.Timestamp(latest["TradeDate"])
        latest_c = float(latest["Close"])
        first_dt = pd.Timestamp(g["TradeDate"].iloc[0])
        first_c = float(g["Close"].iloc[0])
        total_yrs = max((latest_dt - first_dt).days / 365.25, 0.25)

        ytd_c = _snap_prior_close(dates, closes, pd.Timestamp(year=latest_dt.year - 1, month=12, day=31))
        ytd_pct = round(((latest_c / ytd_c) - 1.0) * 100.0, 2) if ytd_c else None

        cagr_dec = (latest_c / first_c) ** (1.0 / total_yrs) - 1.0
        cagr_full = round(cagr_dec * 100.0, 2)
        ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0))
        sharpe = round((cagr_dec - rf_rate) / max(ann_vol, 1e-6), 2)
        sharpe = 0.0 if sharpe == 0 else sharpe

        down_sq = np.minimum(rets, 0.0) ** 2
        down_dev = float(np.sqrt(np.mean(down_sq)) * np.sqrt(252.0)) if len(rets) > 20 else np.nan
        sortino = round((cagr_dec - rf_rate) / down_dev, 2) if (np.isfinite(down_dev) and down_dev > 1e-6) else None
        if sortino == 0:
            sortino = 0.0

        max_dd = round(float(g["DrawdownPct"].min()) * 100.0, 2)
        curr_dd = round(float(latest["DrawdownPct"]) * 100.0, 2)
        sma200 = float(latest["SMA200"]) if pd.notna(latest["SMA200"]) else None
        trend = "Above SMA200 (Uptrend)" if (sma200 and latest_c >= sma200) else "Below SMA200 (Downtrend)"

        # Home-Index Market Beta (strict same-exchange alignment)
        home_bench = bench_in if tk == "RELIANCE.NS" else bench_sp
        home_label = "^NSEI" if tk == "RELIANCE.NS" else "^GSPC"
        s_ret = g.set_index("TradeDate")["DailyReturn"].dropna()
        joined = pd.concat([s_ret.rename("stk"), home_bench.rename("mkt")], axis=1).dropna()
        if len(joined) >= 60:
            cov_m = np.cov(joined["stk"], joined["mkt"], ddof=1)
            beta_home = round(float(cov_m[0, 1] / max(cov_m[1, 1], 1e-10)), 2)
        else:
            beta_home = None

        rows.append(
            {
                "Ticker": tk,
                "Company": str(latest["AssetName"]),
                "Region": str(latest["Region"]),
                "MacroRole": str(latest["Role"]),
                "Currency": "INR" if tk.endswith(".NS") else "USD",
                "LatestDate": latest_dt.strftime("%Y-%m-%d"),
                "LatestClose": round(latest_c, 2),
                "Ret_1D_Pct": round(float(latest["DailyReturn"]) * 100.0, 2) if pd.notna(latest["DailyReturn"]) else None,
                "Ret_1M_Pct": _calc_ret(dates, closes, latest_dt, latest_c, 30, False),
                "Ret_YTD_Pct": ytd_pct,
                "CAGR_1Y_Pct": _calc_ret(dates, closes, latest_dt, latest_c, 365, True),
                "CAGR_3Y_Pct": _calc_ret(dates, closes, latest_dt, latest_c, 1095, True),
                "CAGR_5Y_Pct": _calc_ret(dates, closes, latest_dt, latest_c, 1826, True),
                "CAGR_Full_Pct": cagr_full,
                "AnnVol_Pct": round(ann_vol * 100.0, 2),
                "Sharpe": sharpe,
                "Sortino": sortino,
                "HomeIndex": home_label,
                "HomeBeta": beta_home,
                "MaxDD_Pct": max_dd,
                "CurrentDD_Pct": curr_dd,
                "TrendState": trend,
            }
        )

    sc_df = pd.DataFrame(rows).sort_values("CAGR_Full_Pct", ascending=False).reset_index(drop=True)
    top_ytd = sc_df.sort_values("Ret_YTD_Pct", ascending=False).iloc[0]
    lag_ytd = sc_df.sort_values("Ret_YTD_Pct", ascending=True).iloc[0]
    above_200 = int(sc_df["TrendState"].str.startswith("Above").sum())

    notes = {
        "finance_context": (
            "While core macro risk models stay free of single-company noise, institutional desks always translate "
            "macro regimes into systemic bellwethers—contrasting AI hardware (NVDA, TSM), global consumer/China (AAPL), "
            "banking/rates (JPM), US oil production (XOM), and India's oil-to-telecom giant (RELIANCE.NS)."
        ),
        "ds_methodology": (
            "Computed strictly on native exchange trading days (preserving INR vs. USD local total-return history), "
            "with same-exchange Home-Index Beta (^NSEI for RELIANCE.NS, ^GSPC for US/ADR names) and complete isolation "
            "from core macro covariance matrices."
        ),
        "key_insight": (
            f"YTD Bellwether Leader: {top_ytd['Company']} ({top_ytd['Ticker']}) at {top_ytd['Ret_YTD_Pct']:+.2f}% YTD "
            f"(CurrentDD {top_ytd['CurrentDD_Pct']}%), whereas {lag_ytd['Company']} ({lag_ytd['Ticker']}) lags at "
            f"{lag_ytd['Ret_YTD_Pct']:+.2f}% YTD (CurrentDD {lag_ytd['CurrentDD_Pct']}%). Currently {above_200}/6 "
            f"systemic bellwethers trade above their 200-day SMA."
        ),
        "table_summary": "All 6 systemic bellwethers evaluated on dividend/split-adjusted Total Return (2015–2026) with Home-Index Beta (rf = 0.0% excess-return Sharpe & All-N Sortino across USD/INR tickers).",
    }
    return {"scorecard_df": sc_df, "notes": notes}


# =============================================================================
# 3. CAUSAL MACRO SHOCK STRESS BETA MATRIX (STRICT T-1 FOR RELIANCE.NS)
# =============================================================================
def compute_bellwether_macro_betas() -> dict[str, Any]:
    """
    Quantifies HC3-robust 1-SD Macro Shock Impacts (in basis points) for every Bellwether across:
      - VIX 1D Jump, US 10Y Yield Jump, US Dollar (DXY) Surge, Brent Crude Oil (BZ=F) & Gold (GC=F)
    Plus explicit Asymmetric Energy Shock Contrast:
      - Oil_Surge_Top5Pct_bps (Inflationary oil spike) vs. Oil_Crash_Bot5Pct_bps (Recessionary oil drop)
    STRICT ANTI-LEAKAGE: RELIANCE.NS (Mumbai 10:00 UTC) uses T-1 lagged Western/Macro shocks;
                         US-listed bellwethers (NVDA, AAPL, JPM, XOM, TSM) use same-day (T) shocks.
    """
    macro_tks = ["^VIX", "^TNX", "DX-Y.NYB", "BZ=F", "GC=F"]
    all_tks = BELLWETHERS + macro_tks

    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(all_tks))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, DailyReturn_Aligned, DailyChange_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY TradeDate
            """,
            all_tks,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_chg = df.pivot(index="TradeDate", columns="Ticker", values="DailyChange_Aligned").sort_index()
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index().astype(bool)

    # Raw Western/Macro daily shock series (native Date T)
    shocks_raw = pd.DataFrame(
        {
            "VIX_Chg": piv_chg["^VIX"],
            "TNX_Chg": piv_chg["^TNX"],
            "DXY_Ret": piv_ret["DX-Y.NYB"],
            "BRENT_Ret": piv_ret["BZ=F"],
            "GOLD_Ret": piv_ret["GC=F"],
        },
        index=piv_ret.index,
    )

    q95_oil = float(shocks_raw["BRENT_Ret"].quantile(0.95))
    q05_oil = float(shocks_raw["BRENT_Ret"].quantile(0.05))

    rows: list[dict[str, Any]] = []
    for tk in BELLWETHERS:
        use_t_minus_1 = tk == "RELIANCE.NS"
        align_label = "T-1 Lagged Macro (Mumbai)" if use_t_minus_1 else "Same-Day Macro (NY 4PM ET)"

        X_src = shocks_raw.shift(1) if use_t_minus_1 else shocks_raw
        y = piv_ret[tk]
        trd = piv_trd[tk]

        # Standardized univariate HC3-robust 1-SD shock sensitivity (bps)
        def _impact_1sd(col_name: str) -> tuple[float, float]:
            sub = pd.concat([y.rename("y"), X_src[col_name].rename("x")], axis=1)[trd].dropna()
            xv = sub["x"].to_numpy(dtype=np.float64)
            yv = sub["y"].to_numpy(dtype=np.float64)
            x_sd = float(np.std(xv, ddof=1))
            x_std = (xv - np.mean(xv)) / max(x_sd, 1e-10)
            res = sm.OLS(yv, sm.add_constant(x_std)).fit(cov_type="HC3")
            return round(float(res.params[1] * 10000.0), 1), float(res.pvalues[1])

        vix_bps, _ = _impact_1sd("VIX_Chg")
        tnx_bps, _ = _impact_1sd("TNX_Chg")
        dxy_bps, _ = _impact_1sd("DXY_Ret")
        oil_bps, oil_p = _impact_1sd("BRENT_Ret")
        gold_bps, _ = _impact_1sd("GOLD_Ret")

        # Asymmetric Oil Surge vs Oil Crash tail response (bps)
        oil_s = X_src["BRENT_Ret"]
        oil_surge_vals = y[trd & (oil_s >= q95_oil)].dropna()
        oil_crash_vals = y[trd & (oil_s <= q05_oil)].dropna()
        oil_surge_bps = round(float(oil_surge_vals.mean() * 10000.0), 1) if len(oil_surge_vals) >= 10 else np.nan
        oil_crash_bps = round(float(oil_crash_vals.mean() * 10000.0), 1) if len(oil_crash_vals) >= 10 else np.nan

        # Dominant macro exposure tag
        sens_map = {"VIX Panic": abs(vix_bps), "Rates (US10Y)": abs(tnx_bps), "USD (DXY)": abs(dxy_bps), "Brent Crude": abs(oil_bps)}
        dom_macro = max(sens_map, key=sens_map.get)

        rows.append(
            {
                "Ticker": tk,
                "CausalClock": align_label,
                "VIX_1SD_bps": vix_bps,
                "US10Y_1SD_bps": tnx_bps,
                "USD_1SD_bps": dxy_bps,
                "BrentOil_1SD_bps": oil_bps,
                "Brent_Sig": "p<0.01" if oil_p < 0.01 else ("p<0.05" if oil_p < 0.05 else "NS"),
                "Gold_1SD_bps": gold_bps,
                "Oil_Surge95_bps": oil_surge_bps,
                "Oil_Crash05_bps": oil_crash_bps,
                "Primary_Macro_Lever": dom_macro,
            }
        )

    beta_df = pd.DataFrame(rows)
    xom_r = beta_df[beta_df["Ticker"] == "XOM"].iloc[0]
    rel_r = beta_df[beta_df["Ticker"] == "RELIANCE.NS"].iloc[0]
    nvda_r = beta_df[beta_df["Ticker"] == "NVDA"].iloc[0]
    jpm_r = beta_df[beta_df["Ticker"] == "JPM"].iloc[0]

    notes = {
        "graph_summary": (
            f"Macro Stress Beta Contrast (HC3-Robust, 1-SD Shock in bps): US Oil Major XOM surges {xom_r['Oil_Surge95_bps']:+.1f} bps "
            f"on top-5% Brent Oil spikes (Brent 1SD = {xom_r['BrentOil_1SD_bps']:+.1f} bps, {xom_r['Brent_Sig']}), compared to "
            f"India's RELIANCE.NS ({rel_r['Oil_Surge95_bps']:+.1f} bps on T-1 Oil Surges vs. {rel_r['Oil_Crash05_bps']:+.1f} bps "
            f"on Oil Crashes). Banking giant JPM gains {jpm_r['US10Y_1SD_bps']:+.1f} bps per +1σ US10Y Yield jump, while AI bellwether "
            f"NVDA absorbs the sharpest VIX fear shock ({nvda_r['VIX_1SD_bps']:+.1f} bps per +1σ VIX jump)."
        ),
        "table_summary": (
            f"Oil tail thresholds: Surge >= +{q95_oil*100:.2f}%/day (95th pct), Crash <= {q05_oil*100:.2f}%/day (5th pct). "
            f"RELIANCE.NS strictly uses T-1 lagged Western macro features to guarantee zero timezone look-ahead leakage."
        ),
    }

    return {"macro_betas_df": beta_df, "notes": notes}


# =============================================================================
# 4. LIVE 30-MIN TTL-CACHED NEWS & FINANCIAL VADER SENTIMENT STRIP
# =============================================================================
def _parse_yf_news_item(item: dict[str, Any], ticker: str) -> dict[str, Any] | None:
    """Safely parses both modern yfinance 1.x nested `content` news dicts and legacy flat schemas."""
    if not isinstance(item, dict):
        return None
    content = item.get("content") if isinstance(item.get("content"), dict) else item

    title = str(content.get("title") or item.get("title") or "").strip()
    if not title:
        return None

    provider_obj = content.get("provider")
    if isinstance(provider_obj, dict):
        publisher = str(provider_obj.get("displayName") or "Yahoo Finance")
    else:
        publisher = str(content.get("publisher") or item.get("publisher") or "Yahoo Finance")

    # Extract URL across possible nested keys
    url = ""
    for url_key in ("canonicalUrl", "clickThroughUrl"):
        u_obj = content.get(url_key)
        if isinstance(u_obj, dict) and u_obj.get("url"):
            url = str(u_obj["url"])
            break
    if not url:
        url = str(content.get("link") or item.get("link") or "")

    # Extract readable timestamp
    pub_raw = content.get("pubDate") or content.get("displayTime") or item.get("providerPublishTime")
    if isinstance(pub_raw, (int, float)):
        pub_str = datetime.fromtimestamp(float(pub_raw), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    elif isinstance(pub_raw, str) and pub_raw:
        pub_str = pub_raw.replace("T", " ").replace("Z", " UTC")[:19]
    else:
        pub_str = "Recent"

    summary_txt = str(content.get("summary") or "").strip()
    text_for_vader = f"{title}. {summary_txt[:180]}" if summary_txt else title
    compound = float(_VADER.polarity_scores(text_for_vader)["compound"])

    if compound >= 0.15:
        label = "Bullish"
    elif compound <= -0.15:
        label = "Bearish"
    else:
        label = "Neutral"

    return {
        "Ticker": ticker,
        "Headline": title,
        "Publisher": publisher,
        "PublishedUTC": pub_str,
        "SentimentScore": round(compound, 3),
        "SentimentLabel": label,
        "URL": url,
    }


def fetch_bellwether_live_news(
    tickers: list[str] | None = None,
    max_per_ticker: int = 4,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Fetches live ticker headlines from yfinance with 30-minute in-memory TTL caching
    and finance-tuned VADER sentiment scoring. Gracefully falls back if rate-limited/offline.
    """
    selected = tickers or BELLWETHERS
    now = time.time()
    all_articles: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    cache_hits = 0

    for tk in selected:
        cached = _NEWS_CACHE.get(tk)
        if (not force_refresh) and cached is not None and (now - cached[0] < NEWS_CACHE_TTL_SECONDS):
            articles = cached[1]
            cache_hits += 1
            source_mode = "Cached (30m TTL)"
        else:
            articles = []
            source_mode = "Live yfinance"
            try:
                raw_news = yf.Ticker(tk).news or []
                for item in raw_news:
                    parsed = _parse_yf_news_item(item, tk)
                    if parsed is not None:
                        articles.append(parsed)
                    if len(articles) >= max_per_ticker:
                        break
                _NEWS_CACHE[tk] = (now, articles)
            except Exception:
                source_mode = "Fallback (Unavailable)"
                articles = cached[1] if cached is not None else []

        all_articles.extend(articles)
        if articles:
            scores = [a["SentimentScore"] for a in articles]
            avg_s = float(np.mean(scores))
            bull_c = sum(1 for a in articles if a["SentimentLabel"] == "Bullish")
            bear_c = sum(1 for a in articles if a["SentimentLabel"] == "Bearish")
            mood = "Bullish" if avg_s >= 0.12 else ("Bearish" if avg_s <= -0.12 else "Neutral / Mixed")
            top_hl = articles[0]["Headline"]
        else:
            avg_s, bull_c, bear_c = 0.0, 0, 0
            mood = "No Live Headlines"
            top_hl = "Quantitative DuckDB brief active (external feed unavailable)"

        summary_rows.append(
            {
                "Ticker": tk,
                "HeadlinesCount": len(articles),
                "Avg_VADER_Score": round(avg_s, 3),
                "Bullish_Cnt": bull_c,
                "Bearish_Cnt": bear_c,
                "LiveNewsMood": mood,
                "FeedMode": source_mode,
                "LatestHeadline": top_hl[:85] + ("..." if len(top_hl) > 85 else ""),
            }
        )

    news_summary_df = pd.DataFrame(summary_rows)
    articles_df = pd.DataFrame(all_articles) if all_articles else pd.DataFrame(
        columns=["Ticker", "Headline", "Publisher", "PublishedUTC", "SentimentScore", "SentimentLabel", "URL"]
    )

    notes = {
        "table_summary": (
            f"Live Bellwether News Strip scored {len(articles_df)} headlines across {len(selected)} bellwethers via "
            f"finance-tuned VADER (30-min TTL cache hits: {cache_hits}/{len(selected)}). Sentiment is strictly for live "
            f"qualitative monitoring and is NEVER leaked into historical backtests."
        )
    }
    return {"news_summary_df": news_summary_df, "articles_df": articles_df, "notes": notes}


# =============================================================================
# 5. NORMALIZED BELLWETHER RACE CURVES (BASE = 100)
# =============================================================================
def get_bellwether_race_curves(lookback_days: int = 365) -> dict[str, Any]:
    """Rebases all 6 Bellwethers + S&P 500 + Nifty 50 to 100 over trailing lookback_days."""
    tks = BELLWETHERS + ["^GSPC", "^NSEI"]
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(tks))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, AssetName, Close_FFill
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
            ORDER BY TradeDate
            """,
            tks,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    cutoff = df["TradeDate"].max() - pd.Timedelta(days=lookback_days)
    df = df[df["TradeDate"] >= cutoff].copy()

    parts: list[pd.DataFrame] = []
    for tk, grp in df.groupby("Ticker", sort=False):
        g = grp.sort_values("TradeDate")
        if len(g) < 2:
            continue
        base_c = float(g["Close_FFill"].iloc[0])
        parts.append(
            pd.DataFrame(
                {
                    "TradeDate": g["TradeDate"].dt.strftime("%Y-%m-%d").values,
                    "Ticker": tk,
                    "AssetName": str(g["AssetName"].iloc[0]),
                    "Indexed_100": np.round((g["Close_FFill"].to_numpy(dtype=np.float64) / base_c) * 100.0, 2),
                }
            )
        )
    curves_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return {"lookback_days": lookback_days, "curves_df": curves_df}


# =============================================================================
# 6. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 110)
    print("ANALYTICS MODULE 7 OF 7 (analytics07_bellwether_drilldown.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 110)

    # 1. Bellwether Multi-Horizon Performance & Beta Scorecard
    sc = get_bellwether_scorecard()
    sc_cols = [
        "Ticker", "Currency", "LatestClose", "Ret_1M_Pct", "Ret_YTD_Pct",
        "CAGR_1Y_Pct", "CAGR_5Y_Pct", "CAGR_Full_Pct", "AnnVol_Pct",
        "Sharpe", "HomeIndex", "HomeBeta", "MaxDD_Pct", "CurrentDD_Pct", "TrendState",
    ]
    print("\n1. SIX SYSTEMIC GLOBAL BELLWETHERS — MULTI-HORIZON SCORECARD & HOME-INDEX BETA (2015–2026):")
    print(sc["scorecard_df"][sc_cols].to_string(index=False))
    print(f"\n   [Key Insight] {sc['notes']['key_insight']}")

    # 2. Causal Macro Shock Stress Beta Matrix (Strict T-1 for RELIANCE.NS)
    mb = compute_bellwether_macro_betas()
    print("\n2. CAUSAL MACRO SHOCK STRESS BETA MATRIX (1-SD SHOCK IN BPS + ASYMMETRIC BRENT OIL CONTRAST):")
    print(mb["macro_betas_df"].to_string(index=False))
    print(f"\n   [Graph Summary] {mb['notes']['graph_summary']}")

    # 3. Live 30-Min TTL-Cached News & Financial VADER Sentiment Strip
    nw = fetch_bellwether_live_news(max_per_ticker=4)
    print("\n3. LIVE BELLWETHER NEWS & FINANCE-TUNED VADER SENTIMENT STRIP (30-MIN TTL CACHE):")
    print(nw["news_summary_df"].to_string(index=False))
    print(f"\n   [Table Summary] {nw['notes']['table_summary']}")

    # Quick TTL Cache Speed Verification
    t0 = time.perf_counter()
    nw_cached = fetch_bellwether_live_news(max_per_ticker=4)
    cache_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n4. TTL CACHE LATENCY CHECK (Second Call Across All 6 Tickers): {cache_ms:.2f} ms (Target: < 50 ms)")
    print("=" * 110)