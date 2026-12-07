import io
import os
import pickle
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

# ==============================================================================
# PAGE CONFIG & CLEAN STYLING
# ==============================================================================
st.set_page_config(
    page_title="RS 80+ Dual-Analysis Breakout Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 12px 14px;
    }
    .small-muted {
        font-size: 0.85rem;
        opacity: 0.78;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

IST = timezone(timedelta(hours=5, minutes=30))

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


# ==============================================================================
# HELPERS: CACHING, URLS, DATE EXTRACTION, SAFE YFINANCE PARSING
# ==============================================================================
def get_today_ist_str() -> str:
    return datetime.now(IST).strftime("%Y%m%d")


def get_cache_filename() -> str:
    return f"rs80_cache_{get_today_ist_str()}.pkl"


def load_today_cache():
    path = get_cache_filename()
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


def save_today_cache(payload: dict):
    path = get_cache_filename()
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def clear_all_caches():
    for fname in os.listdir("."):
        if fname.startswith("rs80_cache_") and fname.endswith(".pkl"):
            try:
                os.remove(fname)
            except OSError:
                pass
    st.session_state.pop("scanner_data", None)


def to_tv_symbol(symbol: str) -> str:
    clean = str(symbol).strip().replace("&", "_").replace("-", "_")
    return f"NSE:{clean}"


def to_tv_url(symbol: str) -> str:
    return f"https://www.tradingview.com/chart/?symbol={to_tv_symbol(symbol)}"


def to_screener_url(symbol: str) -> str:
    clean = quote(str(symbol).strip(), safe="")
    return f"https://www.screener.in/company/{clean}/"


def is_likely_etf(symbol: str) -> bool:
    s = str(symbol).upper().strip()
    etf_tokens = ("ETF", "BEES", "IETF", "LIQUID", "NIFTY", "SENSEX", "BANKBETA", "GOLD", "SILVER")
    return any(tok in s for tok in etf_tokens) and s not in {"GOLDIAM", "GOLDTECH"}


def week_friday_to_monday_str(ts: pd.Timestamp) -> str:
    """Converts a W-FRI resampled timestamp to the week's Monday date (matches TradingView 1W cursor)."""
    monday = ts - pd.Timedelta(days=4)
    return monday.strftime("%Y-%m-%d")


def find_exact_breakout_day(daily_df: pd.DataFrame, week_friday_ts: pd.Timestamp, ceiling: float) -> str:
    """Finds the exact daily trading date inside the breakout week when Close first cleared the ceiling."""
    week_start = week_friday_ts - pd.Timedelta(days=4)
    week_slice = daily_df.loc[(daily_df.index >= week_start) & (daily_df.index <= week_friday_ts)]
    if week_slice.empty:
        return week_friday_to_monday_str(week_friday_ts)
    crossed = week_slice[week_slice["Close"] > ceiling]
    if not crossed.empty:
        return crossed.index[0].strftime("%Y-%m-%d")
    return week_slice.index[-1].strftime("%Y-%m-%d")


def extract_yf_field(raw: pd.DataFrame, field: str, batch: list) -> pd.DataFrame:
    """Safely extracts a single OHLCV field (Close/Volume) across yfinance versions."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if field in lvl0:
            df = raw[field]
        elif field in lvl1:
            df = raw.xs(field, axis=1, level=1)
        else:
            return pd.DataFrame()
    else:
        if field in raw.columns:
            df = raw[[field]].copy()
            df.columns = [batch[0]]
        else:
            return pd.DataFrame()

    if isinstance(df, pd.Series):
        df = df.to_frame(name=batch[0])
    return df


# ==============================================================================
# STEP 0: LIQUID NSE UNIVERSE (BHAVCOPY WITH AUTOMATIC NIFTY 500 FALLBACK)
# ==============================================================================
def fetch_bhavcopy_liquid_universe(
    min_turnover_cr: float,
    trading_days: int = 20,
    progress_cb=None,
):
    """Fetches last 20 NSE full Bhavcopies and filters liquid EQ stocks."""
    frames = []
    seen_dates = set()
    check_date = datetime.now(IST)
    attempts = 0
    consecutive_403 = 0

    while len(seen_dates) < trading_days and attempts < 45:
        if check_date.weekday() < 5:
            date_str = check_date.strftime("%d%m%Y")
            url = (
                "https://nsearchives.nseindia.com/products/content/"
                f"sec_bhavdata_full_{date_str}.csv"
            )
            try:
                resp = requests.get(url, headers=HEADERS, timeout=12)
                if resp.status_code == 403:
                    consecutive_403 += 1
                    if consecutive_403 >= 3:
                        return None
                elif resp.status_code == 200 and "SYMBOL" in resp.text[:250]:
                    consecutive_403 = 0
                    df = pd.read_csv(io.StringIO(resp.text), dtype=str)
                    df.columns = df.columns.str.strip()
                    for col in ["SYMBOL", "SERIES", "DATE1", "TURNOVER_LACS"]:
                        if col in df.columns:
                            df[col] = df[col].str.strip()

                    if {"SYMBOL", "SERIES", "DATE1", "TURNOVER_LACS"}.issubset(df.columns):
                        df = df[df["SERIES"] == "EQ"]
                        if not df.empty:
                            s_date = df["DATE1"].iloc[0]
                            if s_date not in seen_dates:
                                seen_dates.add(s_date)
                                df["TURNOVER_CR"] = (
                                    pd.to_numeric(df["TURNOVER_LACS"], errors="coerce") / 100.0
                                )
                                frames.append(df[["SYMBOL", "DATE1", "TURNOVER_CR"]])
                                if progress_cb:
                                    progress_cb(
                                        len(seen_dates) / trading_days,
                                        f"Step 0: Loaded NSE Bhavcopy {len(seen_dates)}/{trading_days} ({s_date})",
                                    )
            except Exception:
                pass
            time.sleep(0.35)

        check_date -= timedelta(days=1)
        attempts += 1

    if len(frames) < 10:
        return None

    all_bhav = pd.concat(frames, ignore_index=True)
    summary = all_bhav.groupby("SYMBOL").agg(
        Avg_Turnover_Cr=("TURNOVER_CR", "mean"),
        Days_Traded=("DATE1", "nunique"),
    )
    min_sessions = max(1, int(len(seen_dates) * 0.75))
    liquid = summary[
        (summary["Avg_Turnover_Cr"] >= min_turnover_cr)
        & (summary["Days_Traded"] >= min_sessions)
    ].copy()
    return liquid, len(summary)


def fetch_nifty500_symbols() -> list:
    """Downloads Nifty 500 constituent list from NSE or NiftyIndices."""
    urls = [
        "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    ]
    for url in urls:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code == 200 and "Symbol" in resp.text[:300]:
                df = pd.read_csv(io.StringIO(resp.text))
                if "Symbol" in df.columns:
                    syms = (
                        df["Symbol"]
                        .dropna()
                        .astype(str)
                        .str.strip()
                        .unique()
                        .tolist()
                    )
                    syms = [s for s in syms if s and "DUMMY" not in s.upper()]
                    if len(syms) > 100:
                        return syms
        except Exception:
            continue
    return []


# ==============================================================================
# YAHOO FINANCE BATCH DOWNLOADERS
# ==============================================================================
def download_close_and_optional_vol(
    tickers: list,
    period: str = "8mo",
    need_volume: bool = False,
    batch_size: int = 50,
    pause: float = 1.5,
    progress_cb=None,
    label: str = "Stage 1",
):
    close_frames, vol_frames = [], []
    total_batches = max(1, (len(tickers) + batch_size - 1) // batch_size)

    for idx in range(0, len(tickers), batch_size):
        batch = tickers[idx : idx + batch_size]
        b_num = (idx // batch_size) + 1
        if progress_cb:
            progress_cb(
                b_num / total_batches,
                f"{label}: Downloading batch {b_num}/{total_batches} ({len(batch)} stocks)...",
            )

        try:
            raw = yf.download(
                batch,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception:
            raw = pd.DataFrame()

        c = extract_yf_field(raw, "Close", batch)
        if not c.empty:
            close_frames.append(c)

        if need_volume:
            v = extract_yf_field(raw, "Volume", batch)
            if not v.empty:
                vol_frames.append(v)

        if idx + batch_size < len(tickers):
            time.sleep(pause)

    if not close_frames:
        return (pd.DataFrame(), pd.DataFrame()) if need_volume else pd.DataFrame()

    close_df = pd.concat(close_frames, axis=1)
    close_df = close_df.loc[:, ~close_df.columns.duplicated()].sort_index().ffill(limit=3)

    if need_volume:
        if vol_frames:
            vol_df = pd.concat(vol_frames, axis=1)
            vol_df = vol_df.loc[:, ~vol_df.columns.duplicated()].sort_index()
        else:
            vol_df = pd.DataFrame(index=close_df.index)
        return close_df, vol_df

    return close_df


def download_ohlcv_dict(
    tickers: list,
    period: str = "2y",
    batch_size: int = 50,
    pause: float = 1.5,
    progress_cb=None,
) -> dict:
    """Downloads 2-year OHLCV data strictly for RS-shortlisted stocks."""
    ohlcv = {}
    if not tickers:
        return ohlcv

    total_batches = max(1, (len(tickers) + batch_size - 1) // batch_size)

    for idx in range(0, len(tickers), batch_size):
        batch = tickers[idx : idx + batch_size]
        b_num = (idx // batch_size) + 1
        if progress_cb:
            progress_cb(
                b_num / total_batches,
                f"Stage 3: Downloading 2Y weekly-ready charts — batch {b_num}/{total_batches} ({len(batch)} stocks)...",
            )

        try:
            raw = yf.download(
                batch,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception:
            raw = pd.DataFrame()

        if raw is None or raw.empty:
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = raw.columns.get_level_values(0)
            lvl1 = raw.columns.get_level_values(1)
            for sym in batch:
                if sym in lvl0:
                    sdf = raw[sym].dropna(how="all")
                elif sym in lvl1:
                    sdf = raw.xs(sym, axis=1, level=1).dropna(how="all")
                else:
                    continue
                if {"Open", "High", "Low", "Close", "Volume"}.issubset(sdf.columns) and len(sdf) >= 60:
                    ohlcv[sym] = sdf[["Open", "High", "Low", "Close", "Volume"]].copy()
        elif len(batch) == 1:
            sdf = raw.dropna(how="all")
            if {"Open", "High", "Low", "Close", "Volume"}.issubset(sdf.columns) and len(sdf) >= 60:
                ohlcv[batch[0]] = sdf[["Open", "High", "Low", "Close", "Volume"]].copy()

        if idx + batch_size < len(tickers):
            time.sleep(pause)

    return ohlcv


# ==============================================================================
# SHARED MARKET DATA FETCH PIPELINE (RUNS ONCE FOR BOTH ANALYSES)
# ==============================================================================
def run_market_data_fetch(
    universe_choice: str,
    fetch_turnover_floor: float,
    uploaded_symbols: list | None = None,
):
    progress_bar = st.progress(0.0, text="Starting market scan...")
    status_box = st.empty()

    def update_progress(pct: float, msg: str):
        clamped = min(max(float(pct), 0.0), 1.0)
        progress_bar.progress(clamped, text=msg)

    universe_note = ""
    turnover_map = {}
    total_nse_seen = 0

    if uploaded_symbols:
        raw_symbols = uploaded_symbols
        total_nse_seen = len(raw_symbols)
        universe_note = f"Custom Uploaded CSV ({len(raw_symbols)} symbols)"
        need_yf_vol = True
    elif universe_choice == "Nifty 500 (Faster ~45 sec)":
        update_progress(0.05, "Step 0: Fetching Nifty 500 constituent list...")
        raw_symbols = fetch_nifty500_symbols()
        if not raw_symbols:
            progress_bar.empty()
            raise RuntimeError(
                "Could not fetch Nifty 500 CSV from NSE/NiftyIndices right now. "
                "Please upload a symbol CSV in the sidebar or retry in a minute."
            )
        total_nse_seen = len(raw_symbols)
        universe_note = "Nifty 500 (Yahoo 20D turnover filter)"
        need_yf_vol = True
    else:
        update_progress(0.02, "Step 0: Fetching last 20 NSE Bhavcopies for full-market liquidity filter...")
        bhav_res = fetch_bhavcopy_liquid_universe(
            min_turnover_cr=fetch_turnover_floor,
            trading_days=20,
            progress_cb=lambda p, m: update_progress(0.02 + p * 0.23, m),
        )
        if bhav_res is not None:
            liquid_df, total_nse_seen = bhav_res
            raw_symbols = liquid_df.index.tolist()
            turnover_map = liquid_df["Avg_Turnover_Cr"].to_dict()
            universe_note = (
                f"Full NSE EQ Bhavcopy ({total_nse_seen} stocks → "
                f"{len(raw_symbols)} liquid ≥ ₹{fetch_turnover_floor:.1f} Cr/day)"
            )
            need_yf_vol = False
        else:
            status_box.info(
                "NSE Bhavcopy was temporarily blocked on this cloud server (HTTP 403). "
                "Automatically falling back to the Nifty 500 universe with Yahoo Finance turnover filtering."
            )
            raw_symbols = fetch_nifty500_symbols()
            if not raw_symbols:
                progress_bar.empty()
                raise RuntimeError(
                    "Both NSE Bhavcopy and Nifty 500 CSV were blocked from this server IP. "
                    "You can upload any NSE symbol CSV (with a 'Symbol' column) in the sidebar to run immediately."
                )
            total_nse_seen = len(raw_symbols)
            universe_note = "Nifty 500 Auto-Fallback (Yahoo 20D turnover filter)"
            need_yf_vol = True

    tickers = [f"{s}.NS" for s in raw_symbols]

    if need_yf_vol:
        close_8m, vol_8m = download_close_and_optional_vol(
            tickers,
            period="8mo",
            need_volume=True,
            batch_size=50,
            pause=1.5,
            progress_cb=lambda p, m: update_progress(0.25 + p * 0.50, m),
            label="Stage 1",
        )
        if close_8m.empty:
            progress_bar.empty()
            raise RuntimeError("Yahoo Finance returned no price data. Wait 1–2 minutes and retry.")

        aligned_vol = vol_8m.reindex(index=close_8m.index, columns=close_8m.columns).fillna(0)
        avg_turn_series = (close_8m.iloc[-20:] * aligned_vol.iloc[-20:]).mean() / 1e7
        keep_cols = []
        for col in close_8m.columns:
            t_val = avg_turn_series.get(col, np.nan)
            if pd.notna(t_val) and t_val >= fetch_turnover_floor:
                keep_cols.append(col)
                turnover_map[col.replace(".NS", "")] = float(t_val)
        close_8m = close_8m[keep_cols]
    else:
        close_8m = download_close_and_optional_vol(
            tickers,
            period="8mo",
            need_volume=False,
            batch_size=50,
            pause=1.5,
            progress_cb=lambda p, m: update_progress(0.25 + p * 0.50, m),
            label="Stage 1",
        )
        if close_8m.empty:
            progress_bar.empty()
            raise RuntimeError("Yahoo Finance returned no price data. Wait 1–2 minutes and retry.")

    if close_8m.empty or close_8m.shape[1] < 2:
        progress_bar.empty()
        raise RuntimeError(
            f"Too few liquid stocks passed the ₹{fetch_turnover_floor:.1f} Cr turnover filter. "
            "Try lowering Min 20-Day Avg Turnover and re-running."
        )

    ret_3m = close_8m.pct_change(periods=63, fill_method=None).dropna(how="all") * 100
    if ret_3m.empty:
        progress_bar.empty()
        raise RuntimeError("Not enough historical trading days returned to compute 3-month returns.")

    rs_history = ret_3m.rank(axis=1, pct=True) * 100
    latest_rs = rs_history.iloc[-1].dropna()

    # Cache 2-year OHLCV for all stocks at RS >= 75 so slider tweaks stay instant
    s3_tickers = latest_rs[latest_rs >= 75].index.tolist()

    ohlcv_2y = download_ohlcv_dict(
        s3_tickers,
        period="2y",
        batch_size=50,
        pause=1.5,
        progress_cb=lambda p, m: update_progress(0.75 + p * 0.24, m),
    )

    update_progress(1.0, "Scan complete! Building dual-analysis dashboard...")
    time.sleep(0.25)
    progress_bar.empty()
    status_box.empty()

    payload = {
        "fetched_at": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "fetch_turnover_floor": fetch_turnover_floor,
        "universe_note": universe_note,
        "total_nse_seen": total_nse_seen,
        "turnover_map": turnover_map,
        "close_8m": close_8m,
        "ohlcv_2y": ohlcv_2y,
    }
    save_today_cache(payload)
    return payload


# ==============================================================================
# BREAKOUT DETECTORS: ANALYSIS 1 (CLASSIC 1Y) & ANALYSIS 2 (STRICT FLAT BASE)
# Both return exact BO_Week (Mon), BO_Day (Exact), FT_Week (Mon), and audit stats
# ==============================================================================
def detect_analysis1_classic(
    df: pd.DataFrame,
    w: pd.DataFrame,
    ema_40w: pd.Series,
    curr_close: float,
    cfg: dict,
) -> dict:
    """Analysis 1: Classic 1-Year Base Breakout (Original Scanner + Exact Breakout Dates)."""
    base_weeks = cfg["base_weeks"]
    max_base_range_pct = cfg["max_base_range_pct"]
    max_dist_40w_at_base = cfg["max_dist_40w_at_base"]
    max_weeks_since_bo = cfg["max_weeks_since_bo"]
    max_extended_above_base = cfg["max_extended_above_base"]
    min_bo_vol_ratio = cfg["min_bo_vol_ratio"]

    if len(w) < base_weeks + max_weeks_since_bo + 2:
        return {"tier": 3}

    start_idx = len(w) - max_weeks_since_bo
    for i in range(start_idx, len(w)):
        base = w.iloc[i - base_weeks : i]
        base_high_c = float(base["Close"].max())
        base_low_c = float(base["Close"].min())
        if base_low_c <= 0:
            continue

        rng_pct = ((base_high_c - base_low_c) / base_low_c) * 100.0
        if rng_pct > max_base_range_pct:
            continue

        ema_at_base_end = float(ema_40w.iloc[i - 1])
        if ema_at_base_end <= 0:
            continue
        dist_ema_pct = abs((float(w["Close"].iloc[i - 1]) / ema_at_base_end) - 1.0) * 100.0
        if dist_ema_pct > max_dist_40w_at_base:
            continue

        bo = w.iloc[i]
        candle_rng = float(bo["High"] - bo["Low"])
        close_pos = (float(bo["Close"] - bo["Low"]) / candle_rng) if candle_rng > 0 else 1.0
        is_bo_candle = (
            (float(bo["Close"]) > float(bo["Open"]))
            and (float(bo["Close"]) > base_high_c)
            and (float(bo["Close"]) > float(ema_40w.iloc[i]))
            and (close_pos >= 0.50)
        )
        if not is_bo_candle:
            continue

        ext_pct = ((curr_close / base_high_c) - 1.0) * 100.0
        if ext_pct <= 0.0 or ext_pct > max_extended_above_base:
            continue

        pre_vol_avg = float(w["Volume"].iloc[max(0, i - 10) : i].mean())
        post_max_vol = float(w["Volume"].iloc[i:].max())
        v_ratio = (post_max_vol / pre_vol_avg) if pre_vol_avg > 0 else 1.0

        has_ft = False
        ft_week_str = "Waiting"
        if i < len(w) - 1:
            after_bo = w.iloc[i + 1 :]
            ft_candles = after_bo[
                (after_bo["Close"] > after_bo["Open"])
                & (after_bo["Close"] > float(bo["Close"]))
            ]
            if len(ft_candles) > 0 and curr_close >= float(bo["Close"]) * 0.98:
                has_ft = True
                ft_week_str = week_friday_to_monday_str(ft_candles.index[0])

        bo_week_ts = w.index[i]
        tier = 1 if (has_ft and v_ratio >= min_bo_vol_ratio) else 2
        label = (
            "TIER 1: 1Y Base BO + Follow-Through"
            if tier == 1
            else "TIER 2: 1Y Base BO (Watch FT/Vol)"
        )
        return {
            "tier": tier,
            "setup": label,
            "bo_week": week_friday_to_monday_str(bo_week_ts),
            "bo_day": find_exact_breakout_day(df, bo_week_ts, base_high_c),
            "ft_week": ft_week_str,
            "ceiling": round(base_high_c, 2),
            "bo_close": round(float(bo["Close"]), 2),
            "base_range_pct": round(rng_pct, 1),
            "wks_since_bo": int((len(w) - 1) - i),
            "above_base_pct": round(ext_pct, 1),
            "vol_ratio": round(v_ratio, 2),
        }

    return {"tier": 3}


def detect_analysis2_flat_base(
    df: pd.DataFrame,
    w: pd.DataFrame,
    ema_40w: pd.Series,
    curr_close: float,
    cfg: dict,
) -> dict:
    """Analysis 2: Shakeout-Proof Flat Stage 1 Base (Aarti Drugs Apr '20 Archetype)."""
    base_weeks = cfg["base_weeks"]
    max_core_band_pct = cfg["max_core_band_pct"]
    max_4m_drift_pct = cfg["max_4m_drift_pct"]
    max_ema_slope_pct = cfg["max_ema_slope_pct"]
    min_pct_weeks_below_ema = cfg["min_pct_weeks_below_ema"]
    ceiling_quantile = cfg["ceiling_quantile"]
    max_weeks_since_bo = cfg["max_weeks_since_bo"]
    max_extended_above_base = cfg["max_extended_above_base"]
    min_bo_vol_ratio = cfg["min_bo_vol_ratio"]

    min_weekly_bars = max(base_weeks, 26) + max_weeks_since_bo + 2
    if len(w) < min_weekly_bars:
        return {"tier": 3}

    start_idx = len(w) - max_weeks_since_bo
    for i in range(start_idx, len(w)):
        base = w.iloc[i - base_weeks : i]
        base_closes = base["Close"]
        base_ema = ema_40w.iloc[i - base_weeks : i]

        # 1. Core Base Tightness (P10–P90 ignores brief 1–2 week shakeout dips)
        p10 = float(base_closes.quantile(0.10))
        p90 = float(base_closes.quantile(0.90))
        if p10 <= 0:
            continue
        core_rng = ((p90 - p10) / p10) * 100.0
        if core_rng > max_core_band_pct:
            continue

        # 2. Pre-BO 4-Month (~16W) Drift Cap (blocks stocks already up 10–15% in last 4M)
        recent_16w = w["Close"].iloc[max(0, i - 16) : i]
        if len(recent_16w) < 12 or float(recent_16w.iloc[0]) <= 0:
            continue
        start_anchor = float(recent_16w.iloc[:3].median())
        end_anchor = float(recent_16w.iloc[-1])
        drift_4m = ((end_anchor / start_anchor) - 1.0) * 100.0
        if drift_4m > max_4m_drift_pct:
            continue

        # Must have visited / hugged the 40W EMA at least once in the last 20 weeks
        recent_20w_c = w["Close"].iloc[max(0, i - 20) : i]
        recent_20w_e = ema_40w.iloc[max(0, i - 20) : i]
        if not bool((recent_20w_c <= recent_20w_e * 1.03).any()):
            continue

        # 3. Flat 40-Week EMA Slope (prior 26 weeks)
        ema_end = float(ema_40w.iloc[i - 1])
        ema_26w_ago = float(ema_40w.iloc[i - 27])
        if ema_end <= 0 or ema_26w_ago <= 0:
            continue
        e_slope = ((ema_end / ema_26w_ago) - 1.0) * 100.0
        if abs(e_slope) > max_ema_slope_pct:
            continue

        # 4. Stage 1 Sideways Chop Across the 40W EMA
        pct_below = float((base_closes <= base_ema).mean()) * 100.0
        if pct_below < min_pct_weeks_below_ema:
            continue

        # 5. Not already extended >15% above 40W EMA right before breakout
        pre_bo_close = float(w["Close"].iloc[i - 1])
        if ((pre_bo_close / ema_end) - 1.0) * 100.0 > 15.0:
            continue

        # 6. Clean Green Weekly Breakout Candle
        ceiling = float(base_closes.quantile(ceiling_quantile))
        bo = w.iloc[i]
        candle_rng = float(bo["High"] - bo["Low"])
        close_pos = (float(bo["Close"] - bo["Low"]) / candle_rng) if candle_rng > 0 else 1.0
        is_bo_candle = (
            (float(bo["Close"]) > float(bo["Open"]))
            and (float(bo["Close"]) > ceiling)
            and (float(bo["Close"]) > float(ema_40w.iloc[i]))
            and (close_pos >= 0.50)
        )
        if not is_bo_candle:
            continue

        # 7. Holding Above Base Ceiling & Not Overextended
        ext_pct = ((curr_close / ceiling) - 1.0) * 100.0
        if ext_pct <= 0.0 or ext_pct > max_extended_above_base:
            continue

        # 8. Volume Expansion vs 20-Week MEDIAN Base Volume
        pre_vol_med = float(w["Volume"].iloc[max(0, i - 20) : i].median())
        post_max_vol = float(w["Volume"].iloc[i:].max())
        v_ratio = (post_max_vol / pre_vol_med) if pre_vol_med > 0 else 1.0

        # 9. Follow-Through Confirmation
        has_ft = False
        ft_week_str = "Waiting"
        if i < len(w) - 1:
            after_bo = w.iloc[i + 1 :]
            ft_candles = after_bo[
                (after_bo["Close"] > after_bo["Open"])
                & (after_bo["Close"] > float(bo["Close"]))
            ]
            if len(ft_candles) > 0 and curr_close >= float(bo["Close"]) * 0.98:
                has_ft = True
                ft_week_str = week_friday_to_monday_str(ft_candles.index[0])

        bo_week_ts = w.index[i]
        tier = 1 if (has_ft and v_ratio >= min_bo_vol_ratio) else 2
        label = (
            "TIER 1: Flat Base BO + Follow-Through"
            if tier == 1
            else "TIER 2: Flat Base BO (Watch FT/Vol)"
        )
        return {
            "tier": tier,
            "setup": label,
            "bo_week": week_friday_to_monday_str(bo_week_ts),
            "bo_day": find_exact_breakout_day(df, bo_week_ts, ceiling),
            "ft_week": ft_week_str,
            "ceiling": round(ceiling, 2),
            "bo_close": round(float(bo["Close"]), 2),
            "core_band_pct": round(core_rng, 1),
            "drift_4m_pct": round(drift_4m, 1),
            "ema_slope_pct": round(e_slope, 1),
            "wks_below_ema_pct": round(pct_below, 0),
            "wks_since_bo": int((len(w) - 1) - i),
            "above_base_pct": round(ext_pct, 1),
            "vol_ratio": round(v_ratio, 2),
        }

    return {"tier": 3}


# ==============================================================================
# UNIFIED IN-MEMORY ENGINE: COMPUTES ANALYSIS 1 + ANALYSIS 2 TOGETHER (< 1 SEC)
# ==============================================================================
def compute_dual_analysis(
    data: dict,
    min_turnover_cr: float,
    rs_cutoff: float,
    max_days_in_rs: int,
    exclude_etfs: bool,
    max_dist_52w_high: float,
    require_above_40w_ema: bool,
    a1_cfg: dict,
    a2_cfg: dict,
):
    close_8m_full = data["close_8m"]
    turnover_map = data["turnover_map"]
    ohlcv_2y = data["ohlcv_2y"]

    valid_cols = []
    for col in close_8m_full.columns:
        clean_sym = col.replace(".NS", "")
        if exclude_etfs and is_likely_etf(clean_sym):
            continue
        if turnover_map.get(clean_sym, 0.0) >= min_turnover_cr:
            valid_cols.append(col)

    empty_ret = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), len(valid_cols))
    if len(valid_cols) < 5:
        return empty_ret

    close_8m = close_8m_full[valid_cols]

    # Stage 1: Cross-sectional 3-month (63 trading days) RS ranking
    ret_3m = close_8m.pct_change(periods=63, fill_method=None).dropna(how="all") * 100
    if ret_3m.empty:
        return empty_ret

    rs_history = ret_3m.rank(axis=1, pct=True) * 100
    latest_rs = rs_history.iloc[-1].dropna()
    rs_zone_tickers = latest_rs[latest_rs >= rs_cutoff].index.tolist()

    # Stage 2: Entry Date, Streak Length, RS Occupancy (60D) & Post-Entry Gain
    stage2_rows = []
    for sym in rs_zone_tickers:
        series = rs_history[sym].dropna()
        below_dates = series[series < rs_cutoff].index
        curr_price = float(close_8m[sym].dropna().iloc[-1])
        rs_1m_ago = float(series.iloc[-23]) if len(series) >= 23 else float(series.iloc[0])
        rs_days_60d = int((series.iloc[-60:] >= rs_cutoff).sum())

        if len(below_dates) > 0:
            streak = series.loc[below_dates[-1] :].iloc[1:]
            entry_date = streak.index[0]
            days_in_zone = int(len(streak))
            entry_price = float(close_8m.loc[entry_date, sym])
            gain_since = ((curr_price / entry_price) - 1.0) * 100.0
            entry_str = entry_date.strftime("%Y-%m-%d")
        else:
            days_in_zone = int(len(series))
            entry_price = None
            gain_since = None
            entry_str = f"Before {series.index[0].strftime('%Y-%m-%d')}"

        clean_sym = sym.replace(".NS", "")
        stage2_rows.append(
            {
                "Ticker": sym,
                "Symbol": clean_sym,
                "Chart": to_tv_url(clean_sym),
                "Screener": to_screener_url(clean_sym),
                "Close": round(curr_price, 2),
                "Current_RS": round(float(latest_rs[sym]), 2),
                "RS_1M_Ago": round(rs_1m_ago, 1),
                "RS80_Days_60D": rs_days_60d,
                "3M_Return_%": round(float(ret_3m[sym].iloc[-1]), 2),
                "Entry_Date": entry_str,
                "Days_in_RS80": days_in_zone,
                "Entry_Price": round(entry_price, 2) if entry_price is not None else np.nan,
                "Gain_Since_Entry_%": round(gain_since, 2) if gain_since is not None else np.nan,
                "Avg_Turnover_Cr": round(float(turnover_map.get(clean_sym, 0.0)), 2),
            }
        )

    full_rs_df = pd.DataFrame(stage2_rows)
    if full_rs_df.empty:
        return empty_ret

    full_rs_df = full_rs_df.sort_values(
        by=["Days_in_RS80", "Current_RS"], ascending=[True, False]
    ).reset_index(drop=True)

    fresh_candidates = full_rs_df[full_rs_df["Days_in_RS80"] <= max_days_in_rs].copy()

    a1_rows, a2_rows, fresh_rows = [], [], []

    for _, row in fresh_candidates.iterrows():
        sym = row["Ticker"]
        sdf = ohlcv_2y.get(sym)
        if sdf is None or len(sdf) < 60:
            continue

        df = sdf.dropna()
        w = (
            df.resample("W-FRI")
            .agg(
                {
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }
            )
            .dropna()
        )
        if len(w) < 15:
            continue

        curr_close = float(df["Close"].iloc[-1])
        ema_40w = w["Close"].ewm(span=40, adjust=False).mean()
        above_40w = bool(curr_close > float(ema_40w.iloc[-1]))

        high_52w = float(df["Close"].iloc[-252:].max())
        from_52w_high = ((curr_close / high_52w) - 1.0) * 100.0

        passes_ema = above_40w if require_above_40w_ema else True
        passes_52w = from_52w_high >= max_dist_52w_high
        if not (passes_ema and passes_52w):
            continue

        prior_10w_avg = float(w["Volume"].iloc[-11:-1].mean()) if len(w) > 11 else 0.0
        vol_ratio_latest = (
            float(w["Volume"].iloc[-1]) / prior_10w_avg if prior_10w_avg > 0 else np.nan
        )

        res1 = detect_analysis1_classic(df, w, ema_40w, curr_close, a1_cfg)
        res2 = detect_analysis2_flat_base(df, w, ema_40w, curr_close, a2_cfg)

        in_a1 = res1["tier"] in (1, 2)
        in_a2 = res2["tier"] in (1, 2)

        if in_a1:
            a1_rows.append(
                {
                    "Tier": res1["tier"],
                    "Setup": res1["setup"],
                    "Symbol": row["Symbol"],
                    "Chart": row["Chart"],
                    "Screener": row["Screener"],
                    "Close": round(curr_close, 2),
                    "BO_Week": res1["bo_week"],
                    "BO_Day": res1["bo_day"],
                    "FT_Week": res1["ft_week"],
                    "Base_Ceiling": res1["ceiling"],
                    "BO_Close": res1["bo_close"],
                    "Base_Range_%": res1["base_range_pct"],
                    "Wks_Since_BO": res1["wks_since_bo"],
                    "Above_Base_%": res1["above_base_pct"],
                    "Vol_Ratio": res1["vol_ratio"],
                    "Current_RS": row["Current_RS"],
                    "RS_1M_Ago": row["RS_1M_Ago"],
                    "RS80_Days_60D": row["RS80_Days_60D"],
                    "Days_in_RS80": row["Days_in_RS80"],
                    "Entry_Date": row["Entry_Date"],
                    "Gain_Since_Entry_%": row["Gain_Since_Entry_%"],
                    "From_52W_High_%": round(from_52w_high, 1),
                    "Avg_Turnover_Cr": row["Avg_Turnover_Cr"],
                }
            )

        if in_a2:
            a2_rows.append(
                {
                    "Tier": res2["tier"],
                    "Setup": res2["setup"],
                    "Symbol": row["Symbol"],
                    "Chart": row["Chart"],
                    "Screener": row["Screener"],
                    "Close": round(curr_close, 2),
                    "BO_Week": res2["bo_week"],
                    "BO_Day": res2["bo_day"],
                    "FT_Week": res2["ft_week"],
                    "Base_Ceiling": res2["ceiling"],
                    "BO_Close": res2["bo_close"],
                    "Core_Band_%": res2["core_band_pct"],
                    "Pre_BO_4M_Drift_%": res2["drift_4m_pct"],
                    "EMA_Slope_%": res2["ema_slope_pct"],
                    "Wks_Below_EMA_%": res2["wks_below_ema_pct"],
                    "Wks_Since_BO": res2["wks_since_bo"],
                    "Above_Base_%": res2["above_base_pct"],
                    "Vol_Ratio": res2["vol_ratio"],
                    "Current_RS": row["Current_RS"],
                    "RS_1M_Ago": row["RS_1M_Ago"],
                    "RS80_Days_60D": row["RS80_Days_60D"],
                    "Days_in_RS80": row["Days_in_RS80"],
                    "Entry_Date": row["Entry_Date"],
                    "From_52W_High_%": round(from_52w_high, 1),
                    "Avg_Turnover_Cr": row["Avg_Turnover_Cr"],
                }
            )

        if in_a1 and in_a2:
            matched_in = "Both A1 & A2"
            match_rank = 1
        elif in_a2:
            matched_in = "Analysis 2 Only"
            match_rank = 2
        elif in_a1:
            matched_in = "Analysis 1 Only"
            match_rank = 3
        else:
            matched_in = "Trend Only (Tier 3)"
            match_rank = 4

        fresh_rows.append(
            {
                "Match_Rank": match_rank,
                "Matched_In": matched_in,
                "Symbol": row["Symbol"],
                "Chart": row["Chart"],
                "Screener": row["Screener"],
                "Close": round(curr_close, 2),
                "A1_Tier": f"T{res1['tier']}" if in_a1 else "—",
                "A1_BO_Day": res1["bo_day"] if in_a1 else "—",
                "A2_Tier": f"T{res2['tier']}" if in_a2 else "—",
                "A2_BO_Day": res2["bo_day"] if in_a2 else "—",
                "Current_RS": row["Current_RS"],
                "RS_1M_Ago": row["RS_1M_Ago"],
                "RS80_Days_60D": row["RS80_Days_60D"],
                "Days_in_RS80": row["Days_in_RS80"],
                "Entry_Date": row["Entry_Date"],
                "Vol_Ratio": round(vol_ratio_latest, 2) if pd.notna(vol_ratio_latest) else np.nan,
                "From_52W_High_%": round(from_52w_high, 1),
                "Avg_Turnover_Cr": row["Avg_Turnover_Cr"],
            }
        )

    a1_df = pd.DataFrame(a1_rows)
    if not a1_df.empty:
        a1_df = a1_df.sort_values(
            by=["Tier", "Wks_Since_BO", "Days_in_RS80", "Current_RS"],
            ascending=[True, True, True, False],
            na_position="last",
        ).reset_index(drop=True)

    a2_df = pd.DataFrame(a2_rows)
    if not a2_df.empty:
        a2_df = a2_df.sort_values(
            by=["Tier", "Wks_Since_BO", "Core_Band_%", "Current_RS"],
            ascending=[True, True, True, False],
            na_position="last",
        ).reset_index(drop=True)

    fresh_df = pd.DataFrame(fresh_rows)
    if not fresh_df.empty:
        fresh_df = fresh_df.sort_values(
            by=["Match_Rank", "Days_in_RS80", "Current_RS"],
            ascending=[True, True, False],
            na_position="last",
        ).reset_index(drop=True)

    return a1_df, a2_df, fresh_df, full_rs_df.drop(columns=["Ticker"]), len(valid_cols)


# ==============================================================================
# AUTO-LOAD TODAY'S CACHE IF PRESENT
# ==============================================================================
if "scanner_data" not in st.session_state:
    cached = load_today_cache()
    if cached is not None:
        st.session_state["scanner_data"] = cached


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Scanner Controls")

    st.subheader("1. Data Fetch (Shared Cache)")
    universe_choice = st.radio(
        "Stock Universe",
        options=["Full NSE Liquid (Auto-fallback Nifty 500)", "Nifty 500 (Faster ~45 sec)"],
        index=0,
        help="Full NSE scans all ~2,500 NSE EQ stocks via Bhavcopy and filters out illiquid names first.",
    )
    min_turnover_cr = st.number_input(
        "Min 20-Day Avg Turnover (₹ Cr)",
        min_value=1.0,
        max_value=500.0,
        value=5.0,
        step=1.0,
    )

    with st.expander("Optional: Upload Custom Symbol CSV"):
        uploaded_file = st.file_uploader(
            "CSV with a 'Symbol' column",
            type=["csv"],
            help="Use this only if you want to scan your own watchlist or if NSE blocks downloads.",
        )

    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        fetch_clicked = st.button("🔄 Fetch Market Data", type="primary", width="stretch")
    with col_btn2:
        clear_clicked = st.button("🗑️ Clear", help="Clear today's cached data", width="stretch")

    if clear_clicked:
        clear_all_caches()
        st.rerun()

    st.divider()
    st.subheader("2. Shared Momentum Filters")

    exclude_etfs = st.checkbox("Exclude ETFs (Equities Only)", value=True)
    rs_cutoff = st.slider("RS Percentile Cutoff", 75, 95, 80, step=1)
    max_days_in_rs = st.slider(
        "Freshness Window (Trading Days)",
        min_value=5,
        max_value=60,
        value=25,
        step=1,
        help="22–25 trading days ≈ 1 calendar month.",
    )
    max_dist_52w_high = st.slider(
        "Max Distance from 52W High (%)",
        min_value=-40,
        max_value=0,
        value=-20,
        step=1,
    )
    require_above_40w_ema = st.checkbox("Require Price > 40-Week EMA", value=True)

    st.divider()
    st.subheader("3. Analysis-Specific Rules")

    with st.expander("📊 Analysis 1: Classic 1Y Base", expanded=False):
        a1_base_weeks = st.slider("Base Window (Weeks)", 26, 60, 44, step=2, key="a1_bw")
        a1_max_base_range = st.slider(
            "Max 1Y Base Height (%)", 25, 80, 50, step=5, key="a1_rng"
        )
        a1_max_dist_ema = st.slider(
            "Max Dist from 40W EMA Before BO (%)", 5, 35, 18, step=1, key="a1_ema"
        )
        a1_max_wks_bo = st.slider("Breakout Within (Weeks)", 1, 8, 4, step=1, key="a1_wks")
        a1_max_ext = st.slider(
            "Max % Extended Above Base", 5, 45, 25, step=5, key="a1_ext"
        )
        a1_min_vol = st.slider(
            "Min Vol Ratio (vs 10W Avg)", 0.8, 3.0, 1.2, step=0.1, key="a1_vol"
        )

    with st.expander("🎯 Analysis 2: Strict Flat Base", expanded=True):
        a2_max_core_band = st.slider(
            "Max Core 1Y Band (P10–P90 %)",
            10,
            50,
            30,
            step=2,
            key="a2_core",
            help="Middle 80% of 1Y closes—stays tight even if there was a brief 2-week shakeout dip.",
        )
        a2_max_4m_drift = st.slider(
            "Max Pre-BO 4-Month Drift (%)",
            2,
            20,
            8,
            step=1,
            key="a2_drift",
            help="Rejects stocks already up 10–15% in the 4 months before breaking out.",
        )
        a2_max_ema_slope = st.slider(
            "Max 40W EMA Slope Over 26W (%)",
            3,
            20,
            10,
            step=1,
            key="a2_slope",
            help="Ensures the 40-week EMA was genuinely flat (Stage 1).",
        )
        a2_min_wks_below = st.slider(
            "Min % of Base Weeks ≤ 40W EMA",
            0,
            60,
            25,
            step=5,
            key="a2_below",
        )
        a2_base_weeks = st.slider("Base Window (Weeks)", 26, 60, 44, step=2, key="a2_bw")
        a2_ceiling_mode = st.radio(
            "Base Ceiling Definition",
            options=["95th Percentile (ignores 1-week spike)", "Strict 100% Max Weekly Close"],
            index=0,
            key="a2_ceil",
        )
        a2_ceiling_q = 0.95 if "95th" in a2_ceiling_mode else 1.0
        a2_max_wks_bo = st.slider("Breakout Within (Weeks)", 1, 8, 4, step=1, key="a2_wks")
        a2_max_ext = st.slider(
            "Max % Extended Above Base", 5, 45, 25, step=5, key="a2_ext"
        )
        a2_min_vol = st.slider(
            "Min Vol Ratio (vs 20W Median)", 1.0, 4.0, 1.5, step=0.1, key="a2_vol"
        )


# ==============================================================================
# HANDLE FETCH ACTION
# ==============================================================================
uploaded_symbols = None
if uploaded_file is not None:
    try:
        udf = pd.read_csv(uploaded_file)
        sym_col = next((c for c in udf.columns if c.strip().lower() == "symbol"), None)
        if sym_col:
            uploaded_symbols = (
                udf[sym_col].dropna().astype(str).str.strip().unique().tolist()
            )
        else:
            st.sidebar.error("Uploaded CSV must contain a 'Symbol' column.")
    except Exception as exc:
        st.sidebar.error(f"Could not read CSV: {exc}")

st.title("📈 RS 80+ Dual-Analysis Breakout Scanner")
st.caption(
    "One data fetch, two side-by-side breakout engines — **Analysis 1 (Classic 1Y Base)** and "
    "**Analysis 2 (Strict Flat Stage 1 Base)** — with exact Weekly & Daily breakout dates and 1-click TradingView + Screener links."
)

if fetch_clicked:
    try:
        payload = run_market_data_fetch(
            universe_choice=universe_choice,
            fetch_turnover_floor=float(min_turnover_cr),
            uploaded_symbols=uploaded_symbols,
        )
        st.session_state["scanner_data"] = payload
    except Exception as exc:
        st.error(f"Data fetch failed: {exc}")


# ==============================================================================
# MAIN DASHBOARD DISPLAY
# ==============================================================================
data = st.session_state.get("scanner_data")

if data is None:
    st.info(
        "👈 Click **Fetch Market Data** in the sidebar to run your first scan (~1–2 minutes). "
        "Today's data is cached automatically so both Analysis 1 and Analysis 2 recalculate in under 1 second."
    )
    st.markdown(
        """
        **Inside This Dual-Analysis Dashboard:**
        * **📊 Analysis 1 (Classic 1Y Base):** Your original 1-year base scanner (`Base ≤ 50%`, `EMA hug ≤ 18%`, `10W Avg Vol ≥ 1.2x`) — now upgraded with exact **BO Week (Mon)**, **BO Day (Exact)**, **FT Week (Mon)**, and **Screener ↗** links.
        * **🎯 Analysis 2 (Strict Flat Stage 1 Base):** Shakeout-proof flat-base engine (`Core Band P10–P90 ≤ 30%`, `Pre-BO 4M Drift ≤ 8%`, `Flat 40W EMA Slope ≤ 10%`, `≥ 25% weeks ≤ 40W EMA`, `20W Median Vol ≥ 1.5x`) calibrated to catch the Aarti Drugs (Apr '20) archetype while dropping grinding Stage 2 uptrends.
        * **⚡ All Fresh RS 80+ (A1 vs A2):** Side-by-side comparison showing which stocks matched **Both**, **Analysis 1 Only**, or **Analysis 2 Only**.
        """
    )
    st.stop()

if float(min_turnover_cr) < float(data.get("fetch_turnover_floor", 0)):
    st.warning(
        f"Cached data was fetched with a ₹{data['fetch_turnover_floor']:.1f} Cr floor. "
        f"Click **Fetch Market Data** again if you want to pull stocks down to ₹{min_turnover_cr:.1f} Cr."
    )

st.markdown(
    f"<div class='small-muted'>🕒 <b>Last Data Refresh:</b> {data['fetched_at']} &nbsp;|&nbsp; "
    f"🌐 <b>Universe:</b> {data['universe_note']}</div>",
    unsafe_allow_html=True,
)
st.write("")

a1_cfg = {
    "base_weeks": int(a1_base_weeks),
    "max_base_range_pct": float(a1_max_base_range),
    "max_dist_40w_at_base": float(a1_max_dist_ema),
    "max_weeks_since_bo": int(a1_max_wks_bo),
    "max_extended_above_base": float(a1_max_ext),
    "min_bo_vol_ratio": float(a1_min_vol),
}

a2_cfg = {
    "base_weeks": int(a2_base_weeks),
    "max_core_band_pct": float(a2_max_core_band),
    "max_4m_drift_pct": float(a2_max_4m_drift),
    "max_ema_slope_pct": float(a2_max_ema_slope),
    "min_pct_weeks_below_ema": float(a2_min_wks_below),
    "ceiling_quantile": float(a2_ceiling_q),
    "max_weeks_since_bo": int(a2_max_wks_bo),
    "max_extended_above_base": float(a2_max_ext),
    "min_bo_vol_ratio": float(a2_min_vol),
}

a1_df, a2_df, fresh_df, full_rs_df, liquid_count = compute_dual_analysis(
    data=data,
    min_turnover_cr=float(min_turnover_cr),
    rs_cutoff=float(rs_cutoff),
    max_days_in_rs=int(max_days_in_rs),
    exclude_etfs=bool(exclude_etfs),
    max_dist_52w_high=float(max_dist_52w_high),
    require_above_40w_ema=bool(require_above_40w_ema),
    a1_cfg=a1_cfg,
    a2_cfg=a2_cfg,
)

overlap_count = (
    int(len(set(a1_df["Symbol"]).intersection(set(a2_df["Symbol"]))))
    if (not a1_df.empty and not a2_df.empty)
    else 0
)

# Top KPI Cards
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Liquid Stocks Ranked", f"{liquid_count:,}")
k2.metric(f"Total RS {rs_cutoff}+ Stocks", f"{len(full_rs_df):,}")
k3.metric("Analysis 1 (Classic 1Y)", f"{len(a1_df):,}")
k4.metric("Analysis 2 (Strict Flat)", f"{len(a2_df):,}")
k5.metric("Overlap (In Both)", f"{overlap_count:,}")

st.write("")

COLUMN_CONFIG = {
    "Chart": st.column_config.LinkColumn("Chart", display_text="Open TV ↗"),
    "Screener": st.column_config.LinkColumn("Fundamentals", display_text="Screener ↗"),
    "Close": st.column_config.NumberColumn("Close (₹)", format="₹%.2f"),
    "BO_Week": st.column_config.TextColumn("BO Week (Mon)"),
    "BO_Day": st.column_config.TextColumn("BO Day (Exact)"),
    "FT_Week": st.column_config.TextColumn("FT Week (Mon)"),
    "A1_BO_Day": st.column_config.TextColumn("A1 BO Day"),
    "A2_BO_Day": st.column_config.TextColumn("A2 BO Day"),
    "Base_Ceiling": st.column_config.NumberColumn("Base Ceiling (₹)", format="₹%.2f"),
    "BO_Close": st.column_config.NumberColumn("BO Close (₹)", format="₹%.2f"),
    "Base_Range_%": st.column_config.NumberColumn("1Y Base %", format="%.1f%%"),
    "Core_Band_%": st.column_config.NumberColumn("Core Band %", format="%.1f%%"),
    "Pre_BO_4M_Drift_%": st.column_config.NumberColumn("Pre-BO 4M Drift", format="%.1f%%"),
    "EMA_Slope_%": st.column_config.NumberColumn("40W EMA Slope", format="%.1f%%"),
    "Wks_Below_EMA_%": st.column_config.NumberColumn("Wks ≤ 40W EMA", format="%.0f%%"),
    "Above_Base_%": st.column_config.NumberColumn("Above Base", format="%.1f%%"),
    "Vol_Ratio": st.column_config.NumberColumn("Vol Ratio", format="%.2fx"),
    "Current_RS": st.column_config.NumberColumn("RS Score", format="%.1f"),
    "RS_1M_Ago": st.column_config.NumberColumn("RS 1M Ago", format="%.1f"),
    "RS80_Days_60D": st.column_config.NumberColumn("RS80 / 60D", format="%d"),
    "Entry_Price": st.column_config.NumberColumn("Entry (₹)", format="₹%.2f"),
    "3M_Return_%": st.column_config.NumberColumn("3M Ret %", format="%.1f%%"),
    "Gain_Since_Entry_%": st.column_config.NumberColumn("Gain Since Entry", format="%.1f%%"),
    "From_52W_High_%": st.column_config.NumberColumn("From 52W High", format="%.1f%%"),
    "Avg_Turnover_Cr": st.column_config.NumberColumn("Turnover (Cr)", format="₹%.1f"),
}


def render_tab_content(
    df: pd.DataFrame,
    csv_name: str,
    empty_msg: str,
    btn_key: str,
    drop_cols: list | None = None,
):
    if df.empty:
        st.info(empty_msg)
        return

    display_df = df.drop(columns=drop_cols or [], errors="ignore")
    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config=COLUMN_CONFIG,
    )

    tv_str = ",".join(to_tv_symbol(s) for s in df["Symbol"].tolist())
    c_left, c_right = st.columns([3, 1])
    with c_left:
        st.markdown("**TradingView Watchlist Import** *(click copy icon on right → paste into TV watchlist)*")
        st.code(tv_str, language=None)
    with c_right:
        st.markdown("**Export Table**")
        csv_bytes = (
            display_df.drop(columns=["Chart", "Screener"], errors="ignore")
            .to_csv(index=False)
            .encode("utf-8")
        )
        st.download_button(
            label="⬇️ Download CSV",
            data=csv_bytes,
            file_name=csv_name,
            mime="text/csv",
            width="stretch",
            key=btn_key,
        )


tab1, tab2, tab3, tab4 = st.tabs(
    [
        f"📊 Analysis 1: Classic 1Y Base ({len(a1_df)})",
        f"🎯 Analysis 2: Strict Flat Base ({len(a2_df)})",
        f"⚡ All Fresh RS {rs_cutoff}+ (A1 vs A2) ({len(fresh_df)})",
        f"📋 Full RS {rs_cutoff}+ Universe ({len(full_rs_df)})",
    ]
)

with tab1:
    st.caption(
        "**Analysis 1 (Original 1Y Base Engine):** Broad 1-year base breakout rules (`Base ≤ 50%`, `EMA hug ≤ 18%`, `10W Avg Vol ≥ 1.2x`), "
        "upgraded with exact **BO Week (Mon)**, **BO Day (Exact)**, **FT Week (Mon)**, and **Screener ↗** links."
    )
    render_tab_content(
        a1_df,
        csv_name=f"RS{rs_cutoff}_Analysis1_Classic_1Y_BO_{get_today_ist_str()}.csv",
        empty_msg=(
            "No stocks matched Analysis 1 criteria right now. "
            "Expand 'Analysis 1: Classic 1Y Base' in the sidebar to relax thresholds."
        ),
        btn_key="dl_a1",
        drop_cols=["Tier"],
    )

with tab2:
    st.caption(
        "**Analysis 2 (Strict Flat Stage 1 Base — Aarti Drugs Archetype):** Shakeout-proof `Core Band (P10–P90 ≤ 30%)`, "
        "`Pre-BO 4M Drift ≤ 8%`, `Flat 40W EMA Slope ≤ ±10%`, `≥ 25% weeks ≤ 40W EMA`, and `20W Median Vol ≥ 1.5x`."
    )
    render_tab_content(
        a2_df,
        csv_name=f"RS{rs_cutoff}_Analysis2_Strict_Flat_BO_{get_today_ist_str()}.csv",
        empty_msg=(
            "No stocks matched Analysis 2 strict flat-base criteria right now. "
            "Try loosening 'Max Core 1Y Band' (30% → 38%) or 'Max Pre-BO 4-Month Drift' (8% → 12%) under Analysis 2 Controls."
        ),
        btn_key="dl_a2",
        drop_cols=["Tier"],
    )

with tab3:
    st.caption(
        f"All fresh RS {rs_cutoff}+ stocks (entered within {max_days_in_rs} trading days) passing 40W EMA and 52W High gates — "
        "showing side-by-side whether each stock qualified in **Both**, **Analysis 1 Only**, **Analysis 2 Only**, or **Trend Only**."
    )
    render_tab_content(
        fresh_df,
        csv_name=f"RS{rs_cutoff}_Fresh_Comparison_A1_vs_A2_{get_today_ist_str()}.csv",
        empty_msg="No fresh setups passed your current shared momentum & trend filters.",
        btn_key="dl_fresh",
        drop_cols=["Match_Rank"],
    )

with tab4:
    st.caption(
        f"Complete list of all liquid stocks currently at RS ≥ {rs_cutoff}, regardless of how long they have been in the zone."
    )
    render_tab_content(
        full_rs_df,
        csv_name=f"RS{rs_cutoff}_Full_Universe_{get_today_ist_str()}.csv",
        empty_msg=f"No stocks found at RS ≥ {rs_cutoff}.",
        btn_key="dl_full",
        drop_cols=[],
    )
