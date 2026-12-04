import io
import os
import pickle
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

# ==============================================================================
# PAGE CONFIG & CLEAN STYLING
# ==============================================================================
st.set_page_config(
    page_title="RS 80+ & 1Y Base Breakout Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 14px 16px;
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
# HELPERS: CACHING, TRADINGVIEW FORMATTING, SAFE YFINANCE EXTRACTION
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
                        # Overseas cloud IP likely blocked by NSE; fail fast to fallback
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
                    # Exclude dummy/placeholder rows if any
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
# FULL MARKET DATA FETCH PIPELINE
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

    # --- STEP 0: UNIVERSE & LIQUIDITY FILTER ---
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

    # --- STAGE 1: 8-MONTH ADJUSTED CLOSE DOWNLOAD ---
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

        # Compute 20-day avg turnover in ₹ Crores directly from Yahoo Finance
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

    # Precompute 3-month returns & RS history to identify Stage 3 download targets
    ret_3m = close_8m.pct_change(periods=63, fill_method=None).dropna(how="all") * 100
    if ret_3m.empty:
        progress_bar.empty()
        raise RuntimeError("Not enough historical trading days returned to compute 3-month returns.")

    rs_history = ret_3m.rank(axis=1, pct=True) * 100
    latest_rs = rs_history.iloc[-1].dropna()

    # Fetch 2-year OHLCV for all stocks currently at RS >= 75 so slider tweaks (75..95 & freshness) stay instant
    s3_tickers = latest_rs[latest_rs >= 75].index.tolist()

    ohlcv_2y = download_ohlcv_dict(
        s3_tickers,
        period="2y",
        batch_size=50,
        pause=1.5,
        progress_cb=lambda p, m: update_progress(0.75 + p * 0.24, m),
    )

    update_progress(1.0, "Scan complete! Building dashboard...")
    time.sleep(0.3)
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
# INSTANT IN-MEMORY FILTERING & 1-YEAR BASE BREAKOUT ENGINE (< 1 SECOND)
# ==============================================================================
def compute_scanner_results(
    data: dict,
    min_turnover_cr: float,
    rs_cutoff: float,
    max_days_in_rs: int,
    base_weeks: int,
    max_base_range_pct: float,
    max_dist_40w_at_base: float,
    max_weeks_since_bo: int,
    max_extended_above_base: float,
    min_bo_vol_ratio: float,
    max_dist_52w_high: float,
    require_above_40w_ema: bool,
):
    close_8m_full = data["close_8m"]
    turnover_map = data["turnover_map"]
    ohlcv_2y = data["ohlcv_2y"]

    # Apply sidebar liquidity threshold dynamically (works instantaneously for any >= fetch floor)
    valid_cols = [
        col
        for col in close_8m_full.columns
        if turnover_map.get(col.replace(".NS", ""), 0.0) >= min_turnover_cr
    ]
    if len(valid_cols) < 5:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), len(valid_cols)

    close_8m = close_8m_full[valid_cols]

    # Stage 1: Cross-sectional 3-month (63 trading days) RS ranking
    ret_3m = close_8m.pct_change(periods=63, fill_method=None).dropna(how="all") * 100
    if ret_3m.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), len(valid_cols)

    rs_history = ret_3m.rank(axis=1, pct=True) * 100
    latest_rs = rs_history.iloc[-1].dropna()
    rs_zone_tickers = latest_rs[latest_rs >= rs_cutoff].index.tolist()

    # Stage 2: Exact Entry Date, Streak Length & Post-Entry Gain
    stage2_rows = []
    for sym in rs_zone_tickers:
        series = rs_history[sym].dropna()
        below_dates = series[series < rs_cutoff].index
        curr_price = float(close_8m[sym].dropna().iloc[-1])
        rs_1m_ago = float(series.iloc[-23]) if len(series) >= 23 else float(series.iloc[0])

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
                "Close": round(curr_price, 2),
                "Current_RS": round(float(latest_rs[sym]), 2),
                "RS_1M_Ago": round(rs_1m_ago, 1),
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
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), len(valid_cols)

    full_rs_df = full_rs_df.sort_values(
        by=["Days_in_RS80", "Current_RS"], ascending=[True, False]
    ).reset_index(drop=True)

    fresh_candidates = full_rs_df[full_rs_df["Days_in_RS80"] <= max_days_in_rs].copy()

    # Stage 3: 1-Year Consolidation Breakout + Follow-Through & Trend Filters
    stage3_rows = []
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

        prior_10w_avg = float(w["Volume"].iloc[-11:-1].mean()) if len(w) > 11 else 0.0
        vol_ratio_latest = (
            float(w["Volume"].iloc[-1]) / prior_10w_avg if prior_10w_avg > 0 else np.nan
        )

        # 1-Year Base Breakout + Follow-Through Detection
        setup_tier = 3
        setup_label = "TIER 3: Fresh RS 80+ Uptrend"
        base_range_pct = np.nan
        weeks_since_bo = np.nan
        above_base_pct = np.nan
        bo_vol_ratio = np.nan

        if len(w) >= base_weeks + max_weeks_since_bo + 2:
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

                # Hugging the 40-Week EMA just before breakout
                ema_at_base_end = float(ema_40w.iloc[i - 1])
                if ema_at_base_end <= 0:
                    continue
                dist_ema_pct = abs((float(w["Close"].iloc[i - 1]) / ema_at_base_end) - 1.0) * 100.0
                if dist_ema_pct > max_dist_40w_at_base:
                    continue

                # Clean green weekly breakout candle closing in upper half & above base ceiling
                bo = w.iloc[i]
                candle_rng = float(bo["High"] - bo["Low"])
                close_pos = (
                    (float(bo["Close"] - bo["Low"]) / candle_rng) if candle_rng > 0 else 1.0
                )
                is_bo_candle = (
                    (float(bo["Close"]) > float(bo["Open"]))
                    and (float(bo["Close"]) > base_high_c)
                    and (float(bo["Close"]) > float(ema_40w.iloc[i]))
                    and (close_pos >= 0.50)
                )
                if not is_bo_candle:
                    continue

                # Holding above base ceiling and not yet overextended
                ext_pct = ((curr_close / base_high_c) - 1.0) * 100.0
                if ext_pct <= 0.0 or ext_pct > max_extended_above_base:
                    continue

                # Volume expansion on breakout or follow-through week
                pre_vol_avg = float(w["Volume"].iloc[max(0, i - 10) : i].mean())
                post_max_vol = float(w["Volume"].iloc[i:].max())
                v_ratio = (post_max_vol / pre_vol_avg) if pre_vol_avg > 0 else 1.0

                # Follow-Through Confirmation: green weekly candle after BO closing higher
                has_follow_through = False
                if i < len(w) - 1:
                    after_bo = w.iloc[i + 1 :]
                    ft_candles = after_bo[
                        (after_bo["Close"] > after_bo["Open"])
                        & (after_bo["Close"] > float(bo["Close"]))
                    ]
                    if len(ft_candles) > 0 and curr_close >= float(bo["Close"]) * 0.98:
                        has_follow_through = True

                base_range_pct = round(rng_pct, 1)
                weeks_since_bo = int((len(w) - 1) - i)
                above_base_pct = round(ext_pct, 1)
                bo_vol_ratio = round(v_ratio, 2)

                if has_follow_through and v_ratio >= min_bo_vol_ratio:
                    setup_tier = 1
                    setup_label = "TIER 1: 1Y Base BO + Follow-Through"
                else:
                    setup_tier = 2
                    setup_label = "TIER 2: 1Y Base BO (Watch FT/Vol)"
                break

        # Apply Stage 3 Trend & High Proximity Filters
        passes_ema = above_40w if require_above_40w_ema else True
        passes_52w = from_52w_high >= max_dist_52w_high

        if passes_ema and passes_52w:
            stage3_rows.append(
                {
                    "Tier": setup_tier,
                    "Setup": setup_label,
                    "Symbol": row["Symbol"],
                    "Chart": row["Chart"],
                    "Close": round(curr_close, 2),
                    "Current_RS": row["Current_RS"],
                    "RS_1M_Ago": row["RS_1M_Ago"],
                    "Days_in_RS80": row["Days_in_RS80"],
                    "Entry_Date": row["Entry_Date"],
                    "Gain_Since_Entry_%": row["Gain_Since_Entry_%"],
                    "Base_Range_%": base_range_pct,
                    "Wks_Since_BO": weeks_since_bo,
                    "Above_Base_%": above_base_pct,
                    "Vol_Ratio": (
                        bo_vol_ratio
                        if pd.notna(bo_vol_ratio)
                        else (round(vol_ratio_latest, 2) if pd.notna(vol_ratio_latest) else np.nan)
                    ),
                    "From_52W_High_%": round(from_52w_high, 1),
                    "Above_40W_EMA": above_40w,
                    "Avg_Turnover_Cr": row["Avg_Turnover_Cr"],
                }
            )

    actionable_df = pd.DataFrame(stage3_rows)
    if actionable_df.empty:
        priority_df = pd.DataFrame()
    else:
        actionable_df = actionable_df.sort_values(
            by=["Tier", "Wks_Since_BO", "Days_in_RS80", "Current_RS"],
            ascending=[True, True, True, False],
            na_position="last",
        ).reset_index(drop=True)
        priority_df = actionable_df[actionable_df["Tier"].isin([1, 2])].reset_index(drop=True)

    return priority_df, actionable_df, full_rs_df.drop(columns=["Ticker"]), len(valid_cols)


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

    st.subheader("1. Data Fetch (Step 0 & Stage 1)")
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
        fetch_clicked = st.button("🔄 Fetch Market Data", type="primary", use_container_width=True)
    with col_btn2:
        clear_clicked = st.button("🗑️ Clear", help="Clear today's cached data", use_container_width=True)

    if clear_clicked:
        clear_all_caches()
        st.rerun()

    st.divider()
    st.subheader("2. Instant Filters (Recalculates < 1s)")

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
    st.subheader("3. 1-Year Base Breakout Rules")
    base_weeks = st.slider("Consolidation Base Length (Weeks)", 26, 60, 44, step=2)
    max_base_range_pct = st.slider(
        "Max 1Y Base Height (%)",
        min_value=25,
        max_value=80,
        value=50,
        step=5,
        help="Tighter % = flatter sideways consolidation.",
    )
    max_dist_40w_at_base = st.slider(
        "Max Distance from 40W EMA Before BO (%)",
        min_value=5,
        max_value=35,
        value=18,
        step=1,
    )
    max_weeks_since_bo = st.slider("Breakout Happened Within (Weeks)", 1, 8, 4, step=1)
    max_extended_above_base = st.slider(
        "Max % Extended Above Base Ceiling",
        min_value=5,
        max_value=45,
        value=25,
        step=5,
    )
    min_bo_vol_ratio = st.slider(
        "Min Breakout/FT Volume Ratio (vs 10W Avg)",
        min_value=0.8,
        max_value=3.0,
        value=1.2,
        step=0.1,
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

st.title("📈 3-Month RS 80+ & 1-Year Base Breakout Scanner")
st.caption(
    "Cross-sectional 3-month Relative Strength ranking with entry-date tracking, "
    "40-week EMA trend alignment, and 1-year consolidation breakout + follow-through detection."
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
        "Today's data is cached automatically so tweaking any slider afterwards recalculates in under 1 second."
    )
    st.markdown(
        """
        **How the 4-Stage Pipeline Works:**
        1. **Step 0 — Liquidity Filter:** Removes illiquid NSE stocks below your ₹ Crore turnover floor before ranking.
        2. **Stage 1 — 3-Month RS 80+ Cut:** Ranks all liquid stocks by 63-trading-day returns and isolates the top 20% (RS ≥ 80).
        3. **Stage 2 — Freshness & Entry Date:** Tracks the exact date each stock entered RS 80+ and its gain since entry.
        4. **Stage 3 — 1-Year Base Breakout + Follow-Through:** Flags stocks breaking out of a flat ~1-year base hugging the 40-week EMA with follow-through confirmation and volume expansion.
        """
    )
    st.stop()

# Warn subtly if user lowered turnover below what was fetched in cache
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

priority_df, actionable_df, full_rs_df, liquid_count = compute_scanner_results(
    data=data,
    min_turnover_cr=float(min_turnover_cr),
    rs_cutoff=float(rs_cutoff),
    max_days_in_rs=int(max_days_in_rs),
    base_weeks=int(base_weeks),
    max_base_range_pct=float(max_base_range_pct),
    max_dist_40w_at_base=float(max_dist_40w_at_base),
    max_weeks_since_bo=int(max_weeks_since_bo),
    max_extended_above_base=float(max_extended_above_base),
    min_bo_vol_ratio=float(min_bo_vol_ratio),
    max_dist_52w_high=float(max_dist_52w_high),
    require_above_40w_ema=bool(require_above_40w_ema),
)

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric("Liquid Stocks Ranked", f"{liquid_count:,}")
k2.metric(f"Total RS {rs_cutoff}+ Stocks", f"{len(full_rs_df):,}")
k3.metric("Tier 1 & 2 Base Breakouts", f"{len(priority_df):,}")
k4.metric("All Fresh Actionable Setups", f"{len(actionable_df):,}")

st.write("")

# Reusable Table + TradingView Export Renderer
COLUMN_CONFIG = {
    "Chart": st.column_config.LinkColumn("Chart", display_text="Open TV ↗"),
    "Close": st.column_config.NumberColumn("Close (₹)", format="₹%.2f"),
    "Entry_Price": st.column_config.NumberColumn("Entry (₹)", format="₹%.2f"),
    "Current_RS": st.column_config.NumberColumn("RS Score", format="%.1f"),
    "RS_1M_Ago": st.column_config.NumberColumn("RS 1M Ago", format="%.1f"),
    "3M_Return_%": st.column_config.NumberColumn("3M Ret %", format="%.1f%%"),
    "Gain_Since_Entry_%": st.column_config.NumberColumn("Gain Since Entry", format="%.1f%%"),
    "Base_Range_%": st.column_config.NumberColumn("1Y Base Height", format="%.1f%%"),
    "Above_Base_%": st.column_config.NumberColumn("Above Base", format="%.1f%%"),
    "From_52W_High_%": st.column_config.NumberColumn("From 52W High", format="%.1f%%"),
    "Vol_Ratio": st.column_config.NumberColumn("Vol Ratio", format="%.2fx"),
    "Avg_Turnover_Cr": st.column_config.NumberColumn("Turnover (Cr)", format="₹%.1f"),
}


def render_tab_content(df: pd.DataFrame, csv_name: str, empty_msg: str, drop_tier_col: bool = True):
    if df.empty:
        st.info(empty_msg)
        return

    display_df = df.drop(columns=["Tier"], errors="ignore") if drop_tier_col else df
    st.dataframe(
        display_df,
        use_container_width=True,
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
        csv_bytes = display_df.drop(columns=["Chart"], errors="ignore").to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download CSV",
            data=csv_bytes,
            file_name=csv_name,
            mime="text/csv",
            use_container_width=True,
        )


tab1, tab2, tab3 = st.tabs(
    [
        f"🎯 Priority: 1Y Base Breakouts ({len(priority_df)})",
        f"⚡ All Fresh RS {rs_cutoff}+ Setups ({len(actionable_df)})",
        f"📋 Full RS {rs_cutoff}+ Universe ({len(full_rs_df)})",
    ]
)

with tab1:
    st.caption(
        "**TIER 1:** Broke out of a flat ~1-year consolidation hugging the 40W EMA + printed a green follow-through week with volume. "
        "**TIER 2:** Clean 1-year base breakout awaiting follow-through or volume confirmation."
    )
    render_tab_content(
        priority_df,
        csv_name=f"RS{rs_cutoff}_1Y_Base_Breakouts_{get_today_ist_str()}.csv",
        empty_msg=(
            "No stocks matched the strict 1-Year Base Breakout criteria right now. "
            "Try widening 'Max 1Y Base Height (%)' to 60% or 'Consolidation Base Length' to 36 weeks in the sidebar."
        ),
    )

with tab2:
    st.caption(
        f"All fresh RS {rs_cutoff}+ stocks (entered within {max_days_in_rs} trading days) passing your 40W EMA and 52-week high filters."
    )
    render_tab_content(
        actionable_df,
        csv_name=f"RS{rs_cutoff}_Fresh_Actionable_{get_today_ist_str()}.csv",
        empty_msg="No fresh setups passed your current Stage 3 filters. Try relaxing the freshness window or 52W high filter.",
    )

with tab3:
    st.caption(
        f"Complete list of all liquid stocks currently at RS ≥ {rs_cutoff}, regardless of how long they have been in the zone."
    )
    render_tab_content(
        full_rs_df,
        csv_name=f"RS{rs_cutoff}_Full_Universe_{get_today_ist_str()}.csv",
        empty_msg=f"No stocks found at RS ≥ {rs_cutoff}.",
        drop_tier_col=False,
    )
