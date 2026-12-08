#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XAUUSD Signal Bot (SCALPING & SWING)
- Sumber data gratis berfailover: Yahoo Chart API langsung -> yfinance -> GC=F (terkalibrasi) -> Stooq (1d saja)
- Skor konfluensi 100 poin: struktur, MTF, momentum, order-flow proxy, Z-Score, ATR/TER, wick sweep
- State persisten SQLite, notifikasi Telegram + Discord opsional, perintah /check
- Backtest + grid search berpenalti drawdown/konsistensi, out-of-sample, grafik PNG
Semua angka yang dikirim dihitung runtime; tidak ada angka backtest yang di-hardcode.
"""

import io
import json
import math
import os
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================================
# KONFIGURASI TERPUSAT (XAUUSD) - sesuaikan nilai di sini saja
# ============================================================================
CONFIG: Dict[str, Any] = {
    "SYMBOL": "XAUUSD",
    "DB_PATH": "trading_signals.db",
    "AUDIT_LOG_PATH": "forensic_audit.log",
    "PLOT_PATH": "backtest_performance.png",

    # Kalibrasi GC=F (futures) -> kuotasi spot XAUUSD di MT5.
    # offset/multiplier dinamis dihitung runtime dari 20 close harian yang tumpang tindih;
    # nilai statis di bawah hanya dipakai bila data spot tidak tersedia untuk kalibrasi.
    "GC_F_CALIBRATION": {
        "static_offset_usd": 0.0,
        "static_multiplier": 1.0,
        "dynamic_window_bars": 20,
    },

    # Rantai sumber data gratis berfailover (urutan = prioritas).
    "DATA_SOURCES": [
        {"name": "yahoo_chart_spot", "kind": "yahoo_chart", "symbol": "XAUUSD=X"},
        {"name": "yahoo_chart_futures", "kind": "yahoo_chart", "symbol": "GC=F",
         "needs_calibration": True},
        {"name": "yf_spot", "kind": "yfinance", "symbol": "XAUUSD=X"},
        {"name": "stooq_daily", "kind": "stooq", "symbol": "xauusd", "max_timeframe": "1d"},
    ],

    # Spesifikasi timeframe: interval/period yfinance, toleransi stale, resample.
    "TIMEFRAME_SPEC": {
        "15m": {"yf_interval": "15m", "yf_period": "60d", "max_stale_bars": 4},
        "1h":  {"yf_interval": "1h",  "yf_period": "90d", "max_stale_bars": 4},
        "4h":  {"yf_interval": "1h",  "yf_period": "730d", "max_stale_bars": 8, "resample_from": "1h"},
        "1d":  {"yf_interval": "1d",  "yf_period": "2y",  "max_stale_bars": 4},
    },

    # Akun & risiko
    "ACCOUNT_BALANCE": 1000.0,        # USD
    "RISK_PER_TRADE_PCT": 1.0,        # % saldo per transaksi
    "CONTRACT_SIZE_OZ": 100.0,        # 1 lot standar XAUUSD = 100 oz
    "LOT_STEP": 0.01,
    "MIN_LOT": 0.01,
    "MAX_LOT": 5.0,

    # Realisme eksekusi
    "SPREAD_USD": 0.35,               # spread tipikal spot emas (USD/oz)
    "SLIPPAGE_USD": 0.10,

    # Zona entry valid (anti mengejar harga yang sudah lewat)
    "ENTRY_ZONE_ATR_MULT": 0.60,      # max jarak close dari level breakout
    "ENTRY_MAX_EXTENSION_ATR": 1.50,  # max jarak close dari EMA20

    # Z-Score
    "Z_OVEREXTENDED": 2.5,            # skor z penuh hanya sampai sini
    "Z_REJECT": 3.5,                  # di luar ini -> NO_SIGNAL

    # Guard operasional per mode
    "COOLDOWN_MINUTES": {"SCALPING": 45, "SWING": 240},
    "FLIP_FLOP": {
        "SCALPING": {"min_minutes": 90, "min_atr_move": 0.50},
        "SWING": {"min_minutes": 720, "min_atr_move": 0.75},
    },

    # Sesi likuiditas emas (UTC): SCALPING hanya London+NY; SWING 24 jam
    "SESSION_WINDOWS_UTC": {"SCALPING": [(7, 21)], "SWING": [(0, 24)]},

    # Parameter dua mode
    "MODE_CONFIG": {
        "SCALPING": {
            "label": "SCALP",
            "trade_tf": "15m", "htf_tf": "1h",
            "atr_period": 14, "sl_atr": 1.2, "tp_r": (1.0, 1.8, 3.0),
            "threshold": 70,
            "structure_lookback": 3, "event_window": 10,
            "z_window": 50, "er_window": 20, "ema_fast": 20, "ema_slow": 50,
            "trail": "BE @ TP1",
        },
        "SWING": {
            "label": "SWING",
            "trade_tf": "4h", "htf_tf": "1d",
            "atr_period": 14, "sl_atr": 2.0, "tp_r": (1.5, 3.0, 5.0),
            "threshold": 65,
            "structure_lookback": 3, "event_window": 10,
            "z_window": 50, "er_window": 20, "ema_fast": 20, "ema_slow": 50,
            "trail": "BE @ TP1",
        },
    },

    # Environment
    "TELEGRAM_BOT_TOKEN": os.environ.get("TELEGRAM_BOT_TOKEN", ""),
    "TELEGRAM_CHAT_ID": os.environ.get("TELEGRAM_CHAT_ID", ""),
    "DISCORD_WEBHOOK_URL": os.environ.get("DISCORD_WEBHOOK_URL", ""),
    "RUN_MODE": os.environ.get("MODE", "BOTH"),        # SCALPING / SWING / BOTH / NONE
    "RUN_BACKTEST": os.environ.get("BACKTEST", "false").lower() in ("1", "true", "yes"),
}

TF_MINUTES = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}
TF_RANK = {"15m": 1, "1h": 2, "4h": 3, "1d": 4}

AUDIT_BUFFER: List[str] = []


class DataUnavailable(Exception):
    """Semua sumber data gratis gagal / stale / kosong."""


# ============================================================================
# AUDIT FORENSIK
# ============================================================================
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def forensic_audit_log(event: str, **fields: Any) -> None:
    entry = {"ts": now_utc().isoformat(), "event": event}
    entry.update(fields)
    line = json.dumps(entry, default=str, ensure_ascii=False)
    AUDIT_BUFFER.append(line)
    try:
        with open(CONFIG["AUDIT_LOG_PATH"], "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


# ============================================================================
# PENGAMBILAN DATA + FAILOVER
# ============================================================================
_YAHOO_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")


def fetch_yahoo_chart(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """Chart API Yahoo langsung (tanpa yfinance), dengan User-Agent browser."""
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
        "Accept": "application/json,text/plain,*/*",
    }
    last_err: Optional[str] = None
    for host in _YAHOO_HOSTS:
        try:
            r = requests.get(
                f"{host}/v8/finance/chart/{symbol}",
                params={"interval": interval, "range": period,
                        "includePrePost": "false", "events": "div,splits"},
                headers=headers, timeout=20)
            r.raise_for_status()
            data = r.json()
            result = (data.get("chart") or {}).get("result") or []
            if not result:
                err = (data.get("chart") or {}).get("error")
                raise ValueError(f"chart kosong ({err})")
            res = result[0]
            ts = res.get("timestamp") or []
            q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
            if not ts or not q.get("close"):
                raise ValueError("chart: tidak ada bar data")
            vol = q.get("volume") or [0.0] * len(ts)
            df = pd.DataFrame(
                {"Open": q.get("open"), "High": q.get("high"), "Low": q.get("low"),
                 "Close": q.get("close"), "Volume": vol},
                index=pd.to_datetime(ts, unit="s", utc=True))
            return df
        except Exception as e:
            last_err = str(e)
    raise ValueError(f"yahoo_chart {symbol}: {last_err}")


def fetch_yfinance(symbol: str, interval: str, period: str) -> pd.DataFrame:
    df = yf.download(symbol, interval=interval, period=period,
                     progress=False, auto_adjust=True, threads=False)
    if df is None or df.empty:
        raise ValueError(f"yfinance {symbol} {interval}: kosong")
    return df


def fetch_stooq() -> pd.DataFrame:
    url = "https://stooq.com/q/d/l/?s=xauusd&i=d"
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    if "Close" not in r.text:
        raise ValueError("stooq: respons tidak valid")
    df = pd.read_csv(io.StringIO(r.text))
    if df.empty or "Close" not in df.columns:
        raise ValueError("stooq: kosong")
    df.index = pd.to_datetime(df["Date"], utc=True)
    return df.drop(columns=["Date"])


def clean_ohlcv(df: pd.DataFrame, source: str, max_age_minutes: float) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError(f"{source}: kosong")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    need = {"Open", "High", "Low", "Close"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"{source}: kolom OHLC tidak lengkap ({list(df.columns)})")
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna()
    df = df[np.isfinite(df[["Open", "High", "Low", "Close"]]).all(axis=1)]
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
    df = df[df["High"] >= df["Low"]]
    ret = df["Close"].pct_change().abs()
    df = df[ret.isna() | (ret < 0.10)]  # buang spike ekstrem (error feed)
    if df.empty:
        raise ValueError(f"{source}: kosong setelah pembersihan")
    if (now_utc() - df.index[-1]) > timedelta(minutes=max_age_minutes):
        raise ValueError(f"{source}: stale (last={df.index[-1].isoformat()})")
    return df


_GC_CAL: Dict[str, Any] = {"done": False, "offset": 0.0, "multiplier": 1.0, "method": "static"}


def gc_calibration() -> Tuple[float, float, str]:
    """Offset dinamis GC=F -> spot: median selisih close harian yang tumpang tindih."""
    if _GC_CAL["done"]:
        return _GC_CAL["offset"], _GC_CAL["multiplier"], _GC_CAL["method"]
    cal = CONFIG["GC_F_CALIBRATION"]
    off = float(cal["static_offset_usd"])
    mult = float(cal["static_multiplier"])
    method = "static"
    try:
        spot = clean_ohlcv(fetch_yfinance("XAUUSD=X", "1d", "1y"), "cal_spot", 60 * 24 * 5)
        gc = clean_ohlcv(fetch_yfinance("GC=F", "1d", "1y"), "cal_gc", 60 * 24 * 5)
        joined = pd.concat([spot["Close"].rename("spot"), gc["Close"].rename("gc")],
                           axis=1).dropna().tail(int(cal["dynamic_window_bars"]))
        if len(joined) >= 10:
            off = float((joined["spot"] - joined["gc"]).median())
            mult = 1.0
            method = f"dynamic(n={len(joined)})"
    except Exception as e:
        forensic_audit_log("CALIBRATION_FALLBACK_STATIC", error=str(e)[:150])
    _GC_CAL.update(done=True, offset=off, multiplier=mult, method=method)
    forensic_audit_log("CALIBRATION", method=method, offset=round(off, 3), multiplier=mult)
    return off, mult, method


def load_tf(tf: str) -> Tuple[pd.DataFrame, str]:
    spec = CONFIG["TIMEFRAME_SPEC"][tf]
    errors: List[str] = []
    for src in CONFIG["DATA_SOURCES"]:
        if src.get("max_timeframe") and TF_RANK[tf] > TF_RANK[src["max_timeframe"]]:
            continue
        try:
            if src["kind"] == "yahoo_chart":
                df = fetch_yahoo_chart(src["symbol"], spec["yf_interval"], spec["yf_period"])
                df = clean_ohlcv(df, src["name"], TF_MINUTES[tf] * spec["max_stale_bars"])
                if src.get("needs_calibration"):
                    off, mult, _ = gc_calibration()
                    df = df.copy()
                    df[["Open", "High", "Low", "Close"]] = \
                        df[["Open", "High", "Low", "Close"]] * mult + off
            elif src["kind"] == "yfinance":
                df = fetch_yfinance(src["symbol"], spec["yf_interval"], spec["yf_period"])
                df = clean_ohlcv(df, src["name"], TF_MINUTES[tf] * spec["max_stale_bars"])
                if src.get("needs_calibration"):
                    off, mult, _ = gc_calibration()
                    df = df.copy()
                    df[["Open", "High", "Low", "Close"]] = \
                        df[["Open", "High", "Low", "Close"]] * mult + off
            elif src["kind"] == "stooq":
                df = clean_ohlcv(fetch_stooq(), src["name"], TF_MINUTES["1d"] * 5)
            else:
                raise ValueError(f"sumber tidak dikenal: {src['kind']}")
            forensic_audit_log("DATA_SOURCE_OK", tf=tf, source=src["name"], bars=len(df))
            return df, src["name"]
        except Exception as e:
            errors.append(f"{src['name']}: {e}")
            forensic_audit_log("DATA_SOURCE_FAIL", tf=tf, source=src["name"], error=str(e)[:200])
    raise DataUnavailable(f"Semua sumber gagal untuk {tf}: " + " | ".join(errors))


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = df.resample(rule, label="left", closed="left").agg(agg).dropna()
    if out.empty:
        raise ValueError(f"resample {rule}: kosong")
    return out


def load_market_data_with_source(mode: str) -> Tuple[Dict[str, pd.DataFrame], str]:
    cfg = CONFIG["MODE_CONFIG"][mode]
    data: Dict[str, pd.DataFrame] = {}
    source = "unknown"
    for tf in dict.fromkeys([cfg["trade_tf"], cfg["htf_tf"]]):
        spec = CONFIG["TIMEFRAME_SPEC"][tf]
        base_tf = spec.get("resample_from", tf)
        df, src = load_tf(base_tf)
        if spec.get("resample_from"):
            df = resample_ohlcv(df, tf)
        data[tf] = df
        if tf == cfg["trade_tf"]:
            source = f"{src}:{tf}"
    return data, source


# ============================================================================
# INDIKATOR & STRUKTUR PASAR
# ============================================================================
def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def atr_wilder(df: pd.DataFrame, period: int) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def rolling_zscore(s: pd.Series, window: int) -> pd.Series:
    m = s.rolling(window).mean()
    sd = s.rolling(window).std()
    return (s - m) / (sd + 1e-8)  # proteksi pembagi nol


def efficiency_ratio(close: pd.Series, window: int) -> pd.Series:
    change = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window).sum()
    return change / (path + 1e-8)  # proteksi pembagi nol


def swing_points(df: pd.DataFrame, k: int = 3) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Swing fractal terkonfirmasi: index = bar konfirmasi (i+k), anti-lookahead.
    Mengembalikan (list swing high, list swing low) sebagai (confirm_idx, price)."""
    highs = df["High"].values
    lows = df["Low"].values
    n = len(df)
    sh: List[Tuple[int, float]] = []
    sl: List[Tuple[int, float]] = []
    for i in range(k, n - k):
        win_h = highs[i - k:i + k + 1]
        if highs[i] == win_h.max() and int((win_h < highs[i]).sum()) >= 2 * k:
            sh.append((i + k, float(highs[i])))
        win_l = lows[i - k:i + k + 1]
        if lows[i] == win_l.min() and int((win_l > lows[i]).sum()) >= 2 * k:
            sl.append((i + k, float(lows[i])))
    return sh, sl


def structure_events(df: pd.DataFrame, k: int = 3) -> Tuple[List[Tuple[int, str, float]], int]:
    """Deteksi BOS/ChoCh kausal dari swing terkonfirmasi.
    Event: (bar_index, 'BOS_UP'|'ChoCh_UP'|'BOS_DOWN'|'ChoCh_DOWN', level)."""
    sh, sl = swing_points(df, k)
    close = df["Close"].values
    events: List[Tuple[int, str, float]] = []
    trend = 0
    hi_idx = 0
    lo_idx = 0
    cur_high: Optional[float] = None
    cur_low: Optional[float] = None
    for i in range(len(df)):
        while hi_idx < len(sh) and sh[hi_idx][0] <= i:
            cur_high = sh[hi_idx][1]
            hi_idx += 1
        while lo_idx < len(sl) and sl[lo_idx][0] <= i:
            cur_low = sl[lo_idx][1]
            lo_idx += 1
        c = close[i]
        if cur_high is not None and c > cur_high:
            events.append((i, "ChoCh_UP" if trend == -1 else "BOS_UP", cur_high))
            trend = 1
            cur_high = None
        if cur_low is not None and c < cur_low:
            events.append((i, "ChoCh_DOWN" if trend == 1 else "BOS_DOWN", cur_low))
            trend = -1
            cur_low = None
    return events, trend


def last_swing_levels(sh: List[Tuple[int, float]], sl: List[Tuple[int, float]],
                      i: int) -> Tuple[Optional[float], Optional[float]]:
    lsh: Optional[float] = None
    lsl: Optional[float] = None
    for idx, p in sh:
        if idx <= i:
            lsh = p
        else:
            break
    for idx, p in sl:
        if idx <= i:
            lsl = p
        else:
            break
    return lsh, lsl


def compute_frame_features(df: pd.DataFrame, cfg: Dict[str, Any],
                           hdf: Optional[pd.DataFrame]) -> pd.DataFrame:
    f = df.copy()
    f.index.name = "ts"
    f["atr"] = atr_wilder(f, cfg["atr_period"])
    f["ema_f"] = ema(f["Close"], cfg["ema_fast"])
    f["ema_s"] = ema(f["Close"], cfg["ema_slow"])
    f["z"] = rolling_zscore(f["Close"], cfg["z_window"])
    f["er"] = efficiency_ratio(f["Close"], cfg["er_window"])
    f["vol_ma"] = f["Volume"].rolling(20).mean()
    if hdf is not None and not hdf.empty:
        hf = pd.DataFrame(index=hdf.index)
        hf.index.name = "ts"
        hf["htf_ema_f"] = ema(hdf["Close"], cfg["ema_fast"])
        hf["htf_ema_s"] = ema(hdf["Close"], cfg["ema_slow"])
        hf = hf.dropna().reset_index()
        merged = pd.merge_asof(f.reset_index(), hf, on="ts", direction="backward").set_index("ts")
        return merged
    f["htf_ema_f"] = np.nan
    f["htf_ema_s"] = np.nan
    return f


# ============================================================================
# MESIN SINYAL (skor konfluensi, dipakai bersama live & backtest)
# ============================================================================
def signal_at(feat: pd.DataFrame, i: int, cfg: Dict[str, Any],
              recent_events: List[Tuple[int, str, float]],
              last_event: Optional[Tuple[int, str, float]],
              last_sh: Optional[float], last_sl: Optional[float]) -> Dict[str, Any]:
    warmup = max(cfg["z_window"], cfg["ema_slow"], cfg["er_window"]) + 5
    if i < warmup:
        return {"direction": None, "reason": "WARMUP", "score": 0}
    row = feat.iloc[i]
    needed = ("atr", "ema_f", "ema_s", "z", "er")
    if any(not np.isfinite(row[c]) for c in needed):
        return {"direction": None, "reason": "WARMUP", "score": 0}
    atr = float(row["atr"])
    if not np.isfinite(atr) or atr <= 0:
        return {"direction": None, "reason": "WARMUP", "score": 0}

    htf_f = row["htf_ema_f"]
    htf_s = row["htf_ema_s"]
    if np.isfinite(htf_f) and np.isfinite(htf_s):
        htf_dir = 1 if htf_f > htf_s else (-1 if htf_f < htf_s else 0)
    else:
        htf_dir = 0

    close = float(row["Close"])
    open_ = float(row["Open"])
    high = float(row["High"])
    low = float(row["Low"])
    rng = high - low
    body = abs(close - open_)
    body_ratio = body / (rng + 1e-8)
    close_pos = (close - low) / (rng + 1e-8)
    mom = (close - float(feat["Close"].iloc[i - 3])) / (atr + 1e-8)
    z = float(row["z"])
    er = float(row["er"])
    sep = row["ema_f"] - row["ema_s"]
    regime = "TREND" if (er > 0.30 and abs(sep) > 0.5 * atr) else "CHOPPY"
    sep_dir = 1 if sep > 0 else (-1 if sep < 0 else 0)

    st_trend = 0
    if last_event is not None:
        st_trend = 1 if last_event[1].endswith("_UP") else -1

    bull_ev: Optional[Tuple[int, float]] = None
    bear_ev: Optional[Tuple[int, float]] = None
    for (_idx, ev, price) in recent_events:
        if ev == "BOS_UP":
            bull_ev = (20, price)
        elif ev == "ChoCh_UP":
            bull_ev = (18, price)
        elif ev == "BOS_DOWN":
            bear_ev = (20, price)
        elif ev == "ChoCh_DOWN":
            bear_ev = (18, price)

    # Wick sweep / fakeout: wick tembus swing level lalu close kembali (non-menghambat)
    sweep_up = False
    sweep_down = False
    if last_sh is not None and high > last_sh and close < last_sh \
            and (high - max(open_, close)) > 0.6 * (body + 1e-8):
        sweep_up = True
    if last_sl is not None and low < last_sl and close > last_sl \
            and (min(open_, close) - low) > 0.6 * (body + 1e-8):
        sweep_down = True

    vol_ma = row["vol_ma"]
    vol_ok = bool(np.isfinite(vol_ma)) and float(vol_ma) > 0

    def flow_pts(d: int) -> int:
        if vol_ok:
            f = (1 if close >= open_ else -1) * float(row["Volume"]) / (float(vol_ma) + 1e-8)
            if d == 1:
                return 10 if f > 0.5 else (5 if f > 0 else 0)
            return 10 if f < -0.5 else (5 if f < 0 else 0)
        if d == 1:
            return 8 if close_pos > 0.6 else (4 if close_pos > 0.55 else 0)
        return 8 if close_pos < 0.4 else (4 if close_pos < 0.45 else 0)

    def score_dir(d: int) -> int:
        s = 0
        s += 15 if st_trend == d else (7 if st_trend == 0 else 0)
        s += 15 if htf_dir == d else (7 if htf_dir == 0 else 0)
        ev = bull_ev if d == 1 else bear_ev
        if ev is not None:
            s += ev[0]
        elif st_trend == d:
            s += 8
        if d == 1 and mom > 0.25:
            s += 10
        if d == -1 and mom < -0.25:
            s += 10
        if d == 1 and body_ratio > 0.5 and close_pos > 0.6:
            s += 5
        if d == -1 and body_ratio > 0.5 and close_pos < 0.4:
            s += 5
        s += flow_pts(d)
        if d == 1:
            if 0.3 <= z <= CONFIG["Z_OVEREXTENDED"]:
                s += 10
            elif -CONFIG["Z_OVEREXTENDED"] <= z < 0.3:
                s += 4
        else:
            if -CONFIG["Z_OVEREXTENDED"] <= z <= -0.3:
                s += 10
            elif z <= 0.3 and z > -CONFIG["Z_OVEREXTENDED"]:
                s += 4
        if regime == "TREND":
            s += 10 if sep_dir == d else 6
        if d == 1 and sweep_down:
            s += 5
        if d == -1 and sweep_up:
            s += 5
        return min(s, 100)

    sb = score_dir(1)
    ss = score_dir(-1)
    if abs(sb - ss) < 10:
        return {"direction": None, "reason": "CONFLICT", "score": 0, "regime": regime, "ter": er}
    d = 1 if sb > ss else -1
    score = max(sb, ss)

    # Filter keras: overextended Z-Score
    if d == 1 and z > CONFIG["Z_REJECT"]:
        return {"direction": None, "reason": "Z_OVEREXTENDED", "score": score, "regime": regime, "ter": er}
    if d == -1 and z < -CONFIG["Z_REJECT"]:
        return {"direction": None, "reason": "Z_OVEREXTENDED", "score": score, "regime": regime, "ter": er}

    # Filter zona entry: terlalu jauh dari EMA20
    if d == 1 and close - float(row["ema_f"]) > CONFIG["ENTRY_MAX_EXTENSION_ATR"] * atr:
        return {"direction": None, "reason": "ENTRY_TOO_FAR", "score": score, "regime": regime, "ter": er}
    if d == -1 and float(row["ema_f"]) - close > CONFIG["ENTRY_MAX_EXTENSION_ATR"] * atr:
        return {"direction": None, "reason": "ENTRY_TOO_FAR", "score": score, "regime": regime, "ter": er}

    # Filter zona entry: sudah lari jauh dari level breakout
    ev = bull_ev if d == 1 else bear_ev
    if ev is not None:
        if d == 1 and close - ev[1] > CONFIG["ENTRY_ZONE_ATR_MULT"] * atr:
            return {"direction": None, "reason": "MISSED_ENTRY_ZONE", "score": score, "regime": regime, "ter": er}
        if d == -1 and ev[1] - close > CONFIG["ENTRY_ZONE_ATR_MULT"] * atr:
            return {"direction": None, "reason": "MISSED_ENTRY_ZONE", "score": score, "regime": regime, "ter": er}

    return {"direction": "BUY" if d == 1 else "SELL", "score": score, "atr": atr,
            "regime": regime, "ter": er, "reason": "OK"}


def session_ok(mode: str) -> bool:
    h = now_utc().hour
    return any(a <= h < b for (a, b) in CONFIG["SESSION_WINDOWS_UTC"][mode])


def session_ok_ts(mode: str, ts: pd.Timestamp) -> bool:
    return any(a <= ts.hour < b for (a, b) in CONFIG["SESSION_WINDOWS_UTC"][mode])


# ============================================================================
# LEVEL HARGA, VALIDASI & LOT
# ============================================================================
def build_levels(direction: str, entry: float, atr: float,
                 cfg: Dict[str, Any]) -> Tuple[float, List[float]]:
    d = 1 if direction == "BUY" else -1
    stop_d = cfg["sl_atr"] * atr
    sl = entry - d * stop_d
    tps = [entry + d * m * stop_d for m in cfg["tp_r"]]
    return sl, tps


def validate_levels(direction: str, entry: float, sl: float, tps: List[float]) -> bool:
    if any(p <= 0 for p in [entry, sl] + tps) or not all(math.isfinite(p) for p in [entry, sl] + tps):
        return False
    if direction == "BUY":
        return sl < entry < tps[0] < tps[1] < tps[2]
    return sl > entry > tps[0] > tps[1] > tps[2]


def compute_lots(entry: float, sl: float) -> float:
    sl_dist = abs(entry - sl)
    risk_amt = CONFIG["ACCOUNT_BALANCE"] * CONFIG["RISK_PER_TRADE_PCT"] / 100.0
    raw = risk_amt / (sl_dist * CONFIG["CONTRACT_SIZE_OZ"] + 1e-8)
    step = CONFIG["LOT_STEP"]
    lots = math.floor(raw / step + 1e-9) * step
    lots = max(CONFIG["MIN_LOT"], min(CONFIG["MAX_LOT"], lots))
    return round(lots, 2)


# ============================================================================
# SQLITE: STATE, RIWAYAT, COOLDOWN
# ============================================================================
def init_db() -> None:
    conn = sqlite3.connect(CONFIG["DB_PATH"])
    conn.execute("""CREATE TABLE IF NOT EXISTS state (
        key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS signals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL, mode TEXT NOT NULL, direction TEXT NOT NULL,
        entry REAL NOT NULL, sl REAL NOT NULL, tp1 REAL NOT NULL,
        tp2 REAL NOT NULL, tp3 REAL NOT NULL, lots REAL NOT NULL,
        score REAL NOT NULL, regime TEXT NOT NULL, ter REAL NOT NULL,
        source TEXT NOT NULL, status TEXT NOT NULL)""")
    conn.commit()
    conn.close()


def get_state(key: str, default: Any = None) -> Any:
    conn = sqlite3.connect(CONFIG["DB_PATH"])
    row = conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    conn.close()
    if row is None:
        return default
    try:
        return json.loads(row[0])
    except Exception:
        return default


def set_state(key: str, value: Any) -> None:
    conn = sqlite3.connect(CONFIG["DB_PATH"])
    conn.execute(
        "INSERT INTO state (key, value, updated_at) VALUES (?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        (key, json.dumps(value, default=str), now_utc().isoformat()))
    conn.commit()
    conn.close()


def db_last_signal(mode: str) -> Optional[Dict[str, Any]]:
    conn = sqlite3.connect(CONFIG["DB_PATH"])
    row = conn.execute(
        "SELECT ts, direction, entry FROM signals WHERE mode=? ORDER BY id DESC LIMIT 1",
        (mode,)).fetchone()
    conn.close()
    if row is None:
        return None
    return {"ts": row[0], "direction": row[1], "entry": row[2]}


def record_signal(sig: Dict[str, Any]) -> None:
    conn = sqlite3.connect(CONFIG["DB_PATH"])
    conn.execute(
        "INSERT INTO signals (ts, mode, direction, entry, sl, tp1, tp2, tp3, lots, "
        "score, regime, ter, source, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (sig["ts"].isoformat(), sig["mode"], sig["direction"], float(sig["entry"]),
         float(sig["sl"]), float(sig["tp1"]), float(sig["tp2"]), float(sig["tp3"]),
         float(sig["lots"]), float(sig["score"]), sig["regime"], float(sig["ter"]),
         sig.get("source", "unknown"), sig.get("status", "SENT")))
    conn.commit()
    conn.close()


def operational_guards(mode: str, direction: str, entry: float,
                       atr: float) -> Tuple[bool, Optional[str]]:
    last = db_last_signal(mode)
    if last is None:
        return True, None
    try:
        last_dt = datetime.fromisoformat(last["ts"])
    except Exception:
        return True, None
    age_min = (now_utc() - last_dt).total_seconds() / 60.0
    if last["direction"] == direction and age_min < CONFIG["COOLDOWN_MINUTES"][mode]:
        return False, "COOLDOWN"
    ff = CONFIG["FLIP_FLOP"][mode]
    if last["direction"] != direction and age_min < ff["min_minutes"]:
        move = abs(entry - float(last["entry"])) / (atr + 1e-8)
        if move < ff["min_atr_move"]:
            return False, "FLIP_FLOP_GUARD"
    return True, None


# ============================================================================
# NOTIFIKASI TELEGRAM / DISCORD
# ============================================================================
def send_telegram(text: str, retries: int = 4) -> bool:
    token = CONFIG["TELEGRAM_BOT_TOKEN"]
    chat = CONFIG["TELEGRAM_CHAT_ID"]
    if not token or not chat:
        forensic_audit_log("NOTIFY_SKIP", why="kredensial telegram tidak lengkap")
        return False
    delay = 1.0
    last_err: Optional[str] = None
    for _ in range(retries):
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
                timeout=15)
            if r.status_code == 200:
                return True
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:
            last_err = str(e)
        time.sleep(delay)
        delay *= 2  # exponential backoff
    forensic_audit_log("TELEGRAM_FAIL", error=str(last_err))
    raise RuntimeError(f"Telegram gagal: {last_err}")


def send_discord(text: str) -> bool:
    url = CONFIG["DISCORD_WEBHOOK_URL"]
    if not url:
        return False
    t = (text.replace("<b>", "**").replace("</b>", "**")
             .replace("<code>", "`").replace("</code>", "`"))
    delay = 1.0
    for _ in range(3):
        try:
            r = requests.post(url, json={"content": t}, timeout=15)
            if r.status_code in (200, 204):
                return True
        except Exception as e:
            forensic_audit_log("DISCORD_FAIL", error=str(e)[:150])
        time.sleep(delay)
        delay *= 2
    return False


def notify(text: str) -> None:
    send_telegram(text)
    try:
        send_discord(text)
    except Exception as e:
        forensic_audit_log("DISCORD_FAIL", error=str(e)[:150])


def format_signal(sig: Dict[str, Any]) -> str:
    cfg = CONFIG["MODE_CONFIG"][sig["mode"]]
    ts = sig["ts"].strftime("%H:%M") + " UTC"
    return (
        f"⚡ <b>XAUUSD | {cfg['label']} | {sig['direction']}</b>\n"
        f"🎯 Entry: <code>{sig['entry']:.2f}</code> | 🛑 SL: <code>{sig['sl']:.2f}</code>\n"
        f"✅ TP1: <code>{sig['tp1']:.2f}</code> | TP2: <code>{sig['tp2']:.2f}</code> | "
        f"TP3: <code>{sig['tp3']:.2f}</code>\n"
        f"📐 Lot: <code>{sig['lots']:.2f}</code> | Skor: <code>{int(round(sig['score']))}</code>/100 | "
        f"🕒 <code>{ts}</code>\n"
        f"📊 TER: <code>{sig['ter']:.2f}</code> | Regime: <code>{sig['regime']}</code> | "
        f"Trail: <code>{cfg['trail']}</code>"
    )


def build_status_reply(results: Dict[str, Dict[str, Any]]) -> str:
    lines = ["📊 <b>XAUUSD Status</b>", ""]
    for mode in ("SCALPING", "SWING"):
        label = CONFIG["MODE_CONFIG"][mode]["label"]
        sig = results.get(mode)
        if sig is None:
            lines.append(f"<b>{label}</b>: NO_SIGNAL (DATA_UNAVAILABLE)")
        elif sig.get("ok"):
            lines.append(
                f"⚡ <b>{label} | {sig['direction']}</b> | Entry: <code>{sig['entry']:.2f}</code> | "
                f"SL: <code>{sig['sl']:.2f}</code> | Skor: <code>{int(round(sig['score']))}</code>/100 | "
                f"Regime: <code>{sig['regime']}</code>")
        else:
            lines.append(f"<b>{label}</b>: NO_SIGNAL ({sig.get('reason', 'NO_SETUP')})")
    lines.append("")
    lines.append(f"🕒 {now_utc().strftime('%Y-%m-%d %H:%M')} UTC")
    return "\n".join(lines)


def poll_telegram(results: Dict[str, Dict[str, Any]]) -> None:
    token = CONFIG["TELEGRAM_BOT_TOKEN"]
    if not token:
        return
    allowed = {c.strip() for c in CONFIG["TELEGRAM_CHAT_ID"].split(",") if c.strip()}
    if not allowed:
        return
    last_id = int(get_state("last_update_id", 0) or 0)
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates",
                         params={"offset": last_id + 1, "timeout": 0}, timeout=15)
        r.raise_for_status()
        updates = r.json().get("result", [])
    except Exception as e:
        forensic_audit_log("GETUPDATES_FAIL", error=str(e)[:200])
        return
    max_id = last_id
    for upd in updates:
        uid = int(upd.get("update_id", 0))
        max_id = max(max_id, uid)
        msg = upd.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        text = (msg.get("text") or "").strip()
        if chat_id not in allowed:
            forensic_audit_log("UNAUTHORIZED_CHAT", chat_id=chat_id, text=text[:50])
            continue
        if text.startswith("/check"):
            reply = build_status_reply(results)
        elif text in ("/start", "/help"):
            reply = "Perintah tersedia:\n/check - status XAUUSD (SCALPING & SWING)"
        else:
            continue
        try:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat_id, "text": reply, "parse_mode": "HTML"},
                          timeout=15)
            forensic_audit_log("CHECK_REPLIED", chat_id=chat_id)
        except Exception as e:
            forensic_audit_log("CHECK_REPLY_FAIL", chat_id=chat_id, error=str(e)[:150])
    if max_id > last_id:
        set_state("last_update_id", max_id)


# ============================================================================
# PIPELINE EVALUASI LIVE
# ============================================================================
def evaluate_mode(mode: str, data: Dict[str, pd.DataFrame], source: str) -> Dict[str, Any]:
    cfg = CONFIG["MODE_CONFIG"][mode]
    tdf = data[cfg["trade_tf"]]
    feat = compute_frame_features(tdf, cfg, data[cfg["htf_tf"]])
    events, _ = structure_events(tdf, cfg["structure_lookback"])
    i = len(feat) - 1
    sig: Dict[str, Any] = {"mode": mode, "ts": tdf.index[-1], "source": source,
                           "entry_raw": float(feat["Close"].iloc[-1]),
                           "ok": False, "score": 0}
    if i < 5:
        sig["reason"] = "WARMUP"
        return sig
    sh, slw = swing_points(tdf, cfg["structure_lookback"])
    last_sh, last_sl = last_swing_levels(sh, slw, i)
    recent = [e for e in events if e[0] > i - cfg["event_window"]]
    last_event = events[-1] if events else None
    res = signal_at(feat, i, cfg, recent, last_event, last_sh, last_sl)
    sig.update(res)
    if res["direction"] is None:
        sig["reason"] = res.get("reason", "NO_SETUP")
        return sig
    eff_th = cfg["threshold"] + (5 if res.get("regime") == "CHOPPY" else 0)
    if res["score"] < eff_th:
        sig["direction"] = None
        sig["reason"] = "SCORE_BELOW_THRESHOLD"
        return sig
    if not session_ok(mode):
        sig["direction"] = None
        sig["reason"] = "OUT_OF_SESSION"
        return sig
    sig["ok"] = True
    return sig


def run_mode(mode: str, send: bool = True) -> Dict[str, Any]:
    try:
        data, source = load_market_data_with_source(mode)
    except DataUnavailable as e:
        forensic_audit_log("NO_DATA", mode=mode, error=str(e)[:300])
        return {"mode": mode, "ok": False, "reason": "INSUFFICIENT_DATA"}
    sig = evaluate_mode(mode, data, source)
    if not sig.get("ok"):
        forensic_audit_log("NO_SIGNAL", mode=mode, reason=sig.get("reason", "NO_SETUP"),
                           score=sig.get("score", 0))
        return sig
    bar_key = f"last_bar_{mode}"
    bar_ts = sig["ts"].isoformat()
    allowed, guard = operational_guards(mode, sig["direction"], sig["entry_raw"], sig["atr"])
    if not allowed:
        sig["ok"] = False
        sig["direction"] = None
        sig["reason"] = guard
        forensic_audit_log("GUARD_BLOCK", mode=mode, guard=guard)
        return sig
    if get_state(bar_key) == bar_ts:
        return {"mode": mode, "ok": False, "reason": "DUPLICATE_BAR"}
    cfg = CONFIG["MODE_CONFIG"][mode]
    entry = sig["entry_raw"]
    sl, tps = build_levels(sig["direction"], entry, sig["atr"], cfg)
    if not validate_levels(sig["direction"], entry, sl, tps):
        sig["ok"] = False
        sig["direction"] = None
        sig["reason"] = "INVALID_LEVEL_ORDER"
        forensic_audit_log("INVALID_LEVEL_ORDER", mode=mode)
        return sig
    sig.update({"entry": entry, "sl": sl, "tp1": tps[0], "tp2": tps[1], "tp3": tps[2],
                "lots": compute_lots(entry, sl), "status": "PENDING"})
    if send:
        try:
            notify(format_signal(sig))
        except Exception as e:
            sig["status"] = "SEND_FAILED"
            forensic_audit_log("SEND_FAIL", mode=mode, error=str(e)[:200])
            return sig
        set_state(bar_key, bar_ts)
        sig["status"] = "SENT"
        record_signal(sig)
    forensic_audit_log("SIGNAL", mode=mode, direction=sig["direction"],
                       entry=sig["entry"], score=sig["score"], lots=sig["lots"])
    return sig


# ============================================================================
# BACKTEST, GRID SEARCH & VISUALISASI
# ============================================================================
def manage_position(pos: Dict[str, Any], i: int, highs: np.ndarray,
                    lows: np.ndarray, trades: List[Dict[str, Any]]) -> bool:
    d = pos["dir"]
    risk = pos["risk"] + 1e-8

    def rr(price: float) -> float:
        return d * (price - pos["entry"]) / risk

    stop_hit = (lows[i] <= pos["stop"]) if d == 1 else (highs[i] >= pos["stop"])
    if stop_hit:  # konservatif: SL dicek lebih dulu daripada TP pada bar yang sama
        remaining = sum(w for k, w in enumerate(pos["weights"]) if not pos["hit"][k])
        pos["r"] += remaining * rr(pos["stop"])
        trades.append({"r": pos["r"], "i_in": pos["i_in"], "i_out": i})
        return True
    for k in range(3):
        if pos["hit"][k]:
            continue
        touched = (highs[i] >= pos["tps"][k]) if d == 1 else (lows[i] <= pos["tps"][k])
        if touched:
            pos["hit"][k] = True
            pos["r"] += pos["weights"][k] * rr(pos["tps"][k])
            if k == 0:
                pos["stop"] = pos["entry"]  # breakeven setelah TP1
    if all(pos["hit"]):
        trades.append({"r": pos["r"], "i_in": pos["i_in"], "i_out": i})
        return True
    return False


def run_backtest(feat: pd.DataFrame, events: List[Tuple[int, str, float]],
                 cfg: Dict[str, Any], mode: str, params: Dict[str, Any],
                 start_i: int, end_i: int) -> List[Dict[str, Any]]:
    trades: List[Dict[str, Any]] = []
    sh, slw = swing_points(feat, cfg["structure_lookback"])
    hi_p = 0
    lo_p = 0
    ev_p = 0
    pos: Optional[Dict[str, Any]] = None
    cooldown_until = start_i
    opens = feat["Open"].values
    highs = feat["High"].values
    lows = feat["Low"].values
    idx = feat.index
    spread = CONFIG["SPREAD_USD"]
    slip = CONFIG["SLIPPAGE_USD"]
    warmup = max(cfg["z_window"], cfg["ema_slow"], cfg["er_window"]) + 5
    for i in range(max(start_i, warmup), end_i - 1):
        while hi_p < len(sh) and sh[hi_p][0] <= i:
            hi_p += 1
        last_sh = sh[hi_p - 1][1] if hi_p > 0 else None
        while lo_p < len(slw) and slw[lo_p][0] <= i:
            lo_p += 1
        last_sl = slw[lo_p - 1][1] if lo_p > 0 else None
        while ev_p < len(events) and events[ev_p][0] <= i:
            ev_p += 1
        last_event = events[ev_p - 1] if ev_p > 0 else None
        recent = [e for e in events[max(0, ev_p - cfg["event_window"]):ev_p]
                  if e[0] > i - cfg["event_window"]]
        if pos is not None:
            if manage_position(pos, i, highs, lows, trades):
                pos = None
                cooldown_until = i + 3
            continue
        if i < cooldown_until:
            continue
        if not session_ok_ts(mode, idx[i]):
            continue
        sig = signal_at(feat, i, cfg, recent, last_event, last_sh, last_sl)
        if sig["direction"] is None:
            continue
        eff_th = params["threshold"] + (5 if sig["regime"] == "CHOPPY" else 0)
        if sig["score"] < eff_th:
            continue
        d = 1 if sig["direction"] == "BUY" else -1
        atr = sig["atr"]
        entry = float(opens[i + 1]) + d * (spread / 2.0 + slip)  # spread + slippage
        stop_d = params["sl_atr"] * atr
        stop = entry - d * stop_d
        tps = [entry + d * m * stop_d for m in params["tp_r"]]
        if d == 1 and not (stop < entry < tps[0] < tps[1] < tps[2]):
            continue
        if d == -1 and not (stop > entry > tps[0] > tps[1] > tps[2]):
            continue
        pos = {"dir": d, "entry": entry, "stop": stop, "tps": tps, "risk": abs(entry - stop),
               "weights": [0.5, 0.3, 0.2], "hit": [False, False, False],
               "r": 0.0, "i_in": i + 1}
    return trades


def backtest_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not trades:
        return {"n": 0, "total_r": 0.0, "winrate": 0.0, "pf": 0.0,
                "maxdd_r": 0.0, "std_r": 0.0}
    r = np.array([t["r"] for t in trades], dtype=float)
    wins = r[r > 0]
    losses = r[r <= 0]
    eq = np.cumsum(r)
    dd = eq - np.maximum.accumulate(eq)
    return {
        "n": int(len(r)),
        "total_r": float(r.sum()),
        "winrate": float(len(wins) / len(r)),
        "pf": float(wins.sum() / (abs(losses.sum()) + 1e-8)),
        "maxdd_r": float(dd.min()) if len(dd) else 0.0,
        "std_r": float(r.std()) if len(r) > 1 else 0.0,
    }


def fitness(m: Dict[str, Any]) -> float:
    if m["n"] < 15:
        return -1e9  # tolak parameter dengan sampel terlalu sedikit (anti overfit)
    return m["total_r"] + 2.0 * m["maxdd_r"] - 0.3 * m["std_r"]


def grid_search(feat: pd.DataFrame, events: List[Tuple[int, str, float]],
                cfg: Dict[str, Any], mode: str, split: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    candidates: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for sl_atr in (1.0, 1.5, 2.0):
        for tp_r in ((1.0, 1.8, 3.0), (1.2, 2.2, 3.5), (1.5, 3.0, 5.0)):
            for th in (68, 72, 76):
                params = {"sl_atr": sl_atr, "tp_r": tp_r, "threshold": th}
                trades = run_backtest(feat, events, cfg, mode, params, 0, split)
                m = backtest_metrics(trades)
                candidates.append((fitness(m), params, m))
    candidates.sort(key=lambda x: x[0], reverse=True)
    best_fit, best_params, best_m = candidates[0]
    if best_fit <= -1e8:
        forensic_audit_log("GRID_FALLBACK_DEFAULT", mode=mode)
        best_params = {"sl_atr": cfg["sl_atr"], "tp_r": tuple(cfg["tp_r"]),
                       "threshold": cfg["threshold"]}
        best_m = {"n": 0, "total_r": 0.0, "winrate": 0.0, "pf": 0.0,
                  "maxdd_r": 0.0, "std_r": 0.0}
    return best_params, best_m


def plot_performance(curves: Dict[str, List[Tuple[int, float]]], path: str) -> None:
    modes = list(curves.keys())
    if not modes:
        return
    fig, axes = plt.subplots(2, len(modes), figsize=(6 * len(modes), 8), squeeze=False)
    for k, mode in enumerate(modes):
        pts = curves[mode]
        rs = np.array([p[1] for p in pts], dtype=float) if pts else np.array([0.0])
        eq = np.cumsum(rs)
        dd = eq - np.maximum.accumulate(eq)
        ax = axes[0][k]
        ax.plot(range(len(eq)), eq, color="#1f77b4", linewidth=1.5)
        ax.set_title(f"{mode} OOS Equity (R)")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative R")
        ax.grid(True, alpha=0.3)
        ax2 = axes[1][k]
        ax2.fill_between(range(len(dd)), dd, 0, color="#d62728", alpha=0.4)
        ax2.set_title(f"{mode} Drawdown (R)")
        ax2.set_xlabel("Trade #")
        ax2.set_ylabel("Drawdown R")
        ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fmt_metrics(m: Dict[str, Any]) -> str:
    return (f"n={m['n']} | WR={m['winrate'] * 100:.1f}% | PF={m['pf']:.2f} | "
            f"TotR={m['total_r']:.1f} | MaxDD={m['maxdd_r']:.1f}R")


def backtest_pipeline(send_report: bool = False) -> None:
    lines: List[str] = []
    curves: Dict[str, List[Tuple[int, float]]] = {}
    for mode in ("SCALPING", "SWING"):
        try:
            data, _ = load_market_data_with_source(mode)
        except DataUnavailable as e:
            forensic_audit_log("BACKTEST_NO_DATA", mode=mode, error=str(e)[:200])
            lines.append(f"<b>{mode}</b>: DATA_UNAVAILABLE")
            continue
        cfg = CONFIG["MODE_CONFIG"][mode]
        tdf = data[cfg["trade_tf"]]
        feat = compute_frame_features(tdf, cfg, data[cfg["htf_tf"]])
        events, _ = structure_events(tdf, cfg["structure_lookback"])
        n = len(feat)
        if n < 300:
            forensic_audit_log("BACKTEST_INSUFFICIENT_DATA", mode=mode, bars=n)
            lines.append(f"<b>{mode}</b>: INSUFFICIENT_DATA (bars={n})")
            continue
        split = int(n * 0.7)
        best_params, is_m = grid_search(feat, events, cfg, mode, split)
        oos_trades = run_backtest(feat, events, cfg, mode, best_params, split, n)
        oos_m = backtest_metrics(oos_trades)
        curves[mode] = [(t["i_out"], t["r"]) for t in oos_trades]
        robust = oos_m["total_r"] > 0 and oos_m["n"] >= 5
        forensic_audit_log("BACKTEST_RESULT", mode=mode,
                           params=json.dumps(best_params, default=str),
                           is_metrics=json.dumps(is_m), oos_metrics=json.dumps(oos_m),
                           robust=robust)
        lines.append(f"<b>{mode}</b> SL={best_params['sl_atr']}xATR "
                     f"TP={best_params['tp_r']} TH={best_params['threshold']}")
        lines.append(f"IS : {fmt_metrics(is_m)}")
        tag = "" if robust else " (NOT_ROBUST)"
        lines.append(f"OOS: {fmt_metrics(oos_m)}{tag}")
        lines.append("")
    if curves:
        try:
            plot_performance(curves, CONFIG["PLOT_PATH"])
            forensic_audit_log("PLOT_SAVED", path=CONFIG["PLOT_PATH"])
        except Exception as e:
            forensic_audit_log("PLOT_FAIL", error=str(e)[:200])
    if send_report and lines:
        msg = "🔬 <b>XAUUSD Backtest</b>\n" + "\n".join(lines).rstrip()
        try:
            notify(msg)
        except Exception as e:
            forensic_audit_log("BACKTEST_REPORT_SEND_FAIL", error=str(e)[:200])


# ============================================================================
# MAIN
# ============================================================================
def main() -> None:
    init_db()
    forensic_audit_log("RUN_START", mode=CONFIG["RUN_MODE"], backtest=CONFIG["RUN_BACKTEST"])
    rm = CONFIG["RUN_MODE"].upper()
    if rm == "SCALPING":
        modes = ["SCALPING"]
    elif rm == "SWING":
        modes = ["SWING"]
    elif rm == "NONE":
        modes = []
    else:
        modes = ["SCALPING", "SWING"]
    results: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        results[mode] = run_mode(mode)
    if modes:
        poll_telegram(results)
    if CONFIG["RUN_BACKTEST"]:
        backtest_pipeline(send_report=True)
    forensic_audit_log("RUN_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        forensic_audit_log("FATAL", error=str(e), traceback=traceback.format_exc())
        try:
            send_telegram("⚠️ XAUUSD bot error: " + str(e)[:300], retries=1)
        except Exception:
            pass
        sys.exit(1)
