#!/usr/bin/env python3
"""
XAUUSD Quantitative Signal & Out-of-Sample Backtest Engine
==========================================================
Single-instrument institutional-grade signal bot for Spot Gold (XAUUSD)
supporting SCALPING & SWING modes, multi-source free data failover with
explicit basis calibration, anti-mugen scoring, SQLite state/telemetry,
Telegram/Discord alerting, /check inspection, forensic auditing, and
deterministic offline self-checks.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
import sqlite3
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf


# =============================================================================
# 1. CENTRALIZED XAUUSD CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class ModeConfig:
    name: str
    label: str
    ltf_interval: str
    mtf_interval: str
    htf_interval: str
    ltf_lookback_bars: int
    mtf_lookback_bars: int
    htf_lookback_bars: int
    min_score: float
    cooldown_minutes: int
    flip_flop_minutes: int
    flip_flop_override_score: float
    atr_min_abs: float
    atr_max_abs: float
    atr_min_pct: float
    atr_max_pct: float
    sl_atr_mult: float
    tp1_rr: float
    tp2_rr: float
    tp3_rr: float
    max_entry_drift_atr: float
    entry_zone_atr: float
    max_cost_to_sl_ratio: float
    max_stale_minutes: int


@dataclass(frozen=True)
class DataSourceSpec:
    name: str
    kind: str  # "yfinance" | "binance" | "kraken"
    symbol: str
    is_proxy: bool
    basis_penalty: float
    is_24_7: bool
    description: str


CONFIG: Dict[str, Any] = {
    "SYMBOL": "XAUUSD",
    "CONTRACT_SIZE": 100.0,  # 1.00 standard lot = 100 troy oz; 0.01 lot = 1 oz ($1 move = $1 PnL)
    "PRICE_DECIMALS": 2,
    "MIN_VALID_GOLD_PRICE": 1000.0,
    "MAX_VALID_GOLD_PRICE": 10000.0,
    "ACCOUNT_BALANCE": float(os.getenv("ACCOUNT_BALANCE", "1000.0")),
    "RISK_PER_TRADE_PCT": float(os.getenv("RISK_PER_TRADE_PCT", "0.01")),
    "MIN_LOT": 0.01,
    "MAX_LOT": 5.00,
    "LOT_STEP": 0.01,
    "DB_PATH": os.getenv("BOT_DB_PATH", "trading_signals.db"),
    "PLOT_PATH": os.getenv("BACKTEST_PLOT_PATH", "backtest_performance.png"),
    "AUDIT_LOG_PATH": os.getenv("AUDIT_LOG_PATH", "forensic_audit.jsonl"),
    "TELEGRAM_BOT_TOKEN": os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
    "TELEGRAM_CHAT_ID": os.getenv("TELEGRAM_CHAT_ID", "").strip(),
    "DISCORD_WEBHOOK_URL": os.getenv("DISCORD_WEBHOOK_URL", "").strip(),
    "HTTP_TIMEOUT_SEC": 12,
    "HTTP_MAX_RETRIES": 3,
    "HTTP_BACKOFF_BASE_SEC": 1.2,
    "BACKTEST_REFRESH_HOURS": 24,
    "EPSILON": 1e-8,
    "MIN_BARS_LTF": 80,
    "MIN_BARS_MTF": 60,
    "MIN_BARS_HTF": 40,
}

MODE_CONFIGS: Dict[str, ModeConfig] = {
    "SCALPING": ModeConfig(
        name="SCALPING",
        label="SCALP",
        ltf_interval="5m",
        mtf_interval="15m",
        htf_interval="1h",
        ltf_lookback_bars=450,
        mtf_lookback_bars=320,
        htf_lookback_bars=240,
        min_score=64.0,
        cooldown_minutes=20,
        flip_flop_minutes=45,
        flip_flop_override_score=78.0,
        atr_min_abs=0.60,
        atr_max_abs=28.0,
        atr_min_pct=0.0002,
        atr_max_pct=0.012,
        sl_atr_mult=1.6,
        tp1_rr=1.2,
        tp2_rr=2.0,
        tp3_rr=3.0,
        max_entry_drift_atr=0.45,
        entry_zone_atr=0.20,
        max_cost_to_sl_ratio=0.24,
        max_stale_minutes=25,
    ),
    "SWING": ModeConfig(
        name="SWING",
        label="SWING",
        ltf_interval="15m",
        mtf_interval="1h",
        htf_interval="4h",
        ltf_lookback_bars=500,
        mtf_lookback_bars=360,
        htf_lookback_bars=200,
        min_score=66.0,
        cooldown_minutes=120,
        flip_flop_minutes=240,
        flip_flop_override_score=80.0,
        atr_min_abs=1.50,
        atr_max_abs=55.0,
        atr_min_pct=0.0005,
        atr_max_pct=0.025,
        sl_atr_mult=2.0,
        tp1_rr=1.4,
        tp2_rr=2.4,
        tp3_rr=3.8,
        max_entry_drift_atr=0.65,
        entry_zone_atr=0.30,
        max_cost_to_sl_ratio=0.16,
        max_stale_minutes=95,
    ),
}

DATA_SOURCES: List[DataSourceSpec] = [
    DataSourceSpec(
        name="binance_vision_paxg",
        kind="binance",
        symbol="PAXGUSDT",
        is_proxy=True,
        basis_penalty=4.0,
        is_24_7=True,
        description="Binance Vision Public Mirror PAXGUSDT (calibrated to Spot XAU/USD)",
    ),
    DataSourceSpec(
        name="kraken_paxg",
        kind="kraken",
        symbol="PAXGUSD",
        is_proxy=True,
        basis_penalty=4.5,
        is_24_7=True,
        description="Kraken Public OHLC PAXGUSD (calibrated to Spot XAU/USD)",
    ),
    DataSourceSpec(
        name="yfinance_futures",
        kind="yfinance",
        symbol="GC=F",
        is_proxy=True,
        basis_penalty=5.0,
        is_24_7=False,
        description="Yahoo Finance COMEX Gold Futures GC=F (calibrated to Spot XAU/USD)",
    ),
]

SESSION_PARAMS: Dict[str, Dict[str, float]] = {
    "ASIA": {"score_adj": -3.0, "half_spread_usd": 0.19, "slippage_usd": 0.15},
    "LONDON": {"score_adj": 4.0, "half_spread_usd": 0.12, "slippage_usd": 0.10},
    "LDN_NY_OVERLAP": {"score_adj": 6.0, "half_spread_usd": 0.10, "slippage_usd": 0.12},
    "NEW_YORK": {"score_adj": 3.0, "half_spread_usd": 0.13, "slippage_usd": 0.12},
    "OFF_PEAK": {"score_adj": -6.0, "half_spread_usd": 0.28, "slippage_usd": 0.22},
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logger = logging.getLogger("xauusd_bot")
_FETCH_CACHE: Dict[Tuple[str, int, int], FetchResult] = {}
_SPOT_ANCHOR_CACHE: Optional[Tuple[datetime, Optional[pd.DataFrame]]] = None


# =============================================================================
# 2. DATA STRUCTURES
# =============================================================================

@dataclass
class CalibrationInfo:
    applied: bool
    multiplier: float
    offset: float
    basis_penalty: float
    anchor_source: str


@dataclass
class FetchResult:
    df: Optional[pd.DataFrame]
    source_name: str
    is_proxy: bool
    calibration: CalibrationInfo
    age_minutes: float
    error_chain: List[str] = field(default_factory=list)


@dataclass
class SignalDecision:
    status: str  # SIGNAL | NO_SIGNAL | INSUFFICIENT_DATA | DATA_UNAVAILABLE
    mode: str
    direction: Optional[str]  # BUY | SELL | None
    score: float
    entry_price: float
    entry_low: float
    entry_high: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    lot_size: float
    ter: float
    vcr: float
    atr: float
    z_score: float
    rsi: float
    clv: float
    signed_flow: float
    cost_to_sl_ratio: float
    regime: str
    session: str
    trailing_rule: str
    data_source: str
    rejection_reason: str
    score_breakdown: Dict[str, float]
    timestamp_utc: datetime
    notes: str = ""


@dataclass
class BacktestSummary:
    mode: str
    split_name: str
    total_trades: int
    wins: int
    losses: int
    winrate_pct: float
    profit_factor: float
    net_return_pct: float
    expectancy_usd: float
    max_drawdown_pct: float
    sharpe_per_trade: float
    consistency_score: float
    objective_score: float
    equity_curve: List[float]
    equity_times: List[datetime]
    drawdown_curve: List[float]
    params_used: Dict[str, float]


# =============================================================================
# 3. NETWORKING WITH EXPONENTIAL BACKOFF & NOTIFICATIONS
# =============================================================================

def request_with_backoff(
    method: str,
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    json_payload: Optional[Dict[str, Any]] = None,
    timeout: int = int(CONFIG["HTTP_TIMEOUT_SEC"]),
    max_retries: int = int(CONFIG["HTTP_MAX_RETRIES"]),
    backoff_base: float = float(CONFIG["HTTP_BACKOFF_BASE_SEC"]),
) -> requests.Response:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.request(
                method=method.upper(),
                url=url,
                params=params,
                json=json_payload,
                timeout=timeout,
                headers={"User-Agent": "XAUUSD-Quant-Bot/1.0"},
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:160]}", response=resp)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                sleep_sec = backoff_base * (2 ** attempt)
                time.sleep(sleep_sec)
    assert last_exc is not None
    raise last_exc


def send_telegram_message(text: str, parse_mode: str = "HTML") -> bool:
    token = CONFIG["TELEGRAM_BOT_TOKEN"]
    chat_id = CONFIG["TELEGRAM_CHAT_ID"]
    if not token or not chat_id:
        logger.warning("Telegram credentials not configured; skipping Telegram send.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text[:4000],
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    try:
        request_with_backoff("POST", url, json_payload=payload)
        return True
    except Exception as exc:
        logger.error("Failed to send Telegram message: %s", exc)
        return False


def send_discord_message(text: str) -> bool:
    webhook_url = CONFIG["DISCORD_WEBHOOK_URL"]
    if not webhook_url:
        return False
    clean_text = (
        text.replace("<b>", "**")
        .replace("</b>", "**")
        .replace("<code>", "`")
        .replace("</code>", "`")
    )
    try:
        request_with_backoff("POST", webhook_url, json_payload={"content": clean_text[:1900]})
        return True
    except Exception as exc:
        logger.error("Failed to send Discord webhook: %s", exc)
        return False


def report_critical_error(context: str, exc: Exception) -> None:
    tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-900:]
    safe_msg = (
        f"🚨 <b>XAUUSD BOT ERROR</b>\n"
        f"Konteks: <code>{context}</code>\n"
        f"Error: <code>{type(exc).__name__}: {str(exc)[:220]}</code>\n"
        f"<pre>{tb_tail.replace('<', '&lt;').replace('>', '&gt;')}</pre>"
    )
    logger.error("Critical error in %s: %s", context, exc)
    send_telegram_message(safe_msg)


def format_signal_telegram(decision: SignalDecision) -> str:
    mode_label = MODE_CONFIGS[decision.mode].label if decision.mode in MODE_CONFIGS else decision.mode
    time_str = decision.timestamp_utc.strftime("%H:%M UTC")
    return (
        f"⚡ <b>XAUUSD | {mode_label} | {decision.direction}</b>\n"
        f"🎯 Entry: <code>{decision.entry_price:.2f}</code> | 🛑 SL: <code>{decision.sl:.2f}</code>\n"
        f"✅ TP1: <code>{decision.tp1:.2f}</code> | TP2: <code>{decision.tp2:.2f}</code> | TP3: <code>{decision.tp3:.2f}</code>\n"
        f"📐 Lot: <code>{decision.lot_size:.2f}</code> | Skor: <code>{int(round(decision.score))}/100</code> | 🕒 <code>{time_str}</code>\n"
        f"📊 TER: <code>{decision.ter:.2f}</code> | Regime: <code>{decision.regime}</code> | Trail: <code>{decision.trailing_rule}</code>\n"
        f"🔬 VCR: <code>{decision.vcr:.2f}</code> | Cost/SL: <code>{decision.cost_to_sl_ratio * 100:.1f}%</code> | Sesi: <code>{decision.session}</code>"
    )


# =============================================================================
# 4. SESSION, MARKET HOURS & OHLCV NORMALIZATION
# =============================================================================

def get_trading_session(ts_utc: datetime) -> str:
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=timezone.utc)
    else:
        ts_utc = ts_utc.astimezone(timezone.utc)
    h = ts_utc.hour
    if 12 <= h < 16:
        return "LDN_NY_OVERLAP"
    if 7 <= h < 12:
        return "LONDON"
    if 16 <= h < 21:
        return "NEW_YORK"
    if 0 <= h < 7:
        return "ASIA"
    return "OFF_PEAK"


def is_spot_market_open(now_utc: datetime) -> bool:
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)
    wd = now_utc.weekday()  # Mon=0 .. Sun=6
    h = now_utc.hour
    if wd == 5:
        return False
    if wd == 4 and h >= 22:
        return False
    if wd == 6 and h < 22:
        return False
    return True


def normalize_ohlcv(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(col[0]).strip().lower() for col in out.columns]
    else:
        out.columns = [str(col).strip().lower() for col in out.columns]

    # Deduplicate column names if flattening created duplicates
    out = out.loc[:, ~out.columns.duplicated()]

    required = ["open", "high", "low", "close"]
    for col in required:
        if col not in out.columns:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    if "volume" not in out.columns:
        out["volume"] = 0.0

    out = out[["open", "high", "low", "close", "volume"]].copy()
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out.dropna(subset=["open", "high", "low", "close"], inplace=True)
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)

    if len(out) == 0:
        return out

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True, errors="coerce")
        out = out[~out.index.isna()]
    else:
        if out.index.tz is None:
            out.index = out.index.tz_localize("UTC")
        else:
            out.index = out.index.tz_convert("UTC")
    out.index = out.index.as_unit("ns")

    min_p = float(CONFIG["MIN_VALID_GOLD_PRICE"])
    max_p = float(CONFIG["MAX_VALID_GOLD_PRICE"])
    valid_mask = (
        (out["open"] >= min_p) & (out["open"] <= max_p) &
        (out["high"] >= min_p) & (out["high"] <= max_p) &
        (out["low"] >= min_p) & (out["low"] <= max_p) &
        (out["close"] >= min_p) & (out["close"] <= max_p)
    )
    out = out.loc[valid_mask].copy()
    if len(out) == 0:
        return out

    # Enforce strict OHLC candle envelope consistency
    out["high"] = np.maximum(out["high"], np.maximum(out["open"], out["close"]))
    out["low"] = np.minimum(out["low"], np.minimum(out["open"], out["close"]))

    out = out[~out.index.duplicated(keep="last")]
    out.sort_index(inplace=True)
    return out


def resample_ohlcv(df: pd.DataFrame, target_rule: str) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    resampled = df.resample(target_rule, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    return normalize_ohlcv(resampled)


def check_data_freshness(
    df: pd.DataFrame, now_utc: datetime, max_stale_minutes: int
) -> Tuple[bool, float]:
    if df is None or len(df) == 0:
        return False, float("inf")
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)
    last_ts = df.index[-1].to_pydatetime()
    if last_ts.tzinfo is None:
        last_ts = last_ts.replace(tzinfo=timezone.utc)
    else:
        last_ts = last_ts.astimezone(timezone.utc)
    age_minutes = max(0.0, (now_utc - last_ts).total_seconds() / 60.0)
    return age_minutes <= float(max_stale_minutes), age_minutes


# =============================================================================
# 5. MULTI-SOURCE FREE DATA FETCHER & PROXY BASIS CALIBRATOR
# =============================================================================

def _yf_period_for_interval(interval: str, lookback_bars: int) -> Tuple[str, Optional[str]]:
    if interval == "5m":
        return ("5d" if lookback_bars <= 500 else "14d"), None
    if interval == "15m":
        return ("14d" if lookback_bars <= 500 else "30d"), None
    if interval == "1h":
        return ("60d" if lookback_bars <= 600 else "180d"), None
    if interval == "4h":
        return "90d", "4h"  # Fetch 1h and resample to 4h UTC
    return "60d", None


def _fetch_yfinance_ohlcv(symbol: str, interval: str, lookback_bars: int) -> pd.DataFrame:
    period, resample_rule = _yf_period_for_interval(interval, lookback_bars)
    yf_interval = "1h" if interval == "4h" else interval
    raw = yf.download(
        tickers=symbol,
        period=period,
        interval=yf_interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    norm = normalize_ohlcv(raw)
    if resample_rule:
        norm = resample_ohlcv(norm, resample_rule)
    return norm.tail(lookback_bars)


def _fetch_binance_klines(symbol: str, interval: str, lookback_bars: int, base_url: str) -> pd.DataFrame:
    interval_map = {"5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h"}
    bn_interval = interval_map.get(interval, "15m")
    limit = min(max(lookback_bars, 100), 1000)
    resp = request_with_backoff(
        "GET",
        f"{base_url}/api/v3/klines",
        params={"symbol": symbol, "interval": bn_interval, "limit": limit},
    )
    rows = resp.json()
    if not isinstance(rows, list) or len(rows) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    records = []
    for r in rows:
        records.append(
            {
                "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
            }
        )
    df = pd.DataFrame(records).set_index("timestamp")
    return normalize_ohlcv(df).tail(lookback_bars)


def _fetch_kraken_ohlc(pair: str, interval: str, lookback_bars: int) -> pd.DataFrame:
    interval_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
    kr_interval = interval_map.get(interval, 15)
    resp = request_with_backoff(
        "GET",
        "https://api.kraken.com/0/public/OHLC",
        params={"pair": pair, "interval": kr_interval},
    )
    payload = resp.json()
    if payload.get("error"):
        raise RuntimeError(f"Kraken API error: {payload['error']}")
    result = payload.get("result", {})
    pair_key = next((k for k in result.keys() if k != "last"), None)
    if not pair_key or not result[pair_key]:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    records = []
    for r in result[pair_key]:
        records.append(
            {
                "timestamp": pd.to_datetime(int(r[0]), unit="s", utc=True),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[6]),
            }
        )
    df = pd.DataFrame(records).set_index("timestamp")
    return normalize_ohlcv(df).tail(lookback_bars)


def _fetch_from_source(spec: DataSourceSpec, interval: str, lookback_bars: int) -> pd.DataFrame:
    if spec.kind == "yfinance":
        return _fetch_yfinance_ohlcv(spec.symbol, interval, lookback_bars)
    if spec.kind == "binance":
        return _fetch_binance_klines(spec.symbol, interval, lookback_bars, "https://data-api.binance.vision")
    if spec.kind == "kraken":
        return _fetch_kraken_ohlc(spec.symbol, interval, lookback_bars)
    raise ValueError(f"Unsupported data source kind: {spec.kind}")


def _fetch_swissquote_spot_anchor(now_utc: datetime) -> Optional[pd.DataFrame]:
    """
    Lightweight, free, zero-key public BBO spot XAU/USD quote from Swissquote
    used solely to calibrate proxy OHLCV offset to true spot XAUUSD.
    """
    global _SPOT_ANCHOR_CACHE
    if _SPOT_ANCHOR_CACHE is not None:
        cached_ts, cached_df = _SPOT_ANCHOR_CACHE
        if abs((now_utc - cached_ts).total_seconds()) < 120:
            return cached_df

    try:
        resp = request_with_backoff(
            "GET",
            "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD",
            timeout=6,
            max_retries=2,
            backoff_base=0.6,
        )
        payload = resp.json()
        mids: List[float] = []
        if isinstance(payload, list):
            for entry in payload:
                for sp in entry.get("spreadProfilePrices", []):
                    bid = float(sp.get("bid", 0.0))
                    ask = float(sp.get("ask", 0.0))
                    if bid > 0.0 and ask >= bid:
                        mid = 0.5 * (bid + ask)
                        if float(CONFIG["MIN_VALID_GOLD_PRICE"]) <= mid <= float(CONFIG["MAX_VALID_GOLD_PRICE"]):
                            mids.append(mid)
        if mids:
            spot_mid = float(np.median(mids))
            ts_idx = pd.to_datetime([now_utc], utc=True).as_unit("ns")
            anchor_df = pd.DataFrame(
                {"open": [spot_mid], "high": [spot_mid], "low": [spot_mid], "close": [spot_mid], "volume": [0.0]},
                index=ts_idx,
            )
            _SPOT_ANCHOR_CACHE = (now_utc, anchor_df)
            return anchor_df
    except Exception as exc:
        logger.debug("Swissquote spot anchor unavailable: %s", exc)

    _SPOT_ANCHOR_CACHE = (now_utc, None)
    return None


def calibrate_proxy_to_spot(
    proxy_df: pd.DataFrame,
    spot_anchor_df: Optional[pd.DataFrame],
    base_basis_penalty: float,
) -> Tuple[pd.DataFrame, CalibrationInfo]:
    if proxy_df is None or len(proxy_df) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"]), CalibrationInfo(
            applied=False, multiplier=1.0, offset=0.0, basis_penalty=base_basis_penalty + 2.0, anchor_source="none"
        )

    if spot_anchor_df is None or len(spot_anchor_df) < 1:
        return proxy_df.copy(), CalibrationInfo(
            applied=False, multiplier=1.0, offset=0.0, basis_penalty=base_basis_penalty + 2.0, anchor_source="unanchored"
        )

    joined = pd.merge_asof(
        proxy_df[["close"]].sort_index().rename(columns={"close": "proxy_close"}),
        spot_anchor_df[["close"]].sort_index().rename(columns={"close": "spot_close"}),
        left_index=True,
        right_index=True,
        direction="backward",
        tolerance=pd.Timedelta(hours=2),
    ).dropna()

    if len(joined) >= 8:
        ratios = joined["spot_close"] / (joined["proxy_close"] + CONFIG["EPSILON"])
        multiplier = float(np.clip(np.median(ratios), 0.96, 1.04))
        residuals = joined["spot_close"] - (joined["proxy_close"] * multiplier)
        offset = float(np.clip(np.median(residuals), -80.0, 80.0))
        anchor_desc = f"matched_bars({len(joined)})"
    else:
        latest_spot = float(spot_anchor_df["close"].iloc[-1])
        latest_proxy = float(proxy_df["close"].iloc[-1])
        multiplier = 1.0
        offset = float(np.clip(latest_spot - latest_proxy, -80.0, 80.0))
        anchor_desc = "live_spot_bbo_anchor"

    calibrated = proxy_df.copy()
    for col in ["open", "high", "low", "close"]:
        calibrated[col] = calibrated[col] * multiplier + offset
    calibrated = normalize_ohlcv(calibrated)
    return calibrated, CalibrationInfo(
        applied=True,
        multiplier=round(multiplier, 6),
        offset=round(offset, 4),
        basis_penalty=base_basis_penalty,
        anchor_source=anchor_desc,
    )


def fetch_ohlcv_with_failover(
    interval: str,
    lookback_bars: int,
    min_bars: int,
    max_stale_minutes: int,
    now_utc: Optional[datetime] = None,
) -> FetchResult:
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    cache_key = (interval, lookback_bars, max_stale_minutes)
    if cache_key in _FETCH_CACHE:
        return _FETCH_CACHE[cache_key]

    errors: List[str] = []
    spot_anchor = _fetch_swissquote_spot_anchor(now_utc)
    if spot_anchor is None:
        errors.append("spot_anchor:swissquote_unavailable")

    for spec in DATA_SOURCES:
        try:
            df = _fetch_from_source(spec, interval, lookback_bars)
            if len(df) < min_bars:
                errors.append(f"{spec.name}:insufficient_bars({len(df)}<{min_bars})")
                continue

            fresh, age_min = check_data_freshness(df, now_utc, max_stale_minutes)
            if not fresh:
                errors.append(f"{spec.name}:stale({age_min:.1f}m>{max_stale_minutes}m)")
                continue

            if spec.is_proxy:
                df_cal, cal_info = calibrate_proxy_to_spot(df, spot_anchor, spec.basis_penalty)
            else:
                df_cal = df
                cal_info = CalibrationInfo(
                    applied=False, multiplier=1.0, offset=0.0, basis_penalty=0.0, anchor_source="native_spot"
                )

            if len(df_cal) < min_bars:
                errors.append(f"{spec.name}:post_cal_insufficient({len(df_cal)})")
                continue

            res = FetchResult(
                df=df_cal,
                source_name=spec.name,
                is_proxy=spec.is_proxy,
                calibration=cal_info,
                age_minutes=age_min,
                error_chain=errors,
            )
            _FETCH_CACHE[cache_key] = res
            return res
        except Exception as exc:
            errors.append(f"{spec.name}:{type(exc).__name__}({str(exc)[:60]})")
            continue

    return FetchResult(
        df=None,
        source_name="NONE",
        is_proxy=False,
        calibration=CalibrationInfo(False, 1.0, 0.0, 0.0, "none"),
        age_minutes=float("inf"),
        error_chain=errors,
    )


# =============================================================================
# 6. QUANTITATIVE INDICATORS & MARKET STRUCTURE ENGINE
# =============================================================================

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    eps = float(CONFIG["EPSILON"])
    out = df.copy()

    out["ema_fast"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema_mid"] = out["close"].ewm(span=21, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=50, adjust=False).mean()

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            (out["high"] - out["low"]).abs(),
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    out["atr_baseline"] = out["atr"].ewm(span=50, adjust=False).mean()
    out["vcr"] = out["atr"] / (out["atr_baseline"] + eps)
    out["atr_pct"] = out["atr"] / (out["close"] + eps)

    # Trend Efficiency Ratio (TER)
    net_change = (out["close"] - out["close"].shift(14)).abs()
    path_sum = out["close"].diff().abs().rolling(14).sum()
    out["ter"] = (net_change / (path_sum + eps)).clip(0.0, 1.0)

    # Rolling Z-Score
    roll_mean = out["close"].rolling(20).mean()
    roll_std = out["close"].rolling(20).std(ddof=0)
    out["z_score"] = (out["close"] - roll_mean) / (roll_std + eps)

    # RSI(14)
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / (loss + eps)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    # Candle pressure, CLV & Signed-Flow Proxy
    candle_range = (out["high"] - out["low"]) + eps
    body = (out["close"] - out["open"]).abs()
    upper_wick = out["high"] - np.maximum(out["open"], out["close"])
    lower_wick = np.minimum(out["open"], out["close"]) - out["low"]

    out["body_ratio"] = (body / candle_range).clip(0.0, 1.0)
    out["upper_wick_ratio"] = (upper_wick / candle_range).clip(0.0, 1.0)
    out["lower_wick_ratio"] = (lower_wick / candle_range).clip(0.0, 1.0)
    out["clv"] = (((out["close"] - out["low"]) - (out["high"] - out["close"])) / candle_range).clip(-1.0, 1.0)

    has_real_volume = (out["volume"].rolling(20).sum() > 0.0)
    raw_flow = np.where(
        has_real_volume,
        out["clv"] * np.log1p(out["volume"]) * (0.4 + 0.6 * out["body_ratio"]),
        out["clv"] * ((out["high"] - out["low"]) / (out["atr"] + eps)) * (0.4 + 0.6 * out["body_ratio"]),
    )
    flow_series = pd.Series(raw_flow, index=out.index)
    flow_z = (flow_series - flow_series.rolling(20).mean()) / (flow_series.rolling(20).std(ddof=0) + eps)
    out["signed_flow"] = np.tanh(flow_z.ewm(span=3, adjust=False).mean() / 2.0)

    return out


def analyze_market_structure(df: pd.DataFrame, pivot_window: int = 3) -> Dict[str, Any]:
    """
    Non-lookahead pivot detection: a pivot at bar p is only confirmed at bar p + pivot_window.
    """
    n = len(df)
    if n < (pivot_window * 2 + 10):
        return {
            "trend": "NEUTRAL",
            "last_swing_high": float(df["high"].max()),
            "last_swing_low": float(df["low"].min()),
            "bos_bull": False,
            "bos_bear": False,
            "choch_bull": False,
            "choch_bear": False,
            "bull_sweep_reclaim": False,
            "bear_sweep_reclaim": False,
        }

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()

    swing_highs: List[Tuple[int, float]] = []
    swing_lows: List[Tuple[int, float]] = []

    for p in range(pivot_window, n - pivot_window):
        window_h = highs[p - pivot_window: p + pivot_window + 1]
        window_l = lows[p - pivot_window: p + pivot_window + 1]
        if highs[p] == np.max(window_h) and np.sum(window_h == highs[p]) >= 1:
            swing_highs.append((p, float(highs[p])))
        if lows[p] == np.min(window_l) and np.sum(window_l == lows[p]) >= 1:
            swing_lows.append((p, float(lows[p])))

    last_sh = swing_highs[-1][1] if swing_highs else float(np.max(highs[-20:-1]))
    prev_sh = swing_highs[-2][1] if len(swing_highs) >= 2 else last_sh
    last_sl = swing_lows[-1][1] if swing_lows else float(np.min(lows[-20:-1]))
    prev_sl = swing_lows[-2][1] if len(swing_lows) >= 2 else last_sl

    last_close = float(closes[-1])
    prev_close = float(closes[-2])

    # Structure trend inference
    if last_sh > prev_sh and last_sl >= prev_sl:
        struct_trend = "BULLISH"
    elif last_sl < prev_sl and last_sh <= prev_sh:
        struct_trend = "BEARISH"
    else:
        struct_trend = "NEUTRAL"

    bos_bull = (last_close > last_sh) and (prev_close <= last_sh or struct_trend == "BULLISH")
    bos_bear = (last_close < last_sl) and (prev_close >= last_sl or struct_trend == "BEARISH")
    choch_bull = (struct_trend == "BEARISH") and (last_close > last_sh)
    choch_bear = (struct_trend == "BULLISH") and (last_close < last_sl)

    # Non-blocking Liquidity Sweep / Wick Reclaim over recent 2 bars
    bull_sweep = False
    bear_sweep = False
    for idx in (-1, -2):
        l_wick_ratio = float(df["lower_wick_ratio"].iloc[idx])
        u_wick_ratio = float(df["upper_wick_ratio"].iloc[idx])
        clv_val = float(df["clv"].iloc[idx])
        bar_low = float(df["low"].iloc[idx])
        bar_high = float(df["high"].iloc[idx])
        bar_close = float(df["close"].iloc[idx])
        if bar_low <= last_sl and bar_close > last_sl and l_wick_ratio >= 0.40 and clv_val > 0.10:
            bull_sweep = True
        if bar_high >= last_sh and bar_close < last_sh and u_wick_ratio >= 0.40 and clv_val < -0.10:
            bear_sweep = True

    return {
        "trend": struct_trend,
        "last_swing_high": last_sh,
        "last_swing_low": last_sl,
        "bos_bull": bos_bull,
        "bos_bear": bos_bear,
        "choch_bull": choch_bull,
        "choch_bear": choch_bear,
        "bull_sweep_reclaim": bull_sweep,
        "bear_sweep_reclaim": bear_sweep,
    }


def classify_regime(ter: float, ema_fast: float, ema_slow: float, atr: float, vcr: float) -> str:
    eps = float(CONFIG["EPSILON"])
    if vcr > 2.50:
        return "HIGH_VOL_SPIKE"
    if ter >= 0.34 and abs(ema_fast - ema_slow) > 0.25 * (atr + eps):
        return "TREND"
    if ter >= 0.20:
        return "TRANSITION"
    return "CHOPPY"


# =============================================================================
# 7. RISK, POSITION SIZING & STRICT PRICE GEOMETRY VALIDATOR
# =============================================================================

def validate_price_levels(
    direction: str, entry: float, sl: float, tp1: float, tp2: float, tp3: float
) -> Tuple[bool, str]:
    vals = [entry, sl, tp1, tp2, tp3]
    if any((not math.isfinite(v) or v <= 0.0) for v in vals):
        return False, "NON_FINITE_OR_NON_POSITIVE_LEVELS"

    if direction == "BUY":
        if not (sl < entry < tp1 < tp2 < tp3):
            return False, f"INVALID_BUY_ORDER(SL={sl},E={entry},TP1={tp1},TP2={tp2},TP3={tp3})"
        return True, "OK"

    if direction == "SELL":
        if not (sl > entry > tp1 > tp2 > tp3):
            return False, f"INVALID_SELL_ORDER(SL={sl},E={entry},TP1={tp1},TP2={tp2},TP3={tp3})"
        return True, "OK"

    return False, f"UNKNOWN_DIRECTION({direction})"


def calculate_lot_size(
    sl_distance: float,
    account_balance: float = float(CONFIG["ACCOUNT_BALANCE"]),
    risk_pct: float = float(CONFIG["RISK_PER_TRADE_PCT"]),
    contract_size: float = float(CONFIG["CONTRACT_SIZE"]),
) -> float:
    eps = float(CONFIG["EPSILON"])
    if not math.isfinite(sl_distance) or sl_distance <= eps:
        return float(CONFIG["MIN_LOT"])
    risk_usd = max(0.0, account_balance * risk_pct)
    raw_lot = risk_usd / (sl_distance * contract_size + eps)
    step = float(CONFIG["LOT_STEP"])
    floored = math.floor(raw_lot / step) * step
    clamped = max(float(CONFIG["MIN_LOT"]), min(float(CONFIG["MAX_LOT"]), floored))
    return round(clamped, 2)


# =============================================================================
# 8. CONFLUENCE SCORING & SIGNAL EVALUATION (ANTI-MUGEN)
# =============================================================================

def _make_rejected_decision(
    mode: str,
    status: str,
    reason: str,
    ts_utc: datetime,
    session: str,
    data_source: str,
    score: float = 0.0,
    ter: float = 0.0,
    vcr: float = 0.0,
    atr: float = 0.0,
    z_score: float = 0.0,
    rsi: float = 50.0,
    clv: float = 0.0,
    signed_flow: float = 0.0,
    cost_ratio: float = 0.0,
    regime: str = "UNKNOWN",
    direction: Optional[str] = None,
    breakdown: Optional[Dict[str, float]] = None,
    notes: str = "",
) -> SignalDecision:
    return SignalDecision(
        status=status,
        mode=mode,
        direction=direction,
        score=round(score, 2),
        entry_price=0.0,
        entry_low=0.0,
        entry_high=0.0,
        sl=0.0,
        tp1=0.0,
        tp2=0.0,
        tp3=0.0,
        lot_size=0.0,
        ter=round(ter, 4),
        vcr=round(vcr, 4),
        atr=round(atr, 4),
        z_score=round(z_score, 4),
        rsi=round(rsi, 2),
        clv=round(clv, 4),
        signed_flow=round(signed_flow, 4),
        cost_to_sl_ratio=round(cost_ratio, 4),
        regime=regime,
        session=session,
        trailing_rule="BE @ TP1",
        data_source=data_source,
        rejection_reason=reason,
        score_breakdown=breakdown or {},
        timestamp_utc=ts_utc,
        notes=notes,
    )


def evaluate_signal(
    ltf_df: pd.DataFrame,
    mtf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    mode_cfg: ModeConfig,
    *,
    data_source: str = "unknown",
    basis_penalty: float = 0.0,
    now_utc: Optional[datetime] = None,
    check_market_hours: bool = True,
    param_overrides: Optional[Dict[str, float]] = None,
    precomputed: bool = False,
    mtf_struct_override: Optional[Dict[str, Any]] = None,
    htf_struct_override: Optional[Dict[str, Any]] = None,
) -> SignalDecision:
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    overrides = param_overrides or {}
    min_score = float(overrides.get("min_score", mode_cfg.min_score))
    sl_atr_mult = float(overrides.get("sl_atr_mult", mode_cfg.sl_atr_mult))
    tp1_rr = float(overrides.get("tp1_rr", mode_cfg.tp1_rr))
    tp2_rr = float(overrides.get("tp2_rr", mode_cfg.tp2_rr))
    tp3_rr = float(overrides.get("tp3_rr", mode_cfg.tp3_rr))

    session = get_trading_session(now_utc)

    # Hard-Block 1: Market hours & Data Integrity
    if check_market_hours and not is_spot_market_open(now_utc):
        return _make_rejected_decision(
            mode_cfg.name, "NO_SIGNAL", "MARKET_CLOSED_WEEKEND", now_utc, session, data_source
        )

    if (
        ltf_df is None or mtf_df is None or htf_df is None
        or len(ltf_df) < int(CONFIG["MIN_BARS_LTF"])
        or len(mtf_df) < int(CONFIG["MIN_BARS_MTF"])
        or len(htf_df) < int(CONFIG["MIN_BARS_HTF"])
    ):
        return _make_rejected_decision(
            mode_cfg.name, "INSUFFICIENT_DATA", "INSUFFICIENT_OHLCV_BARS", now_utc, session, data_source
        )

    if precomputed:
        ltf_ind = ltf_df
        mtf_ind = mtf_df
        htf_ind = htf_df
    else:
        ltf_ind = compute_indicators(ltf_df)
        mtf_ind = compute_indicators(mtf_df)
        htf_ind = compute_indicators(htf_df)

    last_ltf = ltf_ind.iloc[-1]
    last_mtf = mtf_ind.iloc[-1]
    last_htf = htf_ind.iloc[-1]

    bar_ts = ltf_ind.index[-1].to_pydatetime()
    if bar_ts.tzinfo is None:
        bar_ts = bar_ts.replace(tzinfo=timezone.utc)
    session = get_trading_session(bar_ts)

    # Validate finiteness of key indicators
    key_vals = [
        float(last_ltf["close"]), float(last_ltf["atr"]), float(last_ltf["ter"]),
        float(last_ltf["z_score"]), float(last_ltf["vcr"]), float(last_ltf["rsi"]),
        float(last_ltf["clv"]), float(last_ltf["signed_flow"]),
    ]
    if any(not math.isfinite(v) for v in key_vals):
        return _make_rejected_decision(
            mode_cfg.name, "INSUFFICIENT_DATA", "NON_FINITE_INDICATORS", bar_ts, session, data_source
        )

    close_p = float(last_ltf["close"])
    atr = float(last_ltf["atr"])
    atr_pct = float(last_ltf["atr_pct"])
    ter = float(last_ltf["ter"])
    vcr = float(last_ltf["vcr"])
    z_score = float(last_ltf["z_score"])
    rsi = float(last_ltf["rsi"])
    clv = float(last_ltf["clv"])
    signed_flow = float(last_ltf["signed_flow"])
    regime = classify_regime(ter, float(last_ltf["ema_fast"]), float(last_ltf["ema_slow"]), atr, vcr)

    # Hard-Block 2: Dead or Extreme Volatility
    if atr < mode_cfg.atr_min_abs or atr_pct < mode_cfg.atr_min_pct:
        return _make_rejected_decision(
            mode_cfg.name, "NO_SIGNAL", "DEAD_VOLATILITY_ATR", bar_ts, session, data_source,
            ter=ter, vcr=vcr, atr=atr, z_score=z_score, rsi=rsi, clv=clv,
            signed_flow=signed_flow, regime="DEAD_VOL",
        )
    if atr > mode_cfg.atr_max_abs or atr_pct > mode_cfg.atr_max_pct:
        return _make_rejected_decision(
            mode_cfg.name, "NO_SIGNAL", "EXTREME_VOLATILITY_ATR", bar_ts, session, data_source,
            ter=ter, vcr=vcr, atr=atr, z_score=z_score, rsi=rsi, clv=clv,
            signed_flow=signed_flow, regime="EXTREME_VOL",
        )

    # Market structure across LTF, MTF, HTF
    ltf_struct = analyze_market_structure(ltf_ind)
    mtf_struct = mtf_struct_override if mtf_struct_override is not None else analyze_market_structure(mtf_ind)
    htf_struct = htf_struct_override if htf_struct_override is not None else analyze_market_structure(htf_ind)

    # Directional bias votes across HTF, MTF, LTF, Momentum, Flow
    htf_bull = (float(last_htf["ema_fast"]) > float(last_htf["ema_mid"])) and (float(last_htf["close"]) > float(last_htf["ema_slow"]))
    htf_bear = (float(last_htf["ema_fast"]) < float(last_htf["ema_mid"])) and (float(last_htf["close"]) < float(last_htf["ema_slow"]))
    mtf_bull = float(last_mtf["ema_fast"]) > float(last_mtf["ema_mid"])
    mtf_bear = float(last_mtf["ema_fast"]) < float(last_mtf["ema_mid"])
    ltf_bull = float(last_ltf["ema_fast"]) > float(last_ltf["ema_mid"])
    ltf_bear = float(last_ltf["ema_fast"]) < float(last_ltf["ema_mid"])

    bull_vote = 0.0
    bear_vote = 0.0
    bull_vote += 3.0 if htf_bull else (1.5 if htf_struct["trend"] == "BULLISH" else 0.0)
    bear_vote += 3.0 if htf_bear else (1.5 if htf_struct["trend"] == "BEARISH" else 0.0)
    bull_vote += 2.5 if mtf_bull else (1.0 if mtf_struct["trend"] == "BULLISH" else 0.0)
    bear_vote += 2.5 if mtf_bear else (1.0 if mtf_struct["trend"] == "BEARISH" else 0.0)
    bull_vote += 1.5 if ltf_bull else 0.0
    bear_vote += 1.5 if ltf_bear else 0.0
    bull_vote += 2.0 if (ltf_struct["bos_bull"] or ltf_struct["choch_bull"]) else 0.0
    bear_vote += 2.0 if (ltf_struct["bos_bear"] or ltf_struct["choch_bear"]) else 0.0
    bull_vote += 1.5 if signed_flow > 0.15 else 0.0
    bear_vote += 1.5 if signed_flow < -0.15 else 0.0

    if abs(bull_vote - bear_vote) < 1.2:
        return _make_rejected_decision(
            mode_cfg.name, "NO_SIGNAL", "CONFLICTING_DIRECTIONAL_BIAS", bar_ts, session, data_source,
            score=42.0, ter=ter, vcr=vcr, atr=atr, z_score=z_score, rsi=rsi, clv=clv,
            signed_flow=signed_flow, regime=regime,
        )

    direction = "BUY" if bull_vote > bear_vote else "SELL"

    # Compute Continuous Confluence Score (Anti-Mugen: smooth contributors)
    # 1. HTF Bias (0..22)
    if direction == "BUY":
        htf_pts = 22.0 if (htf_bull and htf_struct["trend"] == "BULLISH") else (16.0 if htf_bull else (9.0 if htf_struct["trend"] == "BULLISH" else 2.0))
    else:
        htf_pts = 22.0 if (htf_bear and htf_struct["trend"] == "BEARISH") else (16.0 if htf_bear else (9.0 if htf_struct["trend"] == "BEARISH" else 2.0))

    # 2. MTF Alignment & LTF Structure BOS/ChoCh (0..22)
    mtf_pts = 0.0
    if direction == "BUY":
        if mtf_bull:
            mtf_pts += 10.0
        if ltf_bull:
            mtf_pts += 4.0
        if ltf_struct["bos_bull"] or ltf_struct["choch_bull"]:
            mtf_pts += 8.0
        elif ltf_struct["trend"] == "BULLISH":
            mtf_pts += 5.0
    else:
        if mtf_bear:
            mtf_pts += 10.0
        if ltf_bear:
            mtf_pts += 4.0
        if ltf_struct["bos_bear"] or ltf_struct["choch_bear"]:
            mtf_pts += 8.0
        elif ltf_struct["trend"] == "BEARISH":
            mtf_pts += 5.0

    # 3. TER & Regime Quality (0..16)
    ter_pts = float(np.clip((ter - 0.12) / 0.43, 0.0, 1.0) * 16.0)

    # 4. Z-Score & RSI Positioning (0..16)
    z_pts = 0.0
    if direction == "BUY":
        if -1.4 <= z_score <= 1.2:
            z_pts += 10.0
        elif -2.0 <= z_score < -1.4 or 1.2 < z_score <= 1.8:
            z_pts += 6.0
        elif z_score > 2.2:
            z_pts -= 4.0  # overextended chase penalty
        if 45.0 <= rsi <= 68.0:
            z_pts += 6.0
        elif 38.0 <= rsi < 45.0 or 68.0 < rsi <= 74.0:
            z_pts += 3.0
    else:
        if -1.2 <= z_score <= 1.4:
            z_pts += 10.0
        elif -1.8 <= z_score < -1.2 or 1.4 < z_score <= 2.0:
            z_pts += 6.0
        elif z_score < -2.2:
            z_pts -= 4.0
        if 32.0 <= rsi <= 55.0:
            z_pts += 6.0
        elif 26.0 <= rsi < 32.0 or 55.0 < rsi <= 62.0:
            z_pts += 3.0
    z_pts = float(np.clip(z_pts, 0.0, 16.0))

    # 5. Order Flow & CLV Pressure (0..14)
    aligned_flow = signed_flow if direction == "BUY" else -signed_flow
    aligned_clv = clv if direction == "BUY" else -clv
    flow_pts = float(np.clip((aligned_flow * 0.65 + aligned_clv * 0.35 + 0.5) * 10.0, 0.0, 14.0))

    # 6. Wick Sweep / Fakeout Filter (-8..+10, non-blocking)
    wick_pts = 0.0
    if direction == "BUY":
        if ltf_struct["bull_sweep_reclaim"]:
            wick_pts += 10.0
        elif float(last_ltf["upper_wick_ratio"]) > 0.55 and clv < -0.25:
            wick_pts -= 8.0
    else:
        if ltf_struct["bear_sweep_reclaim"]:
            wick_pts += 10.0
        elif float(last_ltf["lower_wick_ratio"]) > 0.55 and clv > 0.25:
            wick_pts -= 8.0

    # 7. Session, VCR Refinement & Basis Penalty
    sess_cfg = SESSION_PARAMS[session]
    session_pts = float(sess_cfg["score_adj"])
    if 0.85 <= vcr <= 1.75:
        vcr_pts = 4.0
    elif vcr > 2.35:
        vcr_pts = -6.0
    elif vcr < 0.65:
        vcr_pts = -3.0
    else:
        vcr_pts = 1.0

    raw_score = htf_pts + mtf_pts + ter_pts + z_pts + flow_pts + wick_pts + session_pts + vcr_pts - basis_penalty
    final_score = float(np.clip(raw_score, 0.0, 100.0))

    breakdown = {
        "htf": round(htf_pts, 2),
        "mtf_struct": round(mtf_pts, 2),
        "ter": round(ter_pts, 2),
        "z_rsi": round(z_pts, 2),
        "flow_clv": round(flow_pts, 2),
        "wick_sweep": round(wick_pts, 2),
        "session": round(session_pts, 2),
        "vcr": round(vcr_pts, 2),
        "basis_penalty": round(-basis_penalty, 2),
    }

    # Entry, SL, TP levels & Cost-to-SL Viability Guard
    decimals = int(CONFIG["PRICE_DECIMALS"])
    entry = round(close_p, decimals)
    zone_half = mode_cfg.entry_zone_atr * atr
    entry_low = round(entry - zone_half, decimals)
    entry_high = round(entry + zone_half, decimals)

    if direction == "BUY":
        struct_sl_dist = max(0.0, entry - (ltf_struct["last_swing_low"] - 0.35 * atr))
        raw_sl_dist = max(sl_atr_mult * atr, min(struct_sl_dist, 2.8 * atr))
        sl_dist = max(1.1 * atr, raw_sl_dist)
        sl = round(entry - sl_dist, decimals)
        tp1 = round(entry + sl_dist * tp1_rr, decimals)
        tp2 = round(entry + sl_dist * tp2_rr, decimals)
        tp3 = round(entry + sl_dist * tp3_rr, decimals)
    else:
        struct_sl_dist = max(0.0, (ltf_struct["last_swing_high"] + 0.35 * atr) - entry)
        raw_sl_dist = max(sl_atr_mult * atr, min(struct_sl_dist, 2.8 * atr))
        sl_dist = max(1.1 * atr, raw_sl_dist)
        sl = round(entry + sl_dist, decimals)
        tp1 = round(entry - sl_dist * tp1_rr, decimals)
        tp2 = round(entry - sl_dist * tp2_rr, decimals)
        tp3 = round(entry - sl_dist * tp3_rr, decimals)

    modeled_cost = (2.0 * float(sess_cfg["half_spread_usd"])) + float(sess_cfg["slippage_usd"]) * max(1.0, vcr)
    cost_ratio = modeled_cost / (sl_dist + float(CONFIG["EPSILON"]))

    if cost_ratio > mode_cfg.max_cost_to_sl_ratio:
        return _make_rejected_decision(
            mode_cfg.name, "NO_SIGNAL", "COST_TOO_HIGH_FOR_SL", bar_ts, session, data_source,
            score=final_score, ter=ter, vcr=vcr, atr=atr, z_score=z_score, rsi=rsi, clv=clv,
            signed_flow=signed_flow, cost_ratio=cost_ratio, regime=regime, direction=direction,
            breakdown=breakdown,
        )

    levels_ok, level_msg = validate_price_levels(direction, entry, sl, tp1, tp2, tp3)
    if not levels_ok:
        return _make_rejected_decision(
            mode_cfg.name, "NO_SIGNAL", level_msg, bar_ts, session, data_source,
            score=final_score, ter=ter, vcr=vcr, atr=atr, z_score=z_score, rsi=rsi, clv=clv,
            signed_flow=signed_flow, cost_ratio=cost_ratio, regime=regime, direction=direction,
            breakdown=breakdown,
        )

    if final_score < min_score:
        weakest = min(
            [("LOW_TER_CHOPPY", ter_pts / 16.0), ("WEAK_HTF_ALIGNMENT", htf_pts / 22.0),
             ("WEAK_MTF_STRUCTURE", mtf_pts / 22.0), ("WEAK_ORDER_FLOW", flow_pts / 14.0)],
            key=lambda x: x[1],
        )[0]
        return _make_rejected_decision(
            mode_cfg.name, "NO_SIGNAL", f"SCORE_BELOW_THRESHOLD({weakest})", bar_ts, session, data_source,
            score=final_score, ter=ter, vcr=vcr, atr=atr, z_score=z_score, rsi=rsi, clv=clv,
            signed_flow=signed_flow, cost_ratio=cost_ratio, regime=regime, direction=direction,
            breakdown=breakdown,
        )

    lot_size = calculate_lot_size(sl_dist)
    return SignalDecision(
        status="SIGNAL",
        mode=mode_cfg.name,
        direction=direction,
        score=round(final_score, 2),
        entry_price=entry,
        entry_low=entry_low,
        entry_high=entry_high,
        sl=sl,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        lot_size=lot_size,
        ter=round(ter, 4),
        vcr=round(vcr, 4),
        atr=round(atr, 4),
        z_score=round(z_score, 4),
        rsi=round(rsi, 2),
        clv=round(clv, 4),
        signed_flow=round(signed_flow, 4),
        cost_to_sl_ratio=round(cost_ratio, 4),
        regime=regime,
        session=session,
        trailing_rule="BE @ TP1",
        data_source=data_source,
        rejection_reason="NONE",
        score_breakdown=breakdown,
        timestamp_utc=bar_ts,
        notes=f"entry_zone=[{entry_low:.2f},{entry_high:.2f}]",
    )


# =============================================================================
# 9. SQLITE PERSISTENCE, COOLDOWN, ANTI-FLIP-FLOP & NEAR-MISS TELEMETRY
# =============================================================================

def get_db_connection(db_path: str = str(CONFIG["DB_PATH"])) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at_utc TEXT NOT NULL,
            mode TEXT NOT NULL,
            direction TEXT NOT NULL,
            entry_price REAL NOT NULL,
            entry_low REAL NOT NULL,
            entry_high REAL NOT NULL,
            sl REAL NOT NULL,
            tp1 REAL NOT NULL,
            tp2 REAL NOT NULL,
            tp3 REAL NOT NULL,
            lot_size REAL NOT NULL,
            score REAL NOT NULL,
            ter REAL NOT NULL,
            vcr REAL NOT NULL,
            regime TEXT NOT NULL,
            session TEXT NOT NULL,
            data_source TEXT NOT NULL,
            trailing_rule TEXT NOT NULL,
            notes TEXT
        );

        CREATE TABLE IF NOT EXISTS scan_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scanned_at_utc TEXT NOT NULL,
            mode TEXT NOT NULL,
            status TEXT NOT NULL,
            candidate_direction TEXT,
            score REAL NOT NULL,
            rejection_reason TEXT NOT NULL,
            data_source TEXT NOT NULL,
            ter REAL NOT NULL,
            vcr REAL NOT NULL,
            session TEXT NOT NULL,
            regime TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS bot_kv (
            k TEXT PRIMARY KEY,
            v TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS backtest_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at_utc TEXT NOT NULL,
            mode TEXT NOT NULL,
            split_name TEXT NOT NULL,
            total_trades INTEGER NOT NULL,
            winrate_pct REAL NOT NULL,
            profit_factor REAL NOT NULL,
            net_return_pct REAL NOT NULL,
            max_drawdown_pct REAL NOT NULL,
            sharpe_per_trade REAL NOT NULL,
            params_json TEXT NOT NULL
        );
        """
    )
    conn.commit()


def check_cooldown_and_flipflop(
    conn: sqlite3.Connection, decision: SignalDecision, now_utc: datetime
) -> Tuple[bool, str]:
    if decision.status != "SIGNAL" or not decision.direction:
        return True, "NOT_A_SIGNAL"

    mode_cfg = MODE_CONFIGS[decision.mode]
    cur = conn.cursor()
    row = cur.execute(
        "SELECT created_at_utc, direction FROM signals WHERE mode = ? ORDER BY id DESC LIMIT 1",
        (decision.mode,),
    ).fetchone()

    if row is None:
        return True, "OK"

    last_dt = datetime.fromisoformat(row["created_at_utc"])
    if last_dt.tzinfo is None:
        last_dt = last_dt.replace(tzinfo=timezone.utc)
    elapsed_min = (now_utc - last_dt).total_seconds() / 60.0
    last_dir = row["direction"]

    if elapsed_min < mode_cfg.cooldown_minutes:
        return False, f"COOLDOWN_ACTIVE({elapsed_min:.1f}m<{mode_cfg.cooldown_minutes}m)"

    if last_dir != decision.direction and elapsed_min < mode_cfg.flip_flop_minutes:
        if decision.score < mode_cfg.flip_flop_override_score:
            return False, (
                f"ANTI_FLIP_FLOP_LOCK({last_dir}->{decision.direction},"
                f" {elapsed_min:.1f}m<{mode_cfg.flip_flop_minutes}m)"
            )

    return True, "OK"


def record_signal(conn: sqlite3.Connection, decision: SignalDecision, now_utc: datetime) -> int:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO signals (
            created_at_utc, mode, direction, entry_price, entry_low, entry_high,
            sl, tp1, tp2, tp3, lot_size, score, ter, vcr, regime, session,
            data_source, trailing_rule, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_utc.isoformat(),
            decision.mode,
            decision.direction,
            decision.entry_price,
            decision.entry_low,
            decision.entry_high,
            decision.sl,
            decision.tp1,
            decision.tp2,
            decision.tp3,
            decision.lot_size,
            decision.score,
            decision.ter,
            decision.vcr,
            decision.regime,
            decision.session,
            decision.data_source,
            decision.trailing_rule,
            decision.notes,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def record_scan_telemetry(conn: sqlite3.Connection, decision: SignalDecision, now_utc: datetime) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO scan_telemetry (
            scanned_at_utc, mode, status, candidate_direction, score,
            rejection_reason, data_source, ter, vcr, session, regime
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_utc.isoformat(),
            decision.mode,
            decision.status,
            decision.direction,
            decision.score,
            decision.rejection_reason,
            decision.data_source,
            decision.ter,
            decision.vcr,
            decision.session,
            decision.regime,
        ),
    )
    # Update near-miss highest score when rejected
    if decision.status != "SIGNAL" and decision.score > 0.0:
        best_row = cur.execute("SELECT v FROM bot_kv WHERE k = ?", (f"near_miss_{decision.mode}",)).fetchone()
        prev_best = json.loads(best_row["v"]) if best_row else {"score": 0.0}
        if decision.score >= float(prev_best.get("score", 0.0)):
            payload = {
                "score": decision.score,
                "direction": decision.direction or "NONE",
                "reason": decision.rejection_reason,
                "ter": decision.ter,
                "vcr": decision.vcr,
                "session": decision.session,
                "ts_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            }
            cur.execute(
                "INSERT OR REPLACE INTO bot_kv (k, v) VALUES (?, ?)",
                (f"near_miss_{decision.mode}", json.dumps(payload)),
            )
    conn.commit()


def get_telemetry_summary(conn: sqlite3.Connection) -> Dict[str, Any]:
    cur = conn.cursor()
    last_sig = cur.execute("SELECT * FROM signals ORDER BY id DESC LIMIT 1").fetchone()
    top_reasons = cur.execute(
        """
        SELECT rejection_reason, COUNT(*) AS cnt
        FROM scan_telemetry
        WHERE status != 'SIGNAL'
        GROUP BY rejection_reason
        ORDER BY cnt DESC
        LIMIT 3
        """
    ).fetchall()
    near_misses: Dict[str, Any] = {}
    for mode in MODE_CONFIGS.keys():
        row = cur.execute("SELECT v FROM bot_kv WHERE k = ?", (f"near_miss_{mode}",)).fetchone()
        if row:
            near_misses[mode] = json.loads(row["v"])

    latest_oos = cur.execute(
        "SELECT * FROM backtest_runs WHERE split_name = 'OOS' ORDER BY id DESC LIMIT 2"
    ).fetchall()

    return {
        "last_signal": dict(last_sig) if last_sig else None,
        "top_rejections": [(r["rejection_reason"], int(r["cnt"])) for r in top_reasons],
        "near_misses": near_misses,
        "latest_oos": [dict(r) for r in latest_oos],
    }


def forensic_audit_log(decision: SignalDecision, fetch_errors: Optional[List[str]] = None) -> None:
    record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "bar_ts_utc": decision.timestamp_utc.isoformat(),
        "mode": decision.mode,
        "status": decision.status,
        "direction": decision.direction,
        "score": decision.score,
        "rejection_reason": decision.rejection_reason,
        "data_source": decision.data_source,
        "session": decision.session,
        "regime": decision.regime,
        "metrics": {
            "ter": decision.ter,
            "vcr": decision.vcr,
            "atr": decision.atr,
            "z_score": decision.z_score,
            "rsi": decision.rsi,
            "clv": decision.clv,
            "signed_flow": decision.signed_flow,
            "cost_to_sl_ratio": decision.cost_to_sl_ratio,
        },
        "levels": {
            "entry": decision.entry_price,
            "sl": decision.sl,
            "tp1": decision.tp1,
            "tp2": decision.tp2,
            "tp3": decision.tp3,
            "lot": decision.lot_size,
        },
        "score_breakdown": decision.score_breakdown,
        "fetch_errors": fetch_errors or [],
    }
    logger.info("FORENSIC_AUDIT: %s", json.dumps(record, separators=(",", ":")))
    try:
        with open(str(CONFIG["AUDIT_LOG_PATH"]), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Could not write forensic audit log file: %s", exc)


# =============================================================================
# 10. TELEGRAM /check HANDLER (chat_id & update_id VALIDATED)
# =============================================================================

def process_telegram_check_commands(conn: sqlite3.Connection) -> int:
    token = CONFIG["TELEGRAM_BOT_TOKEN"]
    allowed_chat = CONFIG["TELEGRAM_CHAT_ID"]
    if not token or not allowed_chat:
        return 0

    cur = conn.cursor()
    row = cur.execute("SELECT v FROM bot_kv WHERE k = 'telegram_last_update_id'").fetchone()
    last_update_id = int(row["v"]) if row else 0

    try:
        resp = request_with_backoff(
            "GET",
            f"https://api.telegram.org/bot{token}/getUpdates",
            params={"offset": last_update_id + 1, "timeout": 2, "limit": 20},
        )
        data = resp.json()
    except Exception as exc:
        logger.warning("Telegram getUpdates failed: %s", exc)
        return 0

    if not data.get("ok"):
        return 0

    updates = data.get("result", [])
    processed = 0
    max_uid = last_update_id

    for upd in updates:
        uid = int(upd.get("update_id", 0))
        if uid <= last_update_id:
            continue
        max_uid = max(max_uid, uid)

        msg = upd.get("message") or upd.get("edited_message") or {}
        chat_id = str(msg.get("chat", {}).get("id", ""))
        text = str(msg.get("text", "")).strip()

        if chat_id != str(allowed_chat):
            continue

        if text.lower().startswith("/check"):
            summary = get_telemetry_summary(conn)
            lines = ["🛰 <b>XAUUSD BOT STATUS (/check)</b>"]
            last_sig = summary["last_signal"]
            if last_sig:
                lines.append(
                    f"📌 Sinyal Terakhir: <b>{last_sig['mode']} {last_sig['direction']}</b> "
                    f"@ <code>{last_sig['entry_price']:.2f}</code> (Skor {last_sig['score']:.0f}, {last_sig['created_at_utc'][:16]} UTC)"
                )
            else:
                lines.append("📌 Sinyal Terakhir: <code>Belum ada sinyal</code>")

            for mode_name, nm in summary["near_misses"].items():
                lines.append(
                    f"🎯 Near-Miss {mode_name}: <code>{nm['score']:.1f}/100</code> "
                    f"({nm['direction']}) | {nm['reason']} | TER={nm['ter']:.2f} VCR={nm['vcr']:.2f}"
                )

            if summary["top_rejections"]:
                rej_str = ", ".join(f"{r}({c})" for r, c in summary["top_rejections"])
                lines.append(f"🚫 Top Rejection: <code>{rej_str}</code>")

            if summary["latest_oos"]:
                for oos in summary["latest_oos"]:
                    lines.append(
                        f"📈 OOS {oos['mode']}: Trades={oos['total_trades']}, "
                        f"WR={oos['winrate_pct']:.1f}%, PF={oos['profit_factor']:.2f}, DD={oos['max_drawdown_pct']:.1f}%"
                    )

            send_telegram_message("\n".join(lines))
            processed += 1

    if max_uid > last_update_id:
        cur.execute(
            "INSERT OR REPLACE INTO bot_kv (k, v) VALUES ('telegram_last_update_id', ?)",
            (str(max_uid),),
        )
        conn.commit()

    return processed


# =============================================================================
# 11. REALISTIC BACKTEST, OUT-OF-SAMPLE GRID SEARCH & MATPLOTLIB CHART
# =============================================================================

def _align_mtf_htf_indices(
    ltf_df: pd.DataFrame, mtf_df: pd.DataFrame, htf_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Maps each LTF timestamp to the latest CLOSED/available MTF and HTF index
    strictly <= LTF timestamp (zero lookahead).
    """
    ltf_ts = ltf_df.index.asi8
    mtf_ts = mtf_df.index.asi8
    htf_ts = htf_df.index.asi8
    mtf_pos = np.searchsorted(mtf_ts, ltf_ts, side="right") - 1
    htf_pos = np.searchsorted(htf_ts, ltf_ts, side="right") - 1
    return mtf_pos, htf_pos


def run_backtest(
    ltf_df: pd.DataFrame,
    mtf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    mode_cfg: ModeConfig,
    *,
    param_overrides: Optional[Dict[str, float]] = None,
    split_name: str = "FULL",
    initial_balance: float = float(CONFIG["ACCOUNT_BALANCE"]),
) -> BacktestSummary:
    overrides = param_overrides or {}
    if len(ltf_df) < int(CONFIG["MIN_BARS_LTF"]) + 10:
        return BacktestSummary(
            mode=mode_cfg.name, split_name=split_name, total_trades=0, wins=0, losses=0,
            winrate_pct=0.0, profit_factor=0.0, net_return_pct=0.0, expectancy_usd=0.0,
            max_drawdown_pct=0.0, sharpe_per_trade=0.0, consistency_score=0.0,
            objective_score=-999.0, equity_curve=[initial_balance],
            equity_times=[datetime.now(timezone.utc)], drawdown_curve=[0.0],
            params_used=overrides,
        )

    mtf_pos_arr, htf_pos_arr = _align_mtf_htf_indices(ltf_df, mtf_df, htf_df)

    # Precompute strictly causal indicators once per backtest run for >20x speedup
    ltf_ind_full = compute_indicators(ltf_df)
    mtf_ind_full = compute_indicators(mtf_df)
    htf_ind_full = compute_indicators(htf_df)

    cached_m_idx = -1
    cached_m_struct: Optional[Dict[str, Any]] = None
    cached_h_idx = -1
    cached_h_struct: Optional[Dict[str, Any]] = None

    balance = float(initial_balance)
    peak_balance = balance
    equity_curve: List[float] = [balance]
    equity_times: List[datetime] = [ltf_df.index[0].to_pydatetime()]
    drawdown_curve: List[float] = [0.0]
    trade_pnls: List[float] = []

    last_trade_bar = -1000
    last_trade_dir: Optional[str] = None
    cooldown_bars = max(2, mode_cfg.cooldown_minutes // (5 if mode_cfg.ltf_interval == "5m" else 15))
    flip_bars = max(4, mode_cfg.flip_flop_minutes // (5 if mode_cfg.ltf_interval == "5m" else 15))

    i = int(CONFIG["MIN_BARS_LTF"])
    n = len(ltf_df)
    step_stride = 2 if mode_cfg.name == "SCALPING" else 3

    while i < n - 3:
        m_idx = int(mtf_pos_arr[i])
        h_idx = int(htf_pos_arr[i])
        if m_idx < int(CONFIG["MIN_BARS_MTF"]) or h_idx < int(CONFIG["MIN_BARS_HTF"]):
            i += 1
            continue

        ltf_slice = ltf_ind_full.iloc[max(0, i - 140): i + 1]
        mtf_slice = mtf_ind_full.iloc[max(0, m_idx - 100): m_idx + 1]
        htf_slice = htf_ind_full.iloc[max(0, h_idx - 80): h_idx + 1]

        if m_idx != cached_m_idx:
            cached_m_struct = analyze_market_structure(mtf_slice)
            cached_m_idx = m_idx
        if h_idx != cached_h_idx:
            cached_h_struct = analyze_market_structure(htf_slice)
            cached_h_idx = h_idx

        bar_ts = ltf_df.index[i].to_pydatetime()
        dec = evaluate_signal(
            ltf_slice, mtf_slice, htf_slice, mode_cfg,
            data_source="backtest", basis_penalty=0.0,
            now_utc=bar_ts, check_market_hours=False, param_overrides=overrides,
            precomputed=True,
            mtf_struct_override=cached_m_struct,
            htf_struct_override=cached_h_struct,
        )

        if dec.status != "SIGNAL" or not dec.direction:
            i += step_stride
            continue

        if (i - last_trade_bar) < cooldown_bars:
            i += 1
            continue
        if last_trade_dir and last_trade_dir != dec.direction and (i - last_trade_bar) < flip_bars:
            if dec.score < mode_cfg.flip_flop_override_score:
                i += 1
                continue

        # Realistic next-bar open execution + spread & volatility-scaled slippage
        fill_bar = ltf_df.iloc[i + 1]
        raw_open = float(fill_bar["open"])
        if abs(raw_open - dec.entry_price) > mode_cfg.max_entry_drift_atr * max(dec.atr, 0.1):
            i += 1
            continue

        sess_cfg = SESSION_PARAMS[dec.session]
        half_spread = float(sess_cfg["half_spread_usd"])
        slippage = float(sess_cfg["slippage_usd"]) * max(1.0, dec.vcr)

        sl_dist = abs(dec.entry_price - dec.sl)
        if dec.direction == "BUY":
            exec_entry = raw_open + half_spread + slippage
            sl_lvl = exec_entry - sl_dist
            tp1_lvl = exec_entry + sl_dist * float(overrides.get("tp1_rr", mode_cfg.tp1_rr))
            tp2_lvl = exec_entry + sl_dist * float(overrides.get("tp2_rr", mode_cfg.tp2_rr))
            tp3_lvl = exec_entry + sl_dist * float(overrides.get("tp3_rr", mode_cfg.tp3_rr))
        else:
            exec_entry = raw_open - half_spread - slippage
            sl_lvl = exec_entry + sl_dist
            tp1_lvl = exec_entry - sl_dist * float(overrides.get("tp1_rr", mode_cfg.tp1_rr))
            tp2_lvl = exec_entry - sl_dist * float(overrides.get("tp2_rr", mode_cfg.tp2_rr))
            tp3_lvl = exec_entry - sl_dist * float(overrides.get("tp3_rr", mode_cfg.tp3_rr))

        lot = calculate_lot_size(sl_dist, account_balance=balance)
        contract = float(CONFIG["CONTRACT_SIZE"])

        # Partial scaling simulation: 40% TP1 (move SL -> BE), 35% TP2, 25% TP3
        rem_frac = 1.0
        tp1_hit = False
        tp2_hit = False
        active_sl = sl_lvl
        trade_pnl = 0.0
        exit_bar_idx = min(n - 1, i + 48)

        for j in range(i + 1, min(n, i + 49)):
            b = ltf_df.iloc[j]
            b_high = float(b["high"])
            b_low = float(b["low"])

            if dec.direction == "BUY":
                # Conservative SL-first tie-breaking
                if b_low <= active_sl:
                    trade_pnl += (active_sl - half_spread - exec_entry) * lot * contract * rem_frac
                    rem_frac = 0.0
                    exit_bar_idx = j
                    break
                if not tp1_hit and b_high >= tp1_lvl:
                    trade_pnl += (tp1_lvl - half_spread - exec_entry) * lot * contract * 0.40
                    rem_frac -= 0.40
                    tp1_hit = True
                    active_sl = exec_entry + half_spread  # BE @ TP1
                if not tp2_hit and b_high >= tp2_lvl:
                    trade_pnl += (tp2_lvl - half_spread - exec_entry) * lot * contract * 0.35
                    rem_frac -= 0.35
                    tp2_hit = True
                if b_high >= tp3_lvl:
                    trade_pnl += (tp3_lvl - half_spread - exec_entry) * lot * contract * rem_frac
                    rem_frac = 0.0
                    exit_bar_idx = j
                    break
            else:
                if b_high >= active_sl:
                    trade_pnl += (exec_entry - (active_sl + half_spread)) * lot * contract * rem_frac
                    rem_frac = 0.0
                    exit_bar_idx = j
                    break
                if not tp1_hit and b_low <= tp1_lvl:
                    trade_pnl += (exec_entry - (tp1_lvl + half_spread)) * lot * contract * 0.40
                    rem_frac -= 0.40
                    tp1_hit = True
                    active_sl = exec_entry - half_spread  # BE @ TP1
                if not tp2_hit and b_low <= tp2_lvl:
                    trade_pnl += (exec_entry - (tp2_lvl + half_spread)) * lot * contract * 0.35
                    rem_frac -= 0.35
                    tp2_hit = True
                if b_low <= tp3_lvl:
                    trade_pnl += (exec_entry - (tp3_lvl + half_spread)) * lot * contract * rem_frac
                    rem_frac = 0.0
                    exit_bar_idx = j
                    break

        if rem_frac > 0.0:
            last_close = float(ltf_df.iloc[exit_bar_idx]["close"])
            if dec.direction == "BUY":
                trade_pnl += (last_close - half_spread - exec_entry) * lot * contract * rem_frac
            else:
                trade_pnl += (exec_entry - (last_close + half_spread)) * lot * contract * rem_frac

        balance += trade_pnl
        peak_balance = max(peak_balance, balance)
        dd_pct = ((peak_balance - balance) / (peak_balance + float(CONFIG["EPSILON"]))) * 100.0
        trade_pnls.append(trade_pnl)
        equity_curve.append(balance)
        equity_times.append(ltf_df.index[exit_bar_idx].to_pydatetime())
        drawdown_curve.append(dd_pct)

        last_trade_bar = exit_bar_idx
        last_trade_dir = dec.direction
        i = exit_bar_idx + 1

    total_trades = len(trade_pnls)
    wins = sum(1 for p in trade_pnls if p > 0.0)
    losses = sum(1 for p in trade_pnls if p <= 0.0)
    winrate_pct = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(p for p in trade_pnls if p > 0.0)
    gross_loss = abs(sum(p for p in trade_pnls if p < 0.0))
    profit_factor = (gross_profit / (gross_loss + float(CONFIG["EPSILON"]))) if gross_loss > 0 else (3.0 if gross_profit > 0 else 0.0)
    net_return_pct = ((balance - initial_balance) / (initial_balance + float(CONFIG["EPSILON"]))) * 100.0
    expectancy = (sum(trade_pnls) / total_trades) if total_trades > 0 else 0.0
    max_dd_pct = max(drawdown_curve) if drawdown_curve else 0.0

    if total_trades >= 2:
        pnl_arr = np.array(trade_pnls, dtype=float)
        sharpe_trade = float(np.mean(pnl_arr) / (np.std(pnl_arr, ddof=1) + float(CONFIG["EPSILON"]))) * math.sqrt(total_trades)
        chunks = np.array_split(pnl_arr, min(3, total_trades))
        chunk_sums = [float(np.sum(c)) for c in chunks]
        neg_chunks = sum(1 for s in chunk_sums if s < 0.0)
        consistency = max(0.0, 1.0 - 0.25 * neg_chunks - float(np.std(chunk_sums)) / (abs(initial_balance) * 0.05 + 1.0))
    else:
        sharpe_trade = 0.0
        consistency = 0.0

    low_trade_penalty = 25.0 if total_trades < 6 else 0.0
    objective = (
        net_return_pct
        - 1.5 * max_dd_pct
        + 6.0 * min(profit_factor, 3.0)
        + 8.0 * consistency
        - low_trade_penalty
    )

    return BacktestSummary(
        mode=mode_cfg.name,
        split_name=split_name,
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        winrate_pct=round(winrate_pct, 2),
        profit_factor=round(profit_factor, 2),
        net_return_pct=round(net_return_pct, 2),
        expectancy_usd=round(expectancy, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        sharpe_per_trade=round(sharpe_trade, 2),
        consistency_score=round(consistency, 3),
        objective_score=round(objective, 3),
        equity_curve=equity_curve,
        equity_times=equity_times,
        drawdown_curve=drawdown_curve,
        params_used=overrides,
    )


def run_grid_search_oos(
    ltf_df: pd.DataFrame,
    mtf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    mode_cfg: ModeConfig,
) -> Tuple[BacktestSummary, BacktestSummary]:
    split_idx = int(len(ltf_df) * 0.70)
    is_ltf = ltf_df.iloc[:split_idx].copy()
    # Provide warm-up buffer before OOS start for indicators, simulate only from split_idx
    oos_ltf = ltf_df.iloc[max(0, split_idx - int(CONFIG["MIN_BARS_LTF"])):].copy()

    param_grid = []
    for ms in (mode_cfg.min_score - 3.0, mode_cfg.min_score, mode_cfg.min_score + 4.0):
        for sl_m in (mode_cfg.sl_atr_mult - 0.2, mode_cfg.sl_atr_mult, mode_cfg.sl_atr_mult + 0.3):
            for tp1_r in (mode_cfg.tp1_rr, mode_cfg.tp1_rr + 0.2):
                param_grid.append({"min_score": ms, "sl_atr_mult": sl_m, "tp1_rr": tp1_r})

    best_is: Optional[BacktestSummary] = None
    for params in param_grid:
        res = run_backtest(is_ltf, mtf_df, htf_df, mode_cfg, param_overrides=params, split_name="IS")
        if best_is is None or res.objective_score > best_is.objective_score:
            best_is = res

    assert best_is is not None
    oos_res = run_backtest(
        oos_ltf, mtf_df, htf_df, mode_cfg,
        param_overrides=best_is.params_used,
        split_name="OOS",
        initial_balance=best_is.equity_curve[-1] if best_is.equity_curve else float(CONFIG["ACCOUNT_BALANCE"]),
    )
    return best_is, oos_res


def generate_backtest_chart(
    summaries: List[Tuple[BacktestSummary, BacktestSummary]],
    output_path: str = str(CONFIG["PLOT_PATH"]),
) -> str:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=False)
    fig.patch.set_facecolor("#0d1117")
    ax1.set_facecolor("#11161f")
    ax2.set_facecolor("#11161f")

    palette = {"SCALPING": ("#38bdf8", "#818cf8"), "SWING": ("#f59e0b", "#34d399")}
    kpi_lines: List[str] = []

    has_plotted_curve = False
    for is_res, oos_res in summaries:
        c_is, c_oos = palette.get(is_res.mode, ("#38bdf8", "#34d399"))
        if len(is_res.equity_curve) >= 2:
            ax1.plot(is_res.equity_times, is_res.equity_curve, color=c_is, lw=2.0, label=f"{is_res.mode} In-Sample")
            ax2.fill_between(is_res.equity_times, is_res.drawdown_curve, 0.0, color=c_is, alpha=0.28)
            has_plotted_curve = True
        if len(oos_res.equity_curve) >= 2:
            ax1.plot(oos_res.equity_times, oos_res.equity_curve, color=c_oos, lw=2.2, linestyle="--", label=f"{oos_res.mode} Out-of-Sample")
            ax2.fill_between(oos_res.equity_times, oos_res.drawdown_curve, 0.0, color=c_oos, alpha=0.35)
            has_plotted_curve = True
            if oos_res.equity_times:
                ax1.axvline(oos_res.equity_times[0], color="#94a3b8", linestyle=":", alpha=0.7)

        kpi_lines.append(
            f"{is_res.mode} | IS: {is_res.total_trades}t WR {is_res.winrate_pct:.1f}% PF {is_res.profit_factor:.2f} DD {is_res.max_drawdown_pct:.1f}% | "
            f"OOS: {oos_res.total_trades}t WR {oos_res.winrate_pct:.1f}% PF {oos_res.profit_factor:.2f} Ret {oos_res.net_return_pct:+.1f}%"
        )

    if not has_plotted_curve:
        ax1.text(
            0.5, 0.5,
            "0 Qualifying Trades in Historical Window (Strict Anti-Mugen Filter)",
            transform=ax1.transAxes, ha="center", va="center", color="#94a3b8", fontsize=11,
        )

    ax1.set_title("XAUUSD Quantitative Strategy — In-Sample vs Out-of-Sample Equity (Spread + Slippage)", fontsize=12, fontweight="bold", color="#f8fafc")
    ax1.set_ylabel("Equity (USD)", color="#cbd5e1")
    ax1.grid(True, alpha=0.15)
    if has_plotted_curve:
        ax1.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#334155")

    ax2.set_title("Underwater Drawdown (%)", fontsize=10, color="#cbd5e1")
    ax2.set_ylabel("DD %", color="#cbd5e1")
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.15)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    if kpi_lines:
        fig.text(0.015, 0.012, "\n".join(kpi_lines), fontsize=8.5, color="#e2e8f0", family="monospace")

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(output_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


# =============================================================================
# 12. LIVE ORCHESTRATION & BACKTEST RUNNER
# =============================================================================

def run_live_scan(conn: sqlite3.Connection) -> List[SignalDecision]:
    _FETCH_CACHE.clear()
    now_utc = datetime.now(timezone.utc)
    decisions: List[SignalDecision] = []

    for mode_name, mode_cfg in MODE_CONFIGS.items():
        ltf_res = fetch_ohlcv_with_failover(
            mode_cfg.ltf_interval, mode_cfg.ltf_lookback_bars, int(CONFIG["MIN_BARS_LTF"]), mode_cfg.max_stale_minutes, now_utc
        )
        mtf_res = fetch_ohlcv_with_failover(
            mode_cfg.mtf_interval, mode_cfg.mtf_lookback_bars, int(CONFIG["MIN_BARS_MTF"]), max(mode_cfg.max_stale_minutes, 90), now_utc
        )
        htf_res = fetch_ohlcv_with_failover(
            mode_cfg.htf_interval, mode_cfg.htf_lookback_bars, int(CONFIG["MIN_BARS_HTF"]), 300, now_utc
        )

        if ltf_res.df is None or mtf_res.df is None or htf_res.df is None:
            session = get_trading_session(now_utc)
            dec = _make_rejected_decision(
                mode_name, "DATA_UNAVAILABLE", "ALL_FREE_SOURCES_FAILED", now_utc, session, ltf_res.source_name
            )
            record_scan_telemetry(conn, dec, now_utc)
            forensic_audit_log(dec, ltf_res.error_chain + mtf_res.error_chain + htf_res.error_chain)
            decisions.append(dec)
            continue

        dec = evaluate_signal(
            ltf_res.df, mtf_res.df, htf_res.df, mode_cfg,
            data_source=ltf_res.source_name,
            basis_penalty=ltf_res.calibration.basis_penalty,
            now_utc=now_utc,
            check_market_hours=True,
        )

        if dec.status == "SIGNAL":
            allowed, gate_reason = check_cooldown_and_flipflop(conn, dec, now_utc)
            if not allowed:
                dec.status = "NO_SIGNAL"
                dec.rejection_reason = gate_reason

        record_scan_telemetry(conn, dec, now_utc)
        forensic_audit_log(dec, ltf_res.error_chain)
        decisions.append(dec)

        # NO SPAM on NO_SIGNAL: only dispatch notifications on valid SIGNAL
        if dec.status == "SIGNAL":
            record_signal(conn, dec, now_utc)
            msg = format_signal_telegram(dec)
            send_telegram_message(msg)
            send_discord_message(msg)

    return decisions


def run_full_backtest_pipeline(conn: sqlite3.Connection) -> List[Tuple[BacktestSummary, BacktestSummary]]:
    _FETCH_CACHE.clear()
    now_utc = datetime.now(timezone.utc)
    pairs: List[Tuple[BacktestSummary, BacktestSummary]] = []

    for mode_name, mode_cfg in MODE_CONFIGS.items():
        ltf_res = fetch_ohlcv_with_failover(mode_cfg.ltf_interval, 900, int(CONFIG["MIN_BARS_LTF"]), 60 * 72, now_utc)
        mtf_res = fetch_ohlcv_with_failover(mode_cfg.mtf_interval, 600, int(CONFIG["MIN_BARS_MTF"]), 60 * 72, now_utc)
        htf_res = fetch_ohlcv_with_failover(mode_cfg.htf_interval, 300, int(CONFIG["MIN_BARS_HTF"]), 60 * 72, now_utc)

        if ltf_res.df is None or mtf_res.df is None or htf_res.df is None:
            logger.warning("Skipping backtest for %s due to insufficient free data.", mode_name)
            continue

        is_res, oos_res = run_grid_search_oos(ltf_res.df, mtf_res.df, htf_res.df, mode_cfg)
        pairs.append((is_res, oos_res))

        cur = conn.cursor()
        for res in (is_res, oos_res):
            cur.execute(
                """
                INSERT INTO backtest_runs (
                    run_at_utc, mode, split_name, total_trades, winrate_pct,
                    profit_factor, net_return_pct, max_drawdown_pct, sharpe_per_trade, params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc.isoformat(), res.mode, res.split_name, res.total_trades,
                    res.winrate_pct, res.profit_factor, res.net_return_pct,
                    res.max_drawdown_pct, res.sharpe_per_trade, json.dumps(res.params_used),
                ),
            )
        conn.commit()

    if pairs:
        generate_backtest_chart(pairs, str(CONFIG["PLOT_PATH"]))
    return pairs


def _should_refresh_backtest(conn: sqlite3.Connection) -> bool:
    if not os.path.exists(str(CONFIG["PLOT_PATH"])):
        return True
    row = conn.execute("SELECT run_at_utc FROM backtest_runs ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return True
    last_bt = datetime.fromisoformat(row["run_at_utc"])
    if last_bt.tzinfo is None:
        last_bt = last_bt.replace(tzinfo=timezone.utc)
    hours_old = (datetime.now(timezone.utc) - last_bt).total_seconds() / 3600.0
    return hours_old >= float(CONFIG["BACKTEST_REFRESH_HOURS"])


# =============================================================================
# 13. DETERMINISTIC OFFLINE SELF-CHECK SUITE
# =============================================================================

def _make_synthetic_ohlcv(
    bars: int,
    freq: str,
    start_price: float = 2650.0,
    drift_per_bar: float = 0.0,
    noise_amp: float = 1.8,
    end_dt: Optional[datetime] = None,
) -> pd.DataFrame:
    end_dt = end_dt or datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc)  # Wednesday LDN_NY_OVERLAP
    idx = pd.date_range(end=end_dt, periods=bars, freq=freq, tz="UTC")
    rng = np.random.default_rng(42)
    closes = [start_price]
    for i in range(1, bars):
        wave = math.sin(i / 4.0) * (noise_amp * 0.45)
        step = drift_per_bar + wave + float(rng.normal(0.0, noise_amp * 0.25))
        closes.append(max(1200.0, closes[-1] + step))
    close_arr = np.array(closes)
    open_arr = np.roll(close_arr, 1)
    open_arr[0] = start_price - drift_per_bar
    high_arr = np.maximum(open_arr, close_arr) + abs(noise_amp) * 0.55
    low_arr = np.minimum(open_arr, close_arr) - abs(noise_amp) * 0.55
    vol_arr = rng.uniform(50.0, 250.0, size=bars)
    return pd.DataFrame(
        {"open": open_arr, "high": high_arr, "low": low_arr, "close": close_arr, "volume": vol_arr},
        index=idx,
    )


def run_self_check() -> None:
    logger.info("Running deterministic offline run_self_check()...")

    # 1. Price ordering validator
    assert validate_price_levels("BUY", 2650.0, 2642.0, 2660.0, 2668.0, 2678.0)[0] is True
    assert validate_price_levels("BUY", 2650.0, 2655.0, 2660.0, 2668.0, 2678.0)[0] is False
    assert validate_price_levels("SELL", 2650.0, 2658.0, 2640.0, 2632.0, 2620.0)[0] is True
    assert validate_price_levels("SELL", 2650.0, 2648.0, 2640.0, 2632.0, 2620.0)[0] is False

    # 2. Lot sizing in exact 0.01 increments, min 0.01
    for bal, sl_d in [(100.0, 50.0), (1000.0, 10.0), (5000.0, 4.5), (100000.0, 2.0)]:
        lot = calculate_lot_size(sl_d, account_balance=bal, risk_pct=0.01)
        assert lot >= 0.01, f"Lot below minimum: {lot}"
        assert abs(round(lot * 100) - lot * 100) < 1e-6, f"Lot not multiple of 0.01: {lot}"

    # 3. OHLCV normalization (MultiIndex, UTC, NaN/inf, OHLC consistency)
    raw_idx = pd.date_range("2026-06-10 10:00", periods=5, freq="5min")
    mi_cols = pd.MultiIndex.from_tuples(
        [("Open", "XAUUSD=X"), ("High", "XAUUSD=X"), ("Low", "XAUUSD=X"), ("Close", "XAUUSD=X"), ("Volume", "XAUUSD=X")]
    )
    dirty_df = pd.DataFrame(
        [
            [2650.0, 2649.0, 2651.0, 2650.5, 10.0],  # inverted high/low repaired
            [np.nan, 2652.0, 2648.0, 2651.0, 12.0],  # NaN dropped
            [2651.0, np.inf, 2649.0, 2652.0, 15.0],  # inf dropped
            [2652.0, 2655.0, 2650.0, 2654.0, 20.0],
            [2654.0, 2656.0, 2653.0, 2655.0, 25.0],
        ],
        index=raw_idx,
        columns=mi_cols,
    )
    cleaned = normalize_ohlcv(dirty_df)
    assert len(cleaned) == 3
    assert cleaned.index.tz is not None and str(cleaned.index.tz) == "UTC"
    assert (cleaned["high"] >= cleaned[["open", "close"]].max(axis=1)).all()
    assert (cleaned["low"] <= cleaned[["open", "close"]].min(axis=1)).all()

    # 4. Zero-division safety & NO_SIGNAL on flat / insufficient / dead-ATR data
    open_now = datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc)
    flat_ltf = _make_synthetic_ohlcv(120, "5min", start_price=2650.0, drift_per_bar=0.0, noise_amp=0.0, end_dt=open_now)
    flat_mtf = _make_synthetic_ohlcv(90, "15min", start_price=2650.0, drift_per_bar=0.0, noise_amp=0.0, end_dt=open_now)
    flat_htf = _make_synthetic_ohlcv(60, "1h", start_price=2650.0, drift_per_bar=0.0, noise_amp=0.0, end_dt=open_now)
    dead_dec = evaluate_signal(flat_ltf, flat_mtf, flat_htf, MODE_CONFIGS["SCALPING"], now_utc=open_now)
    assert dead_dec.status == "NO_SIGNAL" and "DEAD_VOLATILITY" in dead_dec.rejection_reason

    short_dec = evaluate_signal(flat_ltf.head(10), flat_mtf, flat_htf, MODE_CONFIGS["SCALPING"], now_utc=open_now)
    assert short_dec.status == "INSUFFICIENT_DATA"

    # Weekend market closure check
    sat_now = datetime(2026, 6, 13, 12, 0, tzinfo=timezone.utc)
    wk_dec = evaluate_signal(flat_ltf, flat_mtf, flat_htf, MODE_CONFIGS["SCALPING"], now_utc=sat_now)
    assert wk_dec.status == "NO_SIGNAL" and wk_dec.rejection_reason == "MARKET_CLOSED_WEEKEND"

    # 5. Strong uptrend synthetic test + SQLite cooldown/anti-flip-flop + offline backtest
    trend_ltf = _make_synthetic_ohlcv(260, "5min", start_price=2610.0, drift_per_bar=0.35, noise_amp=1.6, end_dt=open_now)
    trend_mtf = _make_synthetic_ohlcv(140, "15min", start_price=2590.0, drift_per_bar=0.70, noise_amp=2.2, end_dt=open_now)
    trend_htf = _make_synthetic_ohlcv(90, "1h", start_price=2550.0, drift_per_bar=1.40, noise_amp=3.2, end_dt=open_now)
    sig_dec = evaluate_signal(trend_ltf, trend_mtf, trend_htf, MODE_CONFIGS["SCALPING"], now_utc=open_now)
    assert sig_dec.status == "SIGNAL" and sig_dec.direction == "BUY", f"Expected BUY trend signal, got {sig_dec}"
    assert validate_price_levels("BUY", sig_dec.entry_price, sig_dec.sl, sig_dec.tp1, sig_dec.tp2, sig_dec.tp3)[0]

    # Verify precomputed parity (zero divergence between live and fast backtest path)
    sig_dec_pre = evaluate_signal(
        compute_indicators(trend_ltf),
        compute_indicators(trend_mtf),
        compute_indicators(trend_htf),
        MODE_CONFIGS["SCALPING"],
        now_utc=open_now,
        precomputed=True,
    )
    assert abs(sig_dec.score - sig_dec_pre.score) < 1e-6 and sig_dec.direction == sig_dec_pre.direction

    # Verify 1-row spot BBO anchor calibration
    anchor_1row = pd.DataFrame(
        {"open": [2660.0], "high": [2660.0], "low": [2660.0], "close": [2660.0], "volume": [0.0]},
        index=pd.DatetimeIndex([pd.Timestamp(open_now)]).as_unit("ns"),
    )
    cal_df, cal_info = calibrate_proxy_to_spot(trend_ltf, anchor_1row, 4.0)
    assert cal_info.applied is True and abs(float(cal_df["close"].iloc[-1]) - 2660.0) < 1e-4

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        test_conn = get_db_connection(tmp_db.name)
        init_db(test_conn)
        record_signal(test_conn, sig_dec, open_now)
        ok_cd, reason_cd = check_cooldown_and_flipflop(test_conn, sig_dec, open_now)
        assert ok_cd is False and "COOLDOWN_ACTIVE" in reason_cd
        test_conn.close()

    bt_res = run_backtest(trend_ltf, trend_mtf, trend_htf, MODE_CONFIGS["SCALPING"], split_name="SELF_CHECK")
    assert len(bt_res.equity_curve) >= 1 and math.isfinite(bt_res.net_return_pct)

    logger.info("All deterministic offline self-checks PASSED.")


# =============================================================================
# 14. MAIN ENTRYPOINT
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description="XAUUSD Quantitative Signal & Backtest Bot")
    parser.add_argument(
        "--mode",
        choices=["live", "backtest", "self-check", "all"],
        default="all",
        help="Execution mode",
    )
    args = parser.parse_args()

    if args.mode == "self-check":
        run_self_check()
        return 0

    conn = get_db_connection()
    try:
        init_db(conn)
        if args.mode == "live":
            run_live_scan(conn)
            process_telegram_check_commands(conn)
        elif args.mode == "backtest":
            run_full_backtest_pipeline(conn)
        elif args.mode == "all":
            run_self_check()
            run_live_scan(conn)
            if _should_refresh_backtest(conn):
                run_full_backtest_pipeline(conn)
            process_telegram_check_commands(conn)
    except Exception as exc:
        report_critical_error(f"main({args.mode})", exc)
        return 1
    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
