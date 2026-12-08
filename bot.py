import hashlib
import json
import logging
import math
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# 1. KONFIGURASI TERPUSAT XAUUSD (GOLD)
# ==============================================================================

SYMBOL: str = "XAUUSD"
DISPLAY_NAME: str = "XAUUSD"

# Modal, risiko, kontrak & lot
ACCOUNT_BALANCE: float = float(os.getenv("ACCOUNT_BALANCE", "1000.0"))
RISK_PER_TRADE_PCT: float = float(os.getenv("RISK_PER_TRADE_PCT", "1.0"))
CONTRACT_SIZE: float = float(os.getenv("XAU_CONTRACT_SIZE", "100.0"))
PIP_VALUE_PER_LOT_PER_POINT: float = float(os.getenv("XAU_PIP_VALUE_PER_LOT_PER_POINT", "100.0"))
MIN_LOT_SIZE: float = 0.01
LOT_STEP: float = 0.01

# Kalibrasi harga & biaya realistis XAUUSD
PRICE_OFFSET: float = float(os.getenv("XAU_PRICE_OFFSET", "0.0"))
PRICE_MULTIPLIER: float = float(os.getenv("XAU_PRICE_MULTIPLIER", "1.0"))
SPREAD_POINTS: float = float(os.getenv("XAU_SPREAD_POINTS", "0.35"))
SLIPPAGE_POINTS: float = float(os.getenv("XAU_SLIPPAGE_POINTS", "0.15"))
MIN_ATR_PCT: float = float(os.getenv("XAU_MIN_ATR_PCT", "0.00030"))

# Filter Sesi Likuiditas London & New York (UTC)
# London ~ 07:00-16:00 UTC | New York ~ 12:00-21:00 UTC (Overlap ~ 12:00-16:00 UTC)
ENABLE_LONDON_NY_SESSION_FILTER: bool = os.getenv("ENABLE_SESSION_FILTER", "false").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
LONDON_SESSION_UTC: Tuple[int, int] = (7, 16)
NEWYORK_SESSION_UTC: Tuple[int, int] = (12, 21)
SESSION_BONUS_POINTS: float = 4.0

# Sumber data gratis berurutan (failover otomatis)
FREE_DATA_SOURCES: List[str] = [
    "yfinance_spot:XAUUSD=X",
    "biquote_ohlc:XAUUSD",
    "binance_paxg_klines:PAXGUSDT",
    "yfinance_futures_fallback:GC=F",
    "stooq_csv:XAUUSD",
]
PROXY_BASIS_PENALTY_POINTS: float = 4.0
FUTURES_BASIS_PENALTY_POINTS: float = 5.0

# Path penyimpanan & eksekusi
DB_PATH: str = os.getenv("TRADING_DB_PATH", "trading_signals.db")
CHART_PATH: str = os.getenv("BACKTEST_CHART_PATH", "backtest_performance.png")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
DEFAULT_RUN_MODE: str = os.getenv("RUN_MODE", "BOTH").upper()  # SCALPING | SWING | BOTH
ENABLE_BACKTEST_DEFAULT: bool = os.getenv("ENABLE_BACKTEST", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Batas waktu & kesegaran data (UTC)
MAX_STALE_SECONDS_INTRADAY: int = 3600
MAX_STALE_SECONDS_SWING: int = 21600
HTTP_TIMEOUT_SECONDS: int = 12
HTTP_RETRIES: int = 2
BACKTEST_BARS_LIMIT: int = 260
OUT_OF_SAMPLE_RATIO: float = 0.30

# Telegram & Discord
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()
DISCORD_WEBHOOK_URL: str = os.getenv("DISCORD_WEBHOOK_URL", "").strip()


@dataclass(frozen=True)
class ModeConfig:
    name: str
    label: str
    primary_interval: str
    confirm_interval: str
    primary_period: str
    confirm_period: str
    min_bars: int
    swing_window: int
    atr_period: int
    zscore_window: int
    ter_window: int
    min_ter_threshold: float
    sl_atr_mult: float
    min_sl_atr_mult: float
    tp1_atr_mult: float
    tp2_atr_mult: float
    tp3_atr_mult: float
    entry_zone_atr_mult: float
    min_confluence_score: float
    flip_override_score: float
    cooldown_minutes: int
    anti_flip_flop_minutes: int
    trail_rule_short: str
    require_session_filter: bool = False


MODE_CONFIGS: Dict[str, ModeConfig] = {
    "SCALPING": ModeConfig(
        name="SCALPING",
        label="SCALP",
        primary_interval="5m",
        confirm_interval="1h",
        primary_period="10d",
        confirm_period="30d",
        min_bars=90,
        swing_window=3,
        atr_period=14,
        zscore_window=20,
        ter_window=12,
        min_ter_threshold=0.25,
        sl_atr_mult=1.25,
        min_sl_atr_mult=0.75,
        tp1_atr_mult=1.35,
        tp2_atr_mult=2.50,
        tp3_atr_mult=3.80,
        entry_zone_atr_mult=0.72,
        min_confluence_score=62.0,
        flip_override_score=76.0,
        cooldown_minutes=20,
        anti_flip_flop_minutes=35,
        trail_rule_short="BE @ TP1",
        require_session_filter=True,
    ),
    "SWING": ModeConfig(
        name="SWING",
        label="SWING",
        primary_interval="1h",
        confirm_interval="1d",
        primary_period="60d",
        confirm_period="180d",
        min_bars=100,
        swing_window=4,
        atr_period=14,
        zscore_window=24,
        ter_window=14,
        min_ter_threshold=0.35,
        sl_atr_mult=1.60,
        min_sl_atr_mult=1.10,
        tp1_atr_mult=2.00,
        tp2_atr_mult=3.60,
        tp3_atr_mult=5.20,
        entry_zone_atr_mult=0.85,
        min_confluence_score=66.0,
        flip_override_score=82.0,
        cooldown_minutes=120,
        anti_flip_flop_minutes=180,
        trail_rule_short="BE -> Trail @ TP1",
        require_session_filter=False,
    ),
}


# ==============================================================================
# 2. LOGGING & UTILITAS WAKTU UTC + SESI PASAR
# ==============================================================================

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("XAUUSD_MTF_SSRE")

# Redam noise log internal yfinance saat gagal/throttle di runner cloud
_yf_logger = logging.getLogger("yfinance")
_yf_logger.setLevel(logging.CRITICAL)
_yf_logger.propagate = False


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_hhmm() -> str:
    return utc_now().strftime("%H:%M")


def parse_iso_utc(ts_str: Optional[str]) -> Optional[datetime]:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def fmt_gold_price(val: float) -> str:
    return f"{float(val):.2f}"


def get_active_gold_session_utc(dt_utc: Optional[datetime] = None) -> str:
    now_dt = dt_utc or utc_now()
    hour = now_dt.hour
    in_london = LONDON_SESSION_UTC[0] <= hour < LONDON_SESSION_UTC[1]
    in_ny = NEWYORK_SESSION_UTC[0] <= hour < NEWYORK_SESSION_UTC[1]

    if in_london and in_ny:
        return "LDN_NY_OVERLAP"
    if in_london:
        return "LONDON"
    if in_ny:
        return "NEW_YORK"
    return "OFF_PEAK"


def is_in_london_or_ny_session(dt_utc: Optional[datetime] = None) -> bool:
    return get_active_gold_session_utc(dt_utc) in ("LDN_NY_OVERLAP", "LONDON", "NEW_YORK")


# ==============================================================================
# 3. PENYIMPANAN PERSISTEN SQLITE (trading_signals.db)
# ==============================================================================

class SignalDatabase:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS active_state (
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp1_price REAL NOT NULL,
                    tp2_price REAL NOT NULL,
                    tp3_price REAL NOT NULL,
                    lot_size REAL NOT NULL,
                    confluence_score REAL NOT NULL,
                    regime TEXT NOT NULL,
                    ter_value REAL NOT NULL,
                    signal_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (symbol, mode)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    direction TEXT,
                    entry_price REAL,
                    sl_price REAL,
                    tp1_price REAL,
                    tp2_price REAL,
                    tp3_price REAL,
                    lot_size REAL,
                    confluence_score REAL,
                    regime TEXT,
                    ter_value REAL,
                    source_used TEXT,
                    reason TEXT,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telegram_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_update_id INTEGER NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO telegram_state (id, last_update_id, updated_at_utc)
                VALUES (1, 0, ?)
                """,
                (utc_now_iso(),),
            )
            conn.commit()

    def get_last_update_id(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT last_update_id FROM telegram_state WHERE id = 1").fetchone()
            return int(row["last_update_id"]) if row else 0

    def set_last_update_id(self, update_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE telegram_state SET last_update_id = ?, updated_at_utc = ? WHERE id = 1",
                (int(update_id), utc_now_iso()),
            )
            conn.commit()

    def get_state(self, mode: str, symbol: str = SYMBOL) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM active_state WHERE symbol = ? AND mode = ?",
                (symbol, mode),
            ).fetchone()
            return dict(row) if row else None

    def get_latest_history(self, mode: str, symbol: str = SYMBOL) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM signal_history
                WHERE symbol = ? AND mode = ?
                ORDER BY id DESC LIMIT 1
                """,
                (symbol, mode),
            ).fetchone()
            return dict(row) if row else None

    def upsert_active_signal(
        self,
        mode: str,
        direction: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        tp2_price: float,
        tp3_price: float,
        lot_size: float,
        confluence_score: float,
        regime: str,
        ter_value: float,
        signal_hash: str,
        symbol: str = SYMBOL,
    ) -> None:
        now_iso = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO active_state (
                    symbol, mode, direction, entry_price, sl_price,
                    tp1_price, tp2_price, tp3_price, lot_size, confluence_score,
                    regime, ter_value, signal_hash, status, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
                ON CONFLICT(symbol, mode) DO UPDATE SET
                    direction = excluded.direction,
                    entry_price = excluded.entry_price,
                    sl_price = excluded.sl_price,
                    tp1_price = excluded.tp1_price,
                    tp2_price = excluded.tp2_price,
                    tp3_price = excluded.tp3_price,
                    lot_size = excluded.lot_size,
                    confluence_score = excluded.confluence_score,
                    regime = excluded.regime,
                    ter_value = excluded.ter_value,
                    signal_hash = excluded.signal_hash,
                    status = 'OPEN',
                    created_at_utc = excluded.created_at_utc,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    symbol,
                    mode,
                    direction,
                    entry_price,
                    sl_price,
                    tp1_price,
                    tp2_price,
                    tp3_price,
                    lot_size,
                    confluence_score,
                    regime,
                    ter_value,
                    signal_hash,
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()

    def log_event(
        self,
        mode: str,
        status: str,
        direction: Optional[str] = None,
        entry_price: Optional[float] = None,
        sl_price: Optional[float] = None,
        tp1_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
        tp3_price: Optional[float] = None,
        lot_size: Optional[float] = None,
        confluence_score: Optional[float] = None,
        regime: Optional[str] = None,
        ter_value: Optional[float] = None,
        source_used: Optional[str] = None,
        reason: Optional[str] = None,
        symbol: str = SYMBOL,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO signal_history (
                    symbol, mode, status, direction, entry_price, sl_price,
                    tp1_price, tp2_price, tp3_price, lot_size, confluence_score,
                    regime, ter_value, source_used, reason, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    mode,
                    status,
                    direction,
                    entry_price,
                    sl_price,
                    tp1_price,
                    tp2_price,
                    tp3_price,
                    lot_size,
                    confluence_score,
                    regime,
                    ter_value,
                    source_used,
                    reason,
                    utc_now_iso(),
                ),
            )
            conn.commit()


# ==============================================================================
# 4. PENGAMBILAN & FAILOVER DATA GRATIS XAUUSD (MULTI-SOURCE)
# ==============================================================================

@dataclass
class GoldDataResult:
    df: Optional[pd.DataFrame]
    status: str  # OK | INSUFFICIENT_DATA | DATA_UNAVAILABLE
    source_used: str
    basis_penalty: float = 0.0
    error_detail: str = ""


class GoldDataFetcher:
    def __init__(self, timeout: int = HTTP_TIMEOUT_SECONDS, retries: int = HTTP_RETRIES) -> None:
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept": "application/json,text/plain,*/*",
            }
        )

    def _http_get(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[requests.Response]:
        for attempt in range(self.retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 200 and resp.text and resp.text.strip():
                    return resp
                logger.debug("HTTP %s pada %s (percobaan %s)", resp.status_code, url, attempt + 1)
            except requests.RequestException as exc:
                logger.debug("Error jaringan pada %s (percobaan %s): %s", url, attempt + 1, exc)
            if attempt < self.retries:
                time.sleep(0.4 * (2 ** attempt))
        return None

    @staticmethod
    def normalize_ohlcv(
        raw_df: pd.DataFrame,
        offset: float = PRICE_OFFSET,
        multiplier: float = PRICE_MULTIPLIER,
    ) -> Optional[pd.DataFrame]:
        if raw_df is None or raw_df.empty:
            return None

        df = raw_df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(col[0]).lower().strip() for col in df.columns]
        else:
            df.columns = [str(col).lower().strip() for col in df.columns]

        rename_map: Dict[str, str] = {}
        for col in df.columns:
            if col in ("datetime", "date", "time", "timestamp", "opentime", "open_time"):
                rename_map[col] = "timestamp"
        if rename_map:
            df = df.rename(columns=rename_map)

        if "timestamp" not in df.columns:
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df = df.rename(columns={df.columns[0]: "timestamp"})
            else:
                return None

        for req in ("timestamp", "open", "high", "low", "close"):
            if req not in df.columns:
                return None

        if "volume" not in df.columns:
            df["volume"] = 0.0

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
        if df.empty:
            return None

        df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)

        for pcol in ("open", "high", "low", "close"):
            df[pcol] = (df[pcol] * float(multiplier)) + float(offset)

        valid_mask = (
            (df["open"] > 0.0)
            & (df["high"] > 0.0)
            & (df["low"] > 0.0)
            & (df["close"] > 0.0)
            & (df["high"] >= df[["open", "close"]].max(axis=1))
            & (df["low"] <= df[["open", "close"]].min(axis=1))
        )
        df = df.loc[valid_mask].copy()
        if df.empty:
            return None

        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
        return df[["timestamp", "open", "high", "low", "close", "volume"]]

    def _fetch_yfinance(self, ticker: str, interval: str, period: str) -> Optional[pd.DataFrame]:
        for attempt in range(self.retries + 1):
            try:
                raw = yf.download(
                    tickers=ticker,
                    interval=interval,
                    period=period,
                    progress=False,
                    auto_adjust=False,
                    threads=False,
                )
                norm = self.normalize_ohlcv(raw)
                if norm is not None and not norm.empty:
                    return norm
            except Exception as exc:
                logger.debug("yfinance %s (%s) gagal: %s", ticker, interval, exc)
            if attempt < self.retries:
                time.sleep(0.4 * (2 ** attempt))
        return None

    def _fetch_biquote_xauusd_ohlc(self, interval: str, limit: int = 500) -> Optional[pd.DataFrame]:
        supported = {"1m", "5m", "15m", "30m", "1h", "4h", "1d"}
        iv = interval if interval in supported else "1h"
        resp = self._http_get("https://biquote.io/api/XAUUSD/ohlc", params={"interval": iv, "limit": limit})
        if resp is None:
            return None
        try:
            payload = resp.json()
            bars = payload.get("bars") if isinstance(payload, dict) else None
            if not isinstance(bars, list) or not bars:
                return None
            rows: List[Dict[str, Any]] = []
            for b in bars:
                if not isinstance(b, dict):
                    continue
                ts_raw = b.get("openTime") or b.get("timestamp") or b.get("time")
                if ts_raw is None or b.get("close") is None:
                    continue
                rows.append(
                    {
                        "timestamp": ts_raw,
                        "open": b.get("open", b.get("close")),
                        "high": b.get("high", b.get("close")),
                        "low": b.get("low", b.get("close")),
                        "close": b.get("close"),
                        "volume": b.get("volume", 0.0),
                    }
                )
            if not rows:
                return None
            return self.normalize_ohlcv(pd.DataFrame(rows))
        except Exception as exc:
            logger.warning("Gagal parsing biquote XAUUSD OHLC: %s", exc)
            return None

    def _fetch_binance_paxg_klines(self, interval: str, limit: int = 500) -> Optional[pd.DataFrame]:
        iv_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}
        b_iv = iv_map.get(interval, "1h")
        resp = self._http_get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": "PAXGUSDT", "interval": b_iv, "limit": limit},
        )
        if resp is None:
            return None
        try:
            payload = resp.json()
            if not isinstance(payload, list) or not payload:
                return None
            rows: List[Dict[str, Any]] = []
            for item in payload:
                if not isinstance(item, list) or len(item) < 6:
                    continue
                ts_dt = datetime.fromtimestamp(float(item[0]) / 1000.0, tz=timezone.utc)
                rows.append(
                    {
                        "timestamp": ts_dt,
                        "open": float(item[1]),
                        "high": float(item[2]),
                        "low": float(item[3]),
                        "close": float(item[4]),
                        "volume": float(item[5]),
                    }
                )
            if not rows:
                return None
            return self.normalize_ohlcv(pd.DataFrame(rows))
        except Exception as exc:
            logger.warning("Gagal parsing Binance PAXGUSDT klines: %s", exc)
            return None

    def _fetch_stooq_xauusd_daily(self) -> Optional[pd.DataFrame]:
        resp = self._http_get("https://stooq.com/q/d/l/", params={"s": "xauusd", "i": "d"})
        if resp is None:
            return None
        try:
            raw = pd.read_csv(StringIO(resp.text))
            if "Date" not in raw.columns or "Close" not in raw.columns:
                return None
            raw["timestamp"] = pd.to_datetime(raw["Date"], utc=True, errors="coerce")
            return self.normalize_ohlcv(raw)
        except Exception as exc:
            logger.warning("Gagal parsing Stooq XAUUSD: %s", exc)
            return None

    def fetch_gold_series(
        self,
        interval: str,
        period: str,
        min_bars: int,
        is_confirm_tf: bool = False,
    ) -> GoldDataResult:
        errors: List[str] = []
        saw_insufficient = False

        source_handlers: List[Tuple[str, float, Callable[[], Optional[pd.DataFrame]]]] = [
            (
                "yfinance_spot:XAUUSD=X",
                0.0,
                lambda: self._fetch_yfinance("XAUUSD=X", interval=interval, period=period),
            ),
            (
                "biquote_ohlc:XAUUSD",
                0.0,
                lambda: self._fetch_biquote_xauusd_ohlc(interval=interval, limit=500),
            ),
            (
                "binance_paxg_klines:PAXGUSDT",
                PROXY_BASIS_PENALTY_POINTS,
                lambda: self._fetch_binance_paxg_klines(interval=interval, limit=500),
            ),
            (
                "yfinance_futures_fallback:GC=F",
                FUTURES_BASIS_PENALTY_POINTS,
                lambda: self._fetch_yfinance("GC=F", interval=interval, period=period),
            ),
            (
                "stooq_csv:XAUUSD",
                PROXY_BASIS_PENALTY_POINTS,
                self._fetch_stooq_xauusd_daily,
            ),
        ]

        for src_name, penalty, handler in source_handlers:
            df = handler()
            if df is None or df.empty:
                errors.append(f"{src_name}:kosong/gagal")
                continue

            if len(df) >= 2:
                usable_df = df.iloc[:-1].copy().reset_index(drop=True)
            else:
                usable_df = df.copy().reset_index(drop=True)

            if len(usable_df) < min_bars:
                saw_insufficient = True
                errors.append(f"{src_name}:bars={len(usable_df)}<{min_bars}")
                continue

            last_ts: datetime = usable_df["timestamp"].iloc[-1].to_pydatetime()
            if last_ts.tzinfo is None:
                last_ts = last_ts.replace(tzinfo=timezone.utc)
            age_seconds = (utc_now() - last_ts).total_seconds()

            max_age = (
                MAX_STALE_SECONDS_SWING
                if (is_confirm_tf or interval in ("1h", "4h", "1d"))
                else MAX_STALE_SECONDS_INTRADAY
            )
            if not src_name.startswith("binance_paxg_klines") and age_seconds > max_age * 6 and age_seconds > 172800:
                errors.append(f"{src_name}:stale_{int(age_seconds)}s")
                continue

            return GoldDataResult(
                df=usable_df,
                status="OK",
                source_used=src_name,
                basis_penalty=penalty,
            )

        final_status = "INSUFFICIENT_DATA" if saw_insufficient else "DATA_UNAVAILABLE"
        return GoldDataResult(
            df=None,
            status=final_status,
            source_used="NONE",
            error_detail="; ".join(errors) if errors else "Semua sumber data gratis XAUUSD gagal.",
        )


# ==============================================================================
# 5. MESIN ANALISIS KUANTITATIF MTF-SSRE & VALIDASI HARGA/LOT
# ==============================================================================

@dataclass
class GoldSignalDecision:
    mode: str
    status: str  # SIGNAL | NO_SIGNAL | INSUFFICIENT_DATA | DATA_UNAVAILABLE
    direction: Optional[str] = None  # BUY | SELL
    entry: Optional[float] = None
    sl: Optional[float] = None
    tp1: Optional[float] = None
    tp2: Optional[float] = None
    tp3: Optional[float] = None
    entry_zone_min: Optional[float] = None
    entry_zone_max: Optional[float] = None
    lot_size: float = MIN_LOT_SIZE
    confluence_score: float = 0.0
    regime: str = "NEUTRAL"
    ter_value: float = 0.0
    zscore_value: float = 0.0
    atr_value: float = 0.0
    session_name: str = "OFF_PEAK"
    source_used: str = "NONE"
    reason: str = ""
    signal_hash: str = ""


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / max(period, 1), adjust=False, min_periods=max(period, 1)).mean()


def compute_rolling_zscore(series: pd.Series, window: int = 20) -> pd.Series:
    s = series.astype(float)
    min_p = max(5, window // 2)
    mean = s.rolling(window=window, min_periods=min_p).mean()
    std = s.rolling(window=window, min_periods=min_p).std(ddof=0)
    return (s - mean) / (std + 1e-8)


def compute_ter(close: pd.Series, window: int = 12) -> float:
    arr = close.astype(float).tail(window + 1).to_numpy()
    if len(arr) < 3:
        return 0.0
    net_move = abs(float(arr[-1] - arr[0]))
    total_path = float(np.sum(np.abs(np.diff(arr))))
    return round(min(1.0, net_move / (total_path + 1e-8)), 2)


def detect_structure_and_wicks(df: pd.DataFrame, window: int = 3) -> Dict[str, Any]:
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    n = len(df)

    swing_highs: List[float] = []
    swing_lows: List[float] = []

    for idx in range(window, n - window):
        if highs[idx] >= np.max(highs[idx - window : idx]) and highs[idx] > np.max(highs[idx + 1 : idx + window + 1]):
            swing_highs.append(float(highs[idx]))
        if lows[idx] <= np.min(lows[idx - window : idx]) and lows[idx] < np.min(lows[idx + 1 : idx + window + 1]):
            swing_lows.append(float(lows[idx]))

    last_close = float(closes[-1])
    last_open = float(opens[-1])
    last_high = float(highs[-1])
    last_low = float(lows[-1])

    last_sh = swing_highs[-1] if swing_highs else float(np.max(highs[-10:]))
    prev_sh = swing_highs[-2] if len(swing_highs) >= 2 else last_sh
    last_sl = swing_lows[-1] if swing_lows else float(np.min(lows[-10:]))
    prev_sl = swing_lows[-2] if len(swing_lows) >= 2 else last_sl

    bos_bull = last_close > last_sh
    bos_bear = last_close < last_sl

    hh_hl = (last_sh >= prev_sh) and (last_sl >= prev_sl)
    lh_ll = (last_sh <= prev_sh) and (last_sl <= prev_sl)

    choch_bull = (not hh_hl) and (last_close > last_sh)
    choch_bear = (not lh_ll) and (last_close < last_sl)

    bull_fakeout_sweep = (last_low < last_sl) and (last_close > last_sl) and (last_close >= last_open)
    bear_fakeout_sweep = (last_high > last_sh) and (last_close < last_sh) and (last_close <= last_open)

    return {
        "bos_bull": bos_bull,
        "bos_bear": bos_bear,
        "choch_bull": choch_bull,
        "choch_bear": choch_bear,
        "hh_hl": hh_hl,
        "lh_ll": lh_ll,
        "bull_fakeout_sweep": bull_fakeout_sweep,
        "bear_fakeout_sweep": bear_fakeout_sweep,
    }


def evaluate_htf_bias(confirm_df: Optional[pd.DataFrame]) -> str:
    if confirm_df is None or len(confirm_df) < 25:
        return "NEUTRAL"
    close = confirm_df["close"].astype(float)
    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=34, adjust=False).mean()
    slope = float(ema_fast.iloc[-1] - ema_fast.iloc[-4]) if len(ema_fast) >= 4 else 0.0

    if float(ema_fast.iloc[-1]) > float(ema_slow.iloc[-1]) and slope >= 0.0:
        return "BULL"
    if float(ema_fast.iloc[-1]) < float(ema_slow.iloc[-1]) and slope <= 0.0:
        return "BEAR"
    return "NEUTRAL"


def calculate_gold_lot(
    entry_price: float,
    sl_price: float,
    balance: float = ACCOUNT_BALANCE,
    risk_pct: float = RISK_PER_TRADE_PCT,
    pip_value_per_lot: float = PIP_VALUE_PER_LOT_PER_POINT,
) -> float:
    sl_distance = abs(float(entry_price) - float(sl_price))
    if sl_distance <= 1e-8 or balance <= 0.0 or risk_pct <= 0.0 or pip_value_per_lot <= 1e-8:
        return MIN_LOT_SIZE

    risk_usd = float(balance) * (float(risk_pct) / 100.0)
    loss_per_lot_usd = sl_distance * float(pip_value_per_lot)
    raw_lot = risk_usd / (loss_per_lot_usd + 1e-8)
    stepped = math.floor((raw_lot + 1e-12) / LOT_STEP) * LOT_STEP
    return round(max(MIN_LOT_SIZE, stepped), 2)


def validate_price_order(
    direction: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    tp3: float,
    min_dist: float,
) -> Tuple[bool, str]:
    if any(not math.isfinite(x) or x <= 0.0 for x in (entry, sl, tp1, tp2, tp3)):
        return False, "Harga tidak valid atau non-positif."

    if direction == "BUY":
        if not (sl < entry < tp1 < tp2 < tp3):
            return False, f"Pelanggaran urutan BUY: SL={sl}, Entry={entry}, TP1={tp1}, TP2={tp2}, TP3={tp3}."
        if (entry - sl) < min_dist or (tp1 - entry) < min_dist:
            return False, "Jarak SL/TP1 terlalu sempit untuk biaya spread/slippage."
        return True, "OK"

    if direction == "SELL":
        if not (sl > entry > tp1 > tp2 > tp3):
            return False, f"Pelanggaran urutan SELL: SL={sl}, Entry={entry}, TP1={tp1}, TP2={tp2}, TP3={tp3}."
        if (sl - entry) < min_dist or (entry - tp1) < min_dist:
            return False, "Jarak SL/TP1 terlalu sempit untuk biaya spread/slippage."
        return True, "OK"

    return False, "Arah tidak valid."


def make_signal_hash(mode: str, direction: str, entry: float, sl: float, tp1: float) -> str:
    raw = f"{SYMBOL}|{mode}|{direction}|{entry:.2f}|{sl:.2f}|{tp1:.2f}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def analyze_gold_mode(
    mode_cfg: ModeConfig,
    primary_res: GoldDataResult,
    confirm_res: Optional[GoldDataResult],
    balance: float = ACCOUNT_BALANCE,
    risk_pct: float = RISK_PER_TRADE_PCT,
    enforce_session_filter: bool = ENABLE_LONDON_NY_SESSION_FILTER,
    enforce_quality_filters: bool = True,
) -> GoldSignalDecision:
    session_name = get_active_gold_session_utc()
    is_swing = mode_cfg.name == "SWING"

    if primary_res.status != "OK" or primary_res.df is None:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status=primary_res.status,
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=primary_res.error_detail or "Data utama XAUUSD tidak tersedia.",
        )

    df = primary_res.df.copy()
    if len(df) < mode_cfg.min_bars:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="INSUFFICIENT_DATA",
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=f"Bar={len(df)} < min_bars={mode_cfg.min_bars}.",
        )

    if enforce_session_filter and mode_cfg.require_session_filter and not is_in_london_or_ny_session():
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="NO_SIGNAL",
            regime=session_name,
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=f"Di luar sesi London/NY UTC (sesi saat ini: {session_name}).",
        )

    close = df["close"].astype(float)
    open_s = df["open"].astype(float)
    high_s = df["high"].astype(float)
    low_s = df["low"].astype(float)
    vol_s = df["volume"].astype(float)

    atr_series = compute_atr(df, period=mode_cfg.atr_period)
    atr_val = float(atr_series.iloc[-1]) if not np.isnan(atr_series.iloc[-1]) else 0.0
    last_close = float(close.iloc[-1])
    last_open = float(open_s.iloc[-1])
    last_high = float(high_s.iloc[-1])
    last_low = float(low_s.iloc[-1])

    if atr_val <= 1e-8 or last_close <= 0.0:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="NO_SIGNAL",
            session_name=session_name,
            source_used=primary_res.source_used,
            reason="ATR nol atau harga tidak valid.",
        )

    atr_pct = atr_val / (last_close + 1e-8)
    ter_val = compute_ter(close, window=mode_cfg.ter_window)
    z_series = compute_rolling_zscore(close, window=mode_cfg.zscore_window)
    z_val = float(z_series.iloc[-1]) if not np.isnan(z_series.iloc[-1]) else 0.0

    struct = detect_structure_and_wicks(df, window=mode_cfg.swing_window)
    htf_bias = evaluate_htf_bias(confirm_res.df if confirm_res and confirm_res.status == "OK" else None)

    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    ema_20_val = float(ema_20.iloc[-1])
    ema_50_val = float(ema_50.iloc[-1])
    ema_20_slope = float(ema_20.iloc[-1] - ema_20.iloc[-3]) if len(ema_20) >= 3 else 0.0

    candle_range = max(last_high - last_low, 1e-8)
    body_ratio = min(1.0, abs(last_close - last_open) / candle_range)
    close_pos = (last_close - last_low) / candle_range

    vol_mean = float(vol_s.rolling(20, min_periods=5).mean().iloc[-1]) if len(vol_s) >= 5 else 0.0
    has_vol = vol_mean > 1e-8 and float(vol_s.iloc[-1]) > 0.0
    vol_mult = min(2.0, max(0.5, float(vol_s.iloc[-1]) / (vol_mean + 1e-8))) if has_vol else 1.0
    signed_flow = ((last_close - last_open) / candle_range) * vol_mult

    bull_score = 0.0
    bear_score = 0.0

    if struct["bos_bull"]:
        bull_score += 24.0
    if struct["choch_bull"]:
        bull_score += 18.0
    if struct["hh_hl"]:
        bull_score += 10.0
    if last_close > ema_20_val and ema_20_val >= ema_50_val:
        bull_score += 8.0

    if struct["bos_bear"]:
        bear_score += 24.0
    if struct["choch_bear"]:
        bear_score += 18.0
    if struct["lh_ll"]:
        bear_score += 10.0
    if last_close < ema_20_val and ema_20_val <= ema_50_val:
        bear_score += 8.0

    if htf_bias == "BULL":
        bull_score += 24.0
        bear_score -= 14.0 if is_swing else 10.0
    elif htf_bias == "BEAR":
        bear_score += 24.0
        bull_score -= 14.0 if is_swing else 10.0
    else:
        bull_score += 4.0 if is_swing else 8.0
        bear_score += 4.0 if is_swing else 8.0

    if last_close > last_open and ema_20_slope >= -0.05:
        bull_score += min(15.0, (body_ratio * 10.0) + (max(0.0, close_pos - 0.5) * 10.0))
        if signed_flow > 0.12:
            bull_score += min(10.0, signed_flow * 8.0)
    if last_close < last_open and ema_20_slope <= 0.05:
        bear_score += min(15.0, (body_ratio * 10.0) + (max(0.0, 0.5 - close_pos) * 10.0))
        if signed_flow < -0.12:
            bear_score += min(10.0, abs(signed_flow) * 8.0)

    if ter_val >= mode_cfg.min_ter_threshold:
        bull_score += min(10.0, ter_val * 12.0)
        bear_score += min(10.0, ter_val * 12.0)
    else:
        bull_score -= 6.0
        bear_score -= 6.0

    if 0.20 <= z_val <= 3.10:
        bull_score += 6.0
    elif z_val > 3.10:
        bull_score -= 6.0

    if -3.10 <= z_val <= -0.20:
        bear_score += 6.0
    elif z_val < -3.10:
        bear_score -= 6.0

    if struct["bull_fakeout_sweep"]:
        bull_score += 6.0
        bear_score -= 4.0
    if struct["bear_fakeout_sweep"]:
        bear_score += 6.0
        bull_score -= 4.0

    if session_name in ("LDN_NY_OVERLAP", "LONDON", "NEW_YORK"):
        bull_score += SESSION_BONUS_POINTS
        bear_score += SESSION_BONUS_POINTS

    bull_score -= primary_res.basis_penalty
    bear_score -= primary_res.basis_penalty

    bull_score = round(max(0.0, min(100.0, bull_score)), 1)
    bear_score = round(max(0.0, min(100.0, bear_score)), 1)

    regime = "TREND" if (ter_val >= mode_cfg.min_ter_threshold and atr_pct >= MIN_ATR_PCT) else "CHOP"

    if atr_pct < MIN_ATR_PCT:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="NO_SIGNAL",
            confluence_score=max(bull_score, bear_score),
            regime="LOW_VOL",
            ter_value=ter_val,
            zscore_value=round(z_val, 2),
            atr_value=atr_val,
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=f"ATR terlalu rendah ({atr_pct:.6f} < {MIN_ATR_PCT:.6f}).",
        )

    if enforce_quality_filters and ter_val < mode_cfg.min_ter_threshold:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="NO_SIGNAL",
            confluence_score=max(bull_score, bear_score),
            regime="CHOP",
            ter_value=ter_val,
            zscore_value=round(z_val, 2),
            atr_value=atr_val,
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=f"TER terlalu rendah ({ter_val:.2f} < {mode_cfg.min_ter_threshold:.2f}).",
        )

    candidate_dir: Optional[str] = None
    score: float = 0.0
    min_spread_edge = 8.0 if is_swing else 6.0

    if bull_score >= mode_cfg.min_confluence_score and bull_score > (bear_score + min_spread_edge):
        bull_ema_ok = (last_close >= ema_20_val) and (ema_20_slope >= -0.05) and (not is_swing or ema_20_val >= ema_50_val)
        bull_struct_ok = struct["bos_bull"] or struct["choch_bull"] or struct["bull_fakeout_sweep"]
        if enforce_quality_filters and not (bull_ema_ok and bull_struct_ok):
            return GoldSignalDecision(
                mode=mode_cfg.name,
                status="NO_SIGNAL",
                confluence_score=bull_score,
                regime=regime,
                ter_value=ter_val,
                zscore_value=round(z_val, 2),
                atr_value=atr_val,
                session_name=session_name,
                source_used=primary_res.source_used,
                reason="Filter kualitas BUY belum terpenuhi (struktur/EMA/HTF).",
            )
        if is_swing and htf_bias == "BEAR" and not (struct["choch_bull"] and struct["hh_hl"]):
            return GoldSignalDecision(
                mode=mode_cfg.name,
                status="NO_SIGNAL",
                confluence_score=bull_score,
                regime=regime,
                ter_value=ter_val,
                zscore_value=round(z_val, 2),
                atr_value=atr_val,
                session_name=session_name,
                source_used=primary_res.source_used,
                reason="SWING diblokir: HTF BEAR tanpa konfirmasi ChoCh+HH/HL.",
            )
        if htf_bias == "BEAR" and not struct["choch_bull"]:
            return GoldSignalDecision(
                mode=mode_cfg.name,
                status="NO_SIGNAL",
                confluence_score=bull_score,
                regime=regime,
                ter_value=ter_val,
                zscore_value=round(z_val, 2),
                atr_value=atr_val,
                session_name=session_name,
                source_used=primary_res.source_used,
                reason="Konflik MTF: HTF BEAR tanpa ChoCh bull.",
            )
        candidate_dir = "BUY"
        score = bull_score
    elif bear_score >= mode_cfg.min_confluence_score and bear_score > (bull_score + min_spread_edge):
        bear_ema_ok = (last_close <= ema_20_val) and (ema_20_slope <= 0.05) and (not is_swing or ema_20_val <= ema_50_val)
        bear_struct_ok = struct["bos_bear"] or struct["choch_bear"] or struct["bear_fakeout_sweep"]
        if enforce_quality_filters and not (bear_ema_ok and bear_struct_ok):
            return GoldSignalDecision(
                mode=mode_cfg.name,
                status="NO_SIGNAL",
                confluence_score=bear_score,
                regime=regime,
                ter_value=ter_val,
                zscore_value=round(z_val, 2),
                atr_value=atr_val,
                session_name=session_name,
                source_used=primary_res.source_used,
                reason="Filter kualitas SELL belum terpenuhi (struktur/EMA/HTF).",
            )
        if is_swing and htf_bias == "BULL" and not (struct["choch_bear"] and struct["lh_ll"]):
            return GoldSignalDecision(
                mode=mode_cfg.name,
                status="NO_SIGNAL",
                confluence_score=bear_score,
                regime=regime,
                ter_value=ter_val,
                zscore_value=round(z_val, 2),
                atr_value=atr_val,
                session_name=session_name,
                source_used=primary_res.source_used,
                reason="SWING diblokir: HTF BULL tanpa konfirmasi ChoCh+LH/LL.",
            )
        if htf_bias == "BULL" and not struct["choch_bear"]:
            return GoldSignalDecision(
                mode=mode_cfg.name,
                status="NO_SIGNAL",
                confluence_score=bear_score,
                regime=regime,
                ter_value=ter_val,
                zscore_value=round(z_val, 2),
                atr_value=atr_val,
                session_name=session_name,
                source_used=primary_res.source_used,
                reason="Konflik MTF: HTF BULL tanpa ChoCh bear.",
            )
        candidate_dir = "SELL"
        score = bear_score
    else:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="NO_SIGNAL",
            confluence_score=max(bull_score, bear_score),
            regime=regime,
            ter_value=ter_val,
            zscore_value=round(z_val, 2),
            atr_value=atr_val,
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=f"Skor belum memenuhi syarat (BUY={bull_score}, SELL={bear_score}, min={mode_cfg.min_confluence_score}).",
        )

    entry = last_close
    sl_dist = max(atr_val * mode_cfg.sl_atr_mult, atr_val * mode_cfg.min_sl_atr_mult)
    zone_half = atr_val * mode_cfg.entry_zone_atr_mult
    min_dist = max(SPREAD_POINTS + SLIPPAGE_POINTS, atr_val * 0.25)

    if candidate_dir == "BUY":
        sl = entry - sl_dist
        tp1 = entry + (atr_val * mode_cfg.tp1_atr_mult)
        tp2 = entry + (atr_val * mode_cfg.tp2_atr_mult)
        tp3 = entry + (atr_val * mode_cfg.tp3_atr_mult)
        entry_min = entry - (zone_half * 1.15)
        entry_max = entry + (zone_half * 0.85)
        in_zone = entry_min <= last_close <= entry_max
    else:
        sl = entry + sl_dist
        tp1 = entry - (atr_val * mode_cfg.tp1_atr_mult)
        tp2 = entry - (atr_val * mode_cfg.tp2_atr_mult)
        tp3 = entry - (atr_val * mode_cfg.tp3_atr_mult)
        entry_min = entry - (zone_half * 0.85)
        entry_max = entry + (zone_half * 1.15)
        in_zone = entry_min <= last_close <= entry_max

    ok_order, order_msg = validate_price_order(
        direction=candidate_dir,
        entry=entry,
        sl=sl,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        min_dist=min_dist,
    )
    if not ok_order:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="NO_SIGNAL",
            confluence_score=score,
            regime=regime,
            ter_value=ter_val,
            zscore_value=round(z_val, 2),
            atr_value=atr_val,
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=order_msg,
        )

    if not in_zone:
        return GoldSignalDecision(
            mode=mode_cfg.name,
            status="NO_SIGNAL",
            confluence_score=score,
            regime=regime,
            ter_value=ter_val,
            zscore_value=round(z_val, 2),
            atr_value=atr_val,
            session_name=session_name,
            source_used=primary_res.source_used,
            reason=f"Harga di luar zona entry valid [{entry_min:.2f}..{entry_max:.2f}].",
        )

    lot = calculate_gold_lot(entry_price=entry, sl_price=sl, balance=balance, risk_pct=risk_pct)
    sig_hash = make_signal_hash(mode_cfg.name, candidate_dir, entry, sl, tp1)

    return GoldSignalDecision(
        mode=mode_cfg.name,
        status="SIGNAL",
        direction=candidate_dir,
        entry=round(entry, 2),
        sl=round(sl, 2),
        tp1=round(tp1, 2),
        tp2=round(tp2, 2),
        tp3=round(tp3, 2),
        entry_zone_min=round(entry_min, 2),
        entry_zone_max=round(entry_max, 2),
        lot_size=lot,
        confluence_score=score,
        regime=regime,
        ter_value=ter_val,
        zscore_value=round(z_val, 2),
        atr_value=round(atr_val, 4),
        session_name=session_name,
        source_used=primary_res.source_used,
        reason="Sinyal XAUUSD valid.",
        signal_hash=sig_hash,
    )


# ==============================================================================
# 6. GUARD COOLDOWN / ANTI-FLIP-FLOP & NOTIFIKASI TELEGRAM / DISCORD
# ==============================================================================

class Notifier:
    def __init__(
        self,
        tg_token: str = TELEGRAM_BOT_TOKEN,
        tg_chat_id: str = TELEGRAM_CHAT_ID,
        discord_url: str = DISCORD_WEBHOOK_URL,
    ) -> None:
        self.tg_token = tg_token
        self.tg_chat_id = tg_chat_id
        self.discord_url = discord_url
        self.session = requests.Session()

    def _post_backoff(self, url: str, payload: Dict[str, Any], max_attempts: int = 4) -> bool:
        for attempt in range(max_attempts):
            try:
                resp = self.session.post(url, json=payload, timeout=HTTP_TIMEOUT_SECONDS)
                if resp.status_code == 200:
                    return True
                logger.warning("Notifikasi HTTP %s ke %s (percobaan %s)", resp.status_code, url, attempt + 1)
            except requests.RequestException as exc:
                logger.warning("Error kirim notifikasi ke %s (percobaan %s): %s", url, attempt + 1, exc)
            if attempt < max_attempts - 1:
                time.sleep(1.0 * (2 ** attempt))
        return False

    def send_telegram(self, text: str, chat_id: Optional[str] = None, parse_mode: str = "HTML") -> bool:
        target = chat_id or self.tg_chat_id
        if not self.tg_token or not target:
            return False
        url = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
        return self._post_backoff(
            url,
            {
                "chat_id": target,
                "text": text,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            },
        )

    def send_discord(self, content: str) -> bool:
        if not self.discord_url:
            return False
        return self._post_backoff(self.discord_url, {"content": content[:1950]})

    def report_error(self, err_detail: str) -> None:
        safe = err_detail.replace("<", "&lt;").replace(">", "&gt;")
        msg = f"⚠️ <b>XAUUSD BOT ERROR</b> | 🕒 <code>{utc_hhmm()} UTC</code>\n<code>{safe[:500]}</code>"
        self.send_telegram(msg)
        self.send_discord(f"[XAUUSD BOT ERROR] ({utc_hhmm()} UTC) {err_detail[:500]}")

    def fetch_updates(self, offset: int) -> List[Dict[str, Any]]:
        if not self.tg_token:
            return []
        url = f"https://api.telegram.org/bot{self.tg_token}/getUpdates"
        try:
            resp = self.session.get(
                url,
                params={"offset": offset, "timeout": 5, "allowed_updates": json.dumps(["message"])},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and payload.get("ok") and isinstance(payload.get("result"), list):
                    return payload["result"]
        except requests.RequestException as exc:
            logger.warning("Gagal getUpdates Telegram: %s", exc)
        return []


def format_compact_telegram_signal(sig: GoldSignalDecision, mode_cfg: ModeConfig) -> str:
    return (
        f"⚡ <b>XAUUSD | {mode_cfg.label} | {sig.direction}</b>\n"
        f"🎯 Entry: <code>{fmt_gold_price(sig.entry or 0.0)}</code> | 🛑 SL: <code>{fmt_gold_price(sig.sl or 0.0)}</code>\n"
        f"✅ TP1: <code>{fmt_gold_price(sig.tp1 or 0.0)}</code> | TP2: <code>{fmt_gold_price(sig.tp2 or 0.0)}</code> | TP3: <code>{fmt_gold_price(sig.tp3 or 0.0)}</code>\n"
        f"📐 Lot: <code>{sig.lot_size:.2f}</code> | Skor: <code>{int(round(sig.confluence_score))}/100</code> | 🕒 <code>{utc_hhmm()} UTC</code>\n"
        f"📊 TER: <code>{sig.ter_value:.2f}</code> | Regime: <code>{sig.regime}</code> | Trail: <code>{mode_cfg.trail_rule_short}</code>"
    )


def check_cooldown_and_flip_flop(
    db: SignalDatabase,
    decision: GoldSignalDecision,
    mode_cfg: ModeConfig,
) -> Tuple[bool, str]:
    if decision.status != "SIGNAL" or not decision.direction:
        return False, decision.reason

    prev = db.get_state(mode=decision.mode, symbol=SYMBOL)
    if prev is None:
        return True, "Sinyal baru."

    prev_dir = prev.get("direction")
    prev_hash = prev.get("signal_hash")
    updated_dt = parse_iso_utc(prev.get("updated_at_utc"))
    elapsed_min = ((utc_now() - updated_dt).total_seconds() / 60.0) if updated_dt else 9999.0

    if prev_dir == decision.direction and prev_hash == decision.signal_hash and elapsed_min < mode_cfg.cooldown_minutes:
        return False, f"Duplikat dalam cooldown ({elapsed_min:.1f}/{mode_cfg.cooldown_minutes}m)."

    if prev_dir == decision.direction and elapsed_min < mode_cfg.cooldown_minutes:
        return False, f"Cooldown {decision.direction} aktif ({elapsed_min:.1f}/{mode_cfg.cooldown_minutes}m)."

    if prev_dir and prev_dir != decision.direction:
        if elapsed_min < mode_cfg.anti_flip_flop_minutes and decision.confluence_score < mode_cfg.flip_override_score:
            return (
                False,
                f"Anti-flip-flop aktif ({prev_dir}->{decision.direction}, {elapsed_min:.1f}/{mode_cfg.anti_flip_flop_minutes}m).",
            )

    return True, "Lolos guard cooldown & anti-flip-flop."


def process_telegram_check_command(db: SignalDatabase, notifier: Notifier) -> None:
    if not TELEGRAM_BOT_TOKEN:
        return

    current_offset = db.get_last_update_id() + 1
    updates = notifier.fetch_updates(offset=current_offset)
    max_uid = db.get_last_update_id()

    for upd in updates:
        uid = int(upd.get("update_id", 0))
        if uid > max_uid:
            max_uid = uid

        msg = upd.get("message") or {}
        chat = msg.get("chat") or {}
        chat_id = str(chat.get("id", "")).strip()
        text = str(msg.get("text") or "").strip()

        if TELEGRAM_CHAT_ID and chat_id != TELEGRAM_CHAT_ID:
            logger.warning("chat_id tidak valid diabaikan: %s", chat_id)
            continue

        if text.startswith("/check"):
            parts = [f"📌 <b>XAUUSD STATUS</b> | 🕒 <code>{utc_hhmm()} UTC</code>"]
            for m_key in ("SCALPING", "SWING"):
                m_cfg = MODE_CONFIGS[m_key]
                st = db.get_state(mode=m_key, symbol=SYMBOL)
                hist = db.get_latest_history(mode=m_key, symbol=SYMBOL)
                if st and st.get("status") == "OPEN":
                    parts.append(
                        f"• <b>{m_cfg.label}</b>: {st['direction']} @{fmt_gold_price(float(st['entry_price']))} | Lot {float(st['lot_size']):.2f}"
                    )
                elif hist:
                    parts.append(f"• <b>{m_cfg.label}</b>: {hist['status']} ({hist.get('reason') or '-'})")
                else:
                    parts.append(f"• <b>{m_cfg.label}</b>: IDLE")

            notifier.send_telegram("\n".join(parts), chat_id=chat_id)

    if max_uid > db.get_last_update_id():
        db.set_last_update_id(max_uid)


# ==============================================================================
# 7. BACKTEST REALISTIS, GRID SEARCH ANTI-OVERFITTING, FORENSIC AUDIT & GRAFIK
# ==============================================================================

@dataclass
class GoldBacktestResult:
    mode: str
    bars: int
    trades: int
    wins: int
    losses: int
    winrate_pct: float
    net_pnl_usd: float
    profit_factor: float
    max_dd_usd: float
    max_dd_pct: float
    oos_pnl_usd: float
    equity_curve: List[float]


def run_gold_backtest(
    mode_cfg: ModeConfig,
    df: pd.DataFrame,
    initial_balance: float = ACCOUNT_BALANCE,
    risk_pct: float = RISK_PER_TRADE_PCT,
    sl_mult_override: Optional[float] = None,
    tp2_mult_override: Optional[float] = None,
    min_score_override: Optional[float] = None,
) -> GoldBacktestResult:
    work = df.tail(max(BACKTEST_BARS_LIMIT, mode_cfg.min_bars + 20)).reset_index(drop=True)
    n = len(work)
    start_idx = mode_cfg.min_bars
    if n <= start_idx + 5:
        return GoldBacktestResult(
            mode=mode_cfg.name,
            bars=0,
            trades=0,
            wins=0,
            losses=0,
            winrate_pct=0.0,
            net_pnl_usd=0.0,
            profit_factor=0.0,
            max_dd_usd=0.0,
            max_dd_pct=0.0,
            oos_pnl_usd=0.0,
            equity_curve=[round(initial_balance, 2)],
        )

    sl_m = sl_mult_override if sl_mult_override is not None else mode_cfg.sl_atr_mult
    tp2_m = tp2_mult_override if tp2_mult_override is not None else mode_cfg.tp2_atr_mult
    sc_req = min_score_override if min_score_override is not None else mode_cfg.min_confluence_score

    eq = float(initial_balance)
    peak = eq
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    curve: List[float] = [round(eq, 2)]

    gross_win = 0.0
    gross_loss = 0.0
    wins = 0
    losses = 0
    trades = 0
    oos_pnl = 0.0
    oos_start = start_idx + int((n - start_idx) * (1.0 - OUT_OF_SAMPLE_RATIO))
    total_cost = SPREAD_POINTS + SLIPPAGE_POINTS
    half_cost = total_cost * 0.5

    idx = start_idx
    while idx < n - 2:
        sub = work.iloc[: idx + 1].copy()
        mock_res = GoldDataResult(df=sub, status="OK", source_used="BACKTEST", basis_penalty=0.0)
        dec = analyze_gold_mode(
            mode_cfg=mode_cfg,
            primary_res=mock_res,
            confirm_res=None,
            balance=eq,
            risk_pct=risk_pct,
            enforce_session_filter=False,
            enforce_quality_filters=True,
        )

        if dec.status == "SIGNAL" and dec.direction and dec.entry and dec.sl and dec.tp2 and dec.confluence_score >= sc_req:
            atr_now = max(dec.atr_value, 1e-6)
            entry_fill = dec.entry + (half_cost if dec.direction == "BUY" else -half_cost)
            sl_fill = (entry_fill - atr_now * sl_m) if dec.direction == "BUY" else (entry_fill + atr_now * sl_m)
            tp1_fill = (
                (entry_fill + atr_now * mode_cfg.tp1_atr_mult)
                if dec.direction == "BUY"
                else (entry_fill - atr_now * mode_cfg.tp1_atr_mult)
            )
            tp_fill = (entry_fill + atr_now * tp2_m) if dec.direction == "BUY" else (entry_fill - atr_now * tp2_m)

            ok_ord, _ = validate_price_order(
                dec.direction,
                entry_fill,
                sl_fill,
                tp1_fill,
                tp_fill,
                tp_fill + (abs(tp_fill - entry_fill) * 0.35 * (1.0 if dec.direction == "BUY" else -1.0)),
                min_dist=1e-6,
            )
            if not ok_ord:
                idx += 1
                continue

            lot = calculate_gold_lot(entry_price=entry_fill, sl_price=sl_fill, balance=eq, risk_pct=risk_pct)
            exit_px = float(work["close"].iloc[min(idx + 8, n - 1)])
            exit_idx = min(idx + 8, n - 1)
            active_sl = sl_fill
            tp1_hit = False

            for j in range(idx + 1, min(idx + 15, n)):
                bh = float(work["high"].iloc[j])
                bl = float(work["low"].iloc[j])
                if dec.direction == "BUY":
                    if not tp1_hit and bh >= tp1_fill:
                        tp1_hit = True
                        active_sl = max(active_sl, entry_fill + total_cost + (atr_now * 0.15))
                    if bl <= active_sl:
                        exit_px = active_sl
                        exit_idx = j
                        break
                    if bh >= tp_fill:
                        exit_px = tp_fill
                        exit_idx = j
                        break
                else:
                    if not tp1_hit and bl <= tp1_fill:
                        tp1_hit = True
                        active_sl = min(active_sl, entry_fill - total_cost - (atr_now * 0.15))
                    if bh >= active_sl:
                        exit_px = active_sl
                        exit_idx = j
                        break
                    if bl <= tp_fill:
                        exit_px = tp_fill
                        exit_idx = j
                        break

            raw_pts = (exit_px - entry_fill) if dec.direction == "BUY" else (entry_fill - exit_px)
            net_pts = raw_pts - total_cost
            pnl = net_pts * lot * PIP_VALUE_PER_LOT_PER_POINT

            eq = max(1.0, eq + pnl)
            trades += 1
            if idx >= oos_start:
                oos_pnl += pnl

            if pnl >= 0.0:
                wins += 1
                gross_win += pnl
            else:
                losses += 1
                gross_loss += abs(pnl)

            if eq > peak:
                peak = eq
            dd_u = peak - eq
            dd_p = (dd_u / (peak + 1e-8)) * 100.0
            max_dd_usd = max(max_dd_usd, dd_u)
            max_dd_pct = max(max_dd_pct, dd_p)

            curve.append(round(eq, 2))
            idx = max(idx + 1, exit_idx)
        else:
            curve.append(round(eq, 2))
            idx += 1

    winrate = (wins / trades * 100.0) if trades > 0 else 0.0
    pf = (gross_win / (gross_loss + 1e-8)) if gross_loss > 0 else (float(wins) if wins > 0 else 0.0)

    return GoldBacktestResult(
        mode=mode_cfg.name,
        bars=max(0, n - start_idx),
        trades=trades,
        wins=wins,
        losses=losses,
        winrate_pct=round(winrate, 2),
        net_pnl_usd=round(eq - initial_balance, 2),
        profit_factor=round(pf, 2),
        max_dd_usd=round(max_dd_usd, 2),
        max_dd_pct=round(max_dd_pct, 2),
        oos_pnl_usd=round(oos_pnl, 2),
        equity_curve=curve,
    )


def run_grid_search_gold(mode_cfg: ModeConfig, df: pd.DataFrame) -> Dict[str, Any]:
    best_obj = -1e18
    best_params: Dict[str, float] = {
        "sl_mult": mode_cfg.sl_atr_mult,
        "tp2_mult": mode_cfg.tp2_atr_mult,
        "min_score": mode_cfg.min_confluence_score,
    }
    best_res: Optional[GoldBacktestResult] = None

    for sl_m in (round(mode_cfg.sl_atr_mult * 0.90, 3), mode_cfg.sl_atr_mult, round(mode_cfg.sl_atr_mult * 1.15, 3)):
        for tp2_m in (round(mode_cfg.tp2_atr_mult * 0.90, 3), mode_cfg.tp2_atr_mult, round(mode_cfg.tp2_atr_mult * 1.15, 3)):
            for sc_m in (max(58.0, mode_cfg.min_confluence_score - 3.0), mode_cfg.min_confluence_score):
                res = run_gold_backtest(
                    mode_cfg=mode_cfg,
                    df=df,
                    sl_mult_override=sl_m,
                    tp2_mult_override=tp2_m,
                    min_score_override=sc_m,
                )
                trade_penalty = 20.0 if res.trades < 3 else 0.0
                pf_penalty = 15.0 if (res.trades > 0 and res.profit_factor < 1.0) else 0.0
                dd_penalty = (res.max_dd_usd * 1.40) + (res.max_dd_pct * 0.6)
                oos_weight = res.oos_pnl_usd * 0.6
                obj = (res.net_pnl_usd + oos_weight) - dd_penalty - trade_penalty - pf_penalty

                if obj > best_obj:
                    best_obj = obj
                    best_params = {"sl_mult": sl_m, "tp2_mult": tp2_m, "min_score": sc_m}
                    best_res = res

    return {
        "best_objective": round(best_obj, 2),
        "best_params": best_params,
        "metrics": best_res,
    }


def save_performance_chart(curves: Dict[str, List[float]], path: str = CHART_PATH) -> str:
    plt.figure(figsize=(10, 5))
    plotted = False
    for name, eq in curves.items():
        if eq and len(eq) > 1:
            plt.plot(eq, label=name, linewidth=1.6)
            plotted = True
    if not plotted:
        plt.plot([ACCOUNT_BALANCE], label="XAUUSD Baseline")

    plt.title(f"XAUUSD Backtest Equity (Spread + Slippage + DD Penalty) | {utc_now_iso()}")
    plt.xlabel("Langkah Simulasi")
    plt.ylabel("Ekuitas (USD)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    return path


def forensic_audit_log(
    db: SignalDatabase,
    decisions: List[GoldSignalDecision],
    backtests: List[GoldBacktestResult],
) -> Dict[str, Any]:
    status_counts: Dict[str, int] = {}
    sources_used: List[str] = []
    for d in decisions:
        status_counts[d.status] = status_counts.get(d.status, 0) + 1
        sources_used.append(f"{d.mode}:{d.source_used}({d.session_name})")

    open_modes = [
        m for m in ("SCALPING", "SWING") if (db.get_state(mode=m, symbol=SYMBOL) or {}).get("status") == "OPEN"
    ]

    report = {
        "timestamp_utc": utc_now_iso(),
        "symbol": SYMBOL,
        "session_filter_enabled": ENABLE_LONDON_NY_SESSION_FILTER,
        "sources_used": sources_used,
        "balance_usd": ACCOUNT_BALANCE,
        "risk_pct": RISK_PER_TRADE_PCT,
        "status_counts": status_counts,
        "open_modes": open_modes,
        "backtests": [
            {
                "mode": b.mode,
                "trades": b.trades,
                "winrate_pct": b.winrate_pct,
                "net_pnl_usd": b.net_pnl_usd,
                "profit_factor": b.profit_factor,
                "max_dd_pct": b.max_dd_pct,
                "oos_pnl_usd": b.oos_pnl_usd,
            }
            for b in backtests
        ],
    }
    logger.info("FORENSIC_AUDIT_LOG: %s", json.dumps(report, ensure_ascii=False))
    return report


# ==============================================================================
# 8. LOOP EKSEKUSI UTAMA XAUUSD
# ==============================================================================

def main(run_mode: str = DEFAULT_RUN_MODE, enable_backtest: bool = ENABLE_BACKTEST_DEFAULT) -> None:
    db = SignalDatabase(DB_PATH)
    fetcher = GoldDataFetcher(timeout=HTTP_TIMEOUT_SECONDS, retries=HTTP_RETRIES)
    notifier = Notifier(
        tg_token=TELEGRAM_BOT_TOKEN,
        tg_chat_id=TELEGRAM_CHAT_ID,
        discord_url=DISCORD_WEBHOOK_URL,
    )

    process_telegram_check_command(db=db, notifier=notifier)

    if run_mode == "BOTH":
        modes = ["SCALPING", "SWING"]
    elif run_mode in MODE_CONFIGS:
        modes = [run_mode]
    else:
        modes = ["SCALPING", "SWING"]

    decisions: List[GoldSignalDecision] = []
    backtests: List[GoldBacktestResult] = []
    curves: Dict[str, List[float]] = {}

    for m_name in modes:
        m_cfg = MODE_CONFIGS[m_name]
        try:
            primary_res = fetcher.fetch_gold_series(
                interval=m_cfg.primary_interval,
                period=m_cfg.primary_period,
                min_bars=m_cfg.min_bars,
                is_confirm_tf=False,
            )
            confirm_res = fetcher.fetch_gold_series(
                interval=m_cfg.confirm_interval,
                period=m_cfg.confirm_period,
                min_bars=25,
                is_confirm_tf=True,
            )

            dec = analyze_gold_mode(
                mode_cfg=m_cfg,
                primary_res=primary_res,
                confirm_res=confirm_res,
                balance=ACCOUNT_BALANCE,
                risk_pct=RISK_PER_TRADE_PCT,
                enforce_session_filter=ENABLE_LONDON_NY_SESSION_FILTER,
                enforce_quality_filters=True,
            )
            decisions.append(dec)

            logger.info(
                "EVAL [%s]: status=%s dir=%s score=%s TER=%s session=%s src=%s reason=%s",
                m_name,
                dec.status,
                dec.direction or "-",
                dec.confluence_score,
                dec.ter_value,
                dec.session_name,
                dec.source_used,
                dec.reason,
            )

            if dec.status == "SIGNAL" and dec.direction:
                allowed, guard_msg = check_cooldown_and_flip_flop(db=db, decision=dec, mode_cfg=m_cfg)
                if allowed:
                    db.upsert_active_signal(
                        mode=dec.mode,
                        direction=dec.direction,
                        entry_price=dec.entry or 0.0,
                        sl_price=dec.sl or 0.0,
                        tp1_price=dec.tp1 or 0.0,
                        tp2_price=dec.tp2 or 0.0,
                        tp3_price=dec.tp3 or 0.0,
                        lot_size=dec.lot_size,
                        confluence_score=dec.confluence_score,
                        regime=dec.regime,
                        ter_value=dec.ter_value,
                        signal_hash=dec.signal_hash,
                        symbol=SYMBOL,
                    )
                    db.log_event(
                        mode=dec.mode,
                        status="SIGNAL",
                        direction=dec.direction,
                        entry_price=dec.entry,
                        sl_price=dec.sl,
                        tp1_price=dec.tp1,
                        tp2_price=dec.tp2,
                        tp3_price=dec.tp3,
                        lot_size=dec.lot_size,
                        confluence_score=dec.confluence_score,
                        regime=dec.regime,
                        ter_value=dec.ter_value,
                        source_used=dec.source_used,
                        reason=guard_msg,
                        symbol=SYMBOL,
                    )
                    tg_text = format_compact_telegram_signal(dec, m_cfg)
                    notifier.send_telegram(tg_text)
                    notifier.send_discord(
                        f"XAUUSD | {m_cfg.label} | {dec.direction} | "
                        f"Entry={fmt_gold_price(dec.entry or 0.0)} SL={fmt_gold_price(dec.sl or 0.0)} "
                        f"TP1={fmt_gold_price(dec.tp1 or 0.0)} TP2={fmt_gold_price(dec.tp2 or 0.0)} TP3={fmt_gold_price(dec.tp3 or 0.0)} | "
                        f"Lot={dec.lot_size:.2f} Skor={int(round(dec.confluence_score))}/100 TER={dec.ter_value:.2f} Regime={dec.regime}"
                    )
                else:
                    db.log_event(
                        mode=dec.mode,
                        status="NO_SIGNAL",
                        direction=dec.direction,
                        entry_price=dec.entry,
                        sl_price=dec.sl,
                        tp1_price=dec.tp1,
                        lot_size=dec.lot_size,
                        confluence_score=dec.confluence_score,
                        regime=dec.regime,
                        ter_value=dec.ter_value,
                        source_used=dec.source_used,
                        reason=f"Guard: {guard_msg}",
                        symbol=SYMBOL,
                    )
            else:
                db.log_event(
                    mode=dec.mode,
                    status=dec.status,
                    confluence_score=dec.confluence_score,
                    regime=dec.regime,
                    ter_value=dec.ter_value,
                    source_used=dec.source_used,
                    reason=dec.reason,
                    symbol=SYMBOL,
                )

            if enable_backtest and primary_res.status == "OK" and primary_res.df is not None:
                bt = run_gold_backtest(mode_cfg=m_cfg, df=primary_res.df)
                backtests.append(bt)
                curves[f"XAUUSD_{m_cfg.label}"] = bt.equity_curve

                if len(primary_res.df) >= m_cfg.min_bars + 30:
                    gs = run_grid_search_gold(mode_cfg=m_cfg, df=primary_res.df)
                    logger.info("GRID_SEARCH [%s]: params=%s obj=%s", m_name, gs["best_params"], gs["best_objective"])

        except Exception as exc:
            err_msg = f"XAUUSD ({m_name}): {exc}"
            logger.exception("Gagal memproses %s", err_msg)
            db.log_event(mode=m_name, status="DATA_UNAVAILABLE", reason=str(exc), symbol=SYMBOL)
            notifier.report_error(err_msg)

    if enable_backtest:
        save_performance_chart(curves=curves, path=CHART_PATH)

    forensic_audit_log(db=db, decisions=decisions, backtests=backtests)


if __name__ == "__main__":
    cli_mode = sys.argv[1].upper() if len(sys.argv) > 1 else DEFAULT_RUN_MODE
    main(run_mode=cli_mode, enable_backtest=ENABLE_BACKTEST_DEFAULT)
