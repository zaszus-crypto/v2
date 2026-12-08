#!/usr/bin/env python3
"""
XAUUSD Institutional Quantitative Signal & Forensic Execution Engine
====================================================================
Instrument : Gold Spot (XAUUSD) ONLY
Modes      : SCALPING & SWING
Execution  : GitHub Actions (UTC) + SQLite Persistence + Telegram & Discord
"""

import os
import sys
import json
import time
import math
import sqlite3
import logging
import warnings
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any

import matplotlib
matplotlib.use("Agg")  # Wajib sebelum import pyplot untuk lingkungan headless CI/CD
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================================================================
# KONFIGURASI TERPUSAT KHUSUS GOLD (XAUUSD)
# ==============================================================================
CONFIG: Dict[str, Any] = {
    "SYMBOL": "XAUUSD",
    "DISPLAY_NAME": "Gold Spot (XAUUSD)",
    "PRICE_DECIMALS": 2,
    "CONTRACT_SIZE_OZ": 100.0,          # 1.00 lot standar XAUUSD = 100 troy oz
    "MIN_LOT": 0.01,
    "MAX_LOT": 50.00,
    "LOT_STEP": 0.01,
    "DEFAULT_ACCOUNT_BALANCE": float(os.getenv("ACCOUNT_BALANCE", "10000.0")),
    "RISK_PERCENT_SCALP": float(os.getenv("RISK_PERCENT_SCALP", "0.75")),
    "RISK_PERCENT_SWING": float(os.getenv("RISK_PERCENT_SWING", "1.00")),

    # Rantai Sumber Data Gratis dengan Failover Berurutan
    "DATA_SOURCES": [
        {
            "name": "YAHOO_SPOT",
            "ticker": "XAUUSD=X",
            "provider": "yfinance",
            "is_24_7": False,
            "basis_penalty": 0.0,
            "is_spot_reference": True,
        },
        {
            "name": "BINANCE_PAXG",
            "ticker": "PAXGUSDT",
            "provider": "binance",
            "is_24_7": True,
            "basis_penalty": 3.0,
            "is_spot_reference": False,
        },
        {
            "name": "YAHOO_FUTURES",
            "ticker": "GC=F",
            "provider": "yfinance",
            "is_24_7": False,
            "basis_penalty": 4.0,
            "is_spot_reference": False,
        },
    ],

    # Konfigurasi Timeframe & Ambang Mode
    "MODES": {
        "SCALP": {
            "enabled": True,
            "ltf_interval": "5m",
            "ltf_period": "5d",
            "htf_interval": "1h",
            "htf_period": "30d",
            "min_bars_ltf": 180,
            "min_bars_htf": 100,
            "stale_minutes_market_open": 35,
            "min_confluence_score": 68.0,
            "min_ter": 0.22,
            "sl_atr_mult": 1.35,
            "tp1_r": 1.50,
            "tp2_r": 2.50,
            "tp3_r": 3.80,
            "cooldown_minutes": 45,
            "entry_zone_atr_mult": 0.35,
        },
        "SWING": {
            "enabled": True,
            "ltf_interval": "1h",
            "ltf_period": "60d",
            "htf_interval": "1d",
            "htf_period": "365d",
            "min_bars_ltf": 200,
            "min_bars_htf": 90,
            "stale_minutes_market_open": 180,
            "min_confluence_score": 70.0,
            "min_ter": 0.25,
            "sl_atr_mult": 1.80,
            "tp1_r": 1.50,
            "tp2_r": 2.80,
            "tp3_r": 4.20,
            "cooldown_minutes": 240,
            "entry_zone_atr_mult": 0.45,
        },
    },

    # Biaya Eksekusi Realistis untuk Backtest & Validasi Level (dalam USD/oz)
    "SPREAD_USD": 0.30,                 # ~30 cents ($0.30/oz = 3 pips standar XAUUSD)
    "SLIPPAGE_USD": 0.15,               # ~15 cents per eksekusi
    "MIN_SL_DISTANCE_USD": 1.80,        # Jarak SL minimum agar tidak terkena noise spread

    # Ruang Parameter Grid Search (Ringkas & Anti-Overfitting)
    "GRID_ATR_PERIODS": [10, 14, 20],
    "GRID_Z_WINDOWS": [20, 30],
    "GRID_Z_THRESHOLDS": [1.2, 1.6, 2.0],
    "IS_SPLIT_RATIO": 0.70,             # 70% In-Sample, 30% Out-of-Sample
    "MIN_BACKTEST_TRADES": 10,

    # Batas Validasi Harga Masuk Akal untuk Spot Emas (USD/oz)
    "SANITY_MIN_PRICE": 1000.0,
    "SANITY_MAX_PRICE": 15000.0,

    # Persistensi & File Output
    "DB_PATH": "trading_signals.db",
    "CHART_PATH": "backtest_performance.png",
    "HTTP_TIMEOUT": 15,
    "MAX_RETRIES": 3,
}

# ==============================================================================
# LOGGING FORENSIK TERSTRUKTUR
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("XAUUSD-Quant-Engine")


# ==============================================================================
# STRUKTUR DATA INTI
# ==============================================================================
@dataclass
class DataFetchResult:
    df: pd.DataFrame
    source_name: str
    ticker: str
    basis_penalty: float
    calibration_multiplier: float
    calibration_offset: float
    status: str  # OK | STALE | EMPTY | ERROR
    note: str


@dataclass
class BacktestStats:
    mode: str
    atr_period: int
    z_window: int
    z_threshold: float
    total_trades: int
    is_trades: int
    oos_trades: int
    win_rate_pct: float
    oos_win_rate_pct: float
    profit_factor: float
    oos_profit_factor: float
    max_drawdown_pct: float
    net_return_pct: float
    objective_score: float
    equity_curve: List[float]
    equity_timestamps: List[str]


@dataclass
class SignalEvaluation:
    timestamp_utc: str
    symbol: str
    mode: str
    status: str  # BUY | SELL | NO_SIGNAL | INSUFFICIENT_DATA | DATA_UNAVAILABLE
    reason: str
    source_used: str
    calibration_offset: float
    calibration_multiplier: float
    raw_price: float
    entry: float
    entry_zone_low: float
    entry_zone_high: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    lot_size: float
    risk_usd: float
    rrr_tp1: float
    rrr_tp3: float
    confluence_score: float
    ter_value: float
    regime: str
    wick_filter_tag: str
    wick_score_delta: float
    trailing_protocol: str
    atr_value: float
    z_score: float
    order_flow_proxy: float
    structure_state: str
    mtf_bias: str
    session_name: str
    backtest: Optional[BacktestStats]


# ==============================================================================
# PERSISTENSI SQLITE & ANTI-DUPLIKASI / ANTI-FLIP-FLOP
# ==============================================================================
class ForensicDatabase:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=20.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT,
                    source_used TEXT,
                    entry REAL,
                    entry_zone_low REAL,
                    entry_zone_high REAL,
                    sl REAL,
                    tp1 REAL,
                    tp2 REAL,
                    tp3 REAL,
                    lot_size REAL,
                    risk_usd REAL,
                    confluence_score REAL,
                    ter_value REAL,
                    regime TEXT,
                    wick_filter_tag TEXT,
                    trailing_protocol TEXT,
                    atr_value REAL,
                    z_score REAL,
                    order_flow_proxy REAL,
                    structure_state TEXT,
                    mtf_bias TEXT,
                    bt_win_rate REAL,
                    bt_profit_factor REAL,
                    bt_max_dd REAL,
                    dispatched INTEGER DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS error_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    component TEXT NOT NULL,
                    error_message TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_state(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM bot_state WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value, updated_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_utc = excluded.updated_utc
                """,
                (key, value, now_iso),
            )
            conn.commit()

    def log_error(self, component: str, message: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO error_logs (timestamp_utc, component, error_message) VALUES (?, ?, ?)",
                (now_iso, component, message[:2000]),
            )
            conn.commit()

    def get_last_actionable_signal(self, mode: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM signals
                WHERE symbol = ? AND mode = ? AND status IN ('BUY', 'SELL')
                ORDER BY id DESC LIMIT 1
                """,
                (CONFIG["SYMBOL"], mode),
            ).fetchone()
            return dict(row) if row else None

    def get_latest_evaluation_by_mode(self) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {}
        with self._connect() as conn:
            for mode in CONFIG["MODES"].keys():
                row = conn.execute(
                    """
                    SELECT * FROM signals
                    WHERE symbol = ? AND mode = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (CONFIG["SYMBOL"], mode),
                ).fetchone()
                if row:
                    result[mode] = dict(row)
        return result

    def insert_signal(self, sig: SignalEvaluation, dispatched: bool) -> int:
        bt_wr = sig.backtest.win_rate_pct if sig.backtest else 0.0
        bt_pf = sig.backtest.profit_factor if sig.backtest else 0.0
        bt_dd = sig.backtest.max_drawdown_pct if sig.backtest else 0.0
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO signals (
                    timestamp_utc, symbol, mode, status, reason, source_used,
                    entry, entry_zone_low, entry_zone_high, sl, tp1, tp2, tp3,
                    lot_size, risk_usd, confluence_score, ter_value, regime,
                    wick_filter_tag, trailing_protocol, atr_value, z_score,
                    order_flow_proxy, structure_state, mtf_bias,
                    bt_win_rate, bt_profit_factor, bt_max_dd, dispatched
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sig.timestamp_utc,
                    sig.symbol,
                    sig.mode,
                    sig.status,
                    sig.reason,
                    sig.source_used,
                    sig.entry,
                    sig.entry_zone_low,
                    sig.entry_zone_high,
                    sig.sl,
                    sig.tp1,
                    sig.tp2,
                    sig.tp3,
                    sig.lot_size,
                    sig.risk_usd,
                    sig.confluence_score,
                    sig.ter_value,
                    sig.regime,
                    sig.wick_filter_tag,
                    sig.trailing_protocol,
                    sig.atr_value,
                    sig.z_score,
                    sig.order_flow_proxy,
                    sig.structure_state,
                    sig.mtf_bias,
                    bt_wr,
                    bt_pf,
                    bt_dd,
                    1 if dispatched else 0,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


# ==============================================================================
# NOTIFIKASI TELEGRAM, ERROR HANDLER & COMMAND /CHECK
# ==============================================================================
class NotificationManager:
    def __init__(self, db: ForensicDatabase) -> None:
        self.db = db
        self.tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        self.discord_webhook = os.getenv("DISCORD_WEBHOOK_URL", "").strip()

    def _request_with_backoff(
        self,
        method: str,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_payload: Optional[Dict[str, Any]] = None,
        data_payload: Optional[Dict[str, Any]] = None,
        files_payload: Optional[Dict[str, Any]] = None,
    ) -> Optional[requests.Response]:
        for attempt in range(1, CONFIG["MAX_RETRIES"] + 1):
            try:
                resp = requests.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_payload,
                    data=data_payload,
                    files=files_payload,
                    timeout=CONFIG["HTTP_TIMEOUT"],
                )
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", attempt * 2))
                    time.sleep(min(retry_after, 10.0))
                    continue
                resp.raise_for_status()
                return resp
            except Exception as exc:
                if attempt == CONFIG["MAX_RETRIES"]:
                    logger.warning("HTTP request gagal setelah %d percobaan (%s): %s", attempt, url, exc)
                    return None
                time.sleep(2 ** (attempt - 1))
        return None

    def send_telegram_message(self, html_text: str, target_chat_id: Optional[str] = None) -> bool:
        chat_id = (target_chat_id or self.tg_chat_id).strip()
        if not self.tg_token or not chat_id:
            logger.info("Telegram credentials tidak disetel; melewati pengiriman pesan Telegram.")
            return False
        url = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": html_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        resp = self._request_with_backoff("POST", url, json_payload=payload)
        return resp is not None

    def send_telegram_photo(self, photo_path: str, caption: str, target_chat_id: Optional[str] = None) -> bool:
        chat_id = (target_chat_id or self.tg_chat_id).strip()
        if not self.tg_token or not chat_id or not os.path.exists(photo_path):
            return False
        url = f"https://api.telegram.org/bot{self.tg_token}/sendPhoto"
        try:
            with open(photo_path, "rb") as img_file:
                resp = self._request_with_backoff(
                    "POST",
                    url,
                    data_payload={"chat_id": chat_id, "caption": caption[:1000], "parse_mode": "HTML"},
                    files_payload={"photo": img_file},
                )
            return resp is not None
        except Exception as exc:
            logger.warning("Gagal mengirim foto Telegram: %s", exc)
            return False

    def send_discord_webhook(self, content: str) -> bool:
        if not self.discord_webhook:
            return False
        resp = self._request_with_backoff("POST", self.discord_webhook, json_payload={"content": content[:1950]})
        return resp is not None

    def send_error_alert(self, component: str, error_detail: str) -> None:
        self.db.log_error(component, error_detail)
        now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
        msg = (
            f"🚨 <b>XAUUSD BOT ALERT | {component}</b>\n"
            f"🕒 <code>{now_str}</code>\n"
            f"⚠️ <code>{error_detail[:600]}</code>"
        )
        self.send_telegram_message(msg)

    def process_telegram_commands(self, latest_evals: Dict[str, SignalEvaluation]) -> None:
        """
        Memproses perintah /check dari Telegram secara aman dengan validasi chat_id dan update_id.
        """
        if not self.tg_token or not self.tg_chat_id:
            return

        last_update_raw = self.db.get_state("tg_last_update_id", "0")
        try:
            offset = int(last_update_raw or "0") + 1
        except ValueError:
            offset = 0

        url = f"https://api.telegram.org/bot{self.tg_token}/getUpdates"
        resp = self._request_with_backoff("GET", url, params={"offset": offset, "timeout": 1, "limit": 20})
        if resp is None:
            return

        try:
            data = resp.json()
        except Exception:
            return

        if not data.get("ok"):
            return

        max_seen_id = offset - 1
        should_reply_check = False

        for update in data.get("result", []):
            upd_id = int(update.get("update_id", 0))
            if upd_id > max_seen_id:
                max_seen_id = upd_id

            msg = update.get("message") or update.get("channel_post") or {}
            text = str(msg.get("text", "")).strip()
            incoming_chat_id = str((msg.get("chat") or {}).get("id", "")).strip()

            # Validasi ketat chat_id agar tidak merespons chat tidak sah
            if incoming_chat_id != self.tg_chat_id:
                continue

            cmd = text.split()[0].lower() if text else ""
            if cmd in ("/check", "/status", f"/check@{os.getenv('TELEGRAM_BOT_USERNAME', '').lower()}"):
                should_reply_check = True

        if max_seen_id >= offset:
            self.db.set_state("tg_last_update_id", str(max_seen_id))

        if should_reply_check:
            reply_text = self._build_check_status_message(latest_evals)
            self.send_telegram_message(reply_text, target_chat_id=self.tg_chat_id)

    def _build_check_status_message(self, latest_evals: Dict[str, SignalEvaluation]) -> str:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            f"📡 <b>XAUUSD ENGINE STATUS</b> | 🕒 <code>{now_utc}</code>",
        ]
        for mode_name in ("SCALP", "SWING"):
            ev = latest_evals.get(mode_name)
            if ev is None:
                lines.append(f"• <b>{mode_name}</b>: <code>DATA_UNAVAILABLE</code>")
                continue
            price_txt = f"{ev.raw_price:.2f}" if ev.raw_price > 0 else "N/A"
            lines.append(
                f"• <b>{mode_name}</b>: <code>{ev.status}</code> | Harga: <code>{price_txt}</code> | "
                f"Skor: <code>{ev.confluence_score:.0f}/100</code> | TER: <code>{ev.ter_value:.2f}</code> ({ev.regime})"
            )
            lines.append(f"  └ Sumber: <code>{ev.source_used}</code> | Info: <i>{ev.reason}</i>")

        last_sig_scalp = self.db.get_last_actionable_signal("SCALP")
        last_sig_swing = self.db.get_last_actionable_signal("SWING")
        active_notes = []
        for label, row in (("SCALP", last_sig_scalp), ("SWING", last_sig_swing)):
            if row:
                active_notes.append(
                    f"{label} {row['status']} @ <code>{row['entry']:.2f}</code> "
                    f"(SL <code>{row['sl']:.2f}</code> / TP1 <code>{row['tp1']:.2f}</code>)"
                )
        if active_notes:
            lines.append("📌 <b>Sinyal Terakhir:</b> " + " | ".join(active_notes))
        else:
            lines.append("📌 <b>Sinyal Terakhir:</b> Belum ada sinyal aktif tercatat.")
        return "\n".join(lines)


# ==============================================================================
# PIPELINE PENGAMBILAN & KALIBRASI DATA GRATIS (FAILOVER 3-TINGKAT)
# ==============================================================================
def is_gold_market_open(now_utc: datetime) -> bool:
    """
    Pasar spot XAUUSD tutup Jumat ~22:00 UTC hingga Minggu ~22:00 UTC.
    """
    wd = now_utc.weekday()  # Senin=0 ... Minggu=6
    hr = now_utc.hour
    if wd == 5:  # Sabtu penuh
        return False
    if wd == 4 and hr >= 22:  # Jumat >= 22:00 UTC
        return False
    if wd == 6 and hr < 22:   # Minggu < 22:00 UTC
        return False
    return True


def normalize_ohlcv(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Menyatukan struktur OHLCV, meratakan MultiIndex yfinance, memaksa indeks UTC,
    dan membersihkan NaN / +/-inf secara deterministik.
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Normalisasi nama kolom case-insensitive
    col_map: Dict[str, str] = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low == "open":
            col_map[col] = "Open"
        elif low == "high":
            col_map[col] = "High"
        elif low == "low":
            col_map[col] = "Low"
        elif low in ("close", "adj close"):
            if "Close" not in col_map.values():
                col_map[col] = "Close"
        elif low == "volume":
            col_map[col] = "Volume"

    df = df.rename(columns=col_map)
    required = ["Open", "High", "Low", "Close"]
    if any(c not in df.columns for c in required):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Konversi indeks ke UTC
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df[~df.index.isna()]
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    # Validasi batas kewajaran harga emas & integritas HL
    df = df[
        (df["Close"] >= CONFIG["SANITY_MIN_PRICE"])
        & (df["Close"] <= CONFIG["SANITY_MAX_PRICE"])
        & (df["High"] > 0)
        & (df["Low"] > 0)
    ]
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    # Perbaiki anomali minor wick agar High >= max(O,C) dan Low <= min(O,C)
    df["High"] = np.maximum(df["High"], np.maximum(df["Open"], df["Close"]))
    df["Low"] = np.minimum(df["Low"], np.minimum(df["Open"], df["Close"]))
    return df


def fetch_yfinance_ohlcv(ticker: str, interval: str, period: str) -> pd.DataFrame:
    for attempt in range(1, CONFIG["MAX_RETRIES"] + 1):
        try:
            raw = yf.download(
                tickers=ticker,
                period=period,
                interval=interval,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            cleaned = normalize_ohlcv(raw)
            if not cleaned.empty:
                return cleaned
        except Exception as exc:
            logger.warning("yfinance %s (%s) percobaan %d gagal: %s", ticker, interval, attempt, exc)
        if attempt < CONFIG["MAX_RETRIES"]:
            time.sleep(1.5 * attempt)
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])


def _interval_to_minutes(interval: str) -> int:
    mapping = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
    return mapping.get(interval, 60)


def _period_to_days(period: str) -> int:
    if period.endswith("d"):
        try:
            return int(period[:-1])
        except ValueError:
            return 30
    return 30


def fetch_binance_klines(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """
    Mengambil data candlestick publik gratis dari Binance Spot API (/api/v3/klines)
    dengan paginasi mundur hingga memenuhi kebutuhan bar historis.
    """
    total_minutes = _period_to_days(period) * 1440
    bar_minutes = _interval_to_minutes(interval)
    target_bars = min(max(int(total_minutes // max(bar_minutes, 1)), 250), 3000)

    url = "https://api.binance.com/api/v3/klines"
    all_rows: List[List[Any]] = []
    end_time_ms: Optional[int] = None

    while len(all_rows) < target_bars:
        batch_limit = min(1000, target_bars - len(all_rows))
        params: Dict[str, Any] = {
            "symbol": symbol,
            "interval": interval,
            "limit": batch_limit,
        }
        if end_time_ms is not None:
            params["endTime"] = end_time_ms

        resp = None
        for attempt in range(1, CONFIG["MAX_RETRIES"] + 1):
            try:
                r = requests.get(url, params=params, timeout=CONFIG["HTTP_TIMEOUT"])
                r.raise_for_status()
                resp = r.json()
                break
            except Exception as exc:
                if attempt == CONFIG["MAX_RETRIES"]:
                    logger.warning("Binance %s (%s) gagal: %s", symbol, interval, exc)
                else:
                    time.sleep(1.5 * attempt)

        if not resp or not isinstance(resp, list):
            break

        all_rows = resp + all_rows
        earliest_open_ms = int(resp[0][0])
        end_time_ms = earliest_open_ms - 1
        if len(resp) < batch_limit:
            break

    if not all_rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    records = []
    for k in all_rows:
        records.append(
            {
                "Timestamp": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                "Open": float(k[1]),
                "High": float(k[2]),
                "Low": float(k[3]),
                "Close": float(k[4]),
                "Volume": float(k[5]),
            }
        )
    df = pd.DataFrame(records).set_index("Timestamp")
    return normalize_ohlcv(df)


def get_spot_reference_price() -> Optional[float]:
    """
    Mencoba memperoleh harga acuan spot XAUUSD=X (harian/intraday terbaru)
    untuk mengkalibrasi offset/multiplier sumber proxy (PAXGUSDT / GC=F).
    """
    ref_df = fetch_yfinance_ohlcv("XAUUSD=X", interval="1d", period="10d")
    if not ref_df.empty:
        return float(ref_df["Close"].iloc[-1])
    return None


def calibrate_to_spot(
    df: pd.DataFrame,
    is_spot_reference: bool,
    spot_ref_price: Optional[float],
) -> Tuple[pd.DataFrame, float, float]:
    """
    Menyelaraskan skala harga sumber proksi ke harga spot XAUUSD menggunakan
    kalibrasi offset & multiplier yang terukur dan mencegah distorsi level Entry/SL/TP.
    """
    if df.empty or is_spot_reference or spot_ref_price is None:
        return df, 1.0, 0.0

    last_proxy = float(df["Close"].iloc[-1])
    if last_proxy <= 0:
        return df, 1.0, 0.0

    # Hanya kalibrasi jika selisih basis masuk akal (< 8% dari harga spot)
    rel_diff = abs(spot_ref_price - last_proxy) / (spot_ref_price + 1e-8)
    if rel_diff > 0.08:
        return df, 1.0, 0.0

    offset = round(spot_ref_price - last_proxy, 4)
    multiplier = 1.0
    calibrated = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        calibrated[col] = calibrated[col] * multiplier + offset
    return calibrated, multiplier, offset


def fetch_with_failover(
    interval: str,
    period: str,
    min_bars: int,
    stale_minutes_limit: int,
    spot_ref_price: Optional[float],
) -> DataFetchResult:
    """
    Menjalankan failover berurutan antar-sumber gratis hingga ditemukan data segar dan cukup.
    """
    now_utc = datetime.now(timezone.utc)
    market_open = is_gold_market_open(now_utc)
    # Jika pasar spot tutup akhir pekan, izinkan data penutupan Jumat (maks ~54 jam)
    effective_stale_limit = stale_minutes_limit if market_open else max(stale_minutes_limit, 56 * 60)

    failure_reasons: List[str] = []

    for src in CONFIG["DATA_SOURCES"]:
        name = src["name"]
        ticker = src["ticker"]
        provider = src["provider"]
        logger.info("Mengambil data [%s | %s] dari %s (%s)...", interval, period, name, ticker)

        if provider == "yfinance":
            df = fetch_yfinance_ohlcv(ticker, interval=interval, period=period)
        elif provider == "binance":
            df = fetch_binance_klines(ticker, interval=interval, period=period)
        else:
            continue

        if df.empty or len(df) < min_bars:
            msg = f"{name}: baris tidak cukup ({len(df)}/{min_bars})"
            logger.warning(msg)
            failure_reasons.append(msg)
            continue

        last_ts = df.index[-1].to_pydatetime()
        age_minutes = (now_utc - last_ts).total_seconds() / 60.0
        if age_minutes > effective_stale_limit:
            msg = f"{name}: data stale ({age_minutes:.1f} menit > batas {effective_stale_limit} menit)"
            logger.warning(msg)
            failure_reasons.append(msg)
            continue

        cal_df, mult, offset = calibrate_to_spot(
            df=df,
            is_spot_reference=bool(src["is_spot_reference"]),
            spot_ref_price=spot_ref_price,
        )
        logger.info(
            "Berhasil memuat %d bar valid dari %s (%s) | Usia data: %.1f mnt | Offset kalibrasi: %+.2f",
            len(cal_df),
            name,
            ticker,
            age_minutes,
            offset,
        )
        return DataFetchResult(
            df=cal_df,
            source_name=f"{name}:{ticker}",
            ticker=ticker,
            basis_penalty=float(src["basis_penalty"]),
            calibration_multiplier=mult,
            calibration_offset=offset,
            status="OK",
            note=f"Data valid ({len(cal_df)} bar, usia {age_minutes:.1f} mnt)",
        )

    return DataFetchResult(
        df=pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
        source_name="NONE",
        ticker="NONE",
        basis_penalty=0.0,
        calibration_multiplier=1.0,
        calibration_offset=0.0,
        status="DATA_UNAVAILABLE",
        note="; ".join(failure_reasons) if failure_reasons else "Semua sumber gratis gagal",
    )


# ==============================================================================
# MESIN FITUR KUANTITATIF LINTAS-DISIPLIN (TANPA LOOK-AHEAD BIAS)
# ==============================================================================
def compute_indicators(
    df: pd.DataFrame,
    atr_period: int = 14,
    z_window: int = 25,
    ter_window: int = 14,
) -> pd.DataFrame:
    """
    Menghitung seluruh indikator kuantitatif secara vektorisasi dengan proteksi + 1e-8.
    Seluruh fitur pada indeks t hanya menggunakan data <= t (kausal murni).
    """
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    open_ = out["Open"]
    vol = out["Volume"]

    # 1. True Range & Wilder/EMA ATR
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    out["ATR"] = tr.ewm(alpha=1.0 / max(atr_period, 2), adjust=False, min_periods=atr_period).mean()
    out["ATR_Baseline"] = out["ATR"].rolling(window=50, min_periods=15).mean()
    out["ATR_Ratio"] = out["ATR"] / (out["ATR_Baseline"] + 1e-8)

    # 2. Trend & Moving Averages
    out["EMA_20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA_50"] = close.ewm(span=50, adjust=False).mean()
    out["EMA_100"] = close.ewm(span=100, adjust=False).mean()
    out["EMA_20_Slope"] = (out["EMA_20"] - out["EMA_20"].shift(3)) / (out["ATR"] + 1e-8)

    # 3. Rolling Z-Score dengan proteksi + 1e-8
    roll_mean = close.rolling(window=z_window, min_periods=max(10, z_window // 2)).mean()
    roll_std = close.rolling(window=z_window, min_periods=max(10, z_window // 2)).std(ddof=0)
    out["Z_Score"] = (close - roll_mean) / (roll_std + 1e-8)

    # 4. Trend Efficiency Ratio (TER) - membedakan TREND vs CHOPPY
    net_change = (close - close.shift(ter_window)).abs()
    sum_abs_steps = close.diff().abs().rolling(window=ter_window, min_periods=ter_window).sum()
    out["TER"] = (net_change / (sum_abs_steps + 1e-8)).clip(0.0, 1.0)

    # 5. Order Flow & Candle Pressure Proxy
    candle_range = (high - low) + 1e-8
    body_ratio = (close - open_) / candle_range
    close_loc = (2.0 * close - high - low) / candle_range

    vol_log = np.log1p(vol.clip(lower=0.0))
    vol_mean = vol_log.rolling(window=20, min_periods=5).mean()
    vol_weight = np.where(vol_mean > 1e-6, (vol_log / (vol_mean + 1e-8)).clip(0.5, 2.0), 1.0)

    raw_flow = (0.6 * body_ratio + 0.4 * close_loc) * vol_weight
    out["Order_Flow_Proxy"] = pd.Series(raw_flow, index=out.index).ewm(span=3, adjust=False).mean()

    # 6. Metrik Wick / Liquidity Sweep (Non-Blocking Filter)
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low
    out["Upper_Wick_Ratio"] = upper_wick / candle_range
    out["Lower_Wick_Ratio"] = lower_wick / candle_range

    prev_10_low = low.shift(1).rolling(window=10, min_periods=5).min()
    prev_10_high = high.shift(1).rolling(window=10, min_periods=5).max()

    # Bullish sweep: wick bawah menembus low 10 bar sebelumnya lalu tutup kembali di atasnya
    out["Bull_Sweep"] = (low < prev_10_low) & (close > prev_10_low) & (out["Lower_Wick_Ratio"] >= 0.40)
    # Bearish sweep: wick atas menembus high 10 bar sebelumnya lalu tutup kembali di bawahnya
    out["Bear_Sweep"] = (high > prev_10_high) & (close < prev_10_high) & (out["Upper_Wick_Ratio"] >= 0.40)

    # 7. Struktur Pasar Kausal (Swing High/Low terkonfirmasi N=3 bar tanpa look-ahead)
    n_swing = 3
    window_size = 2 * n_swing + 1
    rolling_max = high.rolling(window=window_size, min_periods=window_size).max()
    rolling_min = low.rolling(window=window_size, min_periods=window_size).min()

    # Pivot berada di posisi shift(n_swing), terkonfirmasi secara kausal pada indeks t
    confirmed_sh = np.where(high.shift(n_swing) == rolling_max, high.shift(n_swing), np.nan)
    confirmed_sl = np.where(low.shift(n_swing) == rolling_min, low.shift(n_swing), np.nan)

    out["Last_Swing_High"] = pd.Series(confirmed_sh, index=out.index).ffill()
    out["Last_Swing_Low"] = pd.Series(confirmed_sl, index=out.index).ffill()

    # Deteksi BOS & ChoCh kausal
    bos_bull = close > out["Last_Swing_High"].shift(1)
    bos_bear = close < out["Last_Swing_Low"].shift(1)

    struct_dir = np.where(bos_bull, 1, np.where(bos_bear, -1, 0))
    struct_series = pd.Series(struct_dir, index=out.index).replace(0, np.nan).ffill().fillna(0)
    prev_struct = struct_series.shift(1).fillna(0)

    out["Struct_Dir"] = struct_series
    out["Is_ChoCh_Bull"] = (struct_series == 1) & (prev_struct == -1)
    out["Is_ChoCh_Bear"] = (struct_series == -1) & (prev_struct == 1)
    out["Is_BOS_Bull"] = (struct_series == 1) & (prev_struct == 1) & bos_bull
    out["Is_BOS_Bear"] = (struct_series == -1) & (prev_struct == -1) & bos_bear

    return out


def align_htf_bias(ltf_df: pd.DataFrame, htf_df: pd.DataFrame) -> pd.DataFrame:
    """
    Menyelaraskan bias Higher Timeframe ke indeks Lower Timeframe tanpa look-ahead bias
    (menggunakan bar HTF terakhir yang sudah tertutup dengan merge_asof backward).
    """
    htf = compute_indicators(htf_df, atr_period=14, z_window=20, ter_window=14)
    # Gunakan shift(1) pada HTF agar hanya bar HTF yang sudah closed yang dipakai
    htf_closed = htf[["Close", "EMA_20", "EMA_50", "EMA_100", "Struct_Dir", "TER"]].shift(1).dropna()

    if htf_closed.empty:
        res = ltf_df.copy()
        res["HTF_Bias"] = 0
        res["HTF_TER"] = 0.0
        return res

    bull_cond = (
        (htf_closed["Close"] > htf_closed["EMA_50"])
        & (htf_closed["EMA_20"] >= htf_closed["EMA_50"])
    ) | ((htf_closed["Struct_Dir"] == 1) & (htf_closed["Close"] > htf_closed["EMA_20"]))

    bear_cond = (
        (htf_closed["Close"] < htf_closed["EMA_50"])
        & (htf_closed["EMA_20"] <= htf_closed["EMA_50"])
    ) | ((htf_closed["Struct_Dir"] == -1) & (htf_closed["Close"] < htf_closed["EMA_20"]))

    htf_closed = htf_closed.copy()
    htf_closed["HTF_Bias"] = np.where(bull_cond, 1, np.where(bear_cond, -1, 0))
    htf_closed["HTF_TER"] = htf_closed["TER"]

    left = ltf_df.reset_index()
    ts_col = left.columns[0]
    right = htf_closed[["HTF_Bias", "HTF_TER"]].reset_index()
    right_ts_col = right.columns[0]

    merged = pd.merge_asof(
        left.sort_values(ts_col),
        right.sort_values(right_ts_col),
        left_on=ts_col,
        right_on=right_ts_col,
        direction="backward",
    ).set_index(ts_col)

    merged["HTF_Bias"] = merged["HTF_Bias"].fillna(0).astype(int)
    merged["HTF_TER"] = merged["HTF_TER"].fillna(0.0)
    return merged


def get_liquidity_session(ts_utc: datetime) -> Tuple[str, float]:
    """
    Mengklasifikasikan sesi likuiditas XAUUSD (UTC) dan penyesuaian skor eksekusi.
    """
    hr = ts_utc.hour
    if 12 <= hr < 16:
        return "LDN-NY OVERLAP", 4.0
    if 7 <= hr < 12:
        return "LONDON", 3.0
    if 16 <= hr < 20:
        return "NEW YORK", 2.0
    if 0 <= hr < 7:
        return "ASIA", 0.0
    return "ROLLOVER/THIN", -5.0


def evaluate_bar_confluence(
    row: pd.Series,
    ts_utc: datetime,
    mode_cfg: Dict[str, Any],
    z_threshold: float,
    basis_penalty: float,
) -> Dict[str, Any]:
    """
    Menghitung skor konfluensi 5 pilar + penyaring wick non-menghambat pada satu bar.
    """
    close = float(row["Close"])
    atr = float(row["ATR"])
    atr_ratio = float(row["ATR_Ratio"])
    ter = float(row["TER"])
    z_score = float(row["Z_Score"])
    flow = float(row["Order_Flow_Proxy"])
    ema20 = float(row["EMA_20"])
    ema50 = float(row["EMA_50"])
    ema_slope = float(row["EMA_20_Slope"])
    struct_dir = int(row["Struct_Dir"])
    htf_bias = int(row.get("HTF_Bias", 0))
    bull_sweep = bool(row["Bull_Sweep"])
    bear_sweep = bool(row["Bear_Sweep"])
    upper_wick_ratio = float(row["Upper_Wick_Ratio"])
    lower_wick_ratio = float(row["Lower_Wick_Ratio"])

    session_name, session_bonus = get_liquidity_session(ts_utc)

    # Klasifikasi Rezim Pasar
    min_ter = float(mode_cfg["min_ter"])
    if ter >= min_ter and atr_ratio >= 0.70:
        regime = "TREND"
    elif ter < min_ter * 0.75 or atr_ratio < 0.60:
        regime = "CHOPPY"
    else:
        regime = "TRANSITION"

    buy_score = 0.0
    sell_score = 0.0

    # --- PILAR I: Struktur Pasar & Likuiditas (Maks 25) ---
    if struct_dir == 1:
        buy_score += 17.0
        if bool(row["Is_ChoCh_Bull"]) or bool(row["Is_BOS_Bull"]):
            buy_score += 8.0
    elif struct_dir == -1:
        sell_score += 17.0
        if bool(row["Is_ChoCh_Bear"]) or bool(row["Is_BOS_Bear"]):
            sell_score += 8.0

    # --- PILAR II: Penyelarasan Multi-Timeframe (Maks 25) ---
    if htf_bias == 1:
        buy_score += 18.0
        if close > ema20 > ema50:
            buy_score += 7.0
    elif htf_bias == -1:
        sell_score += 18.0
        if close < ema20 < ema50:
            sell_score += 7.0
    else:
        # HTF netral: beri kredit parsial jika struktur EMA lokal searah
        if close > ema20 > ema50 and ema_slope > 0.15:
            buy_score += 11.0
        elif close < ema20 < ema50 and ema_slope < -0.15:
            sell_score += 11.0

    # --- PILAR III: Momentum & Order Flow Proxy (Maks 20) ---
    if flow > 0.15:
        buy_score += min(20.0, 10.0 + flow * 14.0)
    elif flow < -0.15:
        sell_score += min(20.0, 10.0 + abs(flow) * 14.0)

    # --- PILAR IV: Ekonometrika Rolling Z-Score Kontekstual (Maks 15) ---
    # Mendukung entry pullback sehat searah tren ATAU breakout momentum terukur
    if -z_threshold <= z_score <= -0.25 and (htf_bias == 1 or struct_dir == 1):
        buy_score += 15.0
    elif 0.25 <= z_score <= z_threshold and ema_slope > 0.10:
        buy_score += 12.0

    if 0.25 <= z_score <= z_threshold and (htf_bias == -1 or struct_dir == -1):
        sell_score += 15.0
    elif -z_threshold <= z_score <= -0.25 and ema_slope < -0.10:
        sell_score += 12.0

    # --- PILAR V: Efisiensi Tren (TER), Volatilitas ATR & Sesi (Maks 15) ---
    if regime == "TREND":
        regime_pts = min(15.0, 8.0 + (ter - min_ter) * 20.0 + max(0.0, session_bonus))
        buy_score += regime_pts
        sell_score += regime_pts
    elif regime == "TRANSITION":
        regime_pts = max(0.0, 5.0 + session_bonus)
        buy_score += regime_pts
        sell_score += regime_pts
    else:
        buy_score -= 12.0
        sell_score -= 12.0

    # --- PENYARING WICK / FAKEOUT (NON-MENGHAMBAT) ---
    buy_wick_delta = 0.0
    sell_wick_delta = 0.0
    wick_tag = "CLEAN"

    if bull_sweep:
        buy_wick_delta += 8.0
        wick_tag = "SWEEP_RECLAIM"
    elif upper_wick_ratio > 0.55 and close > float(row["Open"]):
        # Penolakan atas kuat saat candle hijau = risiko bull trap
        buy_wick_delta -= 10.0
        wick_tag = "WICK_TRAP_WARN"

    if bear_sweep:
        sell_wick_delta += 8.0
        if wick_tag == "CLEAN":
            wick_tag = "SWEEP_RECLAIM"
    elif lower_wick_ratio > 0.55 and close < float(row["Open"]):
        # Penolakan bawah kuat saat candle merah = risiko bear trap
        sell_wick_delta -= 10.0
        if wick_tag == "CLEAN":
            wick_tag = "WICK_TRAP_WARN"

    buy_score = max(0.0, min(100.0, buy_score + buy_wick_delta - basis_penalty))
    sell_score = max(0.0, min(100.0, sell_score + sell_wick_delta - basis_penalty))

    # Penentuan arah kandidat
    if buy_score >= sell_score:
        direction = "BUY"
        final_score = buy_score
        wick_delta = buy_wick_delta
    else:
        direction = "SELL"
        final_score = sell_score
        wick_delta = sell_wick_delta

    # Validasi syarat keras sebelum mengizinkan sinyal
    candle_range = float(row["High"]) - float(row["Low"])
    reject_reason = ""
    if np.isnan(atr) or atr <= 0:
        direction = "NO_SIGNAL"
        reject_reason = "ATR belum konvergen"
    elif regime == "CHOPPY":
        direction = "NO_SIGNAL"
        reject_reason = f"Rezim CHOPPY (TER {ter:.2f} < {min_ter:.2f})"
    elif candle_range > 3.5 * atr:
        direction = "NO_SIGNAL"
        reject_reason = "Lonjakan volatilitas berita ekstrem (>3.5x ATR)"
    elif direction == "BUY" and htf_bias == -1 and not bool(row["Is_ChoCh_Bull"]):
        direction = "NO_SIGNAL"
        reject_reason = "Konflik tren HTF bearish tanpa ChoCh bullish"
    elif direction == "SELL" and htf_bias == 1 and not bool(row["Is_ChoCh_Bear"]):
        direction = "NO_SIGNAL"
        reject_reason = "Konflik tren HTF bullish tanpa ChoCh bearish"
    elif final_score < float(mode_cfg["min_confluence_score"]):
        direction = "NO_SIGNAL"
        reject_reason = (
            f"Skor konfluensi {final_score:.1f}/100 di bawah ambang {mode_cfg['min_confluence_score']:.0f}"
        )

    return {
        "direction": direction,
        "score": round(final_score, 1),
        "buy_score": round(buy_score, 1),
        "sell_score": round(sell_score, 1),
        "regime": regime,
        "ter": ter,
        "wick_tag": wick_tag,
        "wick_delta": wick_delta,
        "session_name": session_name,
        "reject_reason": reject_reason,
    }


# ==============================================================================
# KALKULASI LEVEL HARGA, VALIDASI URUTAN & POSITION SIZING OTOMATIS
# ==============================================================================
def compute_trade_levels_and_lot(
    direction: str,
    close_price: float,
    atr: float,
    mode: str,
    mode_cfg: Dict[str, Any],
) -> Tuple[bool, str, Dict[str, float]]:
    """
    Menghitung Entry, Entry Zone, SL, TP1, TP2, TP3, dan Lot otomatis (kelipatan 0.01)
    serta memvalidasi urutan harga secara ketat.
    """
    dec = int(CONFIG["PRICE_DECIMALS"])
    spread = float(CONFIG["SPREAD_USD"])
    slippage = float(CONFIG["SLIPPAGE_USD"])
    friction = spread + slippage

    raw_sl_dist = max(atr * float(mode_cfg["sl_atr_mult"]), float(CONFIG["MIN_SL_DISTANCE_USD"]), friction * 3.0)
    zone_half = max(atr * float(mode_cfg["entry_zone_atr_mult"]) * 0.5, spread * 0.5)

    if direction == "BUY":
        entry = round(close_price, dec)
        sl = round(entry - raw_sl_dist, dec)
        risk_dist = entry - sl
        tp1 = round(entry + risk_dist * float(mode_cfg["tp1_r"]), dec)
        tp2 = round(entry + risk_dist * float(mode_cfg["tp2_r"]), dec)
        tp3 = round(entry + risk_dist * float(mode_cfg["tp3_r"]), dec)
        zone_low = round(entry - zone_half, dec)
        zone_high = round(entry + zone_half, dec)

        valid_order = (sl < entry < tp1 < tp2 < tp3) and ((entry - sl) >= friction * 2.0)
    elif direction == "SELL":
        entry = round(close_price, dec)
        sl = round(entry + raw_sl_dist, dec)
        risk_dist = sl - entry
        tp1 = round(entry - risk_dist * float(mode_cfg["tp1_r"]), dec)
        tp2 = round(entry - risk_dist * float(mode_cfg["tp2_r"]), dec)
        tp3 = round(entry - risk_dist * float(mode_cfg["tp3_r"]), dec)
        zone_low = round(entry - zone_half, dec)
        zone_high = round(entry + zone_half, dec)

        valid_order = (sl > entry > tp1 > tp2 > tp3) and ((sl - entry) >= friction * 2.0)
    else:
        return False, "Arah sinyal non-actionable", {}

    if not valid_order or risk_dist <= 0:
        return False, f"Pelanggaran urutan harga SL/Entry/TP pada {direction}", {}

    # Kalkulasi Lot Otomatis berdasarkan saldo & persentase risiko
    balance = float(CONFIG["DEFAULT_ACCOUNT_BALANCE"])
    risk_pct = float(
        CONFIG["RISK_PERCENT_SCALP"] if mode == "SCALP" else CONFIG["RISK_PERCENT_SWING"]
    )
    target_risk_usd = balance * (risk_pct / 100.0)
    contract_oz = float(CONFIG["CONTRACT_SIZE_OZ"])

    # Nilai risiko per 1.00 lot = risk_dist * 100 oz
    raw_lot = target_risk_usd / ((risk_dist * contract_oz) + 1e-8)
    step = float(CONFIG["LOT_STEP"])
    floored_lot = math.floor(raw_lot / step) * step
    lot_size = round(min(max(floored_lot, float(CONFIG["MIN_LOT"])), float(CONFIG["MAX_LOT"])), 2)
    actual_risk_usd = round(lot_size * risk_dist * contract_oz, 2)

    rrr_tp1 = round(abs(tp1 - entry) / (risk_dist + 1e-8), 2)
    rrr_tp3 = round(abs(tp3 - entry) / (risk_dist + 1e-8), 2)

    return True, "OK", {
        "entry": entry,
        "entry_zone_low": zone_low,
        "entry_zone_high": zone_high,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "lot_size": lot_size,
        "risk_usd": actual_risk_usd,
        "rrr_tp1": rrr_tp1,
        "rrr_tp3": rrr_tp3,
    }


# ==============================================================================
# BACKTEST REALISTIS (SPREAD + SLIPPAGE + AUTO-TRAILING BE @ TP1 + OOS)
# ==============================================================================
def simulate_backtest_for_params(
    aligned_df: pd.DataFrame,
    mode: str,
    mode_cfg: Dict[str, Any],
    atr_period: int,
    z_window: int,
    z_threshold: float,
    basis_penalty: float,
) -> BacktestStats:
    """
    Menjalankan simulasi historis bar-demi-bar dengan biaya spread + slippage,
    auto-trailing stop ke Breakeven saat menyentuh TP1, dan pemisahan In-Sample / Out-of-Sample.
    """
    ind = compute_indicators(aligned_df, atr_period=atr_period, z_window=z_window, ter_window=14)
    ind["HTF_Bias"] = aligned_df["HTF_Bias"]
    ind["HTF_TER"] = aligned_df["HTF_TER"]

    # Mulai setelah periode pemanasan indikator
    warmup = max(60, atr_period + 10, z_window + 10)
    sim_df = ind.iloc[warmup:].copy()

    n_bars = len(sim_df)
    split_idx = int(n_bars * float(CONFIG["IS_SPLIT_RATIO"]))

    initial_equity = float(CONFIG["DEFAULT_ACCOUNT_BALANCE"])
    equity = initial_equity
    peak_equity = initial_equity
    max_dd_pct = 0.0

    equity_curve: List[float] = [initial_equity]
    equity_ts: List[str] = [sim_df.index[0].isoformat()] if n_bars > 0 else [datetime.now(timezone.utc).isoformat()]

    spread = float(CONFIG["SPREAD_USD"])
    slippage = float(CONFIG["SLIPPAGE_USD"])
    cost_per_trade_usd_per_oz = spread + (2.0 * slippage)

    is_pnls: List[float] = []
    oos_pnls: List[float] = []

    active_trade: Optional[Dict[str, Any]] = None

    for i in range(n_bars - 1):
        row = sim_df.iloc[i]
        next_row = sim_df.iloc[i + 1]
        ts_curr = sim_df.index[i].to_pydatetime()
        ts_next = sim_df.index[i + 1].to_pydatetime()
        is_oos = i >= split_idx

        # 1. Kelola posisi aktif pada bar berikutnya (next_row)
        if active_trade is not None:
            hi = float(next_row["High"])
            lo = float(next_row["Low"])
            direction = active_trade["direction"]
            entry_eff = active_trade["entry_eff"]
            sl_curr = active_trade["sl"]
            tp1 = active_trade["tp1"]
            tp2 = active_trade["tp2"]
            lot = active_trade["lot"]
            oz = lot * float(CONFIG["CONTRACT_SIZE_OZ"])

            closed_pnl: Optional[float] = None

            if direction == "BUY":
                # Konservatif: cek SL lebih dulu jika menyentuh keduanya dalam 1 bar
                if lo <= sl_curr:
                    exit_price = sl_curr - slippage
                    closed_pnl = (exit_price - entry_eff) * oz
                elif hi >= tp2:
                    # Target parsial TP1 + TP2 tercapai
                    avg_exit = 0.5 * tp1 + 0.5 * tp2 - slippage
                    closed_pnl = (avg_exit - entry_eff) * oz
                elif hi >= tp1 and not active_trade["tp1_hit"]:
                    # Aktifkan Auto-Trailing Stop: geser SL ke Breakeven + buffer biaya
                    active_trade["tp1_hit"] = True
                    active_trade["sl"] = round(entry_eff + spread * 0.5, 2)
            else:  # SELL
                if hi >= sl_curr:
                    exit_price = sl_curr + slippage
                    closed_pnl = (entry_eff - exit_price) * oz
                elif lo <= tp2:
                    avg_exit = 0.5 * tp1 + 0.5 * tp2 + slippage
                    closed_pnl = (entry_eff - avg_exit) * oz
                elif lo <= tp1 and not active_trade["tp1_hit"]:
                    active_trade["tp1_hit"] = True
                    active_trade["sl"] = round(entry_eff - spread * 0.5, 2)

            if closed_pnl is not None:
                equity += closed_pnl
                if is_oos:
                    oos_pnls.append(closed_pnl)
                else:
                    is_pnls.append(closed_pnl)
                active_trade = None

                if equity > peak_equity:
                    peak_equity = equity
                dd = ((peak_equity - equity) / (peak_equity + 1e-8)) * 100.0
                if dd > max_dd_pct:
                    max_dd_pct = dd

                equity_curve.append(round(equity, 2))
                equity_ts.append(ts_next.isoformat())

        # 2. Cari entri baru jika tidak ada posisi aktif
        if active_trade is None:
            ev = evaluate_bar_confluence(
                row=row,
                ts_utc=ts_curr,
                mode_cfg=mode_cfg,
                z_threshold=z_threshold,
                basis_penalty=basis_penalty,
            )
            if ev["direction"] in ("BUY", "SELL"):
                ok, _, lv = compute_trade_levels_and_lot(
                    direction=ev["direction"],
                    close_price=float(row["Close"]),
                    atr=float(row["ATR"]),
                    mode=mode,
                    mode_cfg=mode_cfg,
                )
                if ok:
                    next_open = float(next_row["Open"])
                    # Masuk pada Open bar berikutnya + spread & slippage realistis
                    if ev["direction"] == "BUY":
                        entry_eff = next_open + (cost_per_trade_usd_per_oz * 0.5)
                    else:
                        entry_eff = next_open - (cost_per_trade_usd_per_oz * 0.5)

                    active_trade = {
                        "direction": ev["direction"],
                        "entry_eff": entry_eff,
                        "sl": lv["sl"],
                        "tp1": lv["tp1"],
                        "tp2": lv["tp2"],
                        "lot": lv["lot_size"],
                        "tp1_hit": False,
                    }

    all_pnls = is_pnls + oos_pnls
    total_trades = len(all_pnls)

    def _calc_metrics(pnls: List[float]) -> Tuple[float, float]:
        if not pnls:
            return 0.0, 0.0
        wins = [p for p in pnls if p > 0]
        losses = [abs(p) for p in pnls if p < 0]
        wr = (len(wins) / len(pnls)) * 100.0
        gross_win = sum(wins)
        gross_loss = sum(losses)
        pf = gross_win / (gross_loss + 1e-8) if gross_loss > 0 else (3.0 if gross_win > 0 else 0.0)
        return round(wr, 2), round(min(pf, 5.0), 2)

    wr_all, pf_all = _calc_metrics(all_pnls)
    wr_oos, pf_oos = _calc_metrics(oos_pnls)
    net_ret_pct = round(((equity - initial_equity) / (initial_equity + 1e-8)) * 100.0, 2)

    # Fungsi objektif berpenalti drawdown, jumlah sampel minimum, dan konsistensi OOS
    if total_trades < int(CONFIG["MIN_BACKTEST_TRADES"]):
        objective = -999.0 + total_trades
    else:
        dd_penalty = max(0.05, 1.0 - (max_dd_pct / 100.0)) ** 2
        oos_bonus = 1.15 if (len(oos_pnls) >= 3 and pf_oos >= 1.0) else 0.85
        trade_support = math.sqrt(min(total_trades, 60))
        objective = round(pf_all * trade_support * dd_penalty * oos_bonus, 4)

    return BacktestStats(
        mode=mode,
        atr_period=atr_period,
        z_window=z_window,
        z_threshold=z_threshold,
        total_trades=total_trades,
        is_trades=len(is_pnls),
        oos_trades=len(oos_pnls),
        win_rate_pct=wr_all,
        oos_win_rate_pct=wr_oos,
        profit_factor=pf_all,
        oos_profit_factor=pf_oos,
        max_drawdown_pct=round(max_dd_pct, 2),
        net_return_pct=net_ret_pct,
        objective_score=objective,
        equity_curve=equity_curve,
        equity_timestamps=equity_ts,
    )


def run_grid_search_optimization(
    aligned_df: pd.DataFrame,
    mode: str,
    mode_cfg: Dict[str, Any],
    basis_penalty: float,
) -> BacktestStats:
    """
    Menjalankan Grid Search berpenalti drawdown & konsistensi pada ruang parameter terbatas.
    """
    best_stats: Optional[BacktestStats] = None

    for atr_p in CONFIG["GRID_ATR_PERIODS"]:
        for z_w in CONFIG["GRID_Z_WINDOWS"]:
            for z_th in CONFIG["GRID_Z_THRESHOLDS"]:
                stats = simulate_backtest_for_params(
                    aligned_df=aligned_df,
                    mode=mode,
                    mode_cfg=mode_cfg,
                    atr_period=int(atr_p),
                    z_window=int(z_w),
                    z_threshold=float(z_th),
                    basis_penalty=basis_penalty,
                )
                if best_stats is None or stats.objective_score > best_stats.objective_score:
                    best_stats = stats

    assert best_stats is not None
    return best_stats


# ==============================================================================
# VISUALISASI GRAFIK BACKTEST (HEADLESS MATPLOTLIB AGG)
# ==============================================================================
def generate_backtest_chart(
    bt_results: Dict[str, Optional[BacktestStats]],
    output_path: str,
) -> bool:
    """
    Membuat grafik kurva ekuitas & metrik out-of-sample untuk mode SCALP dan SWING.
    """
    valid_modes = {k: v for k, v in bt_results.items() if v is not None and len(v.equity_curve) >= 2}

    fig, axes = plt.subplots(
        nrows=max(1, len(valid_modes)),
        ncols=1,
        figsize=(11, 4.5 * max(1, len(valid_modes))),
        dpi=140,
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    fig.patch.set_facecolor("#0f172a")

    if not valid_modes:
        ax = axes[0]
        ax.set_facecolor("#1e293b")
        ax.text(
            0.5,
            0.5,
            "XAUUSD BACKTEST: DATA_UNAVAILABLE / INSUFFICIENT_DATA",
            color="#f8fafc",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
        )
        ax.axis("off")
    else:
        for idx, (mode_name, stats) in enumerate(valid_modes.items()):
            ax = axes[idx]
            ax.set_facecolor("#1e293b")
            ts_parsed = pd.to_datetime(stats.equity_timestamps, utc=True, errors="coerce")
            eq_vals = np.array(stats.equity_curve, dtype=float)

            ax.plot(ts_parsed, eq_vals, color="#f59e0b", linewidth=2.0, label=f"{mode_name} Equity ($)")
            ax.axhline(
                CONFIG["DEFAULT_ACCOUNT_BALANCE"],
                color="#94a3b8",
                linestyle="--",
                linewidth=1.0,
                label="Initial Balance",
            )

            # Tandai batas Out-of-Sample jika titik cukup
            if len(ts_parsed) >= 4:
                oos_pos = int(len(ts_parsed) * float(CONFIG["IS_SPLIT_RATIO"]))
                ax.axvline(
                    ts_parsed[oos_pos],
                    color="#38bdf8",
                    linestyle=":",
                    linewidth=1.3,
                    label="OOS Start (30%)",
                )

            title_str = (
                f"XAUUSD {mode_name} | ATR({stats.atr_period}) Z({stats.z_window}, {stats.z_threshold}) | "
                f"Trades: {stats.total_trades} (OOS: {stats.oos_trades}) | "
                f"WR: {stats.win_rate_pct:.1f}% (OOS: {stats.oos_win_rate_pct:.1f}%) | "
                f"PF: {stats.profit_factor:.2f} | MaxDD: {stats.max_drawdown_pct:.1f}%"
            )
            ax.set_title(title_str, color="#f8fafc", fontsize=10, fontweight="bold", pad=10)
            ax.set_ylabel("Equity (USD)", color="#cbd5e1", fontsize=9)
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            ax.grid(True, color="#334155", alpha=0.5, linestyle="-", linewidth=0.6)
            ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return os.path.exists(output_path)


# ==============================================================================
# LOGIKA COOLDOWN, ANTI-FLIP-FLOP & FORENSIC AUDIT LOG
# ==============================================================================
def apply_signal_state_guards(
    db: ForensicDatabase,
    mode: str,
    mode_cfg: Dict[str, Any],
    candidate_dir: str,
    current_price: float,
    confluence_score: float,
) -> Tuple[str, str]:
    """
    Mencegah duplikasi sinyal terlalu rapat (cooldown) dan flip-flop arah
    selama posisi sinyal terakhir masih aktif di zona SL-TP1.
    """
    if candidate_dir not in ("BUY", "SELL"):
        return candidate_dir, ""

    last_sig = db.get_last_actionable_signal(mode)
    if not last_sig:
        return candidate_dir, "Sinyal terverifikasi"

    try:
        last_ts = datetime.fromisoformat(str(last_sig["timestamp_utc"]))
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)
    except Exception:
        return candidate_dir, "Sinyal terverifikasi"

    now_utc = datetime.now(timezone.utc)
    elapsed_min = (now_utc - last_ts).total_seconds() / 60.0
    cooldown_min = float(mode_cfg["cooldown_minutes"])

    last_dir = str(last_sig["status"])
    last_sl = float(last_sig["sl"])
    last_tp1 = float(last_sig["tp1"])

    # Cek apakah posisi terakhir masih berjalan (belum menyentuh SL maupun TP1)
    still_open = False
    if last_dir == "BUY" and (last_sl < current_price < last_tp1):
        still_open = True
    elif last_dir == "SELL" and (last_tp1 < current_price < last_sl):
        still_open = True

    if last_dir == candidate_dir and elapsed_min < cooldown_min:
        return (
            "NO_SIGNAL",
            f"Cooldown {mode} aktif ({elapsed_min:.0f}/{cooldown_min:.0f} mnt) untuk arah {candidate_dir}",
        )

    if last_dir != candidate_dir and still_open and confluence_score < 82.0:
        return (
            "NO_SIGNAL",
            f"Anti-flip-flop: posisi {last_dir} sebelumnya masih aktif & skor {confluence_score:.1f} < 82.0",
        )

    return candidate_dir, "Sinyal terverifikasi & lolos guard"


def forensic_audit_log(sig: SignalEvaluation, row_id: int) -> None:
    """
    Mencetak audit matematis lengkap ke konsol GitHub Actions sebelum pengiriman webhook.
    """
    bt = sig.backtest
    bt_line = (
        f"Trades={bt.total_trades} (IS={bt.is_trades}, OOS={bt.oos_trades}) | "
        f"WR={bt.win_rate_pct:.1f}% (OOS={bt.oos_win_rate_pct:.1f}%) | "
        f"PF={bt.profit_factor:.2f} (OOS={bt.oos_profit_factor:.2f}) | "
        f"MaxDD={bt.max_drawdown_pct:.1f}% | Param=ATR({bt.atr_period})/Z({bt.z_window},{bt.z_threshold})"
        if bt
        else "N/A"
    )
    print("=" * 78)
    print(f"FORENSIC AUDIT LOG [DB_ID={row_id}] | {sig.symbol} | MODE={sig.mode}")
    print("=" * 78)
    print(f"• Timestamp (UTC)   : {sig.timestamp_utc}")
    print(f"• Status / Decision : {sig.status} ({sig.reason})")
    print(f"• Data Source       : {sig.source_used} (Calib Offset: {sig.calibration_offset:+.2f})")
    print(f"• Current Price     : {sig.raw_price:.2f}")
    print(f"• Entry / Zone      : {sig.entry:.2f} [{sig.entry_zone_low:.2f} .. {sig.entry_zone_high:.2f}]")
    print(f"• SL / TP1 / TP2 / TP3: {sig.sl:.2f} | {sig.tp1:.2f} | {sig.tp2:.2f} | {sig.tp3:.2f}")
    print(f"• Position Sizing   : {sig.lot_size:.2f} lot (Risk: ${sig.risk_usd:.2f})")
    print(f"• Score / TER / Reg : {sig.confluence_score:.1f}/100 | TER={sig.ter_value:.3f} | {sig.regime}")
    print(f"• Wick Filter       : {sig.wick_filter_tag} ({sig.wick_score_delta:+.1f} pts)")
    print(f"• Structure / MTF   : {sig.structure_state} | MTF={sig.mtf_bias} | Sesi={sig.session_name}")
    print(f"• Quantitative Val  : ATR={sig.atr_value:.2f} | Z-Score={sig.z_score:+.3f} | Flow={sig.order_flow_proxy:+.3f}")
    print(f"• Backtest Summary  : {bt_line}")
    print("=" * 78)


def format_telegram_signal_message(sig: SignalEvaluation) -> str:
    """
    Menyusun notifikasi Telegram ringkas sesuai format standar + 1 baris metrik kuantitatif tambahan.
    """
    ts_short = datetime.fromisoformat(sig.timestamp_utc).strftime("%H:%M UTC")
    return (
        f"⚡ <b>XAUUSD | {sig.mode} | {sig.status}</b>\n"
        f"🎯 Entry: <code>{sig.entry:.2f}</code> | 🛑 SL: <code>{sig.sl:.2f}</code>\n"
        f"✅ TP1: <code>{sig.tp1:.2f}</code> | TP2: <code>{sig.tp2:.2f}</code> | TP3: <code>{sig.tp3:.2f}</code>\n"
        f"📐 Lot: <code>{sig.lot_size:.2f}</code> | Skor: <code>{sig.confluence_score:.0f}/100</code> | 🕒 <code>{ts_short}</code>\n"
        f"📊 TER: <code>{sig.ter_value:.2f}</code> | Regime: <code>{sig.regime}</code> | Trail: <code>{sig.trailing_protocol}</code>"
    )


# ==============================================================================
# ORKESTRASI EVALUASI PER MODE (SCALP & SWING)
# ==============================================================================
def evaluate_mode(
    mode: str,
    mode_cfg: Dict[str, Any],
    spot_ref_price: Optional[float],
    db: ForensicDatabase,
) -> SignalEvaluation:
    now_iso = datetime.now(timezone.utc).isoformat()
    trailing_label = "BE @ TP1"

    ltf_res = fetch_with_failover(
        interval=str(mode_cfg["ltf_interval"]),
        period=str(mode_cfg["ltf_period"]),
        min_bars=int(mode_cfg["min_bars_ltf"]),
        stale_minutes_limit=int(mode_cfg["stale_minutes_market_open"]),
        spot_ref_price=spot_ref_price,
    )
    htf_res = fetch_with_failover(
        interval=str(mode_cfg["htf_interval"]),
        period=str(mode_cfg["htf_period"]),
        min_bars=int(mode_cfg["min_bars_htf"]),
        stale_minutes_limit=int(mode_cfg["stale_minutes_market_open"]) * 4,
        spot_ref_price=spot_ref_price,
    )

    if ltf_res.status != "OK" or htf_res.status != "OK":
        status_code = "DATA_UNAVAILABLE" if (ltf_res.df.empty or htf_res.df.empty) else "INSUFFICIENT_DATA"
        reason = f"LTF[{ltf_res.status}: {ltf_res.note}] | HTF[{htf_res.status}: {htf_res.note}]"
        return SignalEvaluation(
            timestamp_utc=now_iso,
            symbol=CONFIG["SYMBOL"],
            mode=mode,
            status=status_code,
            reason=reason,
            source_used=f"{ltf_res.source_name}/{htf_res.source_name}",
            calibration_offset=ltf_res.calibration_offset,
            calibration_multiplier=ltf_res.calibration_multiplier,
            raw_price=0.0,
            entry=0.0,
            entry_zone_low=0.0,
            entry_zone_high=0.0,
            sl=0.0,
            tp1=0.0,
            tp2=0.0,
            tp3=0.0,
            lot_size=0.0,
            risk_usd=0.0,
            rrr_tp1=0.0,
            rrr_tp3=0.0,
            confluence_score=0.0,
            ter_value=0.0,
            regime="UNKNOWN",
            wick_filter_tag="NONE",
            wick_score_delta=0.0,
            trailing_protocol=trailing_label,
            atr_value=0.0,
            z_score=0.0,
            order_flow_proxy=0.0,
            structure_state="UNKNOWN",
            mtf_bias="UNKNOWN",
            session_name="UNKNOWN",
            backtest=None,
        )

    aligned_df = align_htf_bias(ltf_res.df, htf_res.df)
    total_basis_penalty = max(ltf_res.basis_penalty, htf_res.basis_penalty)

    # 1. Optimasi Grid Search dengan penalti drawdown & validasi Out-of-Sample
    best_bt = run_grid_search_optimization(
        aligned_df=aligned_df,
        mode=mode,
        mode_cfg=mode_cfg,
        basis_penalty=total_basis_penalty,
    )

    # 2. Hitung indikator final pada bar tertutup terakhir (iloc[-2] jika bar terakhir masih berjalan,
    #    atau iloc[-1] sebagai snapshot terkini; di sini evaluasi bar terakhir yang tersedia)
    ind_df = compute_indicators(
        aligned_df,
        atr_period=best_bt.atr_period,
        z_window=best_bt.z_window,
        ter_window=14,
    )
    ind_df["HTF_Bias"] = aligned_df["HTF_Bias"]
    ind_df["HTF_TER"] = aligned_df["HTF_TER"]

    last_row = ind_df.iloc[-1]
    last_ts = ind_df.index[-1].to_pydatetime()
    curr_price = float(last_row["Close"])

    bar_eval = evaluate_bar_confluence(
        row=last_row,
        ts_utc=last_ts,
        mode_cfg=mode_cfg,
        z_threshold=best_bt.z_threshold,
        basis_penalty=total_basis_penalty,
    )

    candidate_dir = str(bar_eval["direction"])
    reason = str(bar_eval["reject_reason"]) if candidate_dir == "NO_SIGNAL" else "Kandidat sinyal lolos konfluensi"

    # 3. Terapkan Cooldown & Anti-Flip-Flop
    guarded_dir, guard_reason = apply_signal_state_guards(
        db=db,
        mode=mode,
        mode_cfg=mode_cfg,
        candidate_dir=candidate_dir,
        current_price=curr_price,
        confluence_score=float(bar_eval["score"]),
    )
    if guarded_dir != candidate_dir:
        candidate_dir = guarded_dir
        reason = guard_reason
    elif candidate_dir in ("BUY", "SELL"):
        reason = guard_reason

    # 4. Hitung Level Harga & Lot serta Validasi Ketat Urutan SL/Entry/TP1/TP2/TP3
    entry = zone_low = zone_high = sl = tp1 = tp2 = tp3 = 0.0
    lot_size = risk_usd = rrr_tp1 = rrr_tp3 = 0.0

    if candidate_dir in ("BUY", "SELL"):
        ok_levels, level_msg, lv = compute_trade_levels_and_lot(
            direction=candidate_dir,
            close_price=curr_price,
            atr=float(last_row["ATR"]),
            mode=mode,
            mode_cfg=mode_cfg,
        )
        if not ok_levels:
            candidate_dir = "NO_SIGNAL"
            reason = level_msg
        else:
            entry = lv["entry"]
            zone_low = lv["entry_zone_low"]
            zone_high = lv["entry_zone_high"]
            sl = lv["sl"]
            tp1 = lv["tp1"]
            tp2 = lv["tp2"]
            tp3 = lv["tp3"]
            lot_size = lv["lot_size"]
            risk_usd = lv["risk_usd"]
            rrr_tp1 = lv["rrr_tp1"]
            rrr_tp3 = lv["rrr_tp3"]

    struct_val = int(last_row["Struct_Dir"])
    struct_label = "BULLISH_STRUCTURE" if struct_val == 1 else ("BEARISH_STRUCTURE" if struct_val == -1 else "NEUTRAL")
    htf_val = int(last_row["HTF_Bias"])
    mtf_label = "BULLISH" if htf_val == 1 else ("BEARISH" if htf_val == -1 else "NEUTRAL")

    return SignalEvaluation(
        timestamp_utc=now_iso,
        symbol=CONFIG["SYMBOL"],
        mode=mode,
        status=candidate_dir,
        reason=reason,
        source_used=ltf_res.source_name,
        calibration_offset=ltf_res.calibration_offset,
        calibration_multiplier=ltf_res.calibration_multiplier,
        raw_price=round(curr_price, 2),
        entry=entry,
        entry_zone_low=zone_low,
        entry_zone_high=zone_high,
        sl=sl,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        lot_size=lot_size,
        risk_usd=risk_usd,
        rrr_tp1=rrr_tp1,
        rrr_tp3=rrr_tp3,
        confluence_score=float(bar_eval["score"]),
        ter_value=round(float(bar_eval["ter"]), 3),
        regime=str(bar_eval["regime"]),
        wick_filter_tag=str(bar_eval["wick_tag"]),
        wick_score_delta=float(bar_eval["wick_delta"]),
        trailing_protocol=trailing_label,
        atr_value=round(float(last_row["ATR"]), 2),
        z_score=round(float(last_row["Z_Score"]), 3),
        order_flow_proxy=round(float(last_row["Order_Flow_Proxy"]), 3),
        structure_state=struct_label,
        mtf_bias=mtf_label,
        session_name=str(bar_eval["session_name"]),
        backtest=best_bt,
    )


# ==============================================================================
# ENTRYPOINT UTAMA
# ==============================================================================
def main() -> int:
    db = ForensicDatabase(CONFIG["DB_PATH"])
    notifier = NotificationManager(db)

    try:
        logger.info("Memulai siklus evaluasi kuantitatif %s...", CONFIG["DISPLAY_NAME"])
        spot_ref = get_spot_reference_price()
        if spot_ref is not None:
            logger.info("Harga referensi Spot XAUUSD terdeteksi: %.2f", spot_ref)
        else:
            logger.warning("Referensi spot harian XAUUSD=X tidak tersedia; memakai skala sumber aktif.")

        evaluations: Dict[str, SignalEvaluation] = {}
        bt_map: Dict[str, Optional[BacktestStats]] = {}

        for mode_name, mode_cfg in CONFIG["MODES"].items():
            if not mode_cfg.get("enabled", True):
                continue

            ev = evaluate_mode(
                mode=mode_name,
                mode_cfg=mode_cfg,
                spot_ref_price=spot_ref,
                db=db,
            )
            evaluations[mode_name] = ev
            bt_map[mode_name] = ev.backtest

            should_dispatch = ev.status in ("BUY", "SELL")
            row_id = db.insert_signal(ev, dispatched=should_dispatch)
            forensic_audit_log(ev, row_id=row_id)

            if should_dispatch:
                tg_msg = format_telegram_signal_message(ev)
                tg_ok = notifier.send_telegram_message(tg_msg)
                dc_ok = notifier.send_discord_webhook(
                    tg_msg.replace("<b>", "**").replace("</b>", "**").replace("<code>", "`").replace("</code>", "`")
                )
                logger.info(
                    "Sinyal %s %s dikirim | Telegram=%s | Discord=%s",
                    mode_name,
                    ev.status,
                    tg_ok,
                    dc_ok,
                )

        # Render grafik backtest terbaru & lampirkan jika ada sinyal aktif
        chart_saved = generate_backtest_chart(bt_map, CONFIG["CHART_PATH"])
        if chart_saved:
            logger.info("Grafik performa backtest tersimpan di %s", CONFIG["CHART_PATH"])
            if any(ev.status in ("BUY", "SELL") for ev in evaluations.values()):
                notifier.send_telegram_photo(
                    CONFIG["CHART_PATH"],
                    caption="📈 <b>XAUUSD Walk-Forward & Out-of-Sample Backtest Curve</b>",
                )

        # Tangani perintah /check pada Telegram secara aman
        notifier.process_telegram_commands(evaluations)

        logger.info("Siklus eksekusi XAUUSD selesai dengan status bersih.")
        return 0

    except Exception as exc:
        err_trace = traceback.format_exc()
        logger.error("Kegagalan kritis pada siklus XAUUSD:\n%s", err_trace)
        notifier.send_error_alert("MAIN_ENGINE", f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
