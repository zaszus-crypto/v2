#!/usr/bin/env python3
# ============================================================
# XAUUSD SIGNAL BOT (SCALP + SWING)
# Sumber data gratis dengan failover, SQLite, Telegram /check,
# backtest out-of-sample berpenalti, forensic audit, self-check.
#
# Catatan kejujuran: seluruh angka (skor, lot, harga, metrik
# backtest) dihitung live dari data yang berhasil diambil.
# Tidak ada angka hardcode. Bila semua sumber data gagal,
# sistem mengembalikan DATA_UNAVAILABLE tanpa notifikasi spam.
# ============================================================

import io
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ============================================================
# KONFIGURASI TERPUSAT (XAUUSD ONLY)
# ============================================================
SYMBOL = "XAUUSD"
TIMEFRAME_MAIN = "5m"          # frame scalp
TIMEFRAME_HTF = "1h"           # frame bias / swing
DB_PATH = "trading_signals.db"
AUDIT_LOG_PATH = "forensic_audit.log"
BACKTEST_PNG = "backtest_performance.png"

# --- Skor & konfluensi ---
SCORE_THRESHOLD_SCALP = 65.0
SCORE_THRESHOLD_SWING = 62.0
NEAR_MISS_MIN_SCORE = 55.0     # near-miss dicatat bila skor >= nilai ini
MIN_DIRECTIONAL_NET = 10.0     # konsensus arah minimum (dari bobot signed)

WEIGHTS = {
    "htf_bias": 20.0,
    "structure": 18.0,
    "momentum_z": 15.0,
    "candle_pressure": 12.0,
    "ter_regime": 12.0,
    "flow_proxy": 10.0,
    "session": 8.0,       # poin netral arah (lihat SESSION_POINTS)
    "wick_sweep": 5.0,    # bonus/penalti ringan, tidak pernah hard-block
}

# --- Volatilitas & rezim ---
ATR_PERIOD = 14
ATR_PCT_HARD_MAX = 1.2         # % harga: volatilitas ekstrem -> hard-block
ATR_PCT_HARD_MIN = 0.03        # % harga: pasar mati -> hard-block
Z_PERIOD = 50
TER_PERIOD = 20
TER_TREND_MIN = 0.35
STRUCTURE_MAX_AGE = 60         # usia maksimum event struktur (bar)

# --- Level SL/TP (kali ATR) ---
SL_ATR_MULT = 1.5
TP_ATR_MULTS = (1.0, 2.0, 3.0)
TP_PROFILE_GRID = ((1.0, 2.0, 3.0),   # TP1 = 0.67R (payoff cepat)
                   (1.5, 3.0, 4.5),   # TP1 = 1R (payoff seimbang)
                   (2.0, 3.0, 5.0))   # TP1 = 1.33R (payoff selektif)
ENTRY_ZONE_ATR_FRAC = 0.15
CHOPPY_THRESHOLD_BUMP = 5.0    # ambang skor ekstra saat rezim CHOPPY

# --- Jam rawan spread: rollover NY (5pm ET) & tutup pekan Jumat ---
NO_TRADE_WINDOWS_UTC = ((21, 50, 22, 15),)   # (jam_mulai, menit, jam_selesai, menit)
FRIDAY_LAST_ENTRY_UTC = 20

# --- Money management ---
EQUITY_USD = 10000.0
RISK_PCT = 0.5                 # risiko per trade (% ekuitas)
CONTRACT_OZ_PER_LOT = 100.0    # 1 lot XAUUSD = 100 oz
MIN_LOT = 0.01
MAX_LOT = 5.0
LOT_STEP = 0.01

# --- Biaya eksekusi (backtest) ---
SPREAD_USD = 0.35              # spread tipikal XAUUSD (USD/oz)
SLIPPAGE_USD = 0.10            # slippage per sisi (USD/oz)
MIN_TRADES_OBJ = 12            # sampel backtest di bawah ini dianggap noise

# --- Anti-spam / anti-flip-flop ---
COOLDOWN_MINUTES = 90          # sinyal searah ditahan
FLIP_FLOP_MINUTES = 180        # sinyal berlawanan arah ditahan

# --- Data ---
DATA_STALE_MAX_MIN = 30        # bar 5m lebih tua dari ini -> stale
HTTP_TIMEOUT = 15
HTTP_RETRIES = 3
MIN_BARS_MAIN = 200
MIN_BARS_HTF = 120

# --- Kalibrasi proxy -> spot XAUUSD ---
CALIB_SPOT_MIN = 1000.0        # batas sanity harga spot XAU/USD
CALIB_SPOT_MAX = 10000.0
CALIB_MULT_MIN = 0.90          # rasio kalibrasi wajar (anti data anomali)
CALIB_MULT_MAX = 1.10
CALIB_CACHE_DAYS = 7           # umur maksimum multiplier tersimpan di SQLite
CALIB_PENALTY_REDUCTION = 4.0  # sumber terkalibrasi dianggap lebih dekat ke spot
CALIB_SKIP_ALERT_STREAK = 6    # run gagal kalibrasi beruntun sebelum alarm
CALIB_SKIP_ALERT_COOLDOWN_H = 24

# --- Circuit breaker sumber data ---
CB_MAX_CONSEC_FAILS = 12       # ~1 jam pada cron */5
CB_SKIP_HOURS = 24

# --- Sesi likuiditas (jam UTC) & poin netral ---
SESSION_POINTS = {
    "LDN_NY_OVERLAP": 8.0,
    "LONDON": 6.0,
    "NEW_YORK": 6.0,
    "ASIA": 3.0,
    "OFF_PEAK": 1.0,
}

# --- Bias HTF per mode ---
SCALP_BIAS_FAST = 20
SCALP_BIAS_SLOW = 50           # EMA 20/50 pada 1h
SWING_BIAS_FAST = 50
SWING_BIAS_SLOW = 200          # EMA 50/200 pada 1h

# --- Rantai sumber data gratis (failover berurutan) ---
# GC=F prime + kalibrasi ke spot via anchor Swissquote; XAUUSD=X yang kerap
# 404 dari IP datacenter diturunkan ke posisi terakhir sebagai upaya terakhir.
SOURCE_CHAIN = [
    {"name": "YAHOO_GC_FUTURES", "kind": "yahoo", "yahoo_symbol": "GC=F",
     "basis_penalty": 8.0, "calib": "spot_anchor"},
    {"name": "COINBASE_PAXGUSD", "kind": "coinbase", "pair": "PAXG-USD",
     "basis_penalty": 5.0, "calib": "spot_anchor"},
    {"name": "BINANCEUS_PAXGUSDT", "kind": "binanceus", "pair": "PAXGUSDT",
     "basis_penalty": 5.0, "calib": "spot_anchor"},
    {"name": "STOOQ_XAUUSD", "kind": "stooq", "stooq_symbol": "xauusd",
     "basis_penalty": 2.0, "calib": None},
    {"name": "YAHOO_XAUUSD_SPOT", "kind": "yahoo", "yahoo_symbol": "XAUUSD=X",
     "basis_penalty": 0.0, "calib": None},
]

# --- Kredensial dari environment ---
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID_RAW = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
ALLOWED_CHAT_IDS = set(x.strip() for x in TELEGRAM_CHAT_ID_RAW.split(",") if x.strip())
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class DataUnavailableError(Exception):
    """Semua sumber data gratis gagal diambil."""
    pass


# ============================================================
# UTILITAS DASAR
# ============================================================
def now_utc():
    return datetime.now(timezone.utc)


def ts_str(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def forensic_audit_log(event, details=""):
    line = f"{ts_str(now_utc())} | {event} | {details}"
    try:
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
    print(f"[AUDIT] {line}")


HTTP_SESSION = requests.Session()
HTTP_SESSION.headers.update({
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
})
_yahoo_warmed_up = False


def yahoo_warmup():
    """Ambil cookie Yahoo sekali di awal; tanpa ini Yahoo sering membalas
    404 generik 'symbol may be delisted' pada IP datacenter (GitHub Actions)."""
    global _yahoo_warmed_up
    if _yahoo_warmed_up:
        return
    for url in ("https://fc.yahoo.com", "https://finance.yahoo.com"):
        try:
            HTTP_SESSION.get(url, timeout=HTTP_TIMEOUT)
        except Exception as exc:
            logging.info("Yahoo warmup %s gagal (dilanjutkan): %s", url, exc)
    _yahoo_warmed_up = True


def http_get_json(url, timeout=HTTP_TIMEOUT, retries=HTTP_RETRIES, session=None):
    getter = (session or HTTP_SESSION).get  # sesi berheaders browser untuk semua sumber
    last_err = None
    for attempt in range(retries):
        try:
            resp = getter(url, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            last_err = f"HTTP {resp.status_code}: {resp.text[:150]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"GET gagal setelah {retries} percobaan: {last_err}")


# ============================================================
# NORMALISASI & STALENESS
# ============================================================
def normalize_ohlcv(df, source_name):
    """Samakan format semua sumber: index UTC nanodetik (perbandingan epoch
    konsisten dengan Timestamp.value), kolom OHLCV bersih."""
    out = df.copy()
    out.index = pd.to_datetime(out.index, utc=True).as_unit("ns")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    for col in ("open", "high", "low", "close"):
        if col not in out.columns:
            raise RuntimeError(f"{source_name}: kolom {col} hilang")
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close"])
    out = out[out["close"] > 0]
    # Jaminan konsistensi OHLC
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)
    if "volume" not in out.columns:
        out["volume"] = np.nan
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce")
    if out.empty:
        raise RuntimeError(f"{source_name}: tidak ada bar valid setelah normalisasi")
    return out[["open", "high", "low", "close", "volume"]]


def is_data_stale(df, max_min=DATA_STALE_MAX_MIN):
    last = df.index[-1]
    if getattr(last, "tzinfo", None) is None:
        last = last.tz_localize("UTC")
    age_min = (now_utc() - last.to_pydatetime()).total_seconds() / 60.0
    return age_min > max_min


# ============================================================
# SUMBER DATA & FAILOVER
# ============================================================
def fetch_yahoo_ohlcv(yahoo_symbol, interval, rng):
    """Chart API Yahoo dengan cookie warm-up dan failover host query1/query2."""
    yahoo_warmup()
    last_err = None
    for host in ("query1", "query2"):
        url = (f"https://{host}.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
               f"?interval={interval}&range={rng}")
        try:
            js = http_get_json(url, retries=2)
            result = ((js or {}).get("chart") or {}).get("result") or []
            if not result:
                raise RuntimeError(f"Yahoo tidak mengembalikan hasil untuk {yahoo_symbol}")
            res = result[0]
            stamps = res.get("timestamp") or []
            quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
            if not stamps:
                raise RuntimeError(f"Yahoo timestamp kosong untuk {yahoo_symbol}")
            idx = pd.to_datetime(stamps, unit="s", utc=True)
            df = pd.DataFrame({
                "open": quote.get("open"),
                "high": quote.get("high"),
                "low": quote.get("low"),
                "close": quote.get("close"),
                "volume": quote.get("volume"),
            }, index=idx)
            spot = (res.get("meta") or {}).get("regularMarketPrice")
            return df, (float(spot) if spot else None)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Yahoo {yahoo_symbol} gagal (query1+query2): {last_err}")


def fetch_coinbase_ohlcv(pair, granularity_seconds, candles):
    """Candle publik Coinbase Exchange (tanpa key, ramah IP AS/GitHub).
    Respons: list [time, low, high, open, close, volume], terbaru lebih dulu."""
    url = (f"https://api.exchange.coinbase.com/products/{pair}/candles"
           f"?granularity={granularity_seconds}")
    js = http_get_json(url)
    if not isinstance(js, list) or len(js) < candles // 2:
        raise RuntimeError(f"Coinbase candle terlalu sedikit untuk {pair}: {len(js) if isinstance(js, list) else 0}")
    js_sorted = sorted(js, key=lambda k: int(k[0]))  # urut waktu naik
    idx = pd.to_datetime([int(k[0]) for k in js_sorted], unit="s", utc=True)
    df = pd.DataFrame({
        "open": [float(k[3]) for k in js_sorted],
        "high": [float(k[2]) for k in js_sorted],
        "low": [float(k[1]) for k in js_sorted],
        "close": [float(k[4]) for k in js_sorted],
        "volume": [float(k[5]) for k in js_sorted],
    }, index=idx)
    return df, None


def fetch_stooq_ohlcv(stooq_symbol, interval_min):
    """CSV intraday gratis Stooq (i=5 atau i=60).
    Catatan: dari beberapa IP datacenter Stooq membalas tantangan JavaScript;
    jika itu terjadi, failover berjalan otomatis ke sumber berikutnya."""
    url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i={interval_min}"
    resp = (HTTP_SESSION).get(url, timeout=HTTP_TIMEOUT)
    if resp.status_code != 200 or not resp.text.strip():
        raise RuntimeError(f"Stooq HTTP {resp.status_code}")
    if "<!DOCTYPE" in resp.text[:200] or "<html" in resp.text[:200].lower():
        raise RuntimeError("Stooq membalas halaman tantangan browser, bukan CSV")
    df = pd.read_csv(io.StringIO(resp.text))
    cols = {c.lower(): c for c in df.columns}
    needed = ("date", "time", "open", "high", "low", "close")
    if any(c not in cols for c in needed):
        raise RuntimeError(f"Stooq kolom tak lengkap: {list(df.columns)}")
    ts = pd.to_datetime(df[cols["date"]].astype(str) + " " + df[cols["time"]].astype(str), utc=True)
    out = pd.DataFrame({
        "open": pd.to_numeric(df[cols["open"]], errors="coerce"),
        "high": pd.to_numeric(df[cols["high"]], errors="coerce"),
        "low": pd.to_numeric(df[cols["low"]], errors="coerce"),
        "close": pd.to_numeric(df[cols["close"]], errors="coerce"),
        "volume": pd.to_numeric(df[cols["volume"]], errors="coerce") if "volume" in cols else np.nan,
    }, index=ts)
    return out, None


def fetch_binance_us_ohlcv(pair, interval, limit):
    """Klines Binance.US (bukan binance.com): terdaftar AS, tidak kena HTTP 451
    dari runner GitHub Actions. Format respons identik dengan binance.com."""
    url = f"https://api.binance.us/api/v3/klines?symbol={pair}&interval={interval}&limit={limit}"
    js = http_get_json(url)
    if not isinstance(js, list) or not js:
        raise RuntimeError(f"Binance.US tidak mengembalikan klines untuk {pair}")
    idx = pd.to_datetime([int(k[0]) for k in js], unit="ms", utc=True)
    df = pd.DataFrame({
        "open": [float(k[1]) for k in js],
        "high": [float(k[2]) for k in js],
        "low": [float(k[3]) for k in js],
        "close": [float(k[4]) for k in js],
        "volume": [float(k[5]) for k in js],
    }, index=idx)
    return df, None


# ============================================================
# KALIBRASI SPOT ANCHOR + CIRCUIT BREAKER + STATE SQLITE
# ============================================================
def db_del_state(key):
    con = db_connect()
    try:
        con.execute("DELETE FROM bot_state WHERE key = ?", (key,))
        con.commit()
    finally:
        con.close()


def fetch_swissquote_spot_price():
    """Harga spot tengah XAU/USD dari BBO publik Swissquote (tanpa API key).
    Anchor kalibrasi non-Yahoo: tahan blokir IP datacenter (GitHub Actions)."""
    url = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD"
    js = http_get_json(url, retries=2)
    mids = []
    for entry in js if isinstance(js, list) else []:
        for sp in entry.get("spreadProfilePrices", []) or []:
            bid = float(sp.get("bid", 0.0) or 0.0)
            ask = float(sp.get("ask", 0.0) or 0.0)
            if bid > 0 and ask >= bid:
                mid = 0.5 * (bid + ask)
                if CALIB_SPOT_MIN <= mid <= CALIB_SPOT_MAX:
                    mids.append(mid)
    if not mids:
        raise RuntimeError("Swissquote BBO tanpa harga valid")
    return float(np.median(mids))


def fetch_spot_anchor_price():
    """Rantai anchor kalibrasi: Swissquote -> Yahoo XAUUSD=X -> None.
    Return (harga, nama_anchor) atau (None, None)."""
    try:
        return fetch_swissquote_spot_price(), "SWISSQUOTE_XAUUSD"
    except Exception as exc:
        forensic_audit_log("ANCHOR_FAILOVER", f"SWISSQUOTE_XAUUSD: {exc}")
    try:
        ref_df, ref_spot = fetch_yahoo_ohlcv("XAUUSD=X", "1h", "1d")
        ref_df = normalize_ohlcv(ref_df, "CALIB_XAUUSD")
        price = float(ref_spot) if ref_spot else float(ref_df["close"].iloc[-1])
        if CALIB_SPOT_MIN <= price <= CALIB_SPOT_MAX:
            return price, "YAHOO_XAUUSD_SPOT"
        raise RuntimeError(f"harga anchor di luar batas sanity: {price:.2f}")
    except Exception as exc:
        forensic_audit_log("ANCHOR_FAILOVER", f"YAHOO_XAUUSD_SPOT: {exc}")
    return None, None


def get_cached_calib(source_name):
    """Multiplier kalibrasi terakhir yang tersimpan di SQLite;
    kedaluwarsa setelah CALIB_CACHE_DAYS hari atau rasio di luar batas wajar."""
    raw = db_get_state(f"calib:{source_name}")
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        ts = datetime.fromisoformat(str(obj["ts"]))
        mult = float(obj["mult"])
    except (ValueError, KeyError, TypeError):
        return None
    if not (CALIB_MULT_MIN <= mult <= CALIB_MULT_MAX):
        return None
    age_days = (now_utc() - ts).total_seconds() / 86400.0
    if age_days < 0 or age_days > CALIB_CACHE_DAYS:
        return None
    return mult


def save_calib(source_name, mult):
    db_set_state(f"calib:{source_name}",
                 json.dumps({"mult": float(mult), "ts": now_utc().isoformat()}))


def cb_state_key(name):
    return f"cb:{name}"


def cb_is_open(name):
    """True bila sumber sedang di-skip karena terlalu sering gagal."""
    raw = db_get_state(cb_state_key(name))
    if not raw:
        return False
    try:
        obj = json.loads(raw)
        until = obj.get("open_until")
        fails = int(obj.get("fails", 0))
        if not until:
            return False
        if now_utc() >= datetime.fromisoformat(str(until)):
            if fails >= CB_MAX_CONSEC_FAILS:
                db_del_state(cb_state_key(name))  # masa hukuman habis: coba lagi dari nol
            return False
        return True
    except (ValueError, TypeError):
        return False


def cb_record_failure(name):
    raw = db_get_state(cb_state_key(name))
    fails = 1
    if raw:
        try:
            fails = int(json.loads(raw).get("fails", 0)) + 1
        except (ValueError, TypeError):
            fails = 1
    open_until = None
    if fails >= CB_MAX_CONSEC_FAILS:
        open_until = (now_utc() + timedelta(hours=CB_SKIP_HOURS)).isoformat()
        forensic_audit_log("CIRCUIT_BREAKER_OPEN",
                           f"{name}: {fails} gagal beruntun -> dilewati {CB_SKIP_HOURS} jam")
    db_set_state(cb_state_key(name), json.dumps({"fails": fails, "open_until": open_until}))


def cb_record_success(name):
    db_del_state(cb_state_key(name))


def calib_skip_alert():
    """Alarm Telegram maksimal sekali per 24 jam bila kalibrasi gagal beruntun."""
    try:
        streak = int(db_get_state("calib_skip_streak", "0") or 0)
    except ValueError:
        streak = 0
    streak += 1
    db_set_state("calib_skip_streak", str(streak))
    if streak < CALIB_SKIP_ALERT_STREAK:
        return
    last_raw = db_get_state("calib_alert_last_ts")
    if last_raw:
        try:
            if (now_utc() - datetime.fromisoformat(last_raw)
                    < timedelta(hours=CALIB_SKIP_ALERT_COOLDOWN_H)):
                return
        except ValueError:
            pass
    db_set_state("calib_alert_last_ts", now_utc().isoformat())
    send_telegram(
        "⚠️ <b>XAUUSD Bot — Kalibrasi Tersendat</b>\n"
        f"Kalibrasi ke spot gagal <code>{streak}</code> run beruntun.\n"
        "Sinyal berjalan dengan multiplier 1.0 + penalti basis. "
        "Periksa anchor data (Swissquote/Yahoo)."
    )
    forensic_audit_log("CALIB_ALERT", f"alarm dikirim pada streak={streak}")


def apply_calibration(src, df_main, df_htf, mode="live"):
    """Kalibrasi proxy -> spot, tiga lapis:
    1) anchor live (Swissquote -> Yahoo), 2) cache SQLite (7 hari), 3) mult 1.0.
    Return (mult, status, nama_anchor)."""
    name = src["name"]
    spot, anchor = fetch_spot_anchor_price()
    base_price = float(df_main["close"].iloc[-1])
    if spot and base_price > 0:
        mult = spot / base_price
        if CALIB_MULT_MIN <= mult <= CALIB_MULT_MAX:
            save_calib(name, mult)
            db_set_state("calib_skip_streak", "0")
            forensic_audit_log("CALIB_OK", f"{name} anchor={anchor} mult={mult:.5f}")
            return mult, "OK", anchor
        forensic_audit_log("CALIB_ANOMALY",
                           f"{name}: rasio {mult:.4f} di luar batas wajar, anchor={anchor}")
    cached = get_cached_calib(name)
    if cached is not None:
        forensic_audit_log("CALIB_CACHED",
                           f"{name} mult={cached:.5f} (anchor live gagal, pakai cache SQLite)")
        return cached, "CACHED", "SQLITE_CACHE"
    if mode == "live":
        calib_skip_alert()
    forensic_audit_log("CALIB_SKIPPED",
                       f"{name}: anchor live & cache tidak tersedia, lanjut mult=1.0 "
                       "(risiko basis ditutup penalti sumber)")
    return 1.0, "SKIPPED", "NONE"


def fetch_market_data(mode="live"):
    """Kembalikan (df_main_5m, df_htf_1h, meta) atau raise DataUnavailableError."""
    if mode == "live":
        main_iv, main_rng, htf_iv, htf_rng = "5m", "5d", "1h", "30d"
    else:
        main_iv, main_rng, htf_iv, htf_rng = "5m", "30d", "1h", "90d"
    for src in SOURCE_CHAIN:
        name = src["name"]
        if cb_is_open(name):
            forensic_audit_log("DATA_CB_SKIP", f"{name}: circuit breaker aktif, sumber dilewati")
            continue
        try:
            kind = src["kind"]
            if kind == "yahoo":
                df_main, _ = fetch_yahoo_ohlcv(src["yahoo_symbol"], main_iv, main_rng)
                df_htf, _ = fetch_yahoo_ohlcv(src["yahoo_symbol"], htf_iv, htf_rng)
            elif kind == "coinbase":
                df_main, _ = fetch_coinbase_ohlcv(src["pair"], 300, 300)
                df_htf, _ = fetch_coinbase_ohlcv(src["pair"], 3600, 300)
            elif kind == "binanceus":
                df_main, _ = fetch_binance_us_ohlcv(src["pair"], main_iv, 1000)
                df_htf, _ = fetch_binance_us_ohlcv(src["pair"], htf_iv, 1000)
            elif kind == "stooq":
                df_main, _ = fetch_stooq_ohlcv(src["stooq_symbol"], 5)
                df_htf, _ = fetch_stooq_ohlcv(src["stooq_symbol"], 60)
            else:
                raise RuntimeError(f"kind sumber tidak dikenal: {kind}")
            df_main = normalize_ohlcv(df_main, src["name"])
            df_htf = normalize_ohlcv(df_htf, src["name"] + "_HTF")
            if len(df_main) < MIN_BARS_MAIN or len(df_htf) < MIN_BARS_HTF:
                raise RuntimeError(
                    f"bar kurang: main={len(df_main)} (min {MIN_BARS_MAIN}), "
                    f"htf={len(df_htf)} (min {MIN_BARS_HTF})"
                )
            if is_data_stale(df_main):
                raise RuntimeError("data stale (>{} menit)".format(DATA_STALE_MAX_MIN))
            mult, calib_status, anchor = 1.0, "NOT_NEEDED", "-"
            if src["calib"] == "spot_anchor":
                mult, calib_status, anchor = apply_calibration(src, df_main, df_htf, mode)
                for frame in (df_main, df_htf):
                    for col in ("open", "high", "low", "close"):
                        frame[col] = frame[col] * mult
            cb_record_success(name)
            eff_penalty = src["basis_penalty"]
            if calib_status in ("OK", "CACHED"):
                eff_penalty = max(0.0, eff_penalty - CALIB_PENALTY_REDUCTION)
            meta = {
                "source": name,
                "basis_penalty": eff_penalty,
                "calib_multiplier": mult,
                "calib_status": calib_status,
                "calib_anchor": anchor,
                "last_price": float(df_main["close"].iloc[-1]),
            }
            forensic_audit_log(
                "DATA_OK",
                f"{name} [{mode}] bars={len(df_main)} mult={mult:.5f} "
                f"calib={calib_status}/{anchor} last={meta['last_price']:.2f}",
            )
            return df_main, df_htf, meta
        except Exception as exc:
            cb_record_failure(name)
            forensic_audit_log("DATA_FAILOVER", f"{name} [{mode}]: {exc}")
    raise DataUnavailableError("Semua sumber data gratis gagal diambil")


# ============================================================
# INDIKATOR & FITUR
# ============================================================
def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def atr(df, period=ATR_PERIOD):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def rolling_zscore(series, period=Z_PERIOD):
    mean = series.rolling(period, min_periods=period // 2).mean()
    std = series.rolling(period, min_periods=period // 2).std()
    return (series - mean) / (std + 1e-8)


def trend_efficiency_ratio(close, period=TER_PERIOD):
    net = (close - close.shift(period)).abs()
    path = close.diff().abs().rolling(period, min_periods=1).sum()
    return net / (path + 1e-8)


def detect_structure_events(df, k=2):
    """Event BOS/ChoCh dari close yang menembus swing high/low terkonfirmasi."""
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    n = len(df)
    events = []
    last_dir = 0
    cur_sh_price = None
    cur_sl_price = None
    for i in range(n):
        j = i - k
        if j - k >= 0 and j + k < n:
            if h[j] > h[j - k:j].max() and h[j] > h[j + 1:j + k + 1].max():
                cur_sh_price = float(h[j])
            if l[j] < l[j - k:j].min() and l[j] < l[j + 1:j + k + 1].min():
                cur_sl_price = float(l[j])
        if cur_sh_price is not None and c[i] > cur_sh_price and (i == 0 or c[i - 1] <= cur_sh_price):
            etype = "BOS" if last_dir in (0, 1) else "ChoCh"
            events.append({"pos": i, "type": etype, "dir": 1})
            last_dir = 1
        if cur_sl_price is not None and c[i] < cur_sl_price and (i == 0 or c[i - 1] >= cur_sl_price):
            etype = "BOS" if last_dir in (0, -1) else "ChoCh"
            events.append({"pos": i, "type": etype, "dir": -1})
            last_dir = -1
    return events


def structure_forward_fill(df, k=2):
    events = detect_structure_events(df, k)
    n = len(df)
    ev_dir = np.zeros(n)
    ev_weight = np.zeros(n)
    ev_pos = np.full(n, -1, dtype=int)
    cur_dir, cur_w, cur_pos, eidx = 0.0, 0.0, -1, 0
    for i in range(n):
        while eidx < len(events) and events[eidx]["pos"] <= i:
            ev = events[eidx]
            cur_dir = float(ev["dir"])
            cur_w = 1.0 if ev["type"] == "BOS" else 0.9
            cur_pos = ev["pos"]
            eidx += 1
        ev_dir[i] = cur_dir
        ev_weight[i] = cur_w
        ev_pos[i] = cur_pos
    return {"ev_dir": ev_dir, "ev_weight": ev_weight, "ev_pos": ev_pos}


def sweep_series(df, k=2):
    """Deteksi wick sweep per bar: tembus swing lalu close kembali (anti-fakeout)."""
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    n = len(df)
    out = np.zeros(n)
    for i in range(2 * k + 1, n):
        p = i - k - 1
        if p - k < 0:
            continue
        lo_before, lo_after = l[p - k:p], l[p + 1:p + k + 1]
        if lo_before.size and lo_after.size and l[p] < lo_before.min() and l[p] < lo_after.min():
            if l[i] < l[p] and c[i] > l[p]:
                out[i] = 1.0  # sweep di bawah swing low lalu ditutup kembali: bullish
        hi_before, hi_after = h[p - k:p], h[p + 1:p + k + 1]
        if hi_before.size and hi_after.size and h[p] > hi_before.max() and h[p] > hi_after.max():
            if h[i] > h[p] and c[i] < h[p]:
                out[i] = -1.0  # sweep di atas swing high lalu ditutup kembali: bearish
    return out


def precompute_indicators(df):
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    n = len(df)
    arrs = {"open": o, "high": h, "low": l, "close": c, "n": n}
    arrs["atr"] = atr(df).to_numpy(dtype=float)
    z = rolling_zscore(df["close"]).to_numpy(dtype=float)
    arrs["z"] = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    ter = trend_efficiency_ratio(df["close"]).to_numpy(dtype=float)
    arrs["ter"] = np.nan_to_num(ter, nan=0.0, posinf=0.0, neginf=0.0)
    e5 = ema(df["close"], 5).to_numpy(dtype=float)
    e20 = ema(df["close"], 20).to_numpy(dtype=float)
    arrs["short_bias"] = np.where(e5 >= e20, 1.0, -1.0)
    rng = h - l
    body = c - o
    unit = body / (rng + 1e-8)
    arrs["candle_pressure"] = pd.Series(unit).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.full(n, np.nan)
    if np.isnan(vol).all() or np.nansum(vol) <= 0:
        w = np.maximum(rng, 1e-8)  # feed spot tanpa volume: proxy aktivitas dari range
    else:
        w = np.where(np.isnan(vol), 1.0, np.maximum(vol, 0.0))
    num = pd.Series(unit * w).rolling(10, min_periods=1).sum().to_numpy(dtype=float)
    den = pd.Series(w).rolling(10, min_periods=1).sum().to_numpy(dtype=float)
    arrs["flow"] = np.clip(3.0 * num / (den + 1e-8), -1.0, 1.0)
    arrs["sweep"] = sweep_series(df)
    arrs.update(structure_forward_fill(df))
    return arrs


def build_bias_lookup(df_bias, fast, slow):
    """Lookup bias HTF hanya dari bar 1h yang sudah tertutup (anti-lookahead)."""
    gap = (ema(df_bias["close"], fast) - ema(df_bias["close"], slow)).to_numpy(dtype=float)
    batr = atr(df_bias).to_numpy(dtype=float)
    # Perbandingan pakai epoch nanodetik (int64) agar bebas ambiguitas timezone:
    # .to_numpy() pada DatetimeIndex tz-aware menghasilkan objek Timestamp, bukan datetime64.
    closed_end_ns = (df_bias.index + pd.Timedelta(hours=1)).as_unit("ns").asi8
    gap = np.nan_to_num(gap, nan=0.0, posinf=0.0, neginf=0.0)
    batr = np.nan_to_num(batr, nan=0.0, posinf=0.0, neginf=0.0)

    def lookup(ts):
        ts_ns = pd.Timestamp(ts).tz_convert("UTC").value
        idx = int(np.searchsorted(closed_end_ns, ts_ns, side="right")) - 1
        idx = max(0, idx)
        return float(gap[idx]), float(batr[idx])

    return lookup


def features_at(arrs, i, bias_lookup, ts):
    close = float(arrs["close"][i])
    atr_v = float(arrs["atr"][i])
    gap, batr = bias_lookup(ts)
    ev_pos = int(arrs["ev_pos"][i])
    return {
        "last_close": close,
        "atr": atr_v,
        "atr_pct": atr_v / (close + 1e-8) * 100.0,
        "zscore": float(arrs["z"][i]),
        "ter": float(arrs["ter"][i]),
        "regime": "TREND" if arrs["ter"][i] >= TER_TREND_MIN else "CHOPPY",
        "candle_pressure": float(arrs["candle_pressure"][i]),
        "flow": float(arrs["flow"][i]),
        "sweep": int(np.sign(arrs["sweep"][i])),
        "short_bias": float(arrs["short_bias"][i]),
        "structure_dir": float(arrs["ev_dir"][i]),
        "structure_weight": float(arrs["ev_weight"][i]),
        "structure_age": (i - ev_pos) if ev_pos >= 0 else 10 ** 9,
        "bias_gap": gap,
        "bias_atr": batr,
    }


def session_of(ts):
    hour = pd.Timestamp(ts).hour
    if 0 <= hour < 7:
        return "ASIA"
    if 7 <= hour < 12:
        return "LONDON"
    if 12 <= hour < 16:
        return "LDN_NY_OVERLAP"
    if 16 <= hour < 21:
        return "NEW_YORK"
    return "OFF_PEAK"


def in_no_trade_window(ts):
    """True saat spread XAUUSD rawan melebar: rollover NY 5pm ET dan
    tutup pekan Jumat. Entry baru ditahan; posisi yang ada tetap dikelola."""
    t = pd.Timestamp(ts)
    minutes = t.hour * 60 + t.minute
    if t.day_of_week == 4 and t.hour >= FRIDAY_LAST_ENTRY_UTC:
        return True
    for sh, sm, eh, em in NO_TRADE_WINDOWS_UTC:
        if sh * 60 + sm <= minutes < eh * 60 + em:
            return True
    return False


CATCHUP_MAX_BARS = 36   # maksimum 3 jam bar 5m dievaluasi ulang per run


def closed_bar_positions(df, last_ts_raw, max_bars=CATCHUP_MAX_BARS):
    """Posisi bar yang SUDAH TERTUTUP sejak timestamp terakhir diproses.
    Bar terbuka (sedang berjalan) tidak pernah ikut, anti-repaint.
    Return list posisi naik (lama -> baru), maksimal max_bars terakhir."""
    last_ts = None
    if last_ts_raw:
        try:
            last_ts = pd.Timestamp(last_ts_raw)
            if last_ts.tzinfo is None:
                last_ts = last_ts.tz_localize("UTC")
        except ValueError:
            last_ts = None
    idx_ns = df.index.as_unit("ns").asi8
    if last_ts is not None:
        mask = idx_ns > last_ts.value
    else:
        mask = np.ones(len(df), dtype=bool)
    closed = mask & (idx_ns + 300 * 10**9 <= pd.Timestamp(now_utc()).value)
    pos = np.flatnonzero(closed)
    if pos.size > max_bars:
        pos = pos[-max_bars:]
    return [int(p) for p in pos]


# ============================================================
# MESIN KONFLUENSI (SKOR 0-100)
# ============================================================
def evaluate_at(feat, session_name, basis_penalty):
    comps = {}
    bias_strength = math.tanh(feat["bias_gap"] / (feat["bias_atr"] + 1e-8))
    comps["htf_bias"] = WEIGHTS["htf_bias"] * bias_strength

    if feat["structure_dir"] != 0.0 and feat["structure_age"] <= STRUCTURE_MAX_AGE:
        decay = max(0.0, 1.0 - feat["structure_age"] / STRUCTURE_MAX_AGE)
        comps["structure"] = (WEIGHTS["structure"] * feat["structure_dir"]
                              * feat["structure_weight"] * decay)
    else:
        comps["structure"] = 0.0

    zt = math.tanh(feat["zscore"] / 2.0)
    if feat["regime"] == "TREND":
        comps["momentum_z"] = WEIGHTS["momentum_z"] * zt
        comps["ter_regime"] = (WEIGHTS["ter_regime"] * feat["short_bias"]
                               * min(1.0, feat["ter"] / 0.6))
    else:
        comps["momentum_z"] = -0.5 * WEIGHTS["momentum_z"] * zt  # mean reversion ringan
        comps["ter_regime"] = (WEIGHTS["ter_regime"] * feat["short_bias"]
                               * 0.2 * (feat["ter"] / TER_TREND_MIN))

    comps["candle_pressure"] = WEIGHTS["candle_pressure"] * feat["candle_pressure"]
    comps["flow_proxy"] = WEIGHTS["flow_proxy"] * feat["flow"]

    net = sum(comps.values())
    fallback_score = max(0.0, min(100.0, abs(net) + SESSION_POINTS.get(session_name, 1.0)))
    if abs(net) < MIN_DIRECTIONAL_NET:
        return {"ok": False, "reason": "NO_DIRECTIONAL_CONSENSUS", "score": fallback_score,
                "direction": 0, "comps": comps}

    direction = 1 if net > 0 else -1
    pos_sum = sum(v for v in comps.values() if v > 0.0)
    neg_sum = sum(-v for v in comps.values() if v < 0.0)
    raw = (pos_sum - 0.5 * neg_sum) if direction == 1 else (neg_sum - 0.5 * pos_sum)

    session_pts = SESSION_POINTS.get(session_name, 1.0)
    sweep_pts = 0.0
    if feat["sweep"] == direction:
        sweep_pts = WEIGHTS["wick_sweep"]       # konfirmasi liquidity grab searah
    elif feat["sweep"] != 0:
        sweep_pts = -0.5 * WEIGHTS["wick_sweep"]  # penalti jebakan ringan, non-mematikan

    score = max(0.0, min(100.0, raw + session_pts + sweep_pts - basis_penalty))
    return {"ok": True, "direction": direction, "score": score, "comps": comps}


def evaluate_latest(df, df_bias, bias_fast, bias_slow, basis_penalty, i=-1):
    arrs = precompute_indicators(df)
    bias = build_bias_lookup(df_bias, bias_fast, bias_slow)
    if i is None or i < 0:
        i = len(df) - 1
    ts = df.index[i]
    feat = features_at(arrs, i, bias, ts)
    sess = session_of(ts)
    res = evaluate_at(feat, sess, basis_penalty)
    res["feat"] = feat
    res["session"] = sess
    return res


# ============================================================
# LEVEL HARGA, LOT & VALIDASI
# ============================================================
def validate_levels(direction, entry, sl, tps):
    """BUY: SL < Entry < TP1 < TP2 < TP3. SELL: kebalikannya."""
    if direction == 1:
        return sl < entry < tps[0] < tps[1] < tps[2]
    return sl > entry > tps[0] > tps[1] > tps[2]


def compute_lot(entry, sl):
    """Lot otomatis dari risiko, kelipatan 0.01, minimum 0.01."""
    sl_dist = abs(entry - sl)
    if sl_dist <= 0:
        return MIN_LOT
    risk_usd = EQUITY_USD * RISK_PCT / 100.0
    raw = risk_usd / (sl_dist * CONTRACT_OZ_PER_LOT)
    lot = math.floor(raw / LOT_STEP + 1e-9) * LOT_STEP
    lot = max(MIN_LOT, min(MAX_LOT, lot))
    return round(lot, 2)


def evaluate_side(df_main, df_bias, bias_fast, bias_slow, meta, mode, threshold,
                  bar_index=-1, check_stale=True):
    if len(df_main) < MIN_BARS_MAIN or len(df_bias) < MIN_BARS_HTF:
        return {"mode": mode, "blocked": True, "reason": "INSUFFICIENT_DATA", "score": 0.0}
    if check_stale and is_data_stale(df_main):
        return {"mode": mode, "blocked": True, "reason": "DATA_STALE", "score": 0.0}
    res = evaluate_latest(df_main, df_bias, bias_fast, bias_slow, meta["basis_penalty"],
                          i=bar_index)
    feat = res["feat"]
    if feat["atr_pct"] > ATR_PCT_HARD_MAX:
        return {"mode": mode, "blocked": True, "reason": "ATR_EXTREME", "score": res.get("score", 0.0)}
    if feat["atr_pct"] < ATR_PCT_HARD_MIN:
        return {"mode": mode, "blocked": True, "reason": "ATR_DEAD", "score": res.get("score", 0.0)}
    if in_no_trade_window(df_main.index[bar_index]):
        return {"mode": mode, "blocked": True, "reason": "NO_TRADE_WINDOW", "score": res.get("score", 0.0)}
    if not res["ok"]:
        return {"mode": mode, "blocked": False, "reason": res["reason"], "score": res["score"]}
    if feat["regime"] == "CHOPPY":
        threshold = threshold + CHOPPY_THRESHOLD_BUMP
    if res["score"] < threshold:
        return {"mode": mode, "blocked": False, "reason": "SCORE_BELOW_THRESHOLD",
                "score": res["score"]}

    d = res["direction"]
    entry = feat["last_close"]
    atr_v = feat["atr"]
    zone_low = entry - ENTRY_ZONE_ATR_FRAC * atr_v
    zone_high = entry + ENTRY_ZONE_ATR_FRAC * atr_v
    if not (zone_low < zone_high):
        return {"mode": mode, "blocked": True, "reason": "ENTRY_ZONE_INVALID", "score": res["score"]}
    sl = entry - d * SL_ATR_MULT * atr_v
    tps = [entry + d * m * atr_v for m in TP_ATR_MULTS]
    if not validate_levels(d, entry, sl, tps):
        return {"mode": mode, "blocked": True, "reason": "PRICE_ORDER_INVALID", "score": res["score"]}

    sig = {
        "mode": mode, "direction": d, "score": res["score"],
        "entry": entry, "sl": sl, "tp1": tps[0], "tp2": tps[1], "tp3": tps[2],
        "lot": compute_lot(entry, sl), "session": res["session"],
        "atr": atr_v, "atr_pct": feat["atr_pct"], "ter": feat["ter"],
        "regime": feat["regime"], "zscore": feat["zscore"],
        "data_source": meta["source"], "ts": now_utc(),
    }
    return {"mode": mode, "signal": sig}


# ============================================================
# SQLITE: SINYAL, NEAR-MISS, STATE
# ============================================================
def db_connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    con = db_connect()
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT, mode TEXT, direction INTEGER, score REAL,
                entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL, lot REAL,
                session TEXT, atr REAL, ter REAL, regime TEXT, zscore REAL,
                data_source TEXT
            )""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS no_signal_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT, mode TEXT, score REAL, reason TEXT, near_miss INTEGER
            )""")
        con.execute("CREATE TABLE IF NOT EXISTS bot_state (key TEXT PRIMARY KEY, value TEXT)")
        con.commit()
    finally:
        con.close()


def db_get_state(key, default=None):
    con = db_connect()
    try:
        row = con.execute("SELECT value FROM bot_state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default
    finally:
        con.close()


def db_set_state(key, value):
    con = db_connect()
    try:
        con.execute("INSERT OR REPLACE INTO bot_state (key, value) VALUES (?, ?)", (key, str(value)))
        con.commit()
    finally:
        con.close()


def record_signal(sig):
    con = db_connect()
    try:
        con.execute(
            "INSERT INTO signals (ts, mode, direction, score, entry, sl, tp1, tp2, tp3, lot,"
            " session, atr, ter, regime, zscore, data_source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sig["ts"].isoformat(), sig["mode"], int(sig["direction"]), float(sig["score"]),
             float(sig["entry"]), float(sig["sl"]), float(sig["tp1"]), float(sig["tp2"]),
             float(sig["tp3"]), float(sig["lot"]), sig["session"], float(sig["atr"]),
             float(sig["ter"]), sig["regime"], float(sig["zscore"]), sig["data_source"]),
        )
        con.commit()
    finally:
        con.close()


def record_no_signal(mode, score, reason, near_miss):
    con = db_connect()
    try:
        con.execute(
            "INSERT INTO no_signal_events (ts, mode, score, reason, near_miss) VALUES (?,?,?,?,?)",
            (now_utc().isoformat(), mode, float(score), reason, 1 if near_miss else 0),
        )
        con.commit()
    finally:
        con.close()


def get_last_signal():
    con = db_connect()
    try:
        cur = con.execute(
            "SELECT ts, mode, direction, score, entry, sl, tp1, tp2, tp3, lot, session, data_source"
            " FROM signals ORDER BY id DESC LIMIT 1"
        )
        row = cur.fetchone()
        if not row:
            return None
        keys = ["ts", "mode", "direction", "score", "entry", "sl", "tp1", "tp2", "tp3",
                "lot", "session", "data_source"]
        return dict(zip(keys, row))
    finally:
        con.close()


def get_near_miss_highest():
    con = db_connect()
    try:
        row = con.execute(
            "SELECT mode, score, ts FROM no_signal_events WHERE near_miss = 1"
            " ORDER BY score DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return {"mode": row[0], "score": float(row[1]), "ts": row[2]}
    finally:
        con.close()


def get_top_rejection_reason(hours=24):
    cutoff = (now_utc() - timedelta(hours=hours)).isoformat()
    con = db_connect()
    try:
        row = con.execute(
            "SELECT reason, COUNT(*) AS cnt FROM no_signal_events WHERE ts >= ?"
            " GROUP BY reason ORDER BY cnt DESC LIMIT 1",
            (cutoff,),
        ).fetchone()
        if not row:
            return None
        return {"reason": row[0], "count": int(row[1])}
    finally:
        con.close()


# ============================================================
# NEWS GATE (kalender ForexFactory — fail-open + circuit breaker)
# ============================================================
NEWS_FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NEWS_WINDOW_MIN = 45          # blok +/- 45 menit dari event High USD
NEWS_CB_MAX_FAILS = 12        # gagal beruntun sebelum gate dibuka paksa
NEWS_CB_SKIP_DAYS = 7         # lama circuit breaker terbuka (fail-open)


def news_block_reason(now_ts, events):
    """MURNI (tanpa jaringan, bisa di-selfcheck): kembalikan alasan blok
    bila now_ts dalam +/- NEWS_WINDOW_MIN menit dari event High USD;
    '' bila aman."""
    for ev in (events or []):
        try:
            if str(ev.get("country", "")).upper() != "USD":
                continue
            if str(ev.get("impact", "")).strip().lower() != "high":
                continue
            raw = ev.get("date")
            if not raw:
                continue
            t = pd.Timestamp(raw)
            if t.tzinfo is None:
                t = t.tz_localize("UTC")
            else:
                t = t.tz_convert("UTC")
            delta_min = abs((pd.Timestamp(now_ts) - t).total_seconds()) / 60.0
            if delta_min <= NEWS_WINDOW_MIN:
                return "NEWS_WINDOW(%s @ %sZ)" % (
                    str(ev.get("title", "?"))[:40], t.strftime("%m-%d %H:%M"))
        except Exception:
            continue
    return ""


def fetch_news_events():
    """Ambil kalender ekonomi minggu ini. Raise bila gagal — pemanggil
    yang memutuskan fail-open, agar mudah diuji."""
    resp = HTTP_SESSION.get(NEWS_FEED_URL, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def news_events_safe(now_ts):
    """(events, cb_open) — TIDAK PERNAH raise. Feed mati beruntun >=
    NEWS_CB_MAX_FAILS kali -> circuit breaker 7 hari, gate fail-open."""
    try:
        open_until = db_get_state("news_gate_open_until", "")
        if open_until:
            if pd.Timestamp(open_until) > pd.Timestamp(now_ts):
                return [], True
            db_del_state("news_gate_open_until")
        events = fetch_news_events()
        db_set_state("news_gate_fails", "0")
        return events, False
    except Exception as exc:
        fails = 0
        try:
            fails = int(db_get_state("news_gate_fails", "0") or 0) + 1
            db_set_state("news_gate_fails", str(fails))
            if fails >= NEWS_CB_MAX_FAILS:
                db_set_state(
                    "news_gate_open_until",
                    (pd.Timestamp(now_ts) + pd.Timedelta(days=NEWS_CB_SKIP_DAYS)).isoformat())
        except Exception:
            pass
        forensic_audit_log("NEWS_GATE_FAIL_OPEN",
                           "feed berita gagal: %s | gagal ke-%d" % (exc, fails))
        return [], False

def passes_trading_gates(sig):
    last = get_last_signal()
    if last is None:
        return True, ""
    try:
        last_dt = datetime.fromisoformat(last["ts"])
    except ValueError:
        return True, ""
    mins = (now_utc() - last_dt).total_seconds() / 60.0
    if int(last["direction"]) == sig["direction"] and mins < COOLDOWN_MINUTES:
        return False, "COOLDOWN_ACTIVE"
    if int(last["direction"]) != sig["direction"] and mins < FLIP_FLOP_MINUTES:
        return False, "ANTI_FLIP_FLOP"
    return True, ""


# ============================================================
# TELEGRAM & DISCORD
# ============================================================
def telegram_api(method, payload):
    if not TELEGRAM_BOT_TOKEN:
        return None
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    for attempt in range(HTTP_RETRIES):
        try:
            resp = requests.post(url, json=payload, timeout=HTTP_TIMEOUT)
            if resp.status_code == 200:
                return resp.json()
            logging.warning("Telegram %s HTTP %s: %s", method, resp.status_code, resp.text[:200])
        except Exception as exc:
            logging.warning("Telegram %s error: %s", method, exc)
        time.sleep(min(2 ** attempt, 8))
    return None


def send_telegram(text):
    if not (TELEGRAM_BOT_TOKEN and ALLOWED_CHAT_IDS):
        forensic_audit_log("TELEGRAM_NOT_CONFIGURED", "Token/chat id kosong; pesan hanya dicetak.")
        print(text)
        return False
    sent = False
    for chat_id in sorted(ALLOWED_CHAT_IDS):
        result = telegram_api("sendMessage", {
            "chat_id": chat_id, "text": text,
            "parse_mode": "HTML", "disable_web_page_preview": True,
        })
        sent = sent or bool(result)
    return sent


def send_discord(text):
    if not DISCORD_WEBHOOK_URL:
        return
    plain = re.sub(r"<[^>]+>", "", text)
    try:
        requests.post(DISCORD_WEBHOOK_URL, json={"content": plain}, timeout=HTTP_TIMEOUT)
    except Exception as exc:
        logging.warning("Discord error: %s", exc)


def error_handler(where, exc):
    logging.error("Error di %s: %s", where, exc, exc_info=True)
    forensic_audit_log("ERROR", f"{where}: {exc}")
    try:
        send_telegram(
            f"⚠️ <b>XAUUSD Bot Error</b>\n<b>Modul:</b> <code>{where}</code>\n"
            f"<b>Pesan:</b> <code>{str(exc)[:300]}</code>"
        )
    except Exception:
        pass


# ============================================================
# FORMAT & ALUR SINYAL LIVE
# ============================================================
def format_signal_message(sig):
    d = "BUY" if sig["direction"] == 1 else "SELL"
    return "\n".join([
        f"⚡ <b>XAUUSD | {sig['mode']} | {d}</b>",
        f"🎯 Entry: <code>{sig['entry']:.2f}</code> | 🛑 SL: <code>{sig['sl']:.2f}</code>",
        f"✅ TP1: <code>{sig['tp1']:.2f}</code> | TP2: <code>{sig['tp2']:.2f}</code> | "
        f"TP3: <code>{sig['tp3']:.2f}</code>",
        f"📐 Lot: <code>{sig['lot']:.2f}</code> | Skor: <code>{sig['score']:.0f}/100</code> | "
        f"🕒 <code>{sig['ts'].strftime('%H:%M UTC')}</code>",
        f"📊 TER: <code>{sig['ter']:.2f}</code> | Regime: <code>{sig['regime']}</code> | "
        f"Trail: <code>BE @ TP1</code>",
        f"🌀 ATR(14): <code>{sig['atr']:.2f} ({sig['atr_pct']:.2f}%)</code>",
    ])


def send_and_record(sig, run_ts):
    msg = format_signal_message(sig)
    send_telegram(msg)
    send_discord(msg)
    record_signal(sig)
    d = "BUY" if sig["direction"] == 1 else "SELL"
    db_set_state("last_summary", json.dumps({
        "status": "SIGNAL", "mode": sig["mode"], "direction": d,
        "score": sig["score"], "entry": sig["entry"], "ts": ts_str(run_ts),
    }))
    print(f"STATUS: SIGNAL | {sig['mode']} {d} | skor {sig['score']:.0f} | "
          f"entry {sig['entry']:.2f} | sumber {sig['data_source']}")


def run_signal_mode():
    init_db()
    run_ts = now_utc()
    db_set_state("last_run_ts", ts_str(run_ts))
    try:
        df_main, df_htf, meta = fetch_market_data("live")
    except DataUnavailableError as exc:
        db_set_state("last_data_status", "DATA_UNAVAILABLE")
        record_no_signal("SCALP", 0.0, "DATA_UNAVAILABLE", False)
        record_no_signal("SWING", 0.0, "DATA_UNAVAILABLE", False)
        db_set_state("last_summary", json.dumps({
            "status": "NO_SIGNAL", "reason": "DATA_UNAVAILABLE", "ts": ts_str(run_ts)}))
        forensic_audit_log("SIGNAL_RUN", f"DATA_UNAVAILABLE: {exc}")
        print("STATUS: DATA_UNAVAILABLE")
        return
    db_set_state("last_data_status",
                 f"OK | {meta['source']} | mult x{meta['calib_multiplier']:.5f} "
                 f"({meta.get('calib_status', '-')})")

    prev_feed = db_get_state("last_feed")
    if prev_feed and prev_feed != meta["source"]:
        db_set_state("last_feed", meta["source"])
        record_no_signal("SCALP", 0.0, "FEED_SWITCH_GUARD", False)
        record_no_signal("SWING", 0.0, "FEED_SWITCH_GUARD", False)
        db_set_state("last_summary", json.dumps({
            "status": "NO_SIGNAL", "reason": "FEED_SWITCH_GUARD",
            "from": prev_feed, "to": meta["source"], "ts": ts_str(run_ts)}))
        forensic_audit_log(
            "FEED_SWITCH_GUARD",
            f"{prev_feed} -> {meta['source']}: satu run NO_SIGNAL sebagai konfirmasi feed baru",
        )
        print(f"STATUS: NO_SIGNAL (FEED_SWITCH_GUARD) | {prev_feed} -> {meta['source']}")
        return
    db_set_state("last_feed", meta["source"])

    last_bar_raw = db_get_state("last_bar_ts")
    positions = closed_bar_positions(df_main, last_bar_raw)
    if not positions:
        positions = [len(df_main) - 1]
    if len(positions) > 1:
        forensic_audit_log("CATCHUP_SCAN",
                           f"{len(positions)} bar tertinggal dievaluasi ulang "
                           f"(terakhir diproses {last_bar_raw or '-'})")

    signals = []
    newest_scalp = None
    for pos_i in positions:
        is_newest = pos_i == positions[-1]
        r = evaluate_side(df_main, df_htf, SCALP_BIAS_FAST, SCALP_BIAS_SLOW,
                          meta, "SCALP", SCORE_THRESHOLD_SCALP,
                          bar_index=pos_i, check_stale=is_newest)
        if "signal" in r:
            signals.append(r["signal"])
            if not is_newest:
                age_min = int((now_utc() - df_main.index[pos_i].to_pydatetime())
                              .total_seconds() // 60)
                forensic_audit_log("SIGNAL_CATCHUP",
                                   f"bar {df_main.index[pos_i]} skor={r['signal']['score']:.0f} "
                                   f"tertinggal {age_min} menit")
        if is_newest:
            newest_scalp = r
    swing = evaluate_side(df_htf, df_htf, SWING_BIAS_FAST, SWING_BIAS_SLOW,
                          meta, "SWING", SCORE_THRESHOLD_SWING)
    db_set_state("last_bar_ts", df_main.index[positions[-1]].isoformat())

    def record_ns(ns):
        record_no_signal(ns["mode"], float(ns.get("score", 0.0)),
                         ns.get("reason", "NO_SIGNAL"),
                         float(ns.get("score", 0.0)) >= NEAR_MISS_MIN_SCORE)

    no_sigs = [s for s in (newest_scalp, swing) if "signal" not in s]

    if signals:
        best = max(signals, key=lambda s: s["score"])
        news_events, news_cb_open = news_events_safe(run_ts)
        news_reason = ""
        if not news_cb_open:
            news_reason = (news_block_reason(best["ts"], news_events)
                           or news_block_reason(run_ts, news_events))
        allowed, gate_reason = passes_trading_gates(best)
        if allowed and news_reason:
            allowed, gate_reason = False, news_reason
        if allowed:
            send_and_record(best, run_ts)
            return
        for ns in no_sigs:
            record_ns(ns)
        record_no_signal(best["mode"], float(best["score"]), gate_reason, True)
        db_set_state("last_summary", json.dumps({
            "status": "NO_SIGNAL", "reason": gate_reason, "mode": best["mode"],
            "score": best["score"], "ts": ts_str(run_ts)}))
        print(f"STATUS: NO_SIGNAL ({gate_reason}) | skor {best['score']:.0f}")
        return

    for ns in no_sigs:
        record_ns(ns)
    best_ns = max(no_sigs, key=lambda s: s.get("score", 0.0))
    db_set_state("last_summary", json.dumps({
        "status": "NO_SIGNAL", "reason": best_ns.get("reason", "NO_SIGNAL"),
        "mode": best_ns["mode"], "score": best_ns.get("score", 0.0), "ts": ts_str(run_ts)}))
    print(f"STATUS: NO_SIGNAL | skor tertinggi {best_ns.get('score', 0.0):.0f} | "
          f"alasan: {best_ns.get('reason', 'NO_SIGNAL')}")


# ============================================================
# TELEGRAM /check (tervalidasi chat_id & update_id)
# ============================================================
def build_check_report():
    lines = ["🔍 <b>XAUUSD Bot — Status</b>"]
    lines.append(f"🕒 Run terakhir: <code>{db_get_state('last_run_ts', '-')}</code>")
    lines.append(f"🛰️ Data: <code>{db_get_state('last_data_status', '-')}</code>")
    last = get_last_signal()
    if last:
        d = "BUY" if int(last["direction"]) == 1 else "SELL"
        lines.append(
            f"📡 Sinyal terakhir: <b>{last['mode']} {d}</b> | Entry <code>{last['entry']:.2f}</code> | "
            f"SL <code>{last['sl']:.2f}</code> | TP1 <code>{last['tp1']:.2f}</code> | "
            f"Skor <code>{last['score']:.0f}</code> | <code>{last['ts']}</code>"
        )
    else:
        lines.append("📡 Sinyal terakhir: <i>belum ada</i>")
    nm = get_near_miss_highest()
    if nm:
        lines.append(f"🎯 Near-miss tertinggi: <code>{nm['score']:.0f}/100</code> "
                     f"({nm['mode']}, {nm['ts']})")
    else:
        lines.append("🎯 Near-miss tertinggi: <i>belum ada</i>")
    rr = get_top_rejection_reason(24)
    if rr:
        lines.append(f"🚫 Penolakan terbanyak (24 jam): <code>{rr['reason']}</code> ({rr['count']}x)")
    else:
        lines.append("🚫 Penolakan terbanyak (24 jam): <i>tidak ada</i>")
    summary_raw = db_get_state("last_summary")
    if summary_raw:
        try:
            s = json.loads(summary_raw)
            lines.append(f"🧾 Ringkasan run terakhir: <code>{s.get('status')} | "
                         f"{s.get('reason', '-')} | skor {s.get('score', '-')}</code>")
        except ValueError:
            pass
    return "\n".join(lines)


def run_check_mode():
    init_db()
    if not TELEGRAM_BOT_TOKEN:
        print("CHECK: TELEGRAM_BOT_TOKEN tidak diset; /check dilewati.")
        return
    try:
        offset = int(float(db_get_state("tg_offset", "0") or 0))
    except (TypeError, ValueError):
        offset = 0
    url = (f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
           f"?offset={offset}&timeout=0&allowed_updates=%5B%22message%22%5D")
    try:
        js = http_get_json(url)
    except Exception as exc:
        forensic_audit_log("CHECK_ERROR", str(exc))
        return
    updates = (js or {}).get("result", [])
    if not updates:
        print("CHECK: tidak ada update baru.")
        return
    max_id = offset
    for upd in updates:
        uid = int(upd.get("update_id", 0))
        if uid <= offset:
            continue  # update_id tervalidasi: hanya proses yang lebih baru
        msg = upd.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        if chat_id not in ALLOWED_CHAT_IDS:
            forensic_audit_log("CHECK_UNAUTHORIZED", f"chat_id={chat_id}")
        else:
            text = (msg.get("text") or "").strip()
            if text.startswith("/check"):
                send_telegram(build_check_report())
        max_id = max(max_id, uid)
    db_set_state("tg_offset", str(max_id + 1))
    print(f"CHECK: {len(updates)} update diproses, offset baru {max_id + 1}.")


# ============================================================
# BACKTEST (SPREAD + SLIPPAGE, OUT-OF-SAMPLE, GRID PENALTI)
# ============================================================
def simulate(df, df_bias, sl_mult, threshold, basis_penalty, tp_mults=TP_ATR_MULTS):
    """Simulasi bar-per-bar: entry close + spread/2 + slippage, TP1/2/3 parsial
    (50/30/20%), SL pindah ke BE setelah TP1. SL dieksekusi lebih dulu (konservatif).
    Entry ditahan pada jam rawan spread & ambang dinaikkan saat CHOPPY,
    identik dengan gerbang sinyal live. Hasil dalam unit R (1R = jarak SL)."""
    arrs = precompute_indicators(df)
    bias = build_bias_lookup(df_bias, SCALP_BIAS_FAST, SCALP_BIAS_SLOW)
    n = len(df)
    warmup = 80
    trades = []
    pos = None
    for i in range(warmup, n):
        ts = df.index[i]
        if pos is not None:
            h, l = float(arrs["high"][i]), float(arrs["low"][i])
            d = pos["dir"]
            sl_hit = (l <= pos["sl"]) if d == 1 else (h >= pos["sl"])
            if sl_hit:
                rem = sum(pos["remaining"])
                loss_rr = 0.0 if pos["tp1_done"] else -1.0  # SL di BE setelah TP1
                pos["r"] += rem * loss_rr
                trades.append({"r": pos["r"], "dir": d, "bars": i - pos["entry_i"]})
                pos = None
            else:
                for k in range(3):
                    if pos["remaining"][k] > 0.0:
                        tp_hit = (h >= pos["tps"][k]) if d == 1 else (l <= pos["tps"][k])
                        if tp_hit:
                            pos["r"] += pos["remaining"][k] * pos["rr"][k]
                            pos["remaining"][k] = 0.0
                            if k == 0 and not pos["tp1_done"]:
                                pos["sl"] = pos["entry"]  # Trail: BE @ TP1
                                pos["tp1_done"] = True
            continue
        feat = features_at(arrs, i, bias, ts)
        if feat["atr_pct"] > ATR_PCT_HARD_MAX or feat["atr_pct"] < ATR_PCT_HARD_MIN:
            continue
        if in_no_trade_window(ts):
            continue
        th_eff = threshold + (CHOPPY_THRESHOLD_BUMP if feat["regime"] == "CHOPPY" else 0.0)
        res = evaluate_at(feat, session_of(ts), basis_penalty)
        if not (res["ok"] and res["score"] >= th_eff):
            continue
        d = res["direction"]
        entry_raw = float(arrs["close"][i])
        atr_v = float(arrs["atr"][i])
        if d == 1:
            entry = entry_raw + SPREAD_USD / 2.0 + SLIPPAGE_USD
            sl = entry - sl_mult * atr_v
        else:
            entry = entry_raw - SPREAD_USD / 2.0 - SLIPPAGE_USD
            sl = entry + sl_mult * atr_v
        tps = [entry + d * m * atr_v for m in tp_mults]
        if not validate_levels(d, entry, sl, tps):
            continue
        risk_dist = abs(entry - sl)
        rr = [abs(t - entry) / (risk_dist + 1e-8) for t in tps]
        pos = {"dir": d, "entry": entry, "sl": sl, "tps": tps, "rr": rr,
               "remaining": [0.5, 0.3, 0.2], "tp1_done": False, "r": 0.0,
               "entry_i": i, "risk_dist": risk_dist}
    if pos is not None:
        last_close = float(arrs["close"][n - 1])
        open_rr = pos["dir"] * (last_close - pos["entry"]) / (pos["risk_dist"] + 1e-8)
        pos["r"] += sum(pos["remaining"]) * open_rr
        trades.append({"r": pos["r"], "dir": pos["dir"], "bars": n - 1 - pos["entry_i"]})
    return trades


def backtest_metrics(trades):
    if not trades:
        return {"n_trades": 0, "total_R": 0.0, "winrate": 0.0, "profit_factor": 0.0,
                "max_dd_R": 0.0, "std_R": 0.0, "objective": -999.0}
    rs = np.array([t["r"] for t in trades], dtype=float)
    eq = np.cumsum(rs)
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    max_dd = float(dd.max()) if dd.size else 0.0
    gross_win = float(rs[rs > 0].sum())
    gross_loss = float(-rs[rs < 0].sum())
    pf = min(gross_win / max(gross_loss, 1e-8), 999.0)
    raw_obj = float(eq[-1] - 2.0 * max_dd - 0.5 * float(np.std(rs)))
    sample_factor = min(1.0, float(rs.size) / MIN_TRADES_OBJ)
    objective = raw_obj * sample_factor  # sampel kecil = noise, jangan menang grid
    return {"n_trades": int(rs.size), "total_R": float(eq[-1]),
            "winrate": float((rs > 0).mean() * 100.0), "profit_factor": float(pf),
            "max_dd_R": max_dd, "std_R": float(np.std(rs)), "objective": objective}


def plot_backtest(trades_is, trades_oos, best):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    label_is = f"In-Sample (SL={best['sl_mult']}xATR, ambang={best['threshold']:.0f})"
    for trades, label in ((trades_is, label_is), (trades_oos, "Out-of-Sample")):
        if trades:
            eq = np.cumsum([t["r"] for t in trades])
            axes[0].plot(range(1, len(eq) + 1), eq, marker="o", markersize=3, label=label)
        else:
            axes[0].plot([], [], label=label + " (tidak ada trade)")
    axes[0].set_title("Kurva Ekuitas Backtest XAUUSD (unit R)")
    axes[0].set_ylabel("Kumulatif R")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    if trades_oos:
        rs = np.array([t["r"] for t in trades_oos], dtype=float)
        eq = np.cumsum(rs)
        peak = np.maximum.accumulate(eq)
        dd = peak - eq
        axes[1].fill_between(range(1, len(dd) + 1), dd, 0, alpha=0.4, color="firebrick")
    axes[1].set_title("Drawdown Out-of-Sample (unit R)")
    axes[1].set_xlabel("Trade ke-")
    axes[1].set_ylabel("Drawdown R")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(BACKTEST_PNG, dpi=120)
    plt.close(fig)


def backtest_due(max_age_hours=22):
    """True bila sudah waktunya backtest otomatis harian (state SQLite)."""
    raw = db_get_state("last_backtest_ts")
    if not raw:
        return True
    try:
        age_h = (now_utc() - datetime.fromisoformat(raw)).total_seconds() / 3600.0
        return age_h > max_age_hours
    except ValueError:
        return True


def run_backtest_mode():
    init_db()
    try:
        df_main, df_htf, meta = fetch_market_data("backtest")
    except DataUnavailableError as exc:
        forensic_audit_log("BACKTEST", f"DATA_UNAVAILABLE: {exc}")
        print("BACKTEST STATUS: DATA_UNAVAILABLE")
        return
    print(f"Data: {meta['source']} | bar 5m: {len(df_main)} | bar 1h: {len(df_htf)}")
    split = int(len(df_main) * 0.7)
    if split < 200 or (len(df_main) - split) < 80:
        print("BACKTEST STATUS: INSUFFICIENT_DATA")
        return
    df_is = df_main.iloc[:split].copy()
    df_oos = df_main.iloc[split:].copy()
    grid = [(sl, th, tp)
            for sl in (1.0, 1.5, 2.0)
            for th in (60.0, 65.0, 70.0, 75.0)
            for tp in TP_PROFILE_GRID]
    rows = []
    for sl_mult, th, tp in grid:
        tr = simulate(df_is, df_htf, sl_mult, th, meta["basis_penalty"], tp)
        m = backtest_metrics(tr)
        rows.append({"sl_mult": sl_mult, "threshold": th, "tp": tp, "metrics": m, "_trades": tr})
        print(f"IS  SL={sl_mult:.1f} ambang={th:.0f} TP={tp} | trade={m['n_trades']} "
              f"totalR={m['total_R']:.2f} WR={m['winrate']:.1f}% PF={m['profit_factor']:.2f} "
              f"MaxDD={m['max_dd_R']:.2f} objektif={m['objective']:.2f}")
    best = max(rows, key=lambda r: r["metrics"]["objective"])
    half = split // 2
    tr_h1 = simulate(df_is.iloc[:half].copy(), df_htf, best["sl_mult"], best["threshold"],
                     meta["basis_penalty"], best["tp"])
    tr_h2 = simulate(df_is.iloc[half:].copy(), df_htf, best["sl_mult"], best["threshold"],
                     meta["basis_penalty"], best["tp"])
    m_h1, m_h2 = backtest_metrics(tr_h1), backtest_metrics(tr_h2)
    robust = m_h1["total_R"] > 0 and m_h2["total_R"] > 0
    print(f"Robustness IS: paruh-1 totalR={m_h1['total_R']:.2f} (trade={m_h1['n_trades']}) | "
          f"paruh-2 totalR={m_h2['total_R']:.2f} (trade={m_h2['n_trades']}) -> "
          f"{'ROBUST' if robust else 'NOT_ROBUST'}")
    trades_oos = simulate(df_oos, df_htf, best["sl_mult"], best["threshold"],
                          meta["basis_penalty"], best["tp"])
    m_oos = backtest_metrics(trades_oos)
    print(f"OOS SL={best['sl_mult']:.1f} ambang={best['threshold']:.0f} TP={best['tp']} | "
          f"trade={m_oos['n_trades']} totalR={m_oos['total_R']:.2f} WR={m_oos['winrate']:.1f}% "
          f"PF={m_oos['profit_factor']:.2f} MaxDD={m_oos['max_dd_R']:.2f}")
    forensic_audit_log("BACKTEST", json.dumps({
        "source": meta["source"],
        "best_is": {"sl_mult": best["sl_mult"], "threshold": best["threshold"],
                    "tp_mults": list(best["tp"]), "metrics": best["metrics"]},
        "robustness": {"half1_R": m_h1["total_R"], "half2_R": m_h2["total_R"],
                       "robust": robust},
        "oos_metrics": dict(m_oos),
    }))
    plot_backtest(best["_trades"], trades_oos, best)
    db_set_state("last_backtest_ts", now_utc().isoformat())
    print(f"Grafik tersimpan: {BACKTEST_PNG}")


# ============================================================
# SELF-CHECK DETERMINISTIK
# ============================================================
def run_self_check():
    results = []

    def check(name, cond):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    rng = np.random.default_rng(42)  # deterministik
    n = 600
    idx = pd.date_range(end=pd.Timestamp(now_utc()).floor("min"), periods=n, freq="5min", tz="UTC")
    base = 2650.0 + np.cumsum(rng.normal(0, 0.8, n))
    o = base.copy()
    c = base + rng.normal(0, 0.3, n)
    hi = np.maximum(o, c) + np.abs(rng.normal(0, 0.4, n))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, 0.4, n))
    df = pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c,
                       "volume": rng.integers(100, 5000, n).astype(float)}, index=idx)

    norm = normalize_ohlcv(df, "SELFTEST")
    check("OHLCV ternormalisasi tanpa NaN/inf",
          bool(np.isfinite(norm[["open", "high", "low", "close"]].to_numpy()).all()))
    check("High >= max(O, C)",
          bool((norm["high"] >= norm[["open", "close"]].max(axis=1) - 1e-9).all()))
    check("Low <= min(O, C)",
          bool((norm["low"] <= norm[["open", "close"]].min(axis=1) + 1e-9).all()))

    const = pd.Series(100.0, index=idx)
    z = rolling_zscore(const)
    check("Z-Score seri konstanta = 0 (proteksi +1e-8)",
          float(np.nanmax(np.abs(z.to_numpy()))) < 1e-6)

    arrs = precompute_indicators(norm)
    bias = build_bias_lookup(norm, SCALP_BIAS_FAST, SCALP_BIAS_SLOW)
    i = len(norm) - 1
    feat = features_at(arrs, i, bias, norm.index[i])
    for d in (1, -1):
        entry = feat["last_close"]
        atr_v = max(feat["atr"], 0.5)
        sl = entry - d * SL_ATR_MULT * atr_v
        tps = [entry + d * m * atr_v for m in TP_ATR_MULTS]
        check(f"Urutan harga valid (dir={d})", validate_levels(d, entry, sl, tps))

    lots = [compute_lot(2650.0, 2650.0 - x) for x in (5.0, 15.0, 30.0, 100.0)]
    check("Lot kelipatan 0.01 dan >= 0.01",
          all(abs(l / LOT_STEP - round(l / LOT_STEP)) < 1e-6 and l >= MIN_LOT for l in lots))

    flat = pd.DataFrame({
        "open": np.full(n, 2650.0), "high": np.full(n, 2650.05),
        "low": np.full(n, 2649.95), "close": np.full(n, 2650.0),
        "volume": np.full(n, np.nan),
    }, index=idx)
    res_flat = evaluate_latest(flat, flat, SCALP_BIAS_FAST, SCALP_BIAS_SLOW, 0.0)
    check("Data flat ditolak (skor di bawah ambang -> NO_SIGNAL)",
          (not res_flat["ok"]) or res_flat["score"] < SCORE_THRESHOLD_SCALP)

    stale_idx = pd.date_range(end=now_utc() - timedelta(hours=6), periods=100,
                              freq="5min", tz="UTC")
    df_stale = pd.DataFrame({
        "open": np.full(100, 2650.0), "high": np.full(100, 2650.5),
        "low": np.full(100, 2649.5), "close": np.full(100, 2650.2),
        "volume": np.full(100, np.nan),
    }, index=stale_idx)
    check("Deteksi data stale (>30 menit)", is_data_stale(df_stale))

    db_set_state("calib:SELFCHECK",
                 json.dumps({"mult": 1.005, "ts": now_utc().isoformat()}))
    check("Cache kalibrasi valid terbaca dari SQLite",
          get_cached_calib("SELFCHECK") == 1.005)
    old_ts = (now_utc() - timedelta(days=CALIB_CACHE_DAYS + 1)).isoformat()
    db_set_state("calib:SELFCHECK", json.dumps({"mult": 1.005, "ts": old_ts}))
    check("Cache kalibrasi kedaluwarsa (>7 hari) ditolak",
          get_cached_calib("SELFCHECK") is None)
    db_set_state("calib:SELFCHECK",
                 json.dumps({"mult": 1.5, "ts": now_utc().isoformat()}))
    check("Cache kalibrasi rasio anomali ditolak",
          get_cached_calib("SELFCHECK") is None)
    db_del_state("calib:SELFCHECK")

    for _ in range(CB_MAX_CONSEC_FAILS):
        cb_record_failure("SELFCHECK_CB")
    check("Circuit breaker terbuka setelah gagal beruntun",
          cb_is_open("SELFCHECK_CB"))
    db_set_state(cb_state_key("SELFCHECK_CB"), json.dumps(
        {"fails": CB_MAX_CONSEC_FAILS,
         "open_until": (now_utc() - timedelta(hours=1)).isoformat()}))
    check("Circuit breaker kedaluwarsa -> reset penuh",
          (not cb_is_open("SELFCHECK_CB"))
          and db_get_state(cb_state_key("SELFCHECK_CB")) is None)
    db_del_state(cb_state_key("SELFCHECK_CB"))

    win = [pd.Timestamp("2026-12-09 22:00:00+00:00"),   # Rabu rollover -> tolak
           pd.Timestamp("2026-12-11 20:30:00+00:00"),   # Jumat >= 20:00 -> tolak
           pd.Timestamp("2026-12-09 12:00:00+00:00"),   # Rabu overlap -> boleh
           pd.Timestamp("2026-12-11 19:00:00+00:00")]   # Jumat < 20:00 -> boleh
    check("Jam rawan spread (rollover & Jumat malam) ditolak",
          in_no_trade_window(win[0]) and in_no_trade_window(win[1])
          and not in_no_trade_window(win[2]) and not in_no_trade_window(win[3]))

    rich = [{"r": 1.0} for _ in range(MIN_TRADES_OBJ)]
    tiny = [{"r": 1.0}]
    check("Sampel backtest kecil terpenalti (anti-overfit grid)",
          backtest_metrics(rich)["objective"] > backtest_metrics(tiny)["objective"])

    idx_c = pd.date_range(end=now_utc() - timedelta(minutes=5), periods=10,
                          freq="5min", tz="UTC")
    df_c = pd.DataFrame({"open": np.full(10, 1.0), "high": np.full(10, 1.0),
                         "low": np.full(10, 1.0), "close": np.full(10, 1.0),
                         "volume": np.full(10, 0.0)}, index=idx_c)
    pos_all = closed_bar_positions(df_c, None)
    pos_since = closed_bar_positions(df_c, idx_c[5].isoformat())
    check("Catch-up: bar tertutup sejak terakhir diproses terdeteksi",
          pos_all == list(range(10)) and pos_since == [6, 7, 8, 9])
    df_open = pd.DataFrame({"open": np.full(10, 1.0), "high": np.full(10, 1.0),
                            "low": np.full(10, 1.0), "close": np.full(10, 1.0),
                            "volume": np.full(10, 0.0)},
                           index=pd.date_range(end=now_utc() - timedelta(minutes=2),
                                               periods=10, freq="5min", tz="UTC"))
    check("Catch-up: bar yang masih berjalan tidak ikut (anti-repaint)",
          closed_bar_positions(df_open, None) == list(range(9)))

    # --- News gate (murni, tanpa jaringan) ---
    evs = [
        {"title": "Nonfarm Payrolls", "country": "USD", "impact": "High",
         "date": "2026-01-02T13:30:00+00:00"},
        {"title": "CPI Jerman", "country": "EUR", "impact": "High",
         "date": "2026-01-02T09:00:00+00:00"},
        {"title": "Retail Sales", "country": "USD", "impact": "Low",
         "date": "2026-01-02T14:00:00+00:00"},
    ]
    check("News gate: 10 menit sebelum NFP USD High -> blok",
          news_block_reason(pd.Timestamp("2026-01-02T13:20:00+00:00"), evs)
          .startswith("NEWS_WINDOW"))
    check("News gate: 2 jam setelah NFP -> lolos",
          news_block_reason(pd.Timestamp("2026-01-02T15:30:00+00:00"), evs) == "")
    check("News gate: event EUR High & impact Low -> diabaikan",
          news_block_reason(pd.Timestamp("2026-01-02T09:00:00+00:00"), evs) == ""
          and news_block_reason(pd.Timestamp("2026-01-02T14:00:00+00:00"), evs) == "")
    check("News gate: events None -> lolos",
          news_block_reason(pd.Timestamp("2026-01-02T13:30:00+00:00"), None) == "")

    ok = all(results)
    print(f"SELF_CHECK: {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)} tes lulus)")
    return ok


# ============================================================
# ENTRYPOINT
# ============================================================
def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "signal"
    init_db()
    try:
        if mode == "selfcheck":
            ok = run_self_check()
            sys.exit(0 if ok else 1)
        elif mode == "signal":
            run_signal_mode()
        elif mode == "check":
            run_check_mode()
        elif mode == "backtest":
            run_backtest_mode()
        elif mode == "backtest_due":
            print("yes" if backtest_due() else "no")
        else:
            print("Usage: python botmain.py [signal|check|backtest|backtest_due|selfcheck]")
            sys.exit(2)
    except Exception as exc:
        error_handler(mode, exc)
        raise


if __name__ == "__main__":
    main()
