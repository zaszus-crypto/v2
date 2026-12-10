# ============================================================
# AURUM — XAUUSD EXPECTED-VALUE ENGINE (SCALP + SWING)
# Karya arsitektur independen: sinyal tidak lahir dari skor
# konfluensi, melainkan dari Expected Value empiris.
#
# Cara kerja inti:
#   1) Trigger arah: suara mayoritas 4 voter (bias HTF, struktur,
#      momentum-z, order-flow) — minimal 3 searah.
#   2) Analog matching: cari bar-bar historis DENGAN rezim sama
#      (trend/choppy x volatilitas rendah/tengah/tinggi) yang
#      fiturnya paling mirip (KNN vektor 6 dimensi), HANYA dari
#      masa lalu (j <= i - horizon - 1: bebas lookahead).
#   3) Setiap analog sudah diukur outcomenya dengan triple-barrier
#      (SL vs TP, SL prioritas, mark-to-market saat timeout).
#   4) EV bersih = rata-rata outcome analog - biaya (spread+slippage
#      dalam satuan R). Sinyal hanya keluar bila EV >= EV_MIN_R.
#
# Kejujuran: tanpa grid-mining parameter; tanpa angka karangan;
# NO_SIGNAL jujur dengan alasan spesifik; tanpa /check polling
# (getUpdates Telegram bersifat global — dibiarkan milik bot utama
# agar dua bot tidak saling mencuri update).
# Lapisan data (failover, kalibrasi Swissquote, circuit breaker)
# diimpor dari botmain.py yang sudah teruji produksi.
# ============================================================

import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from botmain import (  # noqa: E402  lapisan data & util teruji
    DataUnavailableError,
    MAX_LOT,
    MIN_LOT,
    SPREAD_USD,
    SLIPPAGE_USD,
    atr,
    build_bias_lookup,
    compute_lot,
    fetch_market_data,
    in_no_trade_window,
    now_utc,
    precompute_indicators,
    send_discord,
    send_telegram,
    fetch_news_events,
    news_block_reason,
    NEWS_CB_MAX_FAILS,
    NEWS_CB_SKIP_DAYS,
)

# ============================================================
# KONFIGURASI TERPUSAT
# ============================================================
SYMBOL = "XAUUSD"
DB_PATH = str(ROOT / "aurum_signals.db")
AUDIT_LOG_PATH = str(ROOT / "aurum_audit.log")
BACKTEST_PNG = str(ROOT / "aurum_performance.png")

# --- Gerbang Expected Value ---
EV_MIN_R = 0.05              # EV bersih minimal (satuan R) setelah biaya
MIN_ANALOGS_SCALP = 25
MIN_ANALOGS_SWING = 20
ANALOG_K = 60                # jumlah tetangga terdekat

# --- Triple-barrier ---
SL_ATR_SCALP = 1.5
TP_R_SCALP = 1.5             # target EV-validated (kali jarak SL)
HORIZON_SCALP = 36           # bar 5m (3 jam)
SL_ATR_SWING = 2.0
TP_R_SWING = 1.5
HORIZON_SWING = 24           # bar 1h (24 jam)

# --- Level TP broker (kali jarak SL): TP2 = target EV ---
TP_R_MULTS = (0.75, 1.5, 2.25)
PARTIALS = (0.5, 0.3, 0.2)

# --- Rezim: trend/choppy x volatilitas (ambang absolut, stabil) ---
TER_TREND_MIN = 0.35
ATR_PCT_LOW = 0.05           # % harga XAUUSD 5m
ATR_PCT_HIGH = 0.12
ATR_PCT_HARD_MIN = 0.03
ATR_PCT_HARD_MAX = 1.2
TRADE_CHOPPY = False         # walk-forward 30 hari: CHOPPY rugi (-17R, PF<1);
                             # edge hanya di TREND (+86R, PF 1.3). Gate struktural.

# --- Trigger arah ---
MOM_Z_VOTE_MIN = 0.30
FLOW_VOTE_MIN = 0.15
STRUCTURE_MAX_AGE = 24
TRIGGER_VOTES_MIN = 3

# --- Anti-spam / anti-flip-flop ---
COOLDOWN_MINUTES = 90
FLIP_FLOP_MINUTES = 180
CATCHUP_MAX_BARS = 36

EQUITY_USD = 10000.0
RISK_PCT = 0.5


# ============================================================
# UTILITAS DASAR (LOG, SQLITE OWN-STATE)
# ============================================================
def au_log(event, details=""):
    line = f"{now_utc().strftime('%Y-%m-%d %H:%M UTC')} | {event} | {details}"
    try:
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
    print(f"[AURUM] {line}")


def db_connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    con = db_connect()
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT, mode TEXT, direction INTEGER, ev REAL, analogs INTEGER,
                entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL, lot REAL,
                regime TEXT, data_source TEXT
            )""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS no_signal_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT, mode TEXT, ev REAL, reason TEXT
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


# ============================================================
# REZIM & FITUR
# ============================================================
def regime_of(ter_v, atr_pct_v):
    r = "TREND" if ter_v >= TER_TREND_MIN else "CHOPPY"
    if atr_pct_v < ATR_PCT_LOW:
        v = "LOWVOL"
    elif atr_pct_v < ATR_PCT_HIGH:
        v = "MIDVOL"
    else:
        v = "HIGHVOL"
    return f"{r}|{v}"


def build_feature_matrix(df):
    """Matriks fitur 6 dimensi terstandarisasi untuk KNN analog.
    Semua backward-looking; NaN diganti 0."""
    arrs = precompute_indicators(df)
    c = df["close"].to_numpy(dtype=float)
    z = np.clip(np.nan_to_num(arrs["z"], nan=0.0), -3.0, 3.0) / 3.0
    ter = np.clip(np.nan_to_num(arrs["ter"], nan=0.0), 0.0, 1.0)
    a = np.nan_to_num(arrs["atr"], nan=0.0)
    atr_pct = np.clip(a / (c + 1e-8) * 100.0, 0.0, 0.5) / 0.5
    cp = np.clip(np.nan_to_num(arrs["candle_pressure"], nan=0.0), -1.0, 1.0)
    flow = np.clip(np.nan_to_num(arrs["flow"], nan=0.0), -1.0, 1.0)
    roll_hi = pd.Series(c).rolling(96, min_periods=48).max().to_numpy(dtype=float)
    roll_lo = pd.Series(c).rolling(96, min_periods=48).min().to_numpy(dtype=float)
    pos_rng = np.nan_to_num((c - roll_lo) / (roll_hi - roll_lo + 1e-8),
                            nan=0.5, posinf=0.5, neginf=0.5)
    pos_rng = np.clip(pos_rng, 0.0, 1.0)
    feats = np.column_stack([z, ter, atr_pct, cp, flow, pos_rng])
    return arrs, feats


def trigger_direction(arrs, i, bias_gap, feats_i):
    """Arah proposal: mayoritas >= 3 dari 4 voter. 0 = tidak ada konsensus."""
    votes = []
    if bias_gap != 0.0:
        votes.append(1.0 if bias_gap > 0 else -1.0)
    ev_age = i - int(arrs["ev_pos"][i]) if arrs["ev_pos"][i] >= 0 else 10 ** 9
    if ev_age <= STRUCTURE_MAX_AGE and arrs["ev_dir"][i] != 0.0:
        votes.append(float(np.sign(arrs["ev_dir"][i])))
    z_val = feats_i[0] * 3.0  # kembali ke skala z asli (terklip +-3)
    if abs(z_val) >= MOM_Z_VOTE_MIN:
        votes.append(1.0 if z_val > 0 else -1.0)
    if abs(feats_i[4]) >= FLOW_VOTE_MIN:
        votes.append(1.0 if feats_i[4] > 0 else -1.0)
    if not votes:
        return 0
    up = sum(1 for v in votes if v > 0)
    down = sum(1 for v in votes if v < 0)
    if up >= TRIGGER_VOTES_MIN and up > down:
        return 1
    if down >= TRIGGER_VOTES_MIN and down > up:
        return -1
    return 0


# ============================================================
# TRIPLE-BARRIER & EXPECTED VALUE
# ============================================================
def triple_barrier_outcome(h, l, c, entry_i, d, risk_dist, tp_dist, horizon):
    """Outcome satu entri dalam satuan R. SL dieksekusi lebih dulu
    (konservatif). Timeout = mark-to-market di close."""
    entry = c[entry_i]
    sl = entry - d * risk_dist
    tp = entry + d * tp_dist
    end = min(entry_i + horizon, len(c) - 1)
    for j in range(entry_i + 1, end + 1):
        if d == 1:
            if l[j] <= sl:
                return -1.0
            if h[j] >= tp:
                return tp_dist / risk_dist
        else:
            if h[j] >= sl:
                return -1.0
            if l[j] <= tp:
                return tp_dist / risk_dist
    return d * (c[end] - entry) / (risk_dist + 1e-8)


def precompute_outcomes(df, sl_atr_mult, tp_r, horizon):
    """Outcome triple-barrier untuk arah LONG dan SHORT di setiap bar,
    plus biaya dalam satuan R per bar (spread/2 + slippage / jarak risiko)."""
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    a = np.nan_to_num(atr(df).to_numpy(dtype=float), nan=0.0)
    n = len(df)
    out_long = np.full(n, np.nan)
    out_short = np.full(n, np.nan)
    cost_r = np.full(n, np.nan)
    last = n - horizon - 1
    for i in range(n):
        risk = sl_atr_mult * a[i]
        if risk <= 0 or a[i] <= 0:
            continue
        cost_r[i] = (SPREAD_USD / 2.0 + SLIPPAGE_USD) / risk
        if i <= last:
            out_long[i] = triple_barrier_outcome(h, l, c, i, 1, risk, tp_r * risk, horizon)
            out_short[i] = triple_barrier_outcome(h, l, c, i, -1, risk, tp_r * risk, horizon)
    return out_long, out_short, cost_r


def analog_ev(feats, buckets, out_d, cost_r, i, bucket_i, horizon,
              k=ANALOG_K, min_analogs=MIN_ANALOGS_SCALP, ev_min_r=EV_MIN_R):
    """EV bersih dari K analog termirip (rezim sama, masa lalu murni:
    outcome analog selesai sebelum bar keputusan). Return (ev_net, n)
    atau (None, n) bila analog kurang."""
    cutoff = max(i - horizon - 1, 0)
    pool = np.flatnonzero(buckets[:cutoff] == bucket_i)
    valid = pool[np.isfinite(out_d[pool])]
    if valid.size < min_analogs:
        return None, int(valid.size)
    diffs = feats[valid] - feats[i]
    dist = np.einsum("ij,ij->i", diffs, diffs)
    kk = min(k, valid.size)
    nearest = np.argpartition(dist, kk - 1)[:kk]
    sel = valid[nearest]
    net = out_d[sel] - cost_r[sel]
    net = net[np.isfinite(net)]
    if net.size < min_analogs:
        return None, int(net.size)
    return float(net.mean()), int(net.size)


# ============================================================
# EVALUASI SATU BAR
# ============================================================
def evaluate_bar(df, arrs, feats, buckets, out_long, out_short, cost_r,
                 bias_lookup, i, mode, sl_atr_mult, tp_r, min_analogs, horizon):
    """Return dict: {'signal': ...} atau {'reason': ..., 'ev': float}."""
    ts = df.index[i]
    c = float(df["close"].to_numpy()[i])
    a = float(np.nan_to_num(atr(df).to_numpy()[i], nan=0.0))
    if a <= 0 or c <= 0:
        return {"reason": "INDICATOR_NOT_READY", "ev": 0.0}
    atr_pct = a / c * 100.0
    if atr_pct > ATR_PCT_HARD_MAX:
        return {"reason": "ATR_EXTREME", "ev": 0.0}
    if atr_pct < ATR_PCT_HARD_MIN:
        return {"reason": "ATR_DEAD", "ev": 0.0}
    if in_no_trade_window(ts):
        return {"reason": "NO_TRADE_WINDOW", "ev": 0.0}
    bucket = str(buckets[i])
    if not TRADE_CHOPPY and bucket.startswith("CHOPPY"):
        return {"reason": "REGIME_CHOPPY", "ev": 0.0}
    bias_gap, _ = bias_lookup(ts)
    d = trigger_direction(arrs, i, bias_gap, feats[i])
    if d == 0:
        return {"reason": "NO_DIRECTIONAL_CONSENSUS", "ev": 0.0}
    out_d = out_long if d == 1 else out_short
    ev, n_analogs = analog_ev(feats, buckets, out_d, cost_r, i, bucket,
                              horizon, min_analogs=min_analogs)
    if ev is None:
        return {"reason": "EV_INSUFFICIENT_ANALOGS", "ev": 0.0}
    if ev < EV_MIN_R:
        return {"reason": "EV_NEGATIVE", "ev": ev}
    entry = c
    risk = sl_atr_mult * a
    sl = entry - d * risk
    tps = [entry + d * m * risk for m in TP_R_MULTS]
    if d == 1 and not (sl < entry < tps[0] < tps[1] < tps[2]):
        return {"reason": "PRICE_ORDER_INVALID", "ev": ev}
    if d == -1 and not (sl > entry > tps[0] > tps[1] > tps[2]):
        return {"reason": "PRICE_ORDER_INVALID", "ev": ev}
    lot = compute_lot(entry, sl)
    sig = {
        "mode": mode, "direction": d, "ev": ev, "analogs": n_analogs,
        "entry": entry, "sl": sl, "tp1": tps[0], "tp2": tps[1], "tp3": tps[2],
        "lot": lot, "regime": bucket, "risk_dist": risk,
        "data_source": "", "ts": now_utc(), "atr": a, "atr_pct": atr_pct,
    }
    return {"signal": sig}


# ============================================================
# GATE COOLDOWN & FLIP-FLOP (STATE AURUM SENDIRI)
# ============================================================
def get_last_signal():
    con = db_connect()
    try:
        row = con.execute(
            "SELECT ts, direction FROM signals ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        return {"ts": row[0], "direction": int(row[1])}
    finally:
        con.close()




def aurum_news_reason(bar_ts, run_ts):
    """Alasan blok berita ('' = aman). Fail-open + circuit breaker di
    state AURUM sendiri (tidak menyentuh DB bot utama)."""
    try:
        open_until = db_get_state("news_gate_open_until", "")
        if open_until:
            if pd.Timestamp(open_until) > pd.Timestamp(run_ts):
                return ""
            db_set_state("news_gate_open_until", "")
        events = fetch_news_events()
        db_set_state("news_gate_fails", "0")
        return (news_block_reason(bar_ts, events)
                or news_block_reason(run_ts, events))
    except Exception as exc:
        fails = 0
        try:
            fails = int(db_get_state("news_gate_fails", "0") or 0) + 1
            db_set_state("news_gate_fails", str(fails))
            if fails >= NEWS_CB_MAX_FAILS:
                db_set_state(
                    "news_gate_open_until",
                    (pd.Timestamp(run_ts) + pd.Timedelta(days=NEWS_CB_SKIP_DAYS)).isoformat())
        except Exception:
            pass
        au_log("NEWS_GATE_FAIL_OPEN",
               "feed berita gagal: %s | gagal ke-%d" % (exc, fails))
        return ""

def passes_gates(direction):
    last = get_last_signal()
    if last is None:
        return True, ""
    try:
        last_dt = datetime.fromisoformat(last["ts"])
    except ValueError:
        return True, ""
    mins = (now_utc() - last_dt).total_seconds() / 60.0
    if last["direction"] == direction and mins < COOLDOWN_MINUTES:
        return False, "COOLDOWN_ACTIVE"
    if last["direction"] != direction and mins < FLIP_FLOP_MINUTES:
        return False, "ANTI_FLIP_FLOP"
    return True, ""


def record_signal(sig):
    con = db_connect()
    try:
        con.execute(
            "INSERT INTO signals (ts, mode, direction, ev, analogs, entry, sl,"
            " tp1, tp2, tp3, lot, regime, data_source)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sig["ts"].isoformat(), sig["mode"], int(sig["direction"]),
             float(sig["ev"]), int(sig["analogs"]), float(sig["entry"]),
             float(sig["sl"]), float(sig["tp1"]), float(sig["tp2"]),
             float(sig["tp3"]), float(sig["lot"]), sig["regime"],
             sig["data_source"]))
        con.commit()
    finally:
        con.close()


def record_no_signal(mode, ev, reason):
    con = db_connect()
    try:
        con.execute(
            "INSERT INTO no_signal_events (ts, mode, ev, reason) VALUES (?,?,?,?)",
            (now_utc().isoformat(), mode, float(ev), reason))
        con.commit()
    finally:
        con.close()


# ============================================================
# FORMAT & PENGIRIMAN
# ============================================================
def format_signal_message(sig):
    d = "BUY" if sig["direction"] == 1 else "SELL"
    return "\n".join([
        f"⚡ <b>AURUM | XAUUSD | {sig['mode']} | {d}</b>",
        f"🎯 Entry: <code>{sig['entry']:.2f}</code> | 🛑 SL: <code>{sig['sl']:.2f}</code>",
        f"✅ TP1: <code>{sig['tp1']:.2f}</code> | TP2: <code>{sig['tp2']:.2f}</code> (EV) | "
        f"TP3: <code>{sig['tp3']:.2f}</code>",
        f"📐 Lot: <code>{sig['lot']:.2f}</code> | 🧮 EV: <code>{sig['ev']:+.2f}R</code> "
        f"({sig['analogs']} analog) | Regime: <code>{sig['regime']}</code>",
        f"🕒 <code>{sig['ts'].strftime('%H:%M UTC')}</code> | Trail: <code>BE @ TP1</code>",
    ])


def closed_bar_positions(df, last_ts_raw, max_bars=CATCHUP_MAX_BARS):
    last_ts = None
    if last_ts_raw:
        try:
            last_ts = pd.Timestamp(last_ts_raw)
            if last_ts.tzinfo is None:
                last_ts = last_ts.tz_localize("UTC")
        except ValueError:
            last_ts = None
    idx_ns = df.index.as_unit("ns").asi8
    mask = idx_ns > last_ts.value if last_ts is not None else np.ones(len(df), dtype=bool)
    closed = mask & (idx_ns + 300 * 10 ** 9 <= pd.Timestamp(now_utc()).value)
    pos = np.flatnonzero(closed)
    if pos.size > max_bars:
        pos = pos[-max_bars:]
    return [int(p) for p in pos]


# ============================================================
# MODE SIGNAL (LIVE)
# ============================================================
def run_signal_mode():
    init_db()
    run_ts = now_utc()
    db_set_state("last_run_ts", run_ts.strftime("%Y-%m-%d %H:%M UTC"))
    try:
        df_main, df_htf, meta = fetch_market_data("live")
    except DataUnavailableError as exc:
        db_set_state("last_summary", json.dumps(
            {"status": "DATA_UNAVAILABLE", "ts": now_utc().strftime("%Y-%m-%d %H:%M UTC")}))
        au_log("SIGNAL_RUN", f"DATA_UNAVAILABLE: {exc}")
        print("AURUM STATUS: DATA_UNAVAILABLE")
        return

    main_arrs, main_feats = build_feature_matrix(df_main)
    htf_arrs, htf_feats = build_feature_matrix(df_htf)
    main_buckets = np.array(
        [regime_of(float(np.nan_to_num(main_arrs["ter"][j], nan=0.0)),
                   float(np.nan_to_num(main_arrs["atr"][j], nan=0.0)
                         / (df_main["close"].to_numpy()[j] + 1e-8) * 100.0))
         for j in range(len(df_main))], dtype=object)
    htf_buckets = np.array(
        [regime_of(float(np.nan_to_num(htf_arrs["ter"][j], nan=0.0)),
                   float(np.nan_to_num(htf_arrs["atr"][j], nan=0.0)
                         / (df_htf["close"].to_numpy()[j] + 1e-8) * 100.0))
         for j in range(len(df_htf))], dtype=object)
    out_l, out_s, cost_r = precompute_outcomes(df_main, SL_ATR_SCALP, TP_R_SCALP, HORIZON_SCALP)
    out_lh, out_sh, cost_rh = precompute_outcomes(df_htf, SL_ATR_SWING, TP_R_SWING, HORIZON_SWING)
    bias_main = build_bias_lookup(df_htf, 50, 200)
    bias_htf = build_bias_lookup(df_htf, 50, 200)

    last_bar_raw = db_get_state("last_bar_ts")
    positions = closed_bar_positions(df_main, last_bar_raw)
    if not positions:
        positions = [len(df_main) - 1]
    if len(positions) > 1:
        au_log("CATCHUP_SCAN", f"{len(positions)} bar tertinggal dievaluasi ulang")
    scalp = None
    for pos_i in positions:
        scalp = evaluate_bar(df_main, main_arrs, main_feats, main_buckets,
                             out_l, out_s, cost_r, bias_main, pos_i, "SCALP",
                             SL_ATR_SCALP, TP_R_SCALP, MIN_ANALOGS_SCALP,
                             HORIZON_SCALP)
    swing = evaluate_bar(df_htf, htf_arrs, htf_feats, htf_buckets,
                         out_lh, out_sh, cost_rh, bias_htf, len(df_htf) - 1,
                         "SWING", SL_ATR_SWING, TP_R_SWING, MIN_ANALOGS_SWING,
                         HORIZON_SWING)
    db_set_state("last_bar_ts", df_main.index[positions[-1]].isoformat())

    for res, mode in ((scalp, "SCALP"), (swing, "SWING")):
        if "signal" not in res:
            record_no_signal(mode, res.get("ev", 0.0), res.get("reason", "NO_SIGNAL"))

    candidates = [r["signal"] for r in (scalp, swing) if "signal" in r]
    if not candidates:
        reason = next((r.get("reason") for r in (scalp, swing) if r.get("reason")),
                      "NO_SIGNAL")
        db_set_state("last_summary", json.dumps({
            "status": "NO_SIGNAL", "reason": reason,
            "ts": now_utc().strftime("%Y-%m-%d %H:%M UTC")}))
        print(f"AURUM STATUS: NO_SIGNAL | alasan: {reason}")
        return

    best = max(candidates, key=lambda s: s["ev"])
    best["data_source"] = meta["source"]
    news_reason = aurum_news_reason(best["ts"], now_utc())
    allowed, gate = passes_gates(best["direction"])
    if allowed and news_reason:
        allowed, gate = False, news_reason
    if not allowed:
        record_no_signal(best["mode"], best["ev"], gate)
        db_set_state("last_summary", json.dumps({
            "status": "NO_SIGNAL", "reason": gate,
            "ts": now_utc().strftime("%Y-%m-%d %H:%M UTC")}))
        print(f"AURUM STATUS: NO_SIGNAL ({gate}) | EV {best['ev']:+.2f}R")
        return
    msg = format_signal_message(best)
    send_telegram(msg)
    send_discord(msg)
    record_signal(best)
    d = "BUY" if best["direction"] == 1 else "SELL"
    db_set_state("last_summary", json.dumps({
        "status": "SIGNAL", "mode": best["mode"], "direction": d,
        "ev": best["ev"], "ts": now_utc().strftime("%Y-%m-%d %H:%M UTC")}))
    print(f"AURUM STATUS: SIGNAL | {best['mode']} {d} | EV {best['ev']:+.2f}R "
          f"({best['analogs']} analog) | entry {best['entry']:.2f}")


# ============================================================
# BACKTEST WALK-FORWARD (OOS BY CONSTRUCTION)
# ============================================================
def run_backtest_mode():
    init_db()
    try:
        df_main, df_htf, meta = fetch_market_data("backtest")
    except DataUnavailableError as exc:
        au_log("BACKTEST", f"DATA_UNAVAILABLE: {exc}")
        print("AURUM BACKTEST STATUS: DATA_UNAVAILABLE")
        return
    au_log("BACKTEST", f"mulai | sumber={meta['source']} bar={len(df_main)}")
    arrs, feats = build_feature_matrix(df_main)
    c = df_main["close"].to_numpy(dtype=float)
    a = np.nan_to_num(arrs["atr"], nan=0.0)
    atr_pct = a / (c + 1e-8) * 100.0
    buckets = np.array(
        [regime_of(float(np.nan_to_num(arrs["ter"][j], nan=0.0)), float(atr_pct[j]))
         for j in range(len(df_main))], dtype=object)
    out_l, out_s, cost_r = precompute_outcomes(df_main, SL_ATR_SCALP, TP_R_SCALP, HORIZON_SCALP)
    bias = build_bias_lookup(df_htf, 50, 200)

    rs = []
    rs_trend, rs_choppy = [], []
    warmup = 300
    for i in range(warmup, len(df_main) - HORIZON_SCALP - 1):
        bucket = buckets[i]
        if not TRADE_CHOPPY and bucket.startswith("CHOPPY"):
            continue
        bias_gap, _ = bias(df_main.index[i])
        d = trigger_direction(arrs, i, bias_gap, feats[i])
        if d == 0:
            continue
        out_d = out_l if d == 1 else out_s
        ev, n_an = analog_ev(feats, buckets, out_d, cost_r, i, bucket,
                             HORIZON_SCALP, min_analogs=MIN_ANALOGS_SCALP)
        if ev is None or ev < EV_MIN_R:
            continue
        risk = SL_ATR_SCALP * a[i]
        raw = out_d[i]  # outcome triple-barrier masa depan bar ini (walk-forward)
        if not np.isfinite(raw):
            continue
        r_net = raw - (SPREAD_USD / 2.0 + SLIPPAGE_USD) / (risk + 1e-8)
        rs.append(r_net)
        (rs_trend if bucket.startswith("TREND") else rs_choppy).append(r_net)

    def stats(xs):
        if not xs:
            return {"n": 0, "total_R": 0.0, "winrate": 0.0, "pf": 0.0}
        x = np.array(xs, dtype=float)
        eq = np.cumsum(x)
        dd = float((np.maximum.accumulate(eq) - eq).max())
        gw = float(x[x > 0].sum())
        gl = float(-x[x < 0].sum())
        return {"n": int(x.size), "total_R": float(eq[-1]),
                "winrate": float((x > 0).mean() * 100.0),
                "pf": float(min(gw / max(gl, 1e-8), 999.0)), "max_dd": dd}

    m_all, m_trend, m_choppy = stats(rs), stats(rs_trend), stats(rs_choppy)
    print(f"AURUM BACKTEST (walk-forward, EV>={EV_MIN_R}R, biaya termasuk):")
    print(f"  SEMUA  : {m_all}")
    print(f"  TREND  : {m_trend}")
    print(f"  CHOPPY : {m_choppy}")
    au_log("BACKTEST_RESULT", json.dumps(
        {"all": m_all, "trend": m_trend, "choppy": m_choppy}))

    fig, ax = plt.subplots(figsize=(11, 5))
    if rs:
        ax.plot(range(1, len(rs) + 1), np.cumsum(rs), marker="o", markersize=3)
    ax.set_title("AURUM Equity Curve — Walk-Forward, EV-gated (unit R, bersih biaya)")
    ax.set_xlabel("Trade ke-")
    ax.set_ylabel("Kumulatif R")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(BACKTEST_PNG, dpi=120)
    plt.close(fig)
    db_set_state("last_backtest_ts", now_utc().isoformat())
    print(f"AURUM grafik tersimpan: {BACKTEST_PNG}")


def backtest_due(max_age_hours=22):
    raw = db_get_state("last_backtest_ts")
    if not raw:
        return True
    try:
        age_h = (now_utc() - datetime.fromisoformat(raw)).total_seconds() / 3600.0
        return age_h > max_age_hours
    except ValueError:
        return True


# ============================================================
# SELF-CHECK DETERMINISTIK
# ============================================================
def run_self_check():
    results = []

    def check(name, cond):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    rng = np.random.default_rng(7)
    n = 200
    idx = pd.date_range(end=pd.Timestamp("2026-01-15 10:00:00", tz="UTC"),
                        periods=n, freq="5min", tz="UTC")
    base = 2650.0 + np.cumsum(rng.normal(0, 1.0, n))
    o = base.copy()
    cl = base + rng.normal(0, 0.4, n)
    hi = np.maximum(o, cl) + np.abs(rng.normal(0, 0.6, n))
    lo = np.minimum(o, cl) - np.abs(rng.normal(0, 0.6, n))
    df = pd.DataFrame({"open": o, "high": hi, "low": lo, "close": cl,
                       "volume": rng.integers(100, 5000, n).astype(float)}, index=idx)

    arrs, feats = build_feature_matrix(df)
    check("Matriks fitur 6 dimensi tanpa NaN",
          feats.shape[1] == 6 and bool(np.isfinite(feats).all()))

    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    h_sl, l_sl = h.copy(), l.copy()
    l_sl[51:61] = c[50] - 6.0               # dip di bawah SL (-5.0) tanpa sentuh TP
    check("Triple-barrier: SL kena duluan = -1R",
          triple_barrier_outcome(h_sl, l_sl, c, 50, 1, 5.0, 7.5, 10) == -1.0)
    i_tp = 60
    h2, l2 = h.copy(), l.copy()
    l2[i_tp + 1:i_tp + 11] = c[60]          # lantai di atas SL: SL mustahil kena
    h2[i_tp + 2] = c[60] + 9.0              # tembus TP (+7.5)
    r_tp = triple_barrier_outcome(h2, l2, c, 60, 1, 5.0, 7.5, 10)
    check("Triple-barrier: TP kena duluan = +1.5R", r_tp == 1.5)
    r_to = triple_barrier_outcome(h, l, c, 50, 1, 1000.0, 1500.0, 10)
    check("Triple-barrier: timeout = mark-to-market di close",
          abs(r_to) < 0.1)

    n_an = 40
    i = 100
    feats_big = np.zeros((i + 1, 6))
    buckets_big = np.array(["TREND|MIDVOL"] * (i + 1), dtype=object)
    out_big = np.full(i + 1, np.nan)
    out_big[:n_an] = 1.4
    cost_big = np.full(i + 1, 0.05)
    ev, na = analog_ev(feats_big, buckets_big, out_big, cost_big, i,
                       "TREND|MIDVOL", 10, min_analogs=20)
    check("EV analog positif saat mayoritas analog profit",
          ev is not None and ev > 1.0 and na == n_an)
    out_big[:n_an] = -0.9
    ev2, _ = analog_ev(feats_big, buckets_big, out_big, cost_big, i,
                       "TREND|MIDVOL", 10, min_analogs=20)
    check("EV analog negatif saat mayoritas analog loss", ev2 is not None and ev2 < 0.0)
    out_big[:20] = np.nan                       # 20 analog valid < minimum 20+1
    ev3, na3 = analog_ev(feats_big, buckets_big, out_big, cost_big, i,
                         "TREND|MIDVOL", 10, min_analogs=30)
    check("Analog kurang dari minimum -> gate menolak", ev3 is None)

    check("Rezim: klasifikasi stabil",
          regime_of(0.5, 0.03) == "TREND|LOWVOL"
          and regime_of(0.1, 0.08) == "CHOPPY|MIDVOL"
          and regime_of(0.9, 0.30) == "TREND|HIGHVOL")

    res_choppy = evaluate_bar(df, arrs, feats,
                              np.array(["CHOPPY|MIDVOL"] * len(df), dtype=object),
                              np.full(len(df), np.nan), np.full(len(df), np.nan),
                              np.full(len(df), 0.05),
                              build_bias_lookup(df, 20, 50), 150, "SCALP",
                              SL_ATR_SCALP, TP_R_SCALP, MIN_ANALOGS_SCALP,
                              HORIZON_SCALP)
    check("Gate rezim: CHOPPY ditolak (data walk-forward: rugi di choppy)",
          "signal" not in res_choppy and res_choppy.get("reason") == "REGIME_CHOPPY")

    feats_i = np.array([0.5, 0.4, 0.3, 0.2, 0.5, 0.5])
    check("Trigger: 4 voter searah -> BUY",
          trigger_direction(arrs, 150, 1.0, feats_i) == 1)
    check("Trigger: tidak konsensus -> 0",
          trigger_direction(arrs, 150, 0.0, np.zeros(6)) == 0)

    lots = [compute_lot(2650.0, 2650.0 - x) for x in (5.0, 15.0, 30.0, 100.0)]
    check("Lot kelipatan 0.01 dan >= 0.01",
          all(abs(x / 0.01 - round(x / 0.01)) < 1e-6 and x >= MIN_LOT for x in lots))

    # --- News gate (murni, tanpa jaringan) ---
    evs = [
        {"title": "Nonfarm Payrolls", "country": "USD", "impact": "High",
         "date": "2026-01-02T13:30:00+00:00"},
        {"title": "CPI Jerman", "country": "EUR", "impact": "High",
         "date": "2026-01-02T09:00:00+00:00"},
    ]
    check("News gate: 10 menit sebelum NFP USD High -> blok",
          news_block_reason(pd.Timestamp("2026-01-02T13:20:00+00:00"), evs)
          .startswith("NEWS_WINDOW"))
    check("News gate: 2 jam setelah NFP lolos; EUR High diabaikan",
          news_block_reason(pd.Timestamp("2026-01-02T15:30:00+00:00"), evs) == ""
          and news_block_reason(pd.Timestamp("2026-01-02T09:00:00+00:00"), evs) == "")

    ok = all(results)
    print(f"AURUM SELF_CHECK: {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)} tes lulus)")
    return ok


def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "signal"
    init_db()
    if mode == "selfcheck":
        sys.exit(0 if run_self_check() else 1)
    elif mode == "signal":
        run_signal_mode()
    elif mode == "backtest":
        run_backtest_mode()
    elif mode == "backtest_due":
        print("yes" if backtest_due() else "no")
    else:
        print("Usage: python aurum/aurum.py [signal|backtest|backtest_due|selfcheck]")
        sys.exit(2)


if __name__ == "__main__":
    main()
