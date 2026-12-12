"""
==============================================================================
AUTO TRADING SIGNAL BOT — BATTLE-READY FORENSIC-HARDENED QUANTITATIVE ENGINE
Versi berjalan selalu = konstanta BOT_VERSION di bagian CENTRAL CONFIG.
Instrumen : XAUUSD, NAS100, BTCUSD, ETHUSD
Mode      : SCALPING (1h HTF / 15m Entry), SWING (4h HTF / 1h Entry)
CLI       : --mode live | --mode backtest | --mode both | --mode check |
            --mode audit | --mode committee | --mode self-test
==============================================================================
"""
from __future__ import annotations

import os
import sys
import html
import json
import time
import hashlib
import math
import random
import statistics
import tempfile
import argparse
import sqlite3
import logging
import traceback
import xml.etree.ElementTree as ET
from decimal import Decimal, ROUND_FLOOR
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Dict, List, Tuple, Optional, Any, Callable

try:
    import fcntl
    HAS_FCNTL = True
except Exception:
    fcntl = None  # type: ignore
    HAS_FCNTL = False

try:
    import requests
    HAS_REQUESTS = True
except Exception:
    requests = None  # type: ignore
    HAS_REQUESTS = False

try:
    import numpy as np
    import pandas as pd
    HAS_DATA_LIBS = True
except Exception:
    HAS_DATA_LIBS = False
    np = None  # type: ignore
    pd = None  # type: ignore

try:
    import yfinance as yf
    HAS_YF = True
except Exception:
    HAS_YF = False
    yf = None  # type: ignore

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False
    plt = None  # type: ignore


# ==============================================================================
# CENTRAL CONFIG
# ==============================================================================
BOT_VERSION = "v5.1.0"

def _env_str(key: str, default: str) -> str:
    val = os.getenv(key)
    if val is None:
        return default
    cleaned = val.strip()
    return cleaned if cleaned else default


def _env_float(key: str, default: float) -> float:
    raw = _env_str(key, str(default))
    try:
        v = float(raw)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _env_int(key: str, default: int) -> int:
    raw = _env_str(key, str(default))
    try:
        return int(float(raw))
    except Exception:
        return default


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


DB_PATH               = _env_str("BOT_DB_PATH", "trading_signals_v4_2.db")
PARAMS_PATH           = _env_str("BOT_PARAMS_PATH", "calibrated_params_v4_2.json")
CHART_PATH            = _env_str("BOT_CHART_PATH", "backtest_performance_v4_2.png")
COMMITTEE_PARAMS_PATH = _env_str("BOT_COMMITTEE_PATH", "committee_params_v1.json")
LATEST_SIGNALS_PATH   = _env_str("BOT_LATEST_SIGNALS_PATH", "latest_signals.json")

TELEGRAM_BOT_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID    = os.getenv("TELEGRAM_CHAT_ID", "").strip()
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
TWELVEDATA_API_KEY  = os.getenv("TWELVEDATA_API_KEY", "").strip()

NY_TZ  = ZoneInfo("America/New_York")
LDN_TZ = ZoneInfo("Europe/London")
WIB_TZ = timezone(timedelta(hours=7))

ACCOUNT = {
    "balance":              _env_float("BOT_BALANCE", 10000.0),
    "risk_pct_scalp":       _env_float("BOT_RISK_SCALP", 0.50),
    "risk_pct_swing":       _env_float("BOT_RISK_SWING", 0.75),
    "max_corr_bucket_risk": _env_float("BOT_MAX_BUCKET_RISK", 1.00),
    "max_total_heat_pct":   _env_float("BOT_MAX_HEAT_PCT", 2.50),
    "max_risk_overshoot":   _env_float("BOT_MAX_RISK_OVERSHOOT", 1.50),
}

CALIBRATE_INTERVAL_H  = _env_float("BOT_CALIBRATE_INTERVAL_H", 24.0)
EXIT_STYLE            = _env_str("BOT_EXIT_STYLE", "manual").lower()
ENABLE_SCALPING       = _env_bool("BOT_ENABLE_SCALPING", False)
TRACK_EQUITY          = _env_bool("BOT_TRACK_EQUITY", False)
USE_COMMITTEE         = _env_bool("BOT_USE_COMMITTEE", True)
CONFIDENCE_SIZING     = _env_bool("BOT_CONFIDENCE_SIZING", True)
NEWS_FEED_URL         = _env_str("BOT_NEWS_FEED_URL", "https://nfs.faireconomy.media/ff_calendar_thisweek.xml")
NEWS_FEED_TZ          = _env_str("BOT_NEWS_FEED_TZ", "UTC")
NEWS_BLOCK_MIN        = _env_float("BOT_NEWS_BLOCK_MIN", 45.0)
NEWS_STALE_MAX_AGE_H  = _env_float("BOT_NEWS_STALE_MAX_AGE_H", 24.0)
NEWS_STALE_BLOCK      = _env_bool("BOT_NEWS_STALE_BLOCK", False)
WEEKLY_DD_LOCK_PCT    = _env_float("BOT_WEEKLY_DD_LOCK_PCT", 3.0)
HIBERNATE_SL_STREAK   = _env_int("BOT_HIBERNATE_SL_STREAK", 3)
HIBERNATE_HOURS       = _env_float("BOT_HIBERNATE_HOURS", 24.0)
MAX_SIGNAL_AGE_MIN    = {"SCALPING": 12.0, "SWING": 90.0}
MAX_ENTRY_DRIFT_FRAC  = _env_float("BOT_MAX_ENTRY_DRIFT_FRAC", 0.30)
WF_FOUR_FOLD_MIN_BARS = _env_int("BOT_WF_FOUR_FOLD_MIN_BARS", 4500)
WF_PURGE_BARS         = _env_int("BOT_WF_PURGE_BARS", 12)

_REJECTS: Dict[str, int] = {}
_NEWS_CACHE: Dict[str, Any] = {"ts": 0.0, "events": None}
_NEWS_FALLBACK: Dict[str, Any] = {"mode": "unknown", "age_h": 0.0}
_MICRO_CACHE: Dict[str, Dict[str, Any]] = {}
_PAIR_DF_CACHE: Dict[Tuple[Any, ...], Tuple[float, Any, Any, Optional[str]]] = {}
_FRED_CACHE: Dict[str, Tuple[float, List[Tuple[str, float]]]] = {}
_state_conn_ref: Dict[str, Any] = {}
_HTTP_SESSION: Optional[Any] = None

GLOBAL: Dict[str, Any] = {
    "min_score_signal":       70,
    "donchian_bars":          20,
    "bos_fresh_max_bars":     12,
    "swing_lookback":         3,
    "rsi_max_buy":            70.0,
    "rsi_min_sell":           30.0,
    "mad_z_max_abs":          3.0,
    "vwap_z_max_abs":         2.2,
    "max_candle_atr":         2.6,
    "max_dist_ema20_atr":     2.1,
    "max_htf_dist_ema20_atr": 3.0,
    "hurst_brk_min":          0.44,
    "max_wick_ratio":         0.42,
    "min_room_swing_atr":     1.15,
    "min_atr_cost_mult":      2.0,
    "min_atr_cost_mult_fee":  2.5,
    "max_spread_mult":        2.8,
    "max_cross_div_bps":      35.0,
    "stale_max_min":          {"1m": 10, "5m": 20, "15m": 45, "1h": 180, "4h": 480},
    "closed_stale_extra_min": 5 * 24 * 60,
    "spike_mad_threshold":    9.0,
    "spread_pts":   {"XAUUSD": 0.35, "NAS100": 1.5, "BTCUSD": 12.0, "ETHUSD": 1.0},
    "slippage_pts": {"XAUUSD": 0.15, "NAS100": 0.5, "BTCUSD":  5.0, "ETHUSD": 0.4},
    "taker_fee_bps": {"XAUUSD": 0.0, "NAS100": 0.0, "BTCUSD":  5.0, "ETHUSD": 5.0},
    "bt_risk_pct":            0.005,
    "bt_min_equity":          2000.0,
    "bt_max_dd_stop":         0.30,
    "bt_min_fold_trades":     5,
    "bt_min_oos_trades":      _env_int("BOT_MIN_OOS_TRADES", 12),
    "bt_min_profit_factor":   1.05,
    "mc_runs":                500,
    "mc_min_prob_profit":     0.55,
    "live_risk_scale":        1.0,
}

INSTRUMENTS: Dict[str, Dict[str, Any]] = {
    "XAUUSD": {
        "source_groups": [
            {"name": "twelvedata_xau", "type": "twelvedata", "symbol": "XAU/USD",  "multiplier": 1.0, "offset": 0.0, "basis_group": "spot_xau"},
            {"name": "coinbase_paxg",  "type": "coinbase",   "symbol": "PAXG-USD", "multiplier": 1.0, "offset": 0.0, "spot_calibrate": True, "basis_group": "spot_xau"},
            {"name": "kraken_paxg",    "type": "kraken",     "symbol": "PAXGUSD",  "multiplier": 1.0, "offset": 0.0, "spot_calibrate": True, "basis_group": "spot_xau"},
            {"name": "binance_paxg",   "type": "paxg",       "symbol": "PAXGUSDT", "multiplier": 1.0, "offset": 0.0, "spot_calibrate": True, "basis_group": "spot_xau"},
            {"name": "yahoo_xauusd",   "type": "yfinance",   "symbol": "XAUUSD=X", "multiplier": 1.0, "offset": 0.0, "basis_group": "spot_xau"},
            {"name": "yahoo_gcf",      "type": "yfinance",   "symbol": "GC=F",     "multiplier": 1.0, "offset": 0.0, "basis_group": "comex_gcf"},
        ],
        "contract": {
            "pip_value_per_lot": _env_float("XAU_PIP_VALUE", 100.0),
            "min_lot": 0.01, "max_lot": 5.0, "lot_step": 0.01, "decimals": 2,
        },
        "session_filter": True,
        "kind": "commodity",
        "corr_bucket": "METALS",
    },
    "NAS100": {
        "source_groups": [
            {"name": "twelvedata_ndx", "type": "twelvedata", "symbol": "NDX",  "multiplier": 1.0, "offset": 0.0, "basis_group": "ndx_cash"},
            {"name": "yahoo_nq",       "type": "yfinance",   "symbol": "NQ=F", "multiplier": 1.0, "offset": 0.0, "basis_group": "nq_fut"},
            {"name": "yahoo_ndx",      "type": "yfinance",   "symbol": "^NDX", "multiplier": 1.0, "offset": 0.0, "basis_group": "ndx_cash"},
        ],
        "contract": {
            "pip_value_per_lot": _env_float("NAS100_PIP_VALUE", 1.0),
            "min_lot": 0.01, "max_lot": 10.0, "lot_step": 0.01, "decimals": 2,
        },
        "session_filter": True,
        "kind": "index",
        "corr_bucket": "US_EQUITY",
    },
    "BTCUSD": {
        "source_groups": [
            {"name": "coinbase_btc", "type": "coinbase", "symbol": "BTC-USD", "multiplier": 1.0, "offset": 0.0, "basis_group": "spot_btc"},
            {"name": "yahoo_btc",    "type": "yfinance", "symbol": "BTC-USD", "multiplier": 1.0, "offset": 0.0, "basis_group": "spot_btc"},
        ],
        "contract": {
            "pip_value_per_lot": _env_float("BTC_PIP_VALUE", 1.0),
            "min_lot": 0.01, "max_lot": 5.0, "lot_step": 0.01, "decimals": 2,
        },
        "session_filter": False,
        "kind": "crypto",
        "corr_bucket": "CRYPTO_BETA",
    },
    "ETHUSD": {
        "source_groups": [
            {"name": "coinbase_eth", "type": "coinbase", "symbol": "ETH-USD", "multiplier": 1.0, "offset": 0.0, "basis_group": "spot_eth"},
            {"name": "yahoo_eth",    "type": "yfinance", "symbol": "ETH-USD", "multiplier": 1.0, "offset": 0.0, "basis_group": "spot_eth"},
        ],
        "contract": {
            "pip_value_per_lot": _env_float("ETH_PIP_VALUE", 1.0),
            "min_lot": 0.01, "max_lot": 50.0, "lot_step": 0.01, "decimals": 2,
        },
        "session_filter": False,
        "kind": "crypto",
        "corr_bucket": "CRYPTO_BETA",
    },
}

TIMEFRAMES = {
    "SCALPING": {
        "htf": "1h", "entry": "15m", "htf_sec": 3600, "entry_sec": 900,
        "period_htf": "60d", "period_entry": "15d",
        "min_bars_htf": 160, "min_bars_entry": 160,
        "sl_atr": 1.8, "trail_atr": 1.25, "be_trigger_r": 1.05, "tp1_r": 1.0,
        "tp_atr": [1.8, 3.0, 4.2], "max_hold_bars": 40,
        "cooldown_same_min": 60, "cooldown_flip_min": 120,
    },
    "SWING": {
        "htf": "4h", "entry": "1h", "htf_sec": 14400, "entry_sec": 3600,
        "period_htf": "90d", "period_entry": "90d",
        "min_bars_htf": 160, "min_bars_entry": 240,
        "sl_atr": 2.2, "trail_atr": 1.45, "be_trigger_r": 1.05, "tp1_r": 1.0,
        "tp_atr": [2.2, 4.0, 5.5], "max_hold_bars": 96,
        "cooldown_same_min": 120, "cooldown_flip_min": 240,
    },
}

COINBASE_GRAN = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "1d": 86400}

SHADOW_CANDIDATES = {
    "th70": {"threshold_delta": 4},
    "tp60": {"tp_override": 6.0},
    "sl26": {"sl_override": 2.6},
    "hu55": {"hurst_min": 0.55},
}
SHADOW_FORCE = {"XAUUSD:SWING"}

COMMITTEE_VARIANTS = {
    "pantulan": [
        {"name": "rev1", "rsi_hi": 68.0, "rsi_lo": 32.0, "z_min": 2.2},
        {"name": "rev2", "rsi_hi": 65.0, "rsi_lo": 35.0, "z_min": 2.0},
    ],
    "level": [
        {"name": "lvl20", "donchian": 20},
        {"name": "lvl34", "donchian": 34},
    ],
}


# ==============================================================================
# STARTUP, HTTP SESSION, FILE ATOMICITY & PROCESS LOCKING
# ==============================================================================
def _http() -> Any:
    global _HTTP_SESSION
    if not HAS_REQUESTS:
        raise RuntimeError("requests library is required for network calls")
    if _HTTP_SESSION is None:
        s = requests.Session()
        s.headers.update({"User-Agent": f"signal-bot/{BOT_VERSION}"})
        _HTTP_SESSION = s
    return _HTTP_SESSION


def _missing_core_modules() -> List[str]:
    missing: List[str] = []
    for _name in ("requests", "numpy", "pandas"):
        try:
            __import__(_name)
        except Exception:
            missing.append(_name)
    return missing


def require_core_dependencies() -> None:
    missing = _missing_core_modules()
    if missing:
        raise SystemExit(
            f"[startup] dependensi inti hilang: {', '.join(missing)} — "
            f"install: pip install {' '.join(missing)} (lihat requirements.txt)"
        )


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )
    for noisy in ("yfinance", "urllib3", "peewee"):
        logging.getLogger(noisy).setLevel(logging.CRITICAL)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_utc_iso() -> str:
    return now_utc().strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(ts: Optional[str]) -> datetime:
    if not ts:
        return now_utc()
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return now_utc()


def note_reject(category: str) -> None:
    _REJECTS[category] = _REJECTS.get(category, 0) + 1


def _atomic_write_json(target_path: str, payload: Any, indent: Optional[int] = 2) -> None:
    parent = os.path.dirname(os.path.abspath(target_path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


class InstanceLock:
    """Non-blocking single-instance lock to prevent overlapping cron executions."""

    def __init__(self, lock_path: str) -> None:
        self.lock_path = lock_path
        self._fp: Optional[Any] = None

    def acquire(self) -> bool:
        if not HAS_FCNTL:
            return True
        parent = os.path.dirname(os.path.abspath(self.lock_path)) or "."
        os.makedirs(parent, exist_ok=True)
        self._fp = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fp.seek(0)
            self._fp.truncate()
            self._fp.write(f"{os.getpid()} {now_utc_iso()}\n")
            self._fp.flush()
            return True
        except OSError:
            self._fp.close()
            self._fp = None
            return False

    def release(self) -> None:
        if self._fp is not None:
            try:
                if HAS_FCNTL:
                    fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self._fp.close()
            except Exception:
                pass
            self._fp = None


# ==============================================================================
# SESSION & TIME GUARDS
# ==============================================================================
def _cme_futures_open(ny: datetime) -> bool:
    wd = ny.weekday()
    if wd == 5:
        return False
    if wd == 4 and ny.hour >= 17:
        return False
    if wd == 6 and ny.hour < 18:
        return False
    if ny.hour == 17:
        return False
    return True


def rollover_blackout(inst: str, now: Optional[datetime] = None) -> bool:
    if INSTRUMENTS[inst]["kind"] == "crypto":
        return False
    ny = (now or now_utc()).astimezone(NY_TZ)
    mins = ny.hour * 60 + ny.minute
    return (16 * 60 + 55) <= mins <= (18 * 60 + 5)


def market_open(
    inst: str,
    now: Optional[datetime] = None,
    for_monitoring: bool = False,
    mode: Optional[str] = None,
) -> bool:
    kind = INSTRUMENTS[inst]["kind"]
    if kind == "crypto":
        return True
    ref = now or now_utc()
    ny = ref.astimezone(NY_TZ)
    wd = ny.weekday()
    mins = ny.hour * 60 + ny.minute

    if kind == "index":
        if for_monitoring:
            return _cme_futures_open(ny)
        if mode == "SWING":
            return (wd < 5) and (8 * 60 <= mins <= 16 * 60)
        return (wd < 5) and (9 * 60 + 30 <= mins < 16 * 60)

    if kind == "commodity":
        return _cme_futures_open(ny)
    return True


def scalping_session_ok(inst: str, now: Optional[datetime] = None) -> bool:
    if not INSTRUMENTS[inst]["session_filter"]:
        return True
    ref = now or now_utc()
    if INSTRUMENTS[inst]["kind"] == "index":
        return market_open(inst, ref, for_monitoring=False, mode="SCALPING")
    ldn = ref.astimezone(LDN_TZ)
    ny = ref.astimezone(NY_TZ)
    return market_open(inst, ref, for_monitoring=False, mode="SCALPING") and (ldn.hour >= 8) and (ny.hour < 14)


def weekend_gap_blackout(inst: str, now: Optional[datetime] = None) -> bool:
    """Block first 2h of Sunday NY CME open (18:00-20:00 NY) and pre-weekend close (Fri 16:45-17:00 NY)."""
    if INSTRUMENTS[inst]["kind"] == "crypto":
        return False
    ny = (now or now_utc()).astimezone(NY_TZ)
    mins = ny.hour * 60 + ny.minute
    if ny.weekday() == 6 and 18 * 60 <= mins < 20 * 60:
        return True
    if ny.weekday() == 4 and 16 * 60 + 45 <= mins < 17 * 60:
        return True
    return False


# ==============================================================================
# LIVE MICROSTRUCTURE & MACRO HELPERS (WITH PER-RUN CACHING)
# ==============================================================================
def _fetch_kraken_quote(pair: str) -> Optional[Tuple[float, float, float]]:
    try:
        r = _http().get(f"https://api.kraken.com/0/public/Ticker?pair={pair}", timeout=5)
        if not r.ok:
            return None
        res = r.json().get("result", {})
        if not res:
            return None
        ticker = next(iter(res.values()))
        ask = float(ticker["a"][0])
        bid = float(ticker["b"][0])
        if ask >= bid > 0:
            return 0.5 * (ask + bid), bid, ask
        return None
    except Exception:
        return None


def _fetch_okx_quote(inst_id: str) -> Optional[Tuple[float, float, float]]:
    try:
        r = _http().get(f"https://www.okx.com/api/v5/market/ticker?instId={inst_id}-USDT", timeout=5)
        if not r.ok:
            return None
        data = r.json().get("data", [])
        if not data:
            return None
        ask = float(data[0].get("askPx", 0) or 0)
        bid = float(data[0].get("bidPx", 0) or 0)
        if ask >= bid > 0:
            return 0.5 * (ask + bid), bid, ask
        return None
    except Exception:
        return None


def _fetch_binance_quote(symbol: str) -> Optional[Tuple[float, float, float]]:
    try:
        r = _http().get(f"https://api.binance.com/api/v3/bookTicker?symbol={symbol}", timeout=5)
        if not r.ok:
            return None
        bd = r.json()
        ask = float(bd.get("askPrice", 0) or 0)
        bid = float(bd.get("bidPrice", 0) or 0)
        if ask >= bid > 0:
            return 0.5 * (ask + bid), bid, ask
        return None
    except Exception:
        return None


def _swissquote_parse(payload: Any) -> Optional[Dict[str, float]]:
    try:
        if isinstance(payload, list) and payload:
            p = payload[0].get("spreadProfilePrices", [])
            if p:
                bid, ask = float(p[0]["bid"]), float(p[0]["ask"])
                if 0 < bid <= ask:
                    return {
                        "bid": bid, "ask": ask,
                        "mid": round((bid + ask) / 2.0, 2),
                        "spread": round(ask - bid, 3),
                        "source": "swissquote_bbo",
                    }
    except Exception:
        pass
    return None


def _goldapi_parse(data: Any) -> Optional[Dict[str, float]]:
    try:
        px = float((data or {}).get("price", 0) or 0)
        if px > 0:
            return {"bid": px, "ask": px, "mid": round(px, 2), "spread": 0.0, "source": "gold_api"}
    except Exception:
        pass
    return None


def _fetch_spot_xau(timeout: int = 8) -> Optional[Dict[str, float]]:
    try:
        r = _http().get(
            "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD",
            timeout=timeout,
        )
        if r.ok:
            q = _swissquote_parse(r.json())
            if q:
                return q
    except Exception:
        pass
    try:
        r = _http().get(
            "https://api.gold-api.com/price/XAU",
            timeout=timeout,
        )
        if r.ok:
            q = _goldapi_parse(r.json())
            if q:
                return q
    except Exception:
        pass
    return None


def consensus_mid_quote(
    quotes: List[Tuple[str, float, float, float]],
    default_spread: float,
) -> Optional[Dict[str, Any]]:
    """Compute outlier-resistant median mid-price and worst pairwise divergence across live venues."""
    clean = [
        (str(v), float(mid), float(bid), float(ask))
        for v, mid, bid, ask in quotes
        if math.isfinite(mid) and mid > 0 and math.isfinite(bid) and math.isfinite(ask) and ask >= bid > 0
    ]
    if not clean:
        return None
    mids = [q[1] for q in clean]
    med_mid = float(statistics.median(mids))
    # Pick spread/bid/ask from venue closest to consensus median mid-price.
    closest = min(clean, key=lambda q: abs(q[1] - med_mid))
    spread = max(closest[3] - closest[2], 0.01, default_spread * 0.1)
    half_sp = spread / 2.0
    worst_div = max(abs(q[1] - med_mid) / med_mid * 10000.0 for q in clean)
    return {
        "price": round(med_mid, 6),
        "bid": round(med_mid - half_sp, 6),
        "ask": round(med_mid + half_sp, 6),
        "spread_pts": spread,
        "div_bps": round(worst_div, 2),
        "source": f"{closest[0]}:consensus({len(clean)})" if len(clean) >= 2 else closest[0],
        "cross_venue": ",".join(q[0] for q in clean),
        "cross_ok": len(clean) >= 2,
    }


def fetch_live_microstructure(inst: str, use_cache: bool = True) -> Dict[str, Any]:
    now_s = time.time()
    if use_cache and inst in _MICRO_CACHE and (now_s - float(_MICRO_CACHE[inst].get("_ts", 0.0))) < 30.0:
        return dict(_MICRO_CACHE[inst]["data"])

    default_sp = float(GLOBAL["spread_pts"].get(inst, 1.0))
    out: Dict[str, Any] = {
        "price": None, "bid": None, "ask": None,
        "spread_pts": default_sp, "div_bps": 0.0,
        "source": "default", "cross_venue": "none", "cross_ok": False,
    }
    try:
        if inst in ("BTCUSD", "ETHUSD"):
            cb_sym = "BTC-USD" if inst == "BTCUSD" else "ETH-USD"
            kr_sym = "XBTUSD" if inst == "BTCUSD" else "ETHUSD"
            ok_sym = "BTC" if inst == "BTCUSD" else "ETH"
            bn_sym = "BTCUSDT" if inst == "BTCUSD" else "ETHUSDT"

            quotes: List[Tuple[str, float, float, float]] = []
            try:
                r_cb = _http().get(
                    f"https://api.exchange.coinbase.com/products/{cb_sym}/ticker",
                    timeout=6,
                )
                if r_cb.ok:
                    d = r_cb.json()
                    bid = float(d.get("bid", 0) or 0)
                    ask = float(d.get("ask", 0) or 0)
                    px = float(d.get("price", 0) or 0)
                    if bid > 0 and ask >= bid and px > 0:
                        quotes.append((f"coinbase:{cb_sym}", 0.5 * (bid + ask), bid, ask))
            except Exception:
                pass

            for venue, fn, arg in (
                ("kraken", _fetch_kraken_quote, kr_sym),
                ("okx", _fetch_okx_quote, ok_sym),
                ("binance", _fetch_binance_quote, bn_sym),
            ):
                q = fn(arg)
                if q is not None:
                    quotes.append((venue, q[0], q[1], q[2]))

            cons = consensus_mid_quote(quotes, default_sp)
            if cons is not None:
                out.update(cons)

        elif inst == "XAUUSD":
            spot = _fetch_spot_xau()
            if spot:
                out["price"], out["bid"], out["ask"] = spot["mid"], spot["bid"], spot["ask"]
                out["spread_pts"] = max(spot["spread"], 0.05)
                out["source"] = spot["source"]
                try:
                    if spot["source"] == "swissquote_bbo":
                        rr = _http().get("https://api.gold-api.com/price/XAU", timeout=6)
                        other = _goldapi_parse(rr.json()) if rr.ok else None
                    else:
                        rr = _http().get(
                            "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD",
                            timeout=6,
                        )
                        other = _swissquote_parse(rr.json()) if rr.ok else None
                    if other:
                        out["cross_venue"] = other["source"]
                        out["div_bps"] = round(abs(spot["mid"] - other["mid"]) / other["mid"] * 10000.0, 2)
                        out["cross_ok"] = True
                except Exception:
                    pass
            else:
                if HAS_YF:
                    try:
                        fi = yf.Ticker("GC=F").fast_info
                        px = float(getattr(fi, "last_price", 0) or 0)
                        if px > 0:
                            out["price"] = px
                            out["source"] = "yfinance:GC=F"
                    except Exception:
                        pass
                if out["price"] is None:
                    r = _http().get(
                        "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?range=1d&interval=1m",
                        timeout=6, headers={"User-Agent": "Mozilla/5.0"},
                    )
                    if r.ok:
                        meta = (r.json().get("chart", {}).get("result") or [{}])[0].get("meta", {})
                        px = float(meta.get("regularMarketPrice", 0) or 0)
                        if px > 0:
                            out["price"] = px
                            out["source"] = "yahoo:GC=F"
        else:
            yf_sym = "NQ=F"
            if HAS_YF:
                try:
                    fi = yf.Ticker(yf_sym).fast_info
                    px = float(getattr(fi, "last_price", 0) or 0)
                    if px > 0:
                        out["price"] = px
                        out["source"] = f"yfinance:{yf_sym}"
                except Exception:
                    pass
            if out["price"] is None:
                r = _http().get(
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_sym}?range=1d&interval=1m",
                    timeout=6, headers={"User-Agent": "Mozilla/5.0"},
                )
                if r.ok:
                    meta = (r.json().get("chart", {}).get("result") or [{}])[0].get("meta", {})
                    px = float(meta.get("regularMarketPrice", 0) or 0)
                    if px > 0:
                        out["price"] = px
                        out["source"] = f"yahoo:{yf_sym}"
    except Exception as e:
        logging.debug(f"[microstructure] {inst}: {e}")

    # Never cache failed ("default") quotes so transient blips recover on the next call.
    if out["price"] is not None:
        _MICRO_CACHE[inst] = {"_ts": now_s, "data": dict(out)}
    return out


def _fred_series(series_id: str, ttl_sec: float = 1800.0) -> List[Tuple[str, float]]:
    now_s = time.time()
    cached = _FRED_CACHE.get(series_id)
    if cached and (now_s - cached[0]) < ttl_sec:
        return cached[1]
    r = _http().get(
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
        timeout=10,
    )
    if not r.ok:
        return cached[1] if cached else []
    out: List[Tuple[str, float]] = []
    for ln in r.text.strip().splitlines()[1:]:
        if not ln.strip():
            continue
        parts = ln.split(",")
        if len(parts) < 2:
            continue
        try:
            out.append((parts[0].strip(), float(parts[1])))
        except (TypeError, ValueError):
            continue
    _FRED_CACHE[series_id] = (now_s, out)
    return out


def _fred_last(series_id: str, obs_lookback: int = 6) -> Optional[Tuple[float, float]]:
    try:
        vals = _fred_series(series_id)
        if len(vals) < 2:
            return None
        last = vals[-1][1]
        idx = max(0, len(vals) - 1 - obs_lookback)
        base = vals[idx][1]
        return (last, round(last - base, 3))
    except Exception:
        return None


# ==============================================================================
# DATA FETCHERS & OHLC INTEGRITY SANITIZATION
# ==============================================================================
def flatten_yf(df: Any) -> Any:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_yf(symbol: str, interval: str, period: str, min_bars: int) -> Optional[Any]:
    if not HAS_YF or not HAS_DATA_LIBS:
        return None
    for attempt in range(2):
        try:
            df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
            if df is None or df.empty:
                time.sleep(0.5)
                continue
            df = flatten_yf(df)
            cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
            df = df[cols].copy()
            if "Volume" not in df.columns:
                df["Volume"] = 0.0
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            if df.index.tzinfo is None:
                df.index = df.index.tz_localize("UTC")
            else:
                df.index = df.index.tz_convert("UTC")
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df if len(df) >= min_bars else None
        except Exception:
            if attempt == 0:
                time.sleep(0.6)
    return None


def fetch_twelvedata(symbol: str, interval: str, outputsize: int, min_bars: int) -> Optional[Any]:
    if not TWELVEDATA_API_KEY or not HAS_DATA_LIBS:
        return None
    iv_map = {"15m": "15min", "1h": "1h", "4h": "4h"}
    td_iv = iv_map.get(interval)
    if not td_iv:
        return None
    try:
        all_values: List[Dict[str, Any]] = []
        end_date: Optional[str] = None
        max_pages = 2 if outputsize >= 4000 else 1
        for page in range(max_pages):
            params: Dict[str, Any] = {
                "symbol": symbol, "interval": td_iv, "outputsize": min(outputsize, 5000),
                "timezone": "UTC", "apikey": TWELVEDATA_API_KEY,
            }
            if end_date:
                params["end_date"] = end_date
            r = _http().get("https://api.twelvedata.com/time_series", params=params, timeout=15)
            if not r.ok:
                break
            payload = r.json()
            values = payload.get("values")
            if not isinstance(values, list) or not values:
                if page == 0 and payload.get("status") == "error":
                    logging.warning(f"[twelvedata] {symbol} {interval}: {payload.get('message', 'API error')}")
                break
            all_values.extend(values)
            if len(all_values) >= outputsize or len(values) < 500:
                break
            oldest_dt = str(values[-1].get("datetime") or "").strip()
            if not oldest_dt or oldest_dt == end_date:
                break
            end_date = oldest_dt
            time.sleep(0.4)

        if len(all_values) < min_bars:
            return None
        rows = [
            {
                "ts": pd.Timestamp(v["datetime"], tz="UTC"),
                "Open": float(v["open"]), "High": float(v["high"]),
                "Low": float(v["low"]), "Close": float(v["close"]),
                "Volume": float(v.get("volume") or 0.0),
            }
            for v in all_values
        ]
        df = pd.DataFrame(rows).set_index("ts").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df if len(df) >= min_bars else None
    except Exception:
        return None


def _paxg_klines_to_df(rows: List[List[Any]]) -> Optional[Any]:
    if not rows:
        return None
    recs = [
        {
            "ts": pd.Timestamp(int(k[0]), unit="ms", tz="UTC"),
            "Open": float(k[1]), "High": float(k[2]), "Low": float(k[3]),
            "Close": float(k[4]), "Volume": float(k[5]),
        }
        for k in rows
    ]
    df = pd.DataFrame(recs).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df if len(df) else None


def fetch_paxg(symbol: str, min_bars: int, max_batches: int = 6) -> Optional[Any]:
    if not HAS_DATA_LIBS:
        return None
    all_rows: List[List[Any]] = []
    end_ms: Optional[int] = None
    per_batch_limit = min(1000, max(min_bars + 10, 50)) if max_batches == 1 else 1000
    try:
        for _ in range(max_batches):
            params: Dict[str, Any] = {"symbol": symbol, "interval": "1h", "limit": per_batch_limit}
            if end_ms is not None:
                params["endTime"] = end_ms
            data = None
            delay = 0.6
            for _ in range(3):
                try:
                    r = _http().get("https://api.binance.com/api/v3/klines", params=params, timeout=20)
                    if r.status_code in (401, 403, 451):
                        logging.info(f"[paxg] binance HTTP {r.status_code} (geo/access block) — skipping immediately")
                        return None
                    if r.status_code == 429:
                        time.sleep(delay)
                        delay = min(delay * 2, 5.0)
                        continue
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception:
                    time.sleep(delay)
                    delay = min(delay * 2, 4.0)
            if not isinstance(data, list) or not data:
                break
            all_rows = list(data) + all_rows
            earliest_open = int(data[0][0])
            if end_ms is not None and earliest_open >= end_ms:
                break
            end_ms = earliest_open - 1
            if len(all_rows) >= min_bars:
                break
            time.sleep(0.15)
        df = _paxg_klines_to_df(all_rows)
        if df is None or len(df) < min_bars:
            return None
        return df
    except Exception as e:
        logging.warning(f"[paxg] fetch failed: {e}")
        return None


def fetch_kraken_paxg(min_bars: int, interval_min: int = 60) -> Optional[Any]:
    if not HAS_DATA_LIBS:
        return None
    try:
        r = _http().get(
            "https://api.kraken.com/0/public/OHLC",
            params={"pair": "PAXGUSD", "interval": interval_min}, timeout=20,
        )
        res = (r.json() or {}).get("result", {})
        key = next((k for k in res if k != "last"), None)
        rows = res.get(key) if key else None
        if not rows:
            return None
        recs = [
            {
                "ts": pd.Timestamp(int(x[0]), unit="s", tz="UTC"),
                "Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]),
                "Close": float(x[4]), "Volume": float(x[6]),
            }
            for x in rows
        ]
        df = pd.DataFrame(recs).set_index("ts").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df if len(df) >= min_bars else None
    except Exception as e:
        logging.warning(f"[kraken-paxg] fetch failed: {e}")
        return None


def fetch_coinbase(product: str, granularity: int, min_bars: int, max_batches: int = 2) -> Optional[Any]:
    if not HAS_DATA_LIBS:
        return None
    try:
        by_ts: Dict[int, List[Any]] = {}
        end_dt = now_utc()
        for b in range(max_batches):
            if b > 0:
                time.sleep(0.15 if max_batches > 4 else 0.05)
            start_dt = pd.Timestamp(end_dt) - pd.Timedelta(seconds=granularity * 290)
            url = (
                f"https://api.exchange.coinbase.com/products/{product}/candles"
                f"?granularity={granularity}"
                f"&start={start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}"
                f"&end={end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}"
            )
            data = None
            delay = 0.6
            for _ in range(3):
                try:
                    r = _http().get(url, timeout=20)
                    if r.status_code == 429:
                        time.sleep(delay)
                        delay = min(delay * 2, 5.0)
                        continue
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception:
                    time.sleep(delay)
                    delay = min(delay * 2, 4.0)
            if isinstance(data, list) and data:
                for row in data:
                    ts_k = int(row[0])
                    if ts_k not in by_ts:
                        by_ts[ts_k] = row
            else:
                break
            end_dt = start_dt.to_pydatetime()
            if max_batches <= 2 and len(by_ts) >= min_bars + 60:
                break
        if not by_ts:
            return None
        arr = sorted(by_ts.values(), key=lambda x: x[0])
        df = pd.DataFrame(arr, columns=["ts", "Low", "High", "Open", "Close", "Volume"])
        for c in ["Low", "High", "Open", "Close", "Volume"]:
            df[c] = df[c].astype(float)
        df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df if len(df) >= min_bars else None
    except Exception:
        return None


def sanitize_and_drop_unclosed(
    df: Any,
    interval: str,
    bar_sec: int,
    min_bars: int,
    instrument: str,
    check_stale: bool = True,
) -> Optional[Any]:
    if df is None or df.empty:
        return None
    df = df.copy()
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Enforce structural OHLC integrity to prevent corrupted/zero candles from poisoning ATR/SL.
    valid_ohlc = (
        np.isfinite(df["Open"]) & np.isfinite(df["High"]) & np.isfinite(df["Low"]) & np.isfinite(df["Close"])
        & (df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)
        & (df["High"] >= df["Low"])
        & (df["High"] >= df["Open"]) & (df["High"] >= df["Close"])
        & (df["Low"] <= df["Open"]) & (df["Low"] <= df["Close"])
    )
    df = df[valid_ohlc]
    if df.empty:
        return None

    now_ts = pd.Timestamp.now(tz="UTC")
    df = df[df.index <= now_ts + pd.Timedelta(seconds=60)]
    if df.empty:
        return None

    last_open = df.index[-1]
    if (now_ts - last_open).total_seconds() < bar_sec:
        df = df.iloc[:-1].copy()
    if len(df) < min_bars:
        return None
    if check_stale:
        last_close = df.index[-1] + pd.Timedelta(seconds=bar_sec)
        age_min = (now_ts - last_close).total_seconds() / 60.0
        limit = GLOBAL["stale_max_min"].get(interval, 150)
        if not market_open(instrument, for_monitoring=True):
            limit = max(limit, GLOBAL["closed_stale_extra_min"])
        if age_min > limit:
            logging.info(f"[sanitize] {instrument} {interval} stale closed age={age_min:.0f}m > {limit}m")
            return None
    return df


def resample_ohlcv(df: Any, rule_sec: int) -> Optional[Any]:
    if df is None or df.empty:
        return None
    freq = "4h" if rule_sec == 14400 else f"{rule_sec}s"
    agg = df.resample(freq, origin="epoch").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum",
    }).dropna(subset=["Open", "High", "Low", "Close"])
    return agg if not agg.empty else None


def _fetch_from_src(
    src: Dict[str, Any],
    instrument: str,
    mode: str,
    history: bool,
    min_bars_override: Optional[int] = None,
) -> Tuple[Optional[Any], Optional[Any]]:
    tf = TIMEFRAMES[mode]
    df_htf = df_ent = None
    check_stale = not history

    if mode == "SWING":
        min_ent = min_bars_override if min_bars_override else (500 if history else tf["min_bars_entry"])
        min_htf = max(4, min_bars_override // 4) if min_bars_override else tf["min_bars_htf"]
        if src["type"] == "twelvedata":
            df_ent = fetch_twelvedata(src["symbol"], "1h", 5000 if history else 400, min_ent)
        elif src["type"] == "yfinance":
            p_ent = "720d" if history else ("30d" if min_bars_override else tf["period_entry"])
            df_ent = fetch_yf(src["symbol"], "1h", p_ent, min_ent)
        elif src["type"] == "coinbase":
            b_ent = 20 if history else (1 if min_bars_override else 4)
            df_ent = fetch_coinbase(src["symbol"], 3600, min_ent, max_batches=b_ent)
        elif src["type"] == "paxg":
            tgt = max(min_ent, 5000) if history else min_ent
            df_ent = fetch_paxg(src["symbol"], tgt, max_batches=7 if history else (1 if min_bars_override else 2))
        elif src["type"] == "kraken":
            df_ent = fetch_kraken_paxg(min_ent, interval_min=int(tf["entry_sec"] // 60))

        df_ent = sanitize_and_drop_unclosed(df_ent, tf["entry"], tf["entry_sec"], min_ent, instrument, check_stale)
        # Apply live spot calibration offset ONLY for live/monitoring, never shifting 5000h historical backtest bars.
        if df_ent is not None and (not history) and src.get("spot_calibrate") and instrument == "XAUUSD":
            spot = _fetch_spot_xau()
            if spot and spot.get("mid"):
                off = round(float(spot["mid"]) - float(df_ent["Close"].iloc[-1]), 2)
                cap = 0.005 * float(spot["mid"])
                if off != 0.0 and abs(off) <= cap:
                    for _c in ("Open", "High", "Low", "Close"):
                        df_ent[_c] = (df_ent[_c] + off).round(2)
                    logging.info(f"[spot-cal] {instrument} {src['name']} offset={off:+.2f} (src={spot['source']})")
                elif abs(off) > cap:
                    logging.warning(f"[spot-cal] {instrument} {src['name']} offset {off:+.2f} > cap ±{cap:.2f} -> ditolak")
                    df_ent = None
        if df_ent is not None:
            df_htf = resample_ohlcv(df_ent, tf["htf_sec"])
            df_htf = sanitize_and_drop_unclosed(df_htf, tf["htf"], tf["htf_sec"], min_htf, instrument, check_stale)
    else:
        min_ent = min_bars_override if min_bars_override else (450 if history else tf["min_bars_entry"])
        min_htf = max(4, min_bars_override // 4) if min_bars_override else (220 if history else tf["min_bars_htf"])
        if src["type"] == "twelvedata":
            df_htf = fetch_twelvedata(src["symbol"], tf["htf"], 1500 if history else 300, min_htf)
            df_ent = fetch_twelvedata(src["symbol"], tf["entry"], 5000 if history else 350, min_ent)
        elif src["type"] == "yfinance":
            p_htf = "720d" if history else tf["period_htf"]
            p_ent = "59d" if history else tf["period_entry"]
            df_htf = fetch_yf(src["symbol"], tf["htf"], p_htf, min_htf)
            df_ent = fetch_yf(src["symbol"], tf["entry"], p_ent, min_ent)
        elif src["type"] == "coinbase":
            g_htf = COINBASE_GRAN.get(tf["htf"])
            g_ent = COINBASE_GRAN.get(tf["entry"])
            if g_htf and g_ent:
                df_htf = fetch_coinbase(src["symbol"], g_htf, min_htf, max_batches=8 if history else (1 if min_bars_override else 2))
                df_ent = fetch_coinbase(src["symbol"], g_ent, min_ent, max_batches=20 if history else (1 if min_bars_override else 2))
        df_htf = sanitize_and_drop_unclosed(df_htf, tf["htf"], tf["htf_sec"], min_htf, instrument, check_stale)
        df_ent = sanitize_and_drop_unclosed(df_ent, tf["entry"], tf["entry_sec"], min_ent, instrument, check_stale)

    if df_htf is not None and df_ent is not None:
        mul, off = src.get("multiplier", 1.0), src.get("offset", 0.0)
        if mul != 1.0 or off != 0.0:
            for df_x in (df_htf, df_ent):
                for col in ["Open", "High", "Low", "Close"]:
                    df_x[col] = df_x[col] * mul + off
        return df_htf, df_ent
    return None, None


_ORIG_FETCH_FROM_SRC = _fetch_from_src


def fetch_pair_locked(
    instrument: str,
    mode: str,
    history: bool = False,
    preferred_source: Optional[str] = None,
    min_bars_override: Optional[int] = None,
    allow_fallback_if_locked_fails: bool = False,
) -> Tuple[Optional[Any], Optional[Any], Optional[str]]:
    use_cache = (_fetch_from_src is _ORIG_FETCH_FROM_SRC)
    cache_key = (instrument, mode, bool(history), preferred_source, min_bars_override, bool(allow_fallback_if_locked_fails))
    ttl = 600.0 if history else 90.0
    if use_cache and cache_key in _PAIR_DF_CACHE:
        ts_c, h_df, e_df, s_id = _PAIR_DF_CACHE[cache_key]
        if (time.time() - ts_c) < ttl:
            return h_df, e_df, s_id

    groups = list(INSTRUMENTS[instrument]["source_groups"])
    if preferred_source:
        pref_name = preferred_source.split(":")[0]
        matched = [g for g in groups if g["name"] == pref_name]
        if matched:
            pref_basis = matched[0].get("basis_group")
            # Enforce same-basis fallback only: never switch Spot XAU -> COMEX Futures GC=F mid-trade!
            others = [
                g for g in groups
                if g["name"] != pref_name and (pref_basis is None or g.get("basis_group") == pref_basis)
            ]
            groups = matched + (others if allow_fallback_if_locked_fails else [])
    elif history:
        groups = sorted(groups, key=lambda g: 0 if g["type"] in ("twelvedata", "paxg", "kraken", "coinbase") else 1)
    best_pair: Optional[Tuple[Any, Any, str]] = None
    best_len = -1
    for src in groups:
        df_htf, df_ent = _fetch_from_src(src, instrument, mode, history, min_bars_override=min_bars_override)
        if df_htf is not None and df_ent is not None:
            src_id = f"{src['name']}:{src['symbol']}"
            if not history or preferred_source is not None:
                if use_cache:
                    _PAIR_DF_CACHE[cache_key] = (time.time(), df_htf, df_ent, src_id)
                return df_htf, df_ent, src_id
            cur_len = len(df_ent)
            if cur_len >= WF_FOUR_FOLD_MIN_BARS:
                if use_cache:
                    _PAIR_DF_CACHE[cache_key] = (time.time(), df_htf, df_ent, src_id)
                return df_htf, df_ent, src_id
            if cur_len > best_len:
                best_len = cur_len
                best_pair = (df_htf, df_ent, src_id)
    if best_pair is not None:
        if use_cache:
            _PAIR_DF_CACHE[cache_key] = (time.time(), best_pair[0], best_pair[1], best_pair[2])
        return best_pair
    return None, None, None


# ==============================================================================
# INDICATORS & SIGNAL ENGINE
# ==============================================================================
def _hurst_exponent(prices: Any, max_lag: int = 20) -> Optional[float]:
    try:
        p = np.asarray(prices, dtype=float)
        p = p[np.isfinite(p) & (p > 0)]
        if p.size < max_lag * 4:
            return None
        lp = np.log(p)
        lags = np.arange(2, max_lag + 1)
        var = np.array([np.var(lp[l:] - lp[:-l]) for l in lags])
        ok = var > 0
        if ok.sum() < 5:
            return None
        slope = np.polyfit(np.log(lags[ok]), np.log(var[ok]), 1)[0]
        return round(float(0.5 * slope), 3)
    except Exception:
        return None


def compute_indicators(df: Any, vwap_win: int = 24) -> Any:
    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]
    raw_vol = df["Volume"].astype(float)

    causal_pos_vol = raw_vol.where(raw_vol > 0, np.nan).shift(1).rolling(20, min_periods=1).median()
    vol = raw_vol.where(raw_vol > 0, causal_pos_vol).fillna(1.0).clip(lower=1e-9)

    df["ema20"]  = close.ewm(span=20,  adjust=False).mean()
    df["ema50"]  = close.ewm(span=50,  adjust=False).mean()
    df["ema200"] = close.ewm(span=200, min_periods=80, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    df["rsi14"] = 100.0 - (100.0 / (1.0 + gain / (loss + 1e-10)))

    up_move, down_move = high.diff(), -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    rma_tr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / (rma_tr + 1e-10)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / (rma_tr + 1e-10)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    df["plus_di"], df["minus_di"] = plus_di, minus_di
    df["adx14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    net_move = (close - close.shift(20)).abs()
    path_sum = close.diff().abs().rolling(20).sum()
    df["er20"] = (net_move / (path_sum + 1e-10)).fillna(0.0)
    df["atr_pct_rank"] = df["atr14"].rolling(100, min_periods=30).apply(
        lambda s: 0.5 if not np.isfinite(s[-1]) else float(np.mean(s <= s[-1])), raw=True
    ).fillna(0.5)

    med20 = close.shift(1).rolling(20).median()
    mad20 = close.shift(1).rolling(20).apply(lambda s: float(np.median(np.abs(s - np.median(s)))), raw=True)
    # Guard flat/zero-MAD windows using ATR/price floor so z-score cannot explode to +/-1e9.
    mad_scale = np.maximum(mad20 * 1.4826, np.maximum(0.05 * df["atr14"].fillna(0.0), close.abs() * 1e-4))
    df["mad_zscore20"] = ((close - med20) / np.maximum(mad_scale, 1e-9)).fillna(0.0)
    df["slope20"] = df["ema20"].diff(5) / 5.0

    vol_med = raw_vol.shift(1).rolling(20, min_periods=10).median()
    df["vol_ratio"] = np.where((raw_vol > 0) & (vol_med > 0), raw_vol / (vol_med + 1e-9), 1.0)

    tp = (high + low + close) / 3.0
    pv_sum = (tp * vol).rolling(vwap_win, min_periods=1).sum()
    v_sum = vol.rolling(vwap_win, min_periods=1).sum()
    vwap = pv_sum / (v_sum + 1e-9)
    vwap_var = ((tp - vwap) ** 2 * vol).rolling(vwap_win, min_periods=1).sum() / (v_sum + 1e-9)
    vwap_std = np.sqrt(vwap_var.clip(lower=0.0))

    real_v_sum = raw_vol.where(raw_vol > 0, 0.0).rolling(vwap_win, min_periods=1).sum()
    no_real_vol = ~(real_v_sum > 0)
    df["vwap"] = np.where(no_real_vol, np.nan, vwap)
    df["vwap_z"] = np.where(no_real_vol, 0.0, np.where(vwap_std > 1e-9, (close - vwap) / vwap_std, 0.0))

    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_w = 4.0 * bb_std
    kc_w = 3.0 * df["atr14"]
    df["squeeze_ratio"] = np.where(kc_w > 1e-9, bb_w / kc_w, 1.0)
    df["squeeze_ratio"] = df["squeeze_ratio"].fillna(1.0)
    return df


def extract_arrays(df: Any) -> Dict[str, Any]:
    cols = (
        "Open", "High", "Low", "Close", "Volume",
        "ema20", "ema50", "ema200", "atr14", "rsi14",
        "plus_di", "minus_di", "adx14", "er20",
        "atr_pct_rank", "mad_zscore20", "slope20", "vol_ratio",
        "vwap", "vwap_z", "squeeze_ratio",
    )
    return {c: df[c].to_numpy(dtype=float) for c in cols}


def extract_causal_swings(df: Any, lookback: int = 3) -> Tuple[Any, Any]:
    n = len(df)
    highs, lows = df["High"].to_numpy(dtype=float), df["Low"].to_numpy(dtype=float)
    last_sh, last_sl = np.full(n, np.nan), np.full(n, np.nan)
    cur_h = cur_l = np.nan
    for i in range(n):
        k = i - lookback
        if k >= lookback:
            if highs[k] == np.max(highs[k - lookback : k + lookback + 1]):
                cur_h = highs[k]
            if lows[k] == np.min(lows[k - lookback : k + lookback + 1]):
                cur_l = lows[k]
        last_sh[i], last_sl[i] = cur_h, cur_l
    return last_sh, last_sl


def align_htf_idx(htf_close_ts: Any, ent_close_ts: float) -> int:
    return int(np.searchsorted(htf_close_ts, ent_close_ts, side="right")) - 1


def detect_regime_vals(adx: float, er: float, atr: float, rk: float, e20: float, e50: float) -> str:
    if not (math.isfinite(atr) and atr > 0):
        return "UNKNOWN"
    if rk < 0.12 and er < 0.24 and adx < 19.0:
        return "CHOPPY"
    ema_sep_atr = abs(e20 - e50) / max(atr, 1e-9)
    if (
        (adx >= 21.0 and er >= 0.22)
        or (adx >= 26.0 and er >= 0.15 and ema_sep_atr >= 0.35)
        or (er >= 0.35 and ema_sep_atr >= 0.45)
    ):
        return "TREND"
    if adx < 18.0 and er < 0.22:
        return "CHOPPY"
    return "RANGE"


def spike_ok_arr(closes: Any, idx: int) -> bool:
    if idx < 25:
        return True
    win = closes[idx - 24 : idx + 1]
    rets = np.diff(win) / np.maximum(win[:-1], 1e-9)
    base, cur = rets[:-1], float(rets[-1])
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    scale = mad * 1.4826
    if scale <= 1e-6:
        scale = float(np.std(base))
    return abs(cur - med) / max(scale, 0.0005) < GLOBAL["spike_mad_threshold"]


def _fresh_bos_bars_ago_v4(
    htf_a: Dict[str, Any],
    htf_sh: Any,
    htf_sl: Any,
    htf_idx: int,
    direction: str,
) -> Optional[int]:
    def is_broken_at(idx: int, d: str) -> bool:
        sw = htf_sh[idx] if d == "BUY" else htf_sl[idx]
        if not math.isfinite(sw):
            return False
        c, o = float(htf_a["Close"][idx]), float(htf_a["Open"][idx])
        rng = max(float(htf_a["High"][idx]) - float(htf_a["Low"][idx]), 1e-9)
        if abs(c - o) / rng < 0.25:
            return False
        return (c > sw * (1.0 + 1e-5) and c > o) if d == "BUY" else (c < sw * (1.0 - 1e-5) and c < o)

    opp_dir = "SELL" if direction == "BUY" else "BUY"
    max_look = min(int(GLOBAL["bos_fresh_max_bars"]), htf_idx - 1)
    for b in range(0, max_look + 1):
        k = htf_idx - b
        if is_broken_at(k, opp_dir):
            return None
        if is_broken_at(k, direction):
            prev_sw = htf_sh[k - 1] if direction == "BUY" else htf_sl[k - 1]
            if not math.isfinite(prev_sw) or not is_broken_at(k - 1, direction):
                return b
    return None


def evaluate_bar_pair_arrays(
    htf_a: Dict[str, Any], htf_sh: Any, htf_sl: Any, htf_idx: int,
    ent_a: Dict[str, Any], ent_idx: int, threshold: int,
    instrument: Optional[str] = None,
    live_spread_pts: Optional[float] = None,
) -> Tuple[Optional[Tuple[str, int, str, str, Dict[str, float]]], str]:
    don_n = int(GLOBAL["donchian_bars"])
    if htf_idx < 80 or ent_idx < max(60, don_n + 1):
        return None, "warmup<80"
    if not (spike_ok_arr(htf_a["Close"], htf_idx) and spike_ok_arr(ent_a["Close"], ent_idx)):
        return None, "spike_guard"
    if not (math.isfinite(htf_sh[htf_idx]) and math.isfinite(htf_sl[htf_idx])):
        return None, "awaiting_swing"

    atr = float(ent_a["atr14"][ent_idx])
    he200 = float(htf_a["ema200"][htf_idx])
    ec = float(ent_a["Close"][ent_idx])
    if not math.isfinite(atr) or atr <= 0 or not math.isfinite(he200):
        return None, "invalid_atr_or_ema200"

    if instrument is not None:
        base_sp = float(GLOBAL["spread_pts"].get(instrument, 0.0))
        sp = float(live_spread_pts) if live_spread_pts is not None else base_sp
        if base_sp > 0 and sp > float(GLOBAL["max_spread_mult"]) * base_sp:
            return None, f"spread_spike ({sp:.2f}>{GLOBAL['max_spread_mult']*base_sp:.2f})"
        fee_bps = float(GLOBAL["taker_fee_bps"].get(instrument, 0.0))
        fee_pts = ec * fee_bps / 10000.0
        rt_cost = sp + 2.0 * float(GLOBAL["slippage_pts"].get(instrument, 0.0)) + 2.0 * fee_pts
        cost_mult_req = float(GLOBAL["min_atr_cost_mult_fee"] if fee_bps > 0 else GLOBAL["min_atr_cost_mult"])
        if rt_cost > 0 and atr < cost_mult_req * rt_cost:
            return None, f"low_atr_vs_cost ({atr:.2f}<{cost_mult_req*rt_cost:.2f})"

    adx = float(htf_a["adx14"][htf_idx])
    prev_adx = float(htf_a["adx14"][htf_idx - 2])
    er = float(htf_a["er20"][htf_idx])
    htf_atr = float(htf_a["atr14"][htf_idx])
    htf_rk = float(htf_a["atr_pct_rank"][htf_idx])
    he20 = float(htf_a["ema20"][htf_idx])
    he50 = float(htf_a["ema50"][htf_idx])
    hc = float(htf_a["Close"][htf_idx])

    regime = detect_regime_vals(adx, er, htf_atr, htf_rk, he20, he50)
    if regime in ("CHOPPY", "UNKNOWN"):
        return None, f"regime={regime} (skip chop)"
    if adx < 18.0 or (math.isfinite(prev_adx) and adx < prev_adx - 3.0 and adx < 24.0):
        return None, f"adx_collapsing ({adx:.1f}<{prev_adx:.1f})"

    htf_trend = 1 if he20 > he50 else -1
    eo = float(ent_a["Open"][ent_idx])
    eh = float(ent_a["High"][ent_idx])
    el = float(ent_a["Low"][ent_idx])
    prev_c = float(ent_a["Close"][ent_idx - 1])

    c_rng = max(eh - el, 1e-9)
    if c_rng > float(GLOBAL["max_candle_atr"]) * atr:
        return None, f"climax_candle ({c_rng/atr:.1f}xATR)"
    close_pos = (ec - el) / c_rng
    body_ratio = abs(ec - eo) / c_rng
    up_wick_r = (eh - max(ec, eo)) / c_rng
    lo_wick_r = (min(ec, eo) - el) / c_rng

    ee20 = float(ent_a["ema20"][ent_idx])
    ee50 = float(ent_a["ema50"][ent_idx])
    slope = float(ent_a["slope20"][ent_idx])
    rsi = float(ent_a["rsi14"][ent_idx])
    mad_z = float(ent_a["mad_zscore20"][ent_idx]) if math.isfinite(ent_a["mad_zscore20"][ent_idx]) else 0.0
    vwap_ok = math.isfinite(ent_a["vwap"][ent_idx])
    vwap = float(ent_a["vwap"][ent_idx]) if vwap_ok else float("nan")
    vwap_z = float(ent_a["vwap_z"][ent_idx]) if vwap_ok else 0.0
    sq_ratio = float(ent_a["squeeze_ratio"][ent_idx])
    pdi = float(htf_a["plus_di"][htf_idx])
    mdi = float(htf_a["minus_di"][htf_idx])
    ent_atr_rk = float(ent_a["atr_pct_rank"][ent_idx])
    dist_e20_atr = abs(ec - ee20) / max(atr, 1e-9)
    htf_dist_atr = abs(hc - he20) / max(htf_atr, 1e-9)
    vol_ratio = float(ent_a["vol_ratio"][ent_idx])
    has_vol = float(ent_a["Volume"][ent_idx]) > 1.5
    hu = _hurst_exponent(ent_a["Close"][max(0, ent_idx - 299) : ent_idx + 1])

    hi20 = float(np.max(ent_a["High"][ent_idx - don_n : ent_idx]))
    lo20 = float(np.min(ent_a["Low"][ent_idx - don_n : ent_idx]))
    vol_ok = (not has_vol) or (vol_ratio >= 1.10)
    hurst_brk_ok = (hu is None) or (hu >= float(GLOBAL["hurst_brk_min"]))
    htf_not_exhausted = htf_dist_atr <= float(GLOBAL["max_htf_dist_ema20_atr"])
    brk_qual_ok = (
        ((regime == "TREND") or (adx >= 20.5 and ent_atr_rk >= 0.35 and sq_ratio >= 0.90 and vol_ok))
        and hurst_brk_ok and htf_not_exhausted
    )

    max_wick = float(GLOBAL["max_wick_ratio"])
    bull_brk = (
        brk_qual_ok and (ec > hi20) and (prev_c <= hi20)
        and (ee20 >= ee50 or ec > ee50)
        and (close_pos >= 0.60) and (body_ratio >= 0.38)
        and (up_wick_r <= max_wick) and (rsi >= 50.0)
        and (dist_e20_atr <= float(GLOBAL["max_dist_ema20_atr"]))
    )
    bear_brk = (
        brk_qual_ok and (ec < lo20) and (prev_c >= lo20)
        and (ee20 <= ee50 or ec < ee50)
        and (close_pos <= 0.40) and (body_ratio >= 0.38)
        and (lo_wick_r <= max_wick) and (rsi <= 50.0)
        and (dist_e20_atr <= float(GLOBAL["max_dist_ema20_atr"]))
    )

    bull_pb = (
        regime == "TREND" and htf_trend == 1 and hc > he50 and hc > he200 and pdi > mdi
        and ee20 > ee50 and slope > 0
        and (ee50 - 0.35 * atr) <= el <= (ee20 + 0.25 * atr)
        and ec > ee20 and ec > eo and close_pos >= 0.62 and body_ratio >= 0.40
        and (up_wick_r <= max_wick) and 42.0 <= rsi <= 65.0
    )
    bear_pb = (
        regime == "TREND" and htf_trend == -1 and hc < he50 and hc < he200 and mdi > pdi
        and ee20 < ee50 and slope < 0
        and (ee20 - 0.25 * atr) <= eh <= (ee50 + 0.35 * atr)
        and ec < ee20 and ec < eo and close_pos <= 0.38 and body_ratio >= 0.40
        and (lo_wick_r <= max_wick) and 35.0 <= rsi <= 58.0
    )

    bos_buy = _fresh_bos_bars_ago_v4(htf_a, htf_sh, htf_sl, htf_idx, "BUY")
    bos_sell = _fresh_bos_bars_ago_v4(htf_a, htf_sh, htf_sl, htf_idx, "SELL")

    sb = ss = 0
    if htf_trend == 1 and hc > he50:
        sb += 18
    elif htf_trend == 1:
        sb += 8
    if htf_trend == -1 and hc < he50:
        ss += 18
    elif htf_trend == -1:
        ss += 8

    if hc > he200 and he50 > he200:
        sb += 18
    elif hc > he200:
        sb += 10
    if hc < he200 and he50 < he200:
        ss += 18
    elif hc < he200:
        ss += 10

    if bull_brk or bull_pb:
        sb += 24
    if bear_brk or bear_pb:
        ss += 24

    if bos_buy is not None:
        sb += 10 if bos_buy <= 6 else 6
    if bos_sell is not None:
        ss += 10 if bos_sell <= 6 else 6

    if pdi > mdi:
        sb += 12 if regime == "TREND" else 6
    if mdi > pdi:
        ss += 12 if regime == "TREND" else 6

    if ec > ee20 and slope > 0:
        sb += 8
    if ec < ee20 and slope < 0:
        ss += 8

    if vwap_ok:
        if ec >= vwap and vwap_z <= 1.8:
            sb += 5
        if ec <= vwap and vwap_z >= -1.8:
            ss += 5

    if (bull_brk or bull_pb) and has_vol and vol_ratio >= 1.25:
        sb += 5
    if (bear_brk or bear_pb) and has_vol and vol_ratio >= 1.25:
        ss += 5

    sb = normalize_signal_score(sb, vwap_ok, has_vol)
    ss = normalize_signal_score(ss, vwap_ok, has_vol)

    hu_s = f"{hu:.2f}" if hu is not None else "n/a"
    diag = f"regime={regime} adx={adx:.1f} er={er:.2f} hu={hu_s} rsi={rsi:.1f} vwap_z={vwap_z:+.1f} sb={sb} ss={ss}"

    if htf_trend == 1 and sb >= threshold and sb >= ss + 10:
        direction, score = "BUY", sb
    elif htf_trend == -1 and ss >= threshold and ss >= sb + 10:
        direction, score = "SELL", ss
    else:
        return None, f"{diag} (score<{threshold})"

    setup_name: Optional[str] = None
    if direction == "BUY":
        setup_name = "BREAKOUT" if bull_brk else ("PULLBACK" if bull_pb else None)
    else:
        setup_name = "BREAKOUT" if bear_brk else ("PULLBACK" if bear_pb else None)

    if setup_name is None:
        return None, f"{diag} (no breakout/pullback)"
    if (direction == "BUY" and (hc <= he200 or hc <= he50)) or (direction == "SELL" and (hc >= he200 or hc >= he50)):
        return None, f"{diag} (counter-HTF EMA50/200)"
    if direction == "BUY" and (rsi > GLOBAL["rsi_max_buy"] or mad_z > GLOBAL["mad_z_max_abs"] or vwap_z > GLOBAL["vwap_z_max_abs"]):
        return None, f"{diag} (overextended BUY)"
    if direction == "SELL" and (rsi < GLOBAL["rsi_min_sell"] or mad_z < -GLOBAL["mad_z_max_abs"] or vwap_z < -GLOBAL["vwap_z_max_abs"]):
        return None, f"{diag} (overextended SELL)"

    if direction == "BUY" and htf_sh[htf_idx] > ec:
        room = (float(htf_sh[htf_idx]) - ec) / max(atr, 1e-9)
        if room < float(GLOBAL["min_room_swing_atr"]):
            return None, f"{diag} (blocked_by_htf_sh {room:.2f}xATR)"
    if direction == "SELL" and htf_sl[htf_idx] < ec:
        room = (ec - float(htf_sl[htf_idx])) / max(atr, 1e-9)
        if room < float(GLOBAL["min_room_swing_atr"]):
            return None, f"{diag} (blocked_by_htf_sl {room:.2f}xATR)"

    return (direction, int(min(100, score)), regime, setup_name, {
        "atr": atr, "rsi": rsi, "mad_z": mad_z, "vwap_z": vwap_z, "adx": adx,
        "er": er, "hurst": (hu if hu is not None else 0.5), "entry": ec,
    }), diag


def compute_signal_tier_scale(score: int, regime: str, enabled: bool = True) -> float:
    """Deterministic conviction risk multiplier bounded to [0.85, 1.15]."""
    if not enabled:
        return 1.0
    if score >= 85 and regime == "TREND":
        return 1.15
    if score >= 80:
        return 1.05
    if score >= 70:
        return 1.00
    return 0.85


def market_session_tag(inst: str, ref: Optional[datetime] = None) -> str:
    if INSTRUMENTS.get(inst, {}).get("kind") == "crypto":
        return "CRYPTO 24/7"
    now_dt = ref or now_utc()
    ldn_h = now_dt.astimezone(LDN_TZ).hour
    ny_h = now_dt.astimezone(NY_TZ).hour
    in_ldn = 8 <= ldn_h < 16
    in_ny = 8 <= ny_h < 17
    if in_ldn and in_ny:
        return "LONDON+NY"
    if in_ny:
        return "NEW_YORK"
    if in_ldn:
        return "LONDON"
    return "ASIA/OFFPEAK"


def compute_signal_analytics(sig: Dict[str, Any], drift_frac: float = MAX_ENTRY_DRIFT_FRAC) -> Dict[str, float]:
    entry = float(sig["entry"])
    sl = float(sig["sl"])
    tp2 = float(sig["tp2"])
    sl_pts = abs(entry - sl)
    tp2_pts = abs(tp2 - entry)
    rr_tp2 = round(tp2_pts / sl_pts, 2) if sl_pts > 1e-9 else 0.0
    drift = sl_pts * float(drift_frac)
    dec = int(INSTRUMENTS.get(str(sig.get("instrument", "")), {}).get("contract", {}).get("decimals", 2))
    return {
        "sl_pts": round(sl_pts, dec),
        "tp2_pts": round(tp2_pts, dec),
        "rr_tp2": rr_tp2,
        "entry_zone_low": round(entry - drift, dec),
        "entry_zone_high": round(entry + drift, dec),
    }


def build_walkforward_folds(
    n_ent: int,
    min_bars_4fold: int = 4500,
    purge_bars: int = 12,
) -> Tuple[List[Tuple[int, int, int]], int]:
    """Build purged walk-forward (is_end, oos_start, oos_end) tuples preventing IS->OOS trade bleed."""
    usable = max(0, n_ent - 80)
    purge = max(0, int(purge_bars))
    if n_ent >= min_bars_4fold:
        raw = [
            (80 + int(usable * 0.500), 80 + int(usable * 0.625)),
            (80 + int(usable * 0.625), 80 + int(usable * 0.750)),
            (80 + int(usable * 0.750), 80 + int(usable * 0.875)),
            (80 + int(usable * 0.875), n_ent),
        ]
        req = 2
    else:
        raw = [
            (80 + int(usable * 0.500), 80 + int(usable * 0.750)),
            (80 + int(usable * 0.750), n_ent),
        ]
        req = 1
    folds = [(is_end, min(is_end + purge, oos_end), oos_end) for is_end, oos_end in raw]
    return folds, req


def normalize_signal_score(raw_score: int, has_vwap: bool, has_vol: bool) -> int:
    """Scale score to 0..100 so zero-volume spot feeds (e.g. XAU/USD, NDX) are not penalized -10 pts."""
    avail_max = 90 + (5 if has_vwap else 0) + (5 if has_vol else 0)
    if avail_max >= 100 or raw_score <= 0:
        return int(min(100, max(0, raw_score)))
    return int(min(100, round(raw_score * 100.0 / float(avail_max))))


def calc_lot(
    balance: float,
    risk_pct: float,
    sl_dist: float,
    contract: Dict[str, Any],
) -> Tuple[float, float, bool, bool]:
    risk_amt = balance * (risk_pct / 100.0)
    if not math.isfinite(sl_dist) or sl_dist <= 0 or not math.isfinite(balance) or balance <= 0:
        return float(contract["min_lot"]), round(max(0.0, risk_amt), 2), True, True
    raw = risk_amt / (sl_dist * float(contract["pip_value_per_lot"]))
    step_dec = Decimal(str(contract["lot_step"]))
    min_dec = Decimal(str(contract["min_lot"]))
    max_dec = Decimal(str(contract["max_lot"]))
    raw_dec = Decimal(str(raw))
    steps = (raw_dec / step_dec).to_integral_value(rounding=ROUND_FLOOR)
    lot_dec = max(min_dec, min(max_dec, steps * step_dec))
    lot = float(lot_dec)
    actual_risk = lot * sl_dist * float(contract["pip_value_per_lot"])
    warn = raw < float(contract["min_lot"]) and actual_risk > risk_amt * 1.25
    reject = raw < float(contract["min_lot"]) and actual_risk > risk_amt * float(ACCOUNT["max_risk_overshoot"])
    return lot, round(actual_risk, 2), warn, reject


def compute_weighted_exit_r(
    direction: str,
    entry: float,
    initial_sl: float,
    tp1: float,
    tp2: float,
    exit_px: float,
    tp1_hit: bool,
    tp2_hit: bool,
    tp1_r: float,
    taker_fee_bps: float,
    manual_exit: bool = False,
) -> float:
    orig_risk = max(abs(entry - initial_sl), 1e-9)
    if manual_exit:
        gross_r = ((exit_px - entry) if direction == "BUY" else (entry - exit_px)) / orig_risk
        fee_r = (entry + max(0.0, float(exit_px))) * (taker_fee_bps / 10000.0) / orig_risk
        return round(gross_r - fee_r, 4)

    tp2_r = abs(tp2 - entry) / orig_risk
    tail_r = ((exit_px - entry) if direction == "BUY" else (entry - exit_px)) / orig_risk

    if tp2_hit:
        gross_r = 0.50 * tp1_r + 0.25 * tp2_r + 0.25 * tail_r
        weighted_exit_px = 0.50 * tp1 + 0.25 * tp2 + 0.25 * exit_px
    elif tp1_hit:
        gross_r = 0.50 * tp1_r + 0.50 * tail_r
        weighted_exit_px = 0.50 * tp1 + 0.50 * exit_px
    else:
        gross_r = tail_r
        weighted_exit_px = exit_px

    fee_r = (entry + max(0.0, float(weighted_exit_px))) * (taker_fee_bps / 10000.0) / orig_risk
    return round(gross_r - fee_r, 4)


def validate_price_order(sig: Dict[str, Any]) -> bool:
    e, s1 = float(sig["entry"]), float(sig["sl"])
    t1, t2, t3 = float(sig["tp1"]), float(sig["tp2"]), float(sig["tp3"])
    if not all(math.isfinite(x) and x > 0 for x in (e, s1, t1, t2, t3)):
        return False
    if sig["direction"] == "BUY":
        return s1 < e < t1 < t2 < t3
    return s1 > e > t1 > t2 > t3


def load_calibrated_params() -> Dict[str, Any]:
    if os.path.exists(PARAMS_PATH):
        try:
            with open(PARAMS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception as exc:
            logging.error(f"[cal-load] GAGAL baca {PARAMS_PATH}: {exc} — fail-closed semua pair terkalibrasi")
            return {
                f"{inst}:{mode}": {"enabled": False, "reason": "corrupt_calibrated_params"}
                for inst in INSTRUMENTS
                for mode in ("SCALPING", "SWING")
            }
    return {}


def load_committee_params() -> Dict[str, Any]:
    if os.path.exists(COMMITTEE_PARAMS_PATH):
        try:
            with open(COMMITTEE_PARAMS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception as exc:
            logging.warning(f"[committee-load] gagal baca {COMMITTEE_PARAMS_PATH}: {exc}")
            return {}
    return {}


def _to_epoch_sec(idx: Any) -> Any:
    base = pd.Timestamp("1970-01-01", tz="UTC")
    utc_idx = idx.tz_localize("UTC") if idx.tzinfo is None else idx.tz_convert("UTC")
    return ((utc_idx - base) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


# ==============================================================================
# NEWS GATE & RISK BRAKES
# ==============================================================================
def _parse_ff_datetime(date_s: str, time_s: str, tz_name: str = "UTC") -> Optional[datetime]:
    d_clean = date_s.strip()
    t_clean = time_s.strip()
    if not d_clean or not t_clean:
        return None
    if t_clean.lower() in ("all day", "tentative", "day"):
        return None
    try:
        src_tz = timezone.utc if tz_name.upper() in ("UTC", "GMT", "Z") else ZoneInfo(tz_name)
    except Exception:
        src_tz = timezone.utc
    dt_str = f"{d_clean} {t_clean}"
    for fmt in (
        "%m-%d-%Y %I:%M%p", "%m-%d-%Y %H:%M:%S", "%m-%d-%Y %H:%M",
        "%Y-%m-%d %I:%M%p", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
        "%b %d, %Y %I:%M%p", "%b %d, %Y %H:%M",
    ):
        try:
            return datetime.strptime(dt_str, fmt).replace(tzinfo=src_tz).astimezone(timezone.utc)
        except Exception:
            continue
    return None


def _parse_ff_xml(xml_bytes: bytes, tz_name: str = "UTC") -> Tuple[bool, List[Tuple[str, str]]]:
    if not xml_bytes or len(xml_bytes) > 2_000_000:
        return False, []
    head = xml_bytes[:1024].upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        logging.warning("[news-gate] rejected unsafe XML containing DOCTYPE/ENTITY")
        return False, []
    try:
        root = ET.fromstring(xml_bytes)
    except Exception as _e:
        logging.warning(f"[news-gate] parse error: {type(_e).__name__}: {_e}")
        return False, []
    parsed: List[Tuple[str, str]] = []
    for ev in root.iter("event"):
        try:
            if (ev.findtext("country") or "").strip() != "USD":
                continue
            if (ev.findtext("impact") or "").strip().lower() != "high":
                continue
            title = (ev.findtext("title") or "").strip()
            dt = _parse_ff_datetime(ev.findtext("date") or "", ev.findtext("time") or "", tz_name=tz_name)
            if title and dt:
                parsed.append((dt.strftime("%Y-%m-%dT%H:%M:%SZ"), title))
        except Exception:
            continue
    return True, parsed


def state_get(conn: sqlite3.Connection, key: str, default: Optional[str] = None) -> Optional[str]:
    row = conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def state_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO state(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )


def state_get_cache(key: str) -> Optional[str]:
    conn = _state_conn_ref.get("conn")
    if conn is None:
        return None
    return state_get(conn, key)


def fetch_news_events() -> List[Tuple[str, str]]:
    now_s = time.time()
    if _NEWS_CACHE["events"] is not None and (now_s - float(_NEWS_CACHE["ts"])) < 900:
        return _NEWS_CACHE["events"]

    events: Optional[List[Tuple[str, str]]] = None
    try:
        r = _http().get(NEWS_FEED_URL, timeout=8)
        if r.ok:
            parse_ok, parsed = _parse_ff_xml(r.content, tz_name=NEWS_FEED_TZ)
            if parse_ok:
                events = parsed
    except Exception as _e:
        logging.warning(f"[news-gate] fetch error: {type(_e).__name__}: {_e}")

    if events is not None:
        _NEWS_CACHE["events"], _NEWS_CACHE["ts"] = events, now_s
        _NEWS_FALLBACK["mode"], _NEWS_FALLBACK["age_h"] = "live", 0.0
        conn = _state_conn_ref.get("conn")
        if conn is not None:
            try:
                state_set(conn, "news_cache", json.dumps({
                    "ts": now_s,
                    "events": [{"ts": ts_s, "title": t} for ts_s, t in events],
                }))
            except Exception:
                pass
        return events

    try:
        cached = json.loads(state_get_cache("news_cache") or "null")
        if cached and (now_s - float(cached.get("ts", 0))) < 7 * 24 * 3600:
            age_h = (now_s - float(cached.get("ts", 0))) / 3600.0
            if age_h > NEWS_STALE_MAX_AGE_H:
                logging.warning(
                    f"[news-gate] cache berita USANG {age_h:.1f}j (> {NEWS_STALE_MAX_AGE_H:.0f}j) — "
                    f"set BOT_NEWS_STALE_BLOCK=1 utk fail-closed"
                )
            else:
                logging.warning("[news-gate] feed unreachable: using cached calendar")
            _NEWS_FALLBACK["mode"], _NEWS_FALLBACK["age_h"] = "cache", age_h
            events = [(e["ts"], e["title"]) for e in cached.get("events", [])]
    except Exception:
        events = []
        _NEWS_FALLBACK["mode"], _NEWS_FALLBACK["age_h"] = "none", 999.0
    if events is None:
        events = []
        _NEWS_FALLBACK["mode"], _NEWS_FALLBACK["age_h"] = "none", 999.0
    _NEWS_CACHE["events"], _NEWS_CACHE["ts"] = events, now_s
    return events


def news_blackout(inst: str, now: Optional[datetime] = None) -> bool:
    if INSTRUMENTS[inst]["kind"] == "crypto":
        return False
    ref = now or now_utc()
    for iso, _title in fetch_news_events():
        dt = _parse_ts(iso)
        if abs((ref - dt).total_seconds()) <= NEWS_BLOCK_MIN * 60.0:
            return True
    if (
        NEWS_STALE_BLOCK
        and str(_NEWS_FALLBACK.get("mode")) == "cache"
        and float(_NEWS_FALLBACK.get("age_h", 0.0)) > NEWS_STALE_MAX_AGE_H
    ):
        return True
    return False


def news_gate_status(inst: str = "XAUUSD") -> Dict[str, Any]:
    mode = str(_NEWS_FALLBACK.get("mode", "unknown"))
    age_h = float(_NEWS_FALLBACK.get("age_h", 0.0))
    stale = bool(mode == "cache" and age_h > NEWS_STALE_MAX_AGE_H)
    try:
        black = news_blackout(inst)
    except Exception:
        black = False
    return {
        "mode": mode,
        "age_h": round(age_h, 1) if age_h < 900.0 else None,
        "stale": stale,
        "blackout": black,
        "fail_closed": bool(NEWS_STALE_BLOCK and stale),
    }


def effective_balance(conn: Optional[sqlite3.Connection] = None) -> float:
    base_bal = float(ACCOUNT["balance"])
    if not TRACK_EQUITY or conn is None:
        return base_bal
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(risk_usd * r_result), 0.0) FROM open_trades "
            "WHERE status!='OPEN' AND r_result IS NOT NULL"
        ).fetchone()
        realized = float(row[0] or 0.0)
        return max(100.0, base_bal + realized)
    except Exception:
        return base_bal


def weekly_drawdown_locked(conn: sqlite3.Connection) -> bool:
    lock_until = state_get(conn, "weekly_lock_until")
    return bool(lock_until) and _parse_ts(lock_until) > now_utc()


def update_weekly_lock(conn: sqlite3.Connection) -> bool:
    now = now_utc()
    week_start = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = conn.execute(
        "SELECT risk_usd, r_result FROM open_trades WHERE status!='OPEN' AND closed_ts IS NOT NULL AND closed_ts>=?",
        (week_start.strftime("%Y-%m-%dT%H:%M:%SZ"),),
    ).fetchall()
    pnl_usd = sum(float(ru or 0.0) * float(rr or 0.0) for ru, rr in rows)
    bal = effective_balance(conn)
    if bal > 0 and rows and pnl_usd <= -bal * (WEEKLY_DD_LOCK_PCT / 100.0):
        next_mon = (week_start + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
        already = state_get(conn, "weekly_lock_until") == next_mon
        if not already:
            state_set(conn, "weekly_lock_until", next_mon)
            logging.warning(f"[weekly-lock] week PnL {pnl_usd:.2f} USD <= -{WEEKLY_DD_LOCK_PCT}%: signals locked until next Monday")
            _notify_all(
                f"🔒 <b>Weekly Drawdown Lock</b>: rugi minggu ini {pnl_usd:.2f} USD "
                f"(≤ -{WEEKLY_DD_LOCK_PCT}% saldo). Sinyal baru dikunci sampai Senin depan."
            )
        return True
    return False


def hibernation_active(conn: sqlite3.Connection) -> bool:
    until = state_get(conn, "hibernate_until")
    return bool(until) and _parse_ts(until) > now_utc()


def check_circuit_breaker(conn: sqlite3.Connection) -> None:
    if hibernation_active(conn):
        return
    last_hib = state_get(conn, "hibernate_until")
    q = (
        "SELECT r_result, closed_ts FROM open_trades WHERE status!='OPEN' AND r_result IS NOT NULL "
        "ORDER BY closed_ts DESC, id DESC LIMIT ?"
    )
    rows = conn.execute(q, (HIBERNATE_SL_STREAK,)).fetchall()
    streak = 0
    latest_loss_ts: Optional[str] = None
    for rr, cts in rows:
        if rr is not None and float(rr) < 0:
            if last_hib and cts and _parse_ts(cts) <= _parse_ts(last_hib):
                break
            if latest_loss_ts is None:
                latest_loss_ts = cts
            streak += 1
        else:
            break
    if streak >= HIBERNATE_SL_STREAK:
        until = (now_utc() + timedelta(hours=HIBERNATE_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        state_set(conn, "hibernate_until", until)
        logging.warning(f"[safe-mode] {streak} SL beruntun -> hibernasi sampai {until}")
        _notify_all(
            f"🛑 <b>SAFE MODE</b>: {streak} SL beruntun terdeteksi. "
            f"Bot hibernasi {HIBERNATE_HOURS:.0f} jam untuk melindungi modal."
        )


def early_warning_update(conn: sqlite3.Connection) -> float:
    rows = conn.execute(
        "SELECT r_result FROM open_trades WHERE status!='OPEN' AND r_result IS NOT NULL "
        "ORDER BY closed_ts DESC, id DESC LIMIT 10"
    ).fetchall()
    rs = [float(r[0]) for r in rows if r[0] is not None]
    try:
        scale = float(state_get(conn, "risk_scale", "1.0") or 1.0)
    except Exception:
        scale = 1.0
    if len(rs) >= 5:
        wr = sum(1 for r in rs if r > 0) / len(rs)
        avg_r = sum(rs) / len(rs)
        if scale >= 1.0 and (avg_r <= -0.30 or wr <= 0.30):
            state_set(conn, "risk_scale", "0.5")
            state_set(conn, "waspada_ts", now_utc_iso())
            logging.warning(f"[waspada] early warning: wr={wr:.0%} avgR={avg_r:+.2f} (last {len(rs)}) -> risk x0.5")
            _notify_all(
                f"⚠️ <b>WASPADA</b>: performa 10 sinyal terakhir melemah (WR {wr:.0%}, "
                f"avgR {avg_r:+.2f}R). Risiko per trade otomatis diturunkan 50%."
            )
            return 0.5
        if scale < 1.0 and avg_r > 0.05:
            state_set(conn, "risk_scale", "1.0")
            logging.info("[waspada] recovery: avgR positif -> risk scale kembali 1.0")
            _notify_all("✅ <b>PULIH</b>: performa membaik. Risiko per trade kembali normal.")
            return 1.0
    return scale


# ==============================================================================
# LIVE SIGNAL EVALUATION & EXECUTION ENGINE
# ==============================================================================
def evaluate_signal(
    instrument: str,
    mode: str,
    calibrated: Optional[Dict[str, Any]] = None,
    bal_override: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    cal = (calibrated or {}).get(f"{instrument}:{mode}")
    if cal is not None and not cal.get("enabled", True):
        logging.info(f"[eval] {instrument} {mode} | skip: disabled ({cal.get('reason', 'oos_fail')})")
        note_reject("disabled")
        return None
    if rollover_blackout(instrument):
        logging.info(f"[eval] {instrument} {mode} | skip: daily rollover blackout")
        note_reject("rollover")
        return None
    if weekend_gap_blackout(instrument):
        logging.info(f"[eval] {instrument} {mode} | skip: weekend/pre-close gap protection")
        note_reject("gap_window")
        return None
    if news_blackout(instrument):
        logging.info(f"[eval] {instrument} {mode} | skip: high-impact USD news window (+/-{NEWS_BLOCK_MIN:.0f}m)")
        note_reject("news")
        return None
    if mode == "SCALPING" and not scalping_session_ok(instrument):
        logging.info(f"[eval] {instrument} {mode} | skip: outside scalp session")
        note_reject("session")
        return None

    micro = fetch_live_microstructure(instrument)
    if micro["div_bps"] > float(GLOBAL["max_cross_div_bps"]):
        logging.warning(f"[eval] {instrument} {mode} | skip: cross-exchange divergence {micro['div_bps']:.1f}bps ({micro['cross_venue']})")
        note_reject("spread")
        return None

    df_htf, df_ent, src = fetch_pair_locked(instrument, mode)
    if df_htf is None or df_ent is None:
        logging.info(f"[eval] {instrument} {mode} | skip: no fresh/sufficient data")
        note_reject("data")
        return None

    df_htf = compute_indicators(df_htf)
    df_ent = compute_indicators(df_ent)
    htf_a, ent_a = extract_arrays(df_htf), extract_arrays(df_ent)
    sw_lb = int(GLOBAL["swing_lookback"])
    htf_sh, htf_sl = extract_causal_swings(df_htf, lookback=sw_lb)

    tf = TIMEFRAMES[mode]
    cal_d = cal or {}
    threshold = int(cal_d.get("threshold", GLOBAL["min_score_signal"]))
    sl_mult = float(cal_d.get("sl_mult", tf["sl_atr"]))
    tp2_mult = float(cal_d.get("tp_mult", tf["tp_atr"][1]))
    trail_mult = float(cal_d.get("trail_mult", tf["trail_atr"]))
    tp3_mult = max(float(tf["tp_atr"][2]), round(tp2_mult * 1.25, 2))

    htf_close_ts = _to_epoch_sec(df_htf.index) + tf["htf_sec"]
    ent_close_ts = _to_epoch_sec(df_ent.index) + tf["entry_sec"]

    eval_idx = len(df_ent) - 1
    htf_idx = align_htf_idx(htf_close_ts, float(ent_close_ts[eval_idx]))
    if htf_idx < 80:
        return None

    res, diag = evaluate_bar_pair_arrays(
        htf_a, htf_sh, htf_sl, htf_idx, ent_a, eval_idx, threshold,
        instrument=instrument, live_spread_pts=micro["spread_pts"],
    )

    jitter_caught = False
    if res is None and mode == "SCALPING" and len(df_ent) >= 3:
        prev_bar_close = df_ent.index[-2] + pd.Timedelta(seconds=tf["entry_sec"])
        age_sec = (pd.Timestamp.now(tz="UTC") - prev_bar_close).total_seconds()
        if age_sec <= 1200:
            prev_htf_idx = align_htf_idx(htf_close_ts, float(ent_close_ts[-2]))
            if prev_htf_idx >= 80:
                res2, diag2 = evaluate_bar_pair_arrays(
                    htf_a, htf_sh, htf_sl, prev_htf_idx, ent_a, len(df_ent) - 2, threshold,
                    instrument=instrument, live_spread_pts=micro["spread_pts"],
                )
                if res2 is not None:
                    c_now = float(ent_a["Close"][-1])
                    if abs(c_now - res2[4]["entry"]) <= 0.35 * res2[4]["atr"]:
                        eval_idx = len(df_ent) - 2
                        jitter_caught = True
                        res = (res2[0], res2[1], res2[2], res2[3], {**res2[4], "entry": c_now})
                        diag = f"{diag2} [jitter-catch -2 aligned]"

    close_px = float(ent_a["Close"][-1])
    if res is None:
        logging.info(f"[eval] {instrument} {mode} | src={src} close={close_px:.2f} | {diag}")
        _d = str(diag)
        if "CHOPPY" in _d:
            _cat = "choppy"
        elif "spread_spike" in _d:
            _cat = "spread_wide"
        elif "score<" in _d:
            _cat = "score"
        else:
            _cat = "gate"
        note_reject(_cat)
        return None

    direction, score, regime, setup_name, ctx = res
    mid_entry, atr = ctx["entry"], ctx["atr"]
    sp_eff = float(micro["spread_pts"] or GLOBAL["spread_pts"].get(instrument, 0.0))
    slip_eff = float(GLOBAL["slippage_pts"].get(instrument, 0.0))
    entry = (mid_entry + sp_eff / 2.0 + slip_eff) if direction == "BUY" else (mid_entry - sp_eff / 2.0 - slip_eff)

    if direction == "BUY":
        sl = entry - sl_mult * atr
        tp1 = entry + tf["tp1_r"] * sl_mult * atr
        tp2 = entry + tp2_mult * atr
        tp3 = entry + tp3_mult * atr
    else:
        sl = entry + sl_mult * atr
        tp1 = entry - tf["tp1_r"] * sl_mult * atr
        tp2 = entry - tp2_mult * atr
        tp3 = entry - tp3_mult * atr

    tier_scale = compute_signal_tier_scale(int(score), str(regime), enabled=CONFIDENCE_SIZING)
    risk_pct = ACCOUNT["risk_pct_scalp"] if mode == "SCALPING" else ACCOUNT["risk_pct_swing"]
    risk_pct *= float(GLOBAL.get("live_risk_scale", 1.0)) * tier_scale
    bal_use = float(bal_override if bal_override is not None else ACCOUNT["balance"])
    lot, risk_usd, risk_warn, risk_reject = calc_lot(
        bal_use, risk_pct, abs(entry - sl),
        INSTRUMENTS[instrument]["contract"],
    )
    if risk_reject:
        logging.warning(f"[eval] {instrument} {mode} | skip: min_lot risk overshoot (${risk_usd:.2f} > {ACCOUNT['max_risk_overshoot']}x budget)")
        note_reject("risk")
        return None

    signal_bar_ts = df_ent.index[eval_idx].strftime("%Y-%m-%dT%H:%M:%SZ")
    # Signal becomes actionable at the close of the trigger bar (or latest bar when jitter-caught).
    action_idx = (len(df_ent) - 1) if jitter_caught else eval_idx
    bar_close_dt = df_ent.index[action_idx] + pd.Timedelta(seconds=tf["entry_sec"])
    bar_close_ts = bar_close_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    monitor_bar_ts = df_ent.index[-1].strftime("%Y-%m-%dT%H:%M:%SZ")

    sig_payload = {
        "instrument": instrument, "mode": mode, "direction": direction, "setup": setup_name,
        "entry": round(entry, 4), "sl": round(sl, 4),
        "tp1": round(tp1, 4), "tp2": round(tp2, 4), "tp3": round(tp3, 4),
        "trail_dist": round(trail_mult * atr, 4),
        "lot": lot, "risk_usd": risk_usd, "risk_warn": risk_warn, "tier_scale": tier_scale,
        "score": score, "regime": regime, "source": src,
        "atr": round(atr, 4), "rsi": round(ctx["rsi"], 1),
        "adx": round(ctx["adx"], 1), "zscore": round(ctx["mad_z"], 2),
        "hurst": round(float(ctx.get("hurst", 0.5)), 2),
        "spread_used": round(sp_eff, 4),
        "ts": now_utc_iso(),
        "bar_ts": signal_bar_ts,
        "bar_close_ts": bar_close_ts,
        "monitor_bar_ts": monitor_bar_ts,
    }
    if not validate_price_order(sig_payload):
        logging.error(f"[eval] {instrument} {mode} | price-order invariant violated - signal dropped")
        note_reject("invariant")
        return None

    logging.info(f"[eval] {instrument} {mode} | src={src} close={close_px:.2f} exec={entry:.2f} | SIGNAL {direction} {setup_name} {score}/100 ({diag})")
    return sig_payload


def _eval_committee_bar(
    family: str,
    var: Dict[str, Any],
    ent_a: Dict[str, Any],
    idx: int,
    htf_a: Optional[Dict[str, Any]] = None,
    htf_idx: int = -1,
    instrument: Optional[str] = None,
    live_spread_pts: Optional[float] = None,
) -> Optional[Tuple[str, float, int]]:
    """Single source of truth for mean-reversion (pantulan) & S/R bounce (level) parity across backtest & live."""
    if idx < 80 or not spike_ok_arr(ent_a["Close"], idx):
        return None
    op, cl = float(ent_a["Open"][idx]), float(ent_a["Close"][idx])
    hi, lo = float(ent_a["High"][idx]), float(ent_a["Low"][idx])
    a = float(ent_a["atr14"][idx])
    if not (math.isfinite(a) and a > 0):
        return None
    c_rng = max(hi - lo, 1e-9)
    if c_rng > float(GLOBAL["max_candle_atr"]) * a:
        return None
    if instrument is not None:
        base_sp = float(GLOBAL["spread_pts"].get(instrument, 0.0))
        sp = float(live_spread_pts) if live_spread_pts is not None else base_sp
        if base_sp > 0 and sp > float(GLOBAL["max_spread_mult"]) * base_sp:
            return None
        fee_bps = float(GLOBAL["taker_fee_bps"].get(instrument, 0.0))
        fee_pts = cl * fee_bps / 10000.0
        rt_cost = sp + 2.0 * float(GLOBAL["slippage_pts"].get(instrument, 0.0)) + 2.0 * fee_pts
        cost_mult_req = float(GLOBAL["min_atr_cost_mult_fee"] if fee_bps > 0 else GLOBAL["min_atr_cost_mult"])
        if rt_cost > 0 and a < cost_mult_req * rt_cost:
            return None

    # Block counter-trend committee signals during runaway high-ADX breakouts.
    if htf_a is not None and htf_idx >= 80:
        adx_h = float(htf_a["adx14"][htf_idx])
        if math.isfinite(adx_h) and adx_h >= 28.0:
            return None

    body = cl - op
    close_pos = (cl - lo) / c_rng
    if family == "pantulan":
        r = float(ent_a["rsi14"][idx])
        zz = float(ent_a["mad_zscore20"][idx])
        if not (math.isfinite(r) and math.isfinite(zz)):
            return None
        if r >= float(var["rsi_hi"]) and zz >= float(var["z_min"]) and body < 0 and close_pos <= 0.45:
            return ("SELL", a, 74)
        if r <= float(var["rsi_lo"]) and zz <= -float(var["z_min"]) and body > 0 and close_pos >= 0.55:
            return ("BUY", a, 74)
        return None

    donchian = int(var.get("donchian", 20))
    if idx < donchian + 20:
        return None
    w0 = idx - donchian + 1
    d_hi = float(np.max(ent_a["High"][w0 : idx + 1]))
    d_lo = float(np.min(ent_a["Low"][w0 : idx + 1]))
    if not (math.isfinite(d_hi) and math.isfinite(d_lo)):
        return None
    if lo <= d_lo * 1.0002 and body > 0 and cl > d_lo * 0.999 and close_pos >= 0.55:
        return ("BUY", a, 72)
    if hi >= d_hi * 0.9998 and body < 0 and cl < d_hi * 1.001 and close_pos <= 0.45:
        return ("SELL", a, 72)
    return None


def evaluate_committee_signal(
    instrument: str,
    mode: str,
    committee_params: Optional[Dict[str, Any]] = None,
    bal_override: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Consult WF-verified RANGE/level committee champions strictly when regime == RANGE and safety gates clear."""
    if not USE_COMMITTEE or not committee_params:
        return None
    active_fams: List[Tuple[str, Dict[str, Any]]] = []
    for fam in ("pantulan", "level"):
        cfg = committee_params.get(f"{instrument}:{mode}:{fam}")
        if isinstance(cfg, dict) and cfg.get("enabled", False) and cfg.get("champion"):
            active_fams.append((fam, cfg))
    if not active_fams:
        return None
    if rollover_blackout(instrument) or weekend_gap_blackout(instrument) or news_blackout(instrument):
        return None
    if mode == "SCALPING" and not scalping_session_ok(instrument):
        return None

    micro = fetch_live_microstructure(instrument)
    if micro["div_bps"] > float(GLOBAL["max_cross_div_bps"]):
        return None
    df_htf, df_ent, src = fetch_pair_locked(instrument, mode)
    if df_htf is None or df_ent is None:
        return None
    df_htf, df_ent = compute_indicators(df_htf), compute_indicators(df_ent)
    htf_a, ent_a = extract_arrays(df_htf), extract_arrays(df_ent)
    tf = TIMEFRAMES[mode]
    htf_close_ts = _to_epoch_sec(df_htf.index) + tf["htf_sec"]
    ent_close_ts = _to_epoch_sec(df_ent.index) + tf["entry_sec"]
    eval_idx = len(df_ent) - 1
    htf_idx = align_htf_idx(htf_close_ts, float(ent_close_ts[eval_idx]))
    if htf_idx < 80:
        return None

    regime = detect_regime_vals(
        float(htf_a["adx14"][htf_idx]), float(htf_a["er20"][htf_idx]),
        float(htf_a["atr14"][htf_idx]), float(htf_a["atr_pct_rank"][htf_idx]),
        float(htf_a["ema20"][htf_idx]), float(htf_a["ema50"][htf_idx]),
    )
    if regime != "RANGE":
        return None

    active_fams.sort(key=lambda item: float(item[1].get("oos_pf", 0.0)), reverse=True)
    for fam, cfg in active_fams:
        var = next((v for v in COMMITTEE_VARIANTS.get(fam, []) if v["name"] == cfg.get("champion")), None)
        if var is None:
            continue
        hit = _eval_committee_bar(
            fam, var, ent_a, eval_idx, htf_a=htf_a, htf_idx=htf_idx,
            instrument=instrument, live_spread_pts=micro["spread_pts"],
        )
        if hit is None:
            continue
        direction, atr, score = hit
        mid_entry = float(ent_a["Close"][eval_idx])
        sp_eff = float(micro["spread_pts"] or GLOBAL["spread_pts"].get(instrument, 0.0))
        slip_eff = float(GLOBAL["slippage_pts"].get(instrument, 0.0))
        entry = (mid_entry + sp_eff / 2.0 + slip_eff) if direction == "BUY" else (mid_entry - sp_eff / 2.0 - slip_eff)
        sl_mult = float(cfg.get("sl_mult", tf["sl_atr"]))
        tp2_mult = float(cfg.get("tp_mult", tf["tp_atr"][1]))
        trail_mult = float(tf["trail_atr"])
        tp3_mult = max(float(tf["tp_atr"][2]), round(tp2_mult * 1.25, 2))
        if direction == "BUY":
            sl = entry - sl_mult * atr
            tp1 = entry + tf["tp1_r"] * sl_mult * atr
            tp2 = entry + tp2_mult * atr
            tp3 = entry + tp3_mult * atr
        else:
            sl = entry + sl_mult * atr
            tp1 = entry - tf["tp1_r"] * sl_mult * atr
            tp2 = entry - tp2_mult * atr
            tp3 = entry - tp3_mult * atr

        tier_scale = compute_signal_tier_scale(score, regime, enabled=CONFIDENCE_SIZING)
        risk_pct = (ACCOUNT["risk_pct_scalp"] if mode == "SCALPING" else ACCOUNT["risk_pct_swing"]) * float(GLOBAL.get("live_risk_scale", 1.0)) * tier_scale
        bal_use = float(bal_override if bal_override is not None else ACCOUNT["balance"])
        lot, risk_usd, risk_warn, risk_reject = calc_lot(bal_use, risk_pct, abs(entry - sl), INSTRUMENTS[instrument]["contract"])
        if risk_reject:
            note_reject("risk")
            return None
        bar_close_ts = (df_ent.index[eval_idx] + pd.Timedelta(seconds=tf["entry_sec"])).strftime("%Y-%m-%dT%H:%M:%SZ")
        sig_payload = {
            "instrument": instrument, "mode": mode, "direction": direction,
            "setup": f"COMMITTEE_{fam.upper()}_{var['name'].upper()}",
            "entry": round(entry, 4), "sl": round(sl, 4),
            "tp1": round(tp1, 4), "tp2": round(tp2, 4), "tp3": round(tp3, 4),
            "trail_dist": round(trail_mult * atr, 4),
            "lot": lot, "risk_usd": risk_usd, "risk_warn": risk_warn, "tier_scale": tier_scale,
            "score": score, "regime": regime, "source": src,
            "atr": round(atr, 4), "rsi": round(float(ent_a["rsi14"][eval_idx]), 1),
            "adx": round(float(htf_a["adx14"][htf_idx]), 1),
            "zscore": round(float(ent_a["mad_zscore20"][eval_idx]), 2),
            "spread_used": round(sp_eff, 4),
            "ts": now_utc_iso(),
            "bar_ts": df_ent.index[eval_idx].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bar_close_ts": bar_close_ts,
            "monitor_bar_ts": df_ent.index[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if validate_price_order(sig_payload):
            logging.info(f"[committee-live] {instrument} {mode} | src={src} exec={entry:.2f} | SIGNAL {direction} {sig_payload['setup']} {score}/100")
            return sig_payload
    return None


# ==============================================================================
# BACKTESTER + WALK-FORWARD + OOS MONTE CARLO
# ==============================================================================
def precompute_signals_for_threshold(
    htf_a: Dict[str, Any], htf_sh: Any, htf_sl: Any, htf_close_ts: Any,
    ent_a: Dict[str, Any], ent_close_ts: Any, ent_dts: List[datetime],
    instrument: str, mode: str, threshold: int,
) -> List[Optional[Tuple[str, float]]]:
    n_ent = len(ent_dts)
    sig_cache: List[Optional[Tuple[str, float]]] = [None] * n_ent
    for i in range(80, n_ent - 2):
        htf_idx = align_htf_idx(htf_close_ts, float(ent_close_ts[i]))
        if htf_idx < 80:
            continue
        bar_dt = ent_dts[i + 1]
        if not market_open(instrument, bar_dt, for_monitoring=False, mode=mode):
            continue
        if rollover_blackout(instrument, bar_dt) or weekend_gap_blackout(instrument, bar_dt):
            continue
        if mode == "SCALPING" and not scalping_session_ok(instrument, bar_dt):
            continue
        res, _ = evaluate_bar_pair_arrays(
            htf_a, htf_sh, htf_sl, htf_idx, ent_a, i, threshold, instrument=instrument
        )
        if res is not None:
            sig_cache[i] = (res[0], float(res[4]["atr"]))
    return sig_cache


def precompute_signals_reversion(
    ent_a: Dict[str, Any], ent_dts: List[datetime], instrument: str, mode: str,
    rsi_hi: float, rsi_lo: float, z_min: float,
) -> List[Optional[Tuple[str, float]]]:
    n = len(ent_dts)
    var = {"rsi_hi": rsi_hi, "rsi_lo": rsi_lo, "z_min": z_min}
    sig_cache: List[Optional[Tuple[str, float]]] = [None] * n
    for i in range(80, n - 2):
        bar_dt = ent_dts[i + 1]
        if not market_open(instrument, bar_dt, for_monitoring=False, mode=mode):
            continue
        if rollover_blackout(instrument, bar_dt) or weekend_gap_blackout(instrument, bar_dt):
            continue
        if mode == "SCALPING" and not scalping_session_ok(instrument, bar_dt):
            continue
        hit = _eval_committee_bar("pantulan", var, ent_a, i, instrument=instrument)
        if hit is not None:
            sig_cache[i] = (hit[0], hit[1])
    return sig_cache


def precompute_signals_level(
    ent_a: Dict[str, Any], ent_dts: List[datetime], instrument: str, mode: str,
    donchian: int,
) -> List[Optional[Tuple[str, float]]]:
    n = len(ent_dts)
    var = {"donchian": donchian}
    sig_cache: List[Optional[Tuple[str, float]]] = [None] * n
    for i in range(donchian + 80, n - 2):
        bar_dt = ent_dts[i + 1]
        if not market_open(instrument, bar_dt, for_monitoring=False, mode=mode):
            continue
        if rollover_blackout(instrument, bar_dt) or weekend_gap_blackout(instrument, bar_dt):
            continue
        if mode == "SCALPING" and not scalping_session_ok(instrument, bar_dt):
            continue
        hit = _eval_committee_bar("level", var, ent_a, i, instrument=instrument)
        if hit is not None:
            sig_cache[i] = (hit[0], hit[1])
    return sig_cache


def backtest_mtf_fast(
    ent_a: Dict[str, Any],
    ent_open_ts: Any,
    sig_cache: List[Optional[Tuple[str, float]]],
    instrument: str,
    mode: str,
    sl_mult: float,
    tp_target_mult: float,
    min_trades: int,
    start_idx: int = 80,
    end_idx: Optional[int] = None,
    exit_style: Optional[str] = None,
    cost_mult: float = 1.0,
) -> Dict[str, Any]:
    tf = TIMEFRAMES[mode]
    manual_exit = (exit_style or EXIT_STYLE).lower() == "manual"
    spread = float(GLOBAL["spread_pts"].get(instrument, 1.0)) * float(cost_mult)
    slip = float(GLOBAL["slippage_pts"].get(instrument, 0.1)) * float(cost_mult)
    fee_r = (float(GLOBAL["taker_fee_bps"].get(instrument, 0.0)) * float(cost_mult)) / 10000.0
    risk_frac = float(GLOBAL["bt_risk_pct"])
    trail_mult = float(tf["trail_atr"])
    be_trigger_r = float(tf["be_trigger_r"])
    tp1_r = float(tf["tp1_r"])
    tp3_mult = max(float(tf["tp_atr"][2]), round(tp_target_mult * 1.25, 2))
    max_hold = int(tf["max_hold_bars"])
    cd_same = float(tf["cooldown_same_min"])
    cd_flip = float(tf["cooldown_flip_min"])

    opens, highs, lows, closes = ent_a["Open"], ent_a["High"], ent_a["Low"], ent_a["Close"]
    equity = peak = 10000.0
    curve, trades_pnl, trades_r = [equity], [], []
    last_exit_ts, last_dir = 0.0, None
    i = max(80, int(start_idx))
    n_ent = min(len(opens), int(end_idx)) if end_idx is not None else len(opens)

    while i < n_ent - 2:
        if equity < GLOBAL["bt_min_equity"] or (peak - equity) / max(peak, 1e-9) > GLOBAL["bt_max_dd_stop"]:
            break
        sig = sig_cache[i]
        if sig is None:
            i += 1
            continue
        direction, atr = sig
        if last_dir is not None:
            cd_min = cd_same if last_dir == direction else cd_flip
            if (ent_open_ts[i] - last_exit_ts) / 60.0 < cd_min:
                i += 1
                continue

        enter_idx = i + 1
        next_open = float(opens[enter_idx])
        sl_dist, trail_dist = sl_mult * atr, trail_mult * atr
        fill = (next_open + spread / 2.0 + slip) if direction == "BUY" else (next_open - spread / 2.0 - slip)
        sl_orig = (fill - sl_dist) if direction == "BUY" else (fill + sl_dist)
        tp1_px = (fill + tp1_r * sl_dist) if direction == "BUY" else (fill - tp1_r * sl_dist)
        tp2_tgt = (fill + tp_target_mult * atr) if direction == "BUY" else (fill - tp_target_mult * atr)
        tp3_tgt = (fill + tp3_mult * atr) if direction == "BUY" else (fill - tp3_mult * atr)

        active_sl, tp1_hit, tp2_hit, rem_frac, realized_gross, max_fav = sl_orig, False, False, 1.0, 0.0, fill
        risk_amt = max(equity * risk_frac, 1e-9)
        units = risk_amt / max(sl_dist, 1e-9)
        max_j = min(enter_idx + max_hold - 1, n_ent - 1)
        exit_px, exit_j = float(closes[max_j]), max_j

        for j in range(enter_idx, max_j + 1):
            o, h, l = float(opens[j]), float(highs[j]), float(lows[j])
            if direction == "BUY":
                bo, bl, bh = o - spread / 2.0, l - spread / 2.0, h - spread / 2.0
                if bo <= active_sl:
                    exit_px, exit_j = bo - slip, j
                    break
                if bl <= active_sl:
                    exit_px, exit_j = active_sl - slip, j
                    break
                if bh > max_fav:
                    max_fav = bh
                if manual_exit:
                    if bh >= tp2_tgt:
                        exit_px, exit_j = tp2_tgt, j
                        break
                    if j == max_j:
                        exit_px = max(float(closes[j]) - spread / 2.0 - slip, active_sl - slip)
                    continue
                if not tp1_hit and bh >= tp1_px:
                    tp1_hit = True
                    realized_gross += (tp1_px - fill) * (units * 0.50)
                    rem_frac = 0.50
                    active_sl = max(active_sl, fill + 0.08 * sl_dist)
                if not tp2_hit and bh >= tp2_tgt:
                    tp2_hit = True
                    realized_gross += (tp2_tgt - fill) * (units * 0.25)
                    rem_frac = 0.25
                    active_sl = max(active_sl, tp1_px)
                if bh >= tp3_tgt:
                    exit_px, exit_j = tp3_tgt, j
                    break
                if (max_fav - fill) >= be_trigger_r * sl_dist:
                    active_sl = max(active_sl, fill + 0.08 * sl_dist, max_fav - trail_dist)
                if j == max_j:
                    exit_px = max(float(closes[j]) - spread / 2.0 - slip, active_sl - slip)
            else:
                ao, ah, al = o + spread / 2.0, h + spread / 2.0, l + spread / 2.0
                if ao >= active_sl:
                    exit_px, exit_j = ao + slip, j
                    break
                if ah >= active_sl:
                    exit_px, exit_j = active_sl + slip, j
                    break
                if al < max_fav:
                    max_fav = al
                if manual_exit:
                    if al <= tp2_tgt:
                        exit_px, exit_j = tp2_tgt, j
                        break
                    if j == max_j:
                        exit_px = min(float(closes[j]) + spread / 2.0 + slip, active_sl + slip)
                    continue
                if not tp1_hit and al <= tp1_px:
                    tp1_hit = True
                    realized_gross += (fill - tp1_px) * (units * 0.50)
                    rem_frac = 0.50
                    active_sl = min(active_sl, fill - 0.08 * sl_dist)
                if not tp2_hit and al <= tp2_tgt:
                    tp2_hit = True
                    realized_gross += (fill - tp2_tgt) * (units * 0.25)
                    rem_frac = 0.25
                    active_sl = min(active_sl, tp1_px)
                if al <= tp3_tgt:
                    exit_px, exit_j = tp3_tgt, j
                    break
                if (fill - max_fav) >= be_trigger_r * sl_dist:
                    active_sl = min(active_sl, fill - 0.08 * sl_dist, max_fav + trail_dist)
                if j == max_j:
                    exit_px = min(float(closes[j]) + spread / 2.0 + slip, active_sl + slip)

        tail_gross = ((exit_px - fill) if direction == "BUY" else (fill - exit_px)) * (units * rem_frac)
        weighted_exit_notional = (
            (tp1_px * 0.50 if tp1_hit else 0.0)
            + (tp2_tgt * 0.25 if tp2_hit else 0.0)
            + max(0.0, exit_px) * rem_frac
        )
        fee_cost = (fill + weighted_exit_notional) * units * fee_r
        pnl = realized_gross + tail_gross - fee_cost
        equity += pnl
        peak = max(peak, equity)
        curve.append(equity)
        trades_pnl.append(pnl)
        trades_r.append(pnl / risk_amt)
        last_exit_ts = float(ent_open_ts[exit_j])
        last_dir = direction
        i = exit_j + 1

    n_tr = len(trades_pnl)
    wins = sum(1 for p in trades_pnl if p > 0)
    wr = (wins / n_tr) if n_tr else 0.0
    gw = sum(p for p in trades_pnl if p > 0)
    gl = abs(sum(p for p in trades_pnl if p < 0))
    pf = (gw / (gl + 1e-8)) if n_tr else 0.0

    pk, mdd = curve[0], 0.0
    for v in curve:
        pk = max(pk, v)
        mdd = max(mdd, (pk - v) / max(pk, 1e-9))
    exp_r = float(sum(trades_r) / n_tr) if n_tr > 0 else 0.0
    std_r = float(np.std(trades_r, ddof=1)) if n_tr > 1 else 1.0
    sqn = (math.sqrt(n_tr) * exp_r / std_r) if (n_tr >= 2 and std_r > 1e-9) else 0.0
    if n_tr < min_trades:
        return {
            "score": -1e9, "trades": n_tr, "winrate": wr, "profit_factor": pf,
            "max_dd": mdd, "sqn": sqn, "equity_curve": curve, "trades_r": trades_r,
        }
    score = exp_r * wr * math.log1p(pf) * (1.0 - mdd) * min(1.0, math.sqrt(n_tr / 40.0))
    return {
        "score": score, "trades": n_tr, "winrate": wr, "profit_factor": pf,
        "max_dd": mdd, "sqn": sqn, "equity_curve": curve, "trades_r": trades_r,
    }


def monte_carlo_prob_profit(trades_r: List[float], runs: int = 500, risk_frac: float = 0.005) -> float:
    n = len(trades_r)
    if n < 5:
        return 0.0
    rng = random.Random(20261125)
    profitable = 0
    for _ in range(runs):
        eq = 10000.0
        for _ in range(n):
            eq += eq * risk_frac * rng.choice(trades_r)
        if eq > 10000.0:
            profitable += 1
    return profitable / float(runs)


def _committee_sig_cache(
    family: str,
    ent_a: Dict[str, Any],
    ent_dts: List[datetime],
    inst: str,
    mode: str,
    var: Dict[str, Any],
) -> List[Optional[Tuple[str, float]]]:
    if family == "pantulan":
        return precompute_signals_reversion(ent_a, ent_dts, inst, mode, var["rsi_hi"], var["rsi_lo"], var["z_min"])
    return precompute_signals_level(ent_a, ent_dts, inst, mode, int(var["donchian"]))


def run_committee_calibration(mode: str = "SWING") -> None:
    sl_grid = (1.7, 2.0) if mode == "SCALPING" else (1.8, 2.0, 2.3)
    tp_grid = (3.0, 3.8) if mode == "SCALPING" else (3.8, 4.8)
    if str(EXIT_STYLE) == "manual":
        tp_grid = (2.0, 3.0, 3.8, 4.8, 6.0) if mode == "SWING" else (2.0, 3.0, 3.8, 4.8)
    out: Dict[str, Any] = {}
    lines: List[str] = []
    for inst in INSTRUMENTS:
        _, df_ent, src = fetch_pair_locked(inst, mode, history=True)
        if df_ent is None or len(df_ent) < 400:
            logging.info(f"[committee-skip] {inst} insufficient history")
            continue
        logging.info(f"[committee-scan] {inst} {mode} src={src} ent={len(df_ent)}")
        df_ent = compute_indicators(df_ent)
        ent_a = extract_arrays(df_ent)
        ent_open_ts = _to_epoch_sec(df_ent.index)
        ent_dts = [ts.to_pydatetime() for ts in df_ent.index]
        n_ent = len(df_ent)
        folds, min_passes_req = build_walkforward_folds(n_ent, WF_FOUR_FOLD_MIN_BARS, WF_PURGE_BARS)
        caches = {
            fam: {var["name"]: _committee_sig_cache(fam, ent_a, ent_dts, inst, mode, var) for var in vars_}
            for fam, vars_ in COMMITTEE_VARIANTS.items()
        }
        for fam, fam_caches in caches.items():
            oos_passes = 0
            stitched_oos_r: List[float] = []
            latest_pick: Optional[Tuple[str, float, float]] = None
            for is_end, oos_start, oos_end in folds:
                best_is = None
                for vname, sc in fam_caches.items():
                    for slm in sl_grid:
                        for tpm in tp_grid:
                            if tpm <= slm * 1.35:
                                continue
                            is_r = backtest_mtf_fast(ent_a, ent_open_ts, sc, inst, mode, slm, tpm, min_trades=5, start_idx=80, end_idx=is_end)
                            if best_is is None or is_r["score"] > best_is[0]:
                                best_is = (is_r["score"], vname, slm, tpm)
                if best_is is None:
                    continue
                _, vname, slm, tpm = best_is
                latest_pick = (vname, slm, tpm)
                oos_r = backtest_mtf_fast(ent_a, ent_open_ts, fam_caches[vname], inst, mode, slm, tpm, min_trades=1, start_idx=oos_start, end_idx=oos_end)
                stitched_oos_r.extend(oos_r["trades_r"])
                if oos_r["trades"] >= 2 and oos_r["profit_factor"] >= 0.98 and oos_r["max_dd"] <= 0.25:
                    oos_passes += 1
            if latest_pick is None:
                out[f"{inst}:{mode}:{fam}"] = {
                    "champion": None, "enabled": False,
                    "reason": "no_signals_generated", "updated_at": now_utc_iso(),
                }
                logging.info(f"[committee] {inst} {fam} TIDAK LAYAK: tidak menghasilkan sinyal apa pun")
                continue
            vname, slm, tpm = latest_pick
            oos_gw = sum(r for r in stitched_oos_r if r > 0)
            oos_gl = abs(sum(r for r in stitched_oos_r if r < 0))
            stitched_oos_pf = (oos_gw / (oos_gl + 1e-8)) if stitched_oos_r else 0.0
            full_r = backtest_mtf_fast(ent_a, ent_open_ts, fam_caches[vname], inst, mode, slm, tpm, min_trades=8, start_idx=80, end_idx=n_ent)
            stress_r = backtest_mtf_fast(ent_a, ent_open_ts, fam_caches[vname], inst, mode, slm, tpm, min_trades=1, start_idx=80, end_idx=n_ent, cost_mult=2.0)
            stress_pf = float(stress_r["profit_factor"])
            mc_prob = monte_carlo_prob_profit(stitched_oos_r, runs=int(GLOBAL["mc_runs"]), risk_frac=float(GLOBAL["bt_risk_pct"]))
            n_folds = len(folds)
            enabled = (
                (oos_passes >= min_passes_req)
                and (len(stitched_oos_r) >= int(GLOBAL["bt_min_oos_trades"]))
                and (stitched_oos_pf >= 1.02)
                and (full_r["trades"] >= 8)
                and (full_r["profit_factor"] >= float(GLOBAL["bt_min_profit_factor"]))
                and (mc_prob >= float(GLOBAL["mc_min_prob_profit"]))
                and (stress_pf >= 1.0)
            )
            n_lab = "PRELIMINER" if len(stitched_oos_r) < 40 else "TERKONFIRMASI(n>=40)"
            out[f"{inst}:{mode}:{fam}"] = {
                "champion": vname, "enabled": enabled, "label": n_lab,
                "reason": f"passed_wf(folds={oos_passes}/{n_folds})" if enabled else
                    f"failed_wf(folds={oos_passes}/{n_folds},oos_pf={stitched_oos_pf:.2f},pf={full_r['profit_factor']:.2f},mc={mc_prob:.0%},stress2x={stress_pf:.2f})",
                "variant": vname, "sl_mult": slm, "tp_mult": tpm,
                "oos_trades": len(stitched_oos_r), "oos_pf": round(stitched_oos_pf, 2),
                "full_pf": round(full_r["profit_factor"], 2), "sqn": round(full_r["sqn"], 2),
                "winrate": round(full_r["winrate"], 3), "max_dd": round(full_r["max_dd"], 3),
                "stress_pf_2x": round(stress_pf, 2), "mc_prob": round(mc_prob, 3),
                "folds_passed": oos_passes, "updated_at": now_utc_iso(),
            }
            verdict = "JUARA LULUS" if enabled else "TIDAK LAYAK"
            logging.info(
                f"[committee] {inst} {fam} -> {verdict} ({n_lab}) champion={vname} sl={slm} tp={tpm} "
                f"folds={oos_passes}/{n_folds} oos_tr={len(stitched_oos_r)} oos_PF={stitched_oos_pf:.2f} "
                f"trades={full_r['trades']} PF={full_r['profit_factor']:.2f} WR={full_r['winrate']:.1%} "
                f"SQN={full_r['sqn']:.2f} MDD={full_r['max_dd']:.1%} OOS_MC={mc_prob:.0%} STRESS2X_PF={stress_pf:.2f}"
            )
            mark = "✅ lulus" if enabled else "⛔ gagal"
            lines.append(
                f"• <b>{inst}</b> {fam}: {mark} | champion <code>{vname}</code> | "
                f"OOS PF <code>{stitched_oos_pf:.2f}</code> (n={len(stitched_oos_r)}) | Full PF <code>{full_r['profit_factor']:.2f}</code> | "
                f"WR <code>{full_r['winrate']:.0%}</code> | MDD <code>{full_r['max_dd']:.0%}</code> | MC <code>{mc_prob:.0%}</code> | stress2x <code>{stress_pf:.2f}</code> | {n_lab}"
            )
    _atomic_write_json(COMMITTEE_PARAMS_PATH, out, indent=2)
    logging.info(f"[committee] champions written -> {COMMITTEE_PARAMS_PATH}")
    if lines:
        _notify_all(f"🏛 <b>Komite Keluarga ({mode})</b> — juara per keluarga (lapis 1)\n" + "\n".join(lines))


def run_calibration(mode: str = "SWING", plot_chart: bool = True) -> None:
    calibrated = load_calibrated_params()
    curves: Dict[str, List[float]] = {}
    summary_lines: List[str] = []
    tf = TIMEFRAMES[mode]
    sl_grid = (1.7, 2.0) if mode == "SCALPING" else (1.8, 2.0, 2.3)
    tp_grid = (3.0, 3.8) if mode == "SCALPING" else (3.8, 4.8)
    if str(EXIT_STYLE) == "manual":
        tp_grid = (2.0, 3.0, 3.8, 4.8) if mode == "SCALPING" else (2.2, 3.0, 3.8, 4.8, 6.0)
    sw_lb = int(GLOBAL["swing_lookback"])

    for inst in INSTRUMENTS:
        df_htf, df_ent, src = fetch_pair_locked(inst, mode, history=True)
        if df_htf is None or df_ent is None or len(df_ent) < 400:
            logging.info(f"[cal-skip] {inst} {mode} insufficient history")
            continue
        logging.info(f"[cal-scan] {inst} {mode} src={src} htf={len(df_htf)} ent={len(df_ent)}")
        df_htf, df_ent = compute_indicators(df_htf), compute_indicators(df_ent)
        htf_a, ent_a = extract_arrays(df_htf), extract_arrays(df_ent)
        htf_sh, htf_sl = extract_causal_swings(df_htf, lookback=sw_lb)

        htf_close_ts = _to_epoch_sec(df_htf.index) + tf["htf_sec"]
        ent_open_ts = _to_epoch_sec(df_ent.index)
        ent_close_ts = ent_open_ts + tf["entry_sec"]
        ent_dts = [ts.to_pydatetime() for ts in df_ent.index]
        n_ent = len(df_ent)
        folds, min_passes_req = build_walkforward_folds(n_ent, WF_FOUR_FOLD_MIN_BARS, WF_PURGE_BARS)

        sig_caches = {
            th: precompute_signals_for_threshold(htf_a, htf_sh, htf_sl, htf_close_ts, ent_a, ent_close_ts, ent_dts, inst, mode, th)
            for th in (64, 68, 72)
        }

        oos_passes = 0
        stitched_oos_r: List[float] = []
        latest_pick = (68, tf["sl_atr"], tf["tp_atr"][1])
        for is_end, oos_start, oos_end in folds:
            best_is = None
            for th, sc in sig_caches.items():
                for slm in sl_grid:
                    for tpm in tp_grid:
                        if tpm <= slm * 1.35:
                            continue
                        is_r = backtest_mtf_fast(ent_a, ent_open_ts, sc, inst, mode, slm, tpm, min_trades=5, start_idx=80, end_idx=is_end)
                        if best_is is None or is_r["score"] > best_is[0]:
                            best_is = (is_r["score"], th, slm, tpm)
            if best_is is None:
                continue
            _, th, slm, tpm = best_is
            latest_pick = (th, slm, tpm)
            oos_r = backtest_mtf_fast(ent_a, ent_open_ts, sig_caches[th], inst, mode, slm, tpm, min_trades=1, start_idx=oos_start, end_idx=oos_end)
            stitched_oos_r.extend(oos_r["trades_r"])
            if oos_r["trades"] >= 2 and oos_r["profit_factor"] >= 0.98 and oos_r["max_dd"] <= 0.25:
                oos_passes += 1

        oos_gw = sum(r for r in stitched_oos_r if r > 0)
        oos_gl = abs(sum(r for r in stitched_oos_r if r < 0))
        stitched_oos_pf = (oos_gw / (oos_gl + 1e-8)) if stitched_oos_r else 0.0

        th, slm, tpm = latest_pick
        full_r = backtest_mtf_fast(ent_a, ent_open_ts, sig_caches[th], inst, mode, slm, tpm, min_trades=8, start_idx=80, end_idx=n_ent)
        stress_r = backtest_mtf_fast(ent_a, ent_open_ts, sig_caches[th], inst, mode, slm, tpm, min_trades=1, start_idx=80, end_idx=n_ent, cost_mult=2.0)
        stress_pf = float(stress_r["profit_factor"])
        mc_prob = monte_carlo_prob_profit(stitched_oos_r, runs=int(GLOBAL["mc_runs"]), risk_frac=float(GLOBAL["bt_risk_pct"]))
        n_folds = len(folds)
        enabled = (
            (oos_passes >= min_passes_req)
            and (len(stitched_oos_r) >= int(GLOBAL["bt_min_oos_trades"]))
            and (stitched_oos_pf >= 1.02)
            and (full_r["trades"] >= 8)
            and (full_r["profit_factor"] >= float(GLOBAL["bt_min_profit_factor"]))
            and (mc_prob >= float(GLOBAL["mc_min_prob_profit"]))
            and (stress_pf >= 1.0)
        )

        calibrated[f"{inst}:{mode}"] = {
            "enabled": enabled,
            "reason": (
                f"passed_{n_folds}f_purged_wf_oos_and_mc_stress2x"
                if enabled
                else f"failed_wf(folds={oos_passes}/{n_folds},oos_pf={stitched_oos_pf:.2f},pf={full_r['profit_factor']:.2f},mc={mc_prob:.0%},stress2x={stress_pf:.2f})"
            ),
            "sl_mult": slm, "tp_mult": tpm, "trail_mult": tf["trail_atr"], "threshold": th,
            "oos_trades": len(stitched_oos_r), "oos_pf": round(stitched_oos_pf, 2),
            "full_pf": round(full_r["profit_factor"], 2), "sqn": round(full_r["sqn"], 2),
            "stress_pf_2x": round(stress_pf, 2),
            "mc_prob": round(mc_prob, 3), "folds_passed": oos_passes,
            "updated_at": now_utc_iso(),
        }
        if enabled:
            curves[inst] = full_r["equity_curve"]
            logging.info(
                f"[cal] {inst} {mode} ENABLED folds={oos_passes}/{n_folds} oos_tr={len(stitched_oos_r)} oos_PF={stitched_oos_pf:.2f} th={th} sl={slm} tp={tpm} "
                f"trades={full_r['trades']} PF={full_r['profit_factor']:.2f} WR={full_r['winrate']:.1%} "
                f"SQN={full_r['sqn']:.2f} MDD={full_r['max_dd']:.1%} OOS_MC={mc_prob:.0%} STRESS2X_PF={stress_pf:.2f}"
            )
            summary_lines.append(
                f"• <b>{inst}</b> ✅ {oos_passes}/{n_folds} F | OOS PF <code>{stitched_oos_pf:.2f}</code> | Full PF <code>{full_r['profit_factor']:.2f}</code> | SQN <code>{full_r['sqn']:.2f}</code> | MC <code>{mc_prob:.0%}</code>"
            )
        else:
            logging.info(
                f"[cal-skip] {inst} {mode} DISABLED folds={oos_passes}/{n_folds} oos_tr={len(stitched_oos_r)} oos_PF={stitched_oos_pf:.2f} th={th} sl={slm} tp={tpm} "
                f"trades={full_r['trades']} PF={full_r['profit_factor']:.2f} SQN={full_r['sqn']:.2f} OOS_MC={mc_prob:.0%} STRESS2X_PF={stress_pf:.2f}"
            )
            summary_lines.append(
                f"• <b>{inst}</b> ⛔ off ({oos_passes}/{n_folds} F, OOS PF {stitched_oos_pf:.2f}, Full PF {full_r['profit_factor']:.2f}, MC {mc_prob:.0%})"
            )

    _write_calibrated_with_meta(calibrated)
    if summary_lines:
        _notify_all(f"📊 <b>Walk-Forward ({mode})</b>\n" + "\n".join(summary_lines))
    if plot_chart and curves and HAS_MPL:
        plt.figure(figsize=(10, 5))
        for name, c in curves.items():
            plt.plot(c, label=name)
        plt.title(f"Purged WF MTF + Exit Parity + Weighted Fees ({mode})")
        plt.xlabel("Trade #")
        plt.ylabel("Equity ($)")
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(CHART_PATH, dpi=110)
        plt.close()


def calibration_config_sig() -> str:
    return f"{BOT_VERSION}|{EXIT_STYLE}|{GLOBAL['bt_min_oos_trades']}|{WF_FOUR_FOLD_MIN_BARS}|{WF_PURGE_BARS}"


def calibration_config_stale() -> bool:
    if not os.path.exists(PARAMS_PATH):
        return True
    try:
        cal = load_calibrated_params()
        meta = cal.get("_meta")
        return not isinstance(meta, dict) or meta.get("config_sig") != calibration_config_sig()
    except Exception:
        return True


def _write_calibrated_with_meta(calibrated: Dict[str, Any]) -> None:
    calibrated["_meta"] = {
        "bot_version": BOT_VERSION,
        "config_sig": calibration_config_sig(),
        "updated_at": now_utc_iso(),
    }
    _atomic_write_json(PARAMS_PATH, calibrated, indent=2)


def calibration_due(conn: sqlite3.Connection) -> bool:
    if calibration_config_stale():
        return True
    last = state_get(conn, "last_cal_ts")
    if not last:
        return True
    try:
        age_h = (now_utc() - _parse_ts(last)).total_seconds() / 3600.0
    except Exception:
        return True
    return age_h >= float(CALIBRATE_INTERVAL_H)


def run_daily_calibration_if_due(conn: sqlite3.Connection) -> None:
    if not calibration_due(conn):
        return
    logging.info("[cal-daily] due: running state-gated daily calibration")
    try:
        run_calibration("SWING", plot_chart=True)
        if ENABLE_SCALPING:
            run_calibration("SCALPING", plot_chart=False)
        if USE_COMMITTEE:
            run_committee_calibration("SWING")
        state_set(conn, "last_cal_ts", now_utc_iso())
        cal = load_calibrated_params()
        lines = [f"🧪 <b>Bot {BOT_VERSION} Daily Calibration</b> | {now_utc_iso()}"]
        for key in sorted(cal):
            if ":" not in key:
                continue
            d = cal[key] or {}
            flag = "✅ ENABLED" if d.get("enabled", True) else "⛔ DISABLED"
            mc = int(round(100.0 * float(d.get("mc_prob", 0.0) or 0.0)))
            lines.append(f"• {key}: {flag} | oos_PF={d.get('oos_pf')} PF={d.get('full_pf')} MC={mc}%")
        _notify_all("\n".join(lines))
    except Exception as e:
        logging.error(f"[cal-daily] failed (will retry on next run): {e}")


# ==============================================================================
# DATABASE, NOTIFICATIONS, EXPORT & LIVE TRADE MONITOR
# ==============================================================================
CANONICAL_DDL = {
    "signals": """
        CREATE TABLE {tbl} (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, bar_ts TEXT,
            instrument TEXT NOT NULL, mode TEXT NOT NULL, direction TEXT NOT NULL,
            entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL, lot REAL,
            risk_usd REAL, score INTEGER, setup TEXT, regime TEXT, source TEXT,
            message TEXT, notified INTEGER DEFAULT 0, signal_id TEXT, bar_close_ts TEXT
        )
    """,
    "open_trades": """
        CREATE TABLE {tbl} (
            id INTEGER PRIMARY KEY AUTOINCREMENT, opened_ts TEXT NOT NULL,
            instrument TEXT NOT NULL, mode TEXT NOT NULL, direction TEXT NOT NULL,
            entry REAL NOT NULL, initial_sl REAL NOT NULL, sl REAL NOT NULL,
            tp1 REAL NOT NULL, tp2 REAL NOT NULL, tp3 REAL NOT NULL,
            lot REAL NOT NULL, risk_usd REAL DEFAULT 0, be_active INTEGER DEFAULT 0,
            tp1_hit INTEGER DEFAULT 0, tp2_hit INTEGER DEFAULT 0,
            max_fav REAL, status TEXT DEFAULT 'OPEN', closed_ts TEXT,
            exit_price REAL, r_result REAL, trail_dist REAL DEFAULT 0,
            last_bar_ts TEXT, bars_held INTEGER DEFAULT 0, source TEXT, signal_id TEXT
        )
    """,
    "cooldown": """
        CREATE TABLE {tbl} (
            instrument TEXT NOT NULL, mode TEXT NOT NULL, direction TEXT NOT NULL,
            last_ts TEXT NOT NULL, last_bar_ts TEXT, PRIMARY KEY (instrument, mode)
        )
    """,
    "state": "CREATE TABLE {tbl} (key TEXT PRIMARY KEY, value TEXT)",
    "shadow_signals": """
        CREATE TABLE {tbl} (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
            instrument TEXT NOT NULL, mode TEXT NOT NULL, strategy TEXT NOT NULL,
            direction TEXT NOT NULL, bar_ts TEXT NOT NULL,
            entry REAL, sl REAL, tp REAL, outcome TEXT DEFAULT 'OPEN', r_result REAL,
            UNIQUE(instrument, mode, strategy, bar_ts)
        )
    """,
}


def db_init(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    for tbl, ddl in CANONICAL_DDL.items():
        conn.execute(ddl.format(tbl=f"IF NOT EXISTS {tbl}"))
    scol = {r[1] for r in conn.execute("PRAGMA table_info(signals)").fetchall()}
    if "signal_id" not in scol:
        conn.execute("ALTER TABLE signals ADD COLUMN signal_id TEXT")
    if "bar_close_ts" not in scol:
        conn.execute("ALTER TABLE signals ADD COLUMN bar_close_ts TEXT")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(open_trades)").fetchall()}
    if "tp1_hit" not in cols:
        conn.execute("ALTER TABLE open_trades ADD COLUMN tp1_hit INTEGER DEFAULT 0")
    if "tp2_hit" not in cols:
        conn.execute("ALTER TABLE open_trades ADD COLUMN tp2_hit INTEGER DEFAULT 0")
    if "max_fav" not in cols:
        conn.execute("ALTER TABLE open_trades ADD COLUMN max_fav REAL")
    if "signal_id" not in cols:
        conn.execute("ALTER TABLE open_trades ADD COLUMN signal_id TEXT")
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_signals_inst_id ON signals(instrument, id DESC);
        CREATE INDEX IF NOT EXISTS idx_signals_bar ON signals(instrument, mode, bar_ts);
        CREATE INDEX IF NOT EXISTS idx_signals_sid ON signals(signal_id);
        CREATE INDEX IF NOT EXISTS idx_open_trades_status ON open_trades(status, instrument, mode);
    """)
    conn.commit()


def make_signal_id(instrument: str, mode: str, bar_ts: str, direction: str) -> str:
    raw = f"{instrument}|{mode}|{bar_ts}|{direction}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=False)


def _chunk_lines(text: str, max_len: int) -> List[str]:
    if len(text) <= max_len:
        return [text]
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for line in text.splitlines():
        if len(line) > max_len:
            if cur:
                chunks.append("\n".join(cur))
                cur, cur_len = [], 0
            for i in range(0, len(line), max_len):
                chunks.append(line[i : i + max_len])
            continue
        add_len = len(line) + (1 if cur else 0)
        if cur_len + add_len > max_len and cur:
            chunks.append("\n".join(cur))
            cur, cur_len = [line], len(line)
        else:
            cur.append(line)
            cur_len += add_len
    if cur:
        chunks.append("\n".join(cur))
    return chunks or [text[:max_len]]


def send_telegram(text: str, chat_id: Optional[str] = None, retries: int = 4) -> bool:
    if not TELEGRAM_BOT_TOKEN or not (chat_id or TELEGRAM_CHAT_ID):
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    cid = chat_id or TELEGRAM_CHAT_ID
    for chunk in _chunk_lines(text, 3900):
        delay = 1.0
        sent = False
        for _ in range(retries):
            try:
                r = _http().post(
                    url,
                    json={"chat_id": cid, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": True},
                    timeout=20,
                )
                if r.ok:
                    sent = True
                    break
                if r.status_code == 429:
                    time.sleep(float(r.json().get("parameters", {}).get("retry_after", delay)))
                    continue
            except Exception:
                pass
            time.sleep(delay)
            delay = min(delay * 2, 20.0)
        if not sent:
            return False
    return True


def send_discord(text: str, retries: int = 3) -> bool:
    if not DISCORD_WEBHOOK_URL:
        return False
    plain = html.unescape(
        text.replace("<b>", "**").replace("</b>", "**").replace("<code>", "`").replace("</code>", "`")
    )
    chunks = _chunk_lines(plain, 1950)
    delay = 1.0
    for chunk in chunks:
        sent = False
        for _ in range(retries):
            try:
                r = _http().post(DISCORD_WEBHOOK_URL, json={"content": chunk}, timeout=20)
                if r.ok:
                    sent = True
                    break
                if r.status_code == 429:
                    retry_after = float(r.json().get("retry_after", delay))
                    time.sleep(min(retry_after, 15.0))
                    continue
            except Exception:
                pass
            time.sleep(delay)
            delay = min(delay * 2, 10.0)
        if not sent:
            return False
    return True


def _notify_all(msg: str) -> Tuple[bool, bool]:
    return send_telegram(msg), send_discord(msg)


def retry_pending_notifications(conn: sqlite3.Connection) -> None:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID) and not DISCORD_WEBHOOK_URL:
        return
    rows = conn.execute(
        "SELECT id, ts, message FROM signals WHERE notified=0 ORDER BY id DESC LIMIT 10"
    ).fetchall()
    now_dt = now_utc()
    for sid, ts_str, msg in rows:
        if (now_dt - _parse_ts(ts_str)).total_seconds() <= 1800 and msg:
            tg_ok, dc_ok = _notify_all(msg)
            if tg_ok or dc_ok:
                conn.execute("UPDATE signals SET notified=1 WHERE id=?", (sid,))
                conn.commit()


def _wib_hhmm(iso_ts: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        wib = dt.astimezone(WIB_TZ)
        return wib.strftime("%H:%M WIB")
    except Exception:
        return ""


def compute_signal_expiry(sig: Dict[str, Any]) -> Tuple[str, str, int]:
    mode = str(sig.get("mode", "SWING"))
    max_age_min = float(MAX_SIGNAL_AGE_MIN.get(mode, 30.0))
    close_ts = sig.get("bar_close_ts")
    if not close_ts:
        tf_sec = int(TIMEFRAMES.get(mode, TIMEFRAMES["SWING"])["entry_sec"])
        open_dt = _parse_ts(str(sig["bar_ts"]))
        close_ts = (open_dt + timedelta(seconds=tf_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
    close_dt = _parse_ts(close_ts)
    exp_iso = (close_dt + timedelta(minutes=max_age_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(close_ts), exp_iso, int(max_age_min)


def format_signal_message(sig: Dict[str, Any]) -> str:
    badge = "🟢" if sig["direction"] == "BUY" else "🔴"
    warn_txt = " ⚠️" if sig["risk_warn"] else ""
    dec = int(INSTRUMENTS.get(sig["instrument"], {}).get("contract", {}).get("decimals", 2))
    _t = sorted([float(sig["tp1"]), float(sig["tp2"]), float(sig["tp3"])], reverse=(sig["direction"] == "SELL"))
    bar_close_ts, exp_iso, age_lim = compute_signal_expiry(sig)
    analytics = compute_signal_analytics(sig)
    sess_tag = market_session_tag(str(sig["instrument"]), _parse_ts(bar_close_ts))
    close_wib = _wib_hhmm(bar_close_ts)
    exp_wib = _wib_hhmm(exp_iso)
    wib_part = f" (= <code>{close_wib}</code>)" if close_wib else ""
    exp_txt = (
        f"⏳ Berlaku s/d: <code>{exp_iso}</code>"
        + (f" (= <code>{exp_wib}</code>)" if exp_wib else "")
        + f" | batas keras {age_lim} mnt"
    )

    manual_mode = str(EXIT_STYLE).lower() == "manual"
    tp_line = (
        f"🎯 TP2 (target utama): <code>{_t[1]:.{dec}f}</code> (R:R <code>1:{analytics['rr_tp2']:.2f}</code> | ref TP1 <code>{_t[0]:.{dec}f}</code> / TP3 <code>{_t[2]:.{dec}f}</code>)"
        if manual_mode
        else f"🎯 TP1: <code>{_t[0]:.{dec}f}</code> | TP2: <code>{_t[1]:.{dec}f}</code> (<code>1:{analytics['rr_tp2']:.2f}</code>) | TP3: <code>{_t[2]:.{dec}f}</code>"
    )
    style_note = (
        "🧪 Mode <code>manual</code>: 1 posisi penuh, 1 SL + 1 TP2 (tanpa partial/trail)."
        if manual_mode
        else "🧪 Mode <code>staged</code>: partial TP1 (50%) / TP2 (25%) / runner TP3 + trail."
    )

    return (
        f"{badge} <b>{_esc(sig['instrument'])} | {_esc(sig['mode'])} | {_esc(sig['direction'])}</b>\n"
        f"Bar close: <code>{_esc(bar_close_ts)}</code> (UTC){wib_part} | Sesi: <code>{sess_tag}</code> | Skor: <code>{sig['score']}/100</code>\n"
        f"Setup: <code>{_esc(sig['setup'])}</code> ({_esc(sig['regime'])})\n"
        f"Entry (market): <code>{float(sig['entry']):.{dec}f}</code> (zona valid: <code>{analytics['entry_zone_low']:.{dec}f}</code>–<code>{analytics['entry_zone_high']:.{dec}f}</code>) | Sumber: <code>{_esc(sig['source'])}</code>\n"
        f"SL: <code>{float(sig['sl']):.{dec}f}</code> (jarak <code>{analytics['sl_pts']:.{dec}f}</code>)\n"
        f"{tp_line}\n"
        f"Lot: <code>{sig['lot']:.2f}</code>{warn_txt} (${sig['risk_usd']:.0f}) | "
        f"ADX {sig['adx']:.1f} | RSI {sig['rsi']:.0f} | <code>{_esc(bar_close_ts[11:16])} UTC</code>\n"
        f"{style_note}\n"
        f"⚡ Eksekusi ≤{age_lim} mnt; skip jika geser >{int(MAX_ENTRY_DRIFT_FRAC*100)}% jarak SL; tanpa SL = tidak trade.\n"
        f"{exp_txt}"
    )


def export_machine_signals(conn: sqlite3.Connection) -> None:
    try:
        cutoff = (now_utc() - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = conn.execute(
            "SELECT s.signal_id, s.ts, s.bar_ts, s.bar_close_ts, s.instrument, s.mode, s.direction, "
            "s.entry, s.sl, s.tp1, s.tp2, s.tp3, s.lot, s.risk_usd, s.score, s.setup, s.regime, s.source, "
            "COALESCE(ot.status, 'UNKNOWN') "
            "FROM signals s "
            "LEFT JOIN open_trades ot ON ot.signal_id = s.signal_id "
            "WHERE s.ts >= ? AND s.entry IS NOT NULL AND s.sl IS NOT NULL AND s.tp2 IS NOT NULL "
            "ORDER BY s.id DESC LIMIT 50",
            (cutoff,),
        ).fetchall()
        sigs_out = []
        for r in rows:
            mode = str(r[5])
            bar_ts = str(r[2] or "")
            close_ts, exp_iso, _ = compute_signal_expiry({"mode": mode, "bar_ts": bar_ts, "bar_close_ts": r[3]})
            analytics = compute_signal_analytics({
                "instrument": r[4], "entry": r[7], "sl": r[8], "tp2": r[10],
            })
            sigs_out.append({
                "signal_id": r[0], "ts": r[1], "bar_ts": bar_ts,
                "bar_close_ts": close_ts, "expires_at": exp_iso,
                "session": market_session_tag(str(r[4]), _parse_ts(close_ts)),
                "instrument": r[4], "mode": mode, "direction": r[6],
                "entry": r[7], "sl": r[8], "tp1": r[9], "tp2": r[10], "tp3": r[11],
                "entry_zone_low": analytics["entry_zone_low"],
                "entry_zone_high": analytics["entry_zone_high"],
                "rr_tp2": analytics["rr_tp2"],
                "lot": r[12], "risk_usd": r[13], "score": r[14],
                "setup": r[15], "regime": r[16], "source": r[17], "trade_status": r[18],
            })
        payload = {
            "schema": "bot-signals-v2",
            "bot_version": BOT_VERSION,
            "generated_at": now_utc_iso(),
            "exit_style": EXIT_STYLE,
            "max_age_min": MAX_SIGNAL_AGE_MIN,
            "max_entry_drift_frac": MAX_ENTRY_DRIFT_FRAC,
            "signals": sigs_out,
        }
        if os.path.exists(LATEST_SIGNALS_PATH):
            try:
                with open(LATEST_SIGNALS_PATH, "r", encoding="utf-8") as f:
                    prev = json.load(f)
                if (
                    isinstance(prev, dict)
                    and prev.get("schema") == payload["schema"]
                    and prev.get("bot_version") == payload["bot_version"]
                    and prev.get("exit_style") == payload["exit_style"]
                    and prev.get("signals") == payload["signals"]
                ):
                    logging.info(f"[export] {LATEST_SIGNALS_PATH}: unchanged ({len(rows)} sinyal)")
                    return
            except Exception:
                pass
        _atomic_write_json(LATEST_SIGNALS_PATH, payload, indent=1)
        logging.info(f"[export] {LATEST_SIGNALS_PATH}: {len(rows)} sinyal (<24 jam)")
    except Exception as exc:
        logging.warning(f"[export] gagal tulis {LATEST_SIGNALS_PATH}: {exc}")


def monitor_open_trades(conn: sqlite3.Connection) -> None:
    manual_exit = str(EXIT_STYLE).lower() == "manual"
    rows = conn.execute(
        "SELECT id, opened_ts, instrument, mode, direction, entry, initial_sl, sl, tp1, tp2, tp3, "
        "be_active, COALESCE(tp1_hit, 0), COALESCE(tp2_hit, 0), max_fav, trail_dist, last_bar_ts, bars_held, source "
        "FROM open_trades WHERE status='OPEN'"
    ).fetchall()

    for (
        tid, opened_ts, inst, mode, direction, entry, initial_sl, sl, tp1, tp2, tp3,
        be_active, tp1_hit_val, tp2_hit_val, max_fav_val, trail_dist, last_bar_ts, bars_held, src_locked,
    ) in rows:
        if not market_open(inst, for_monitoring=True):
            continue
        tf = TIMEFRAMES[mode]
        ref_ts = last_bar_ts or opened_ts
        elapsed_bars = max(10, int((now_utc() - _parse_ts(ref_ts)).total_seconds() // tf["entry_sec"]) + 10)
        min_bars_need = min(elapsed_bars, int(tf["max_hold_bars"]) + 20)
        _, df_ent, _ = fetch_pair_locked(
            inst, mode, preferred_source=src_locked,
            min_bars_override=min_bars_need, allow_fallback_if_locked_fails=True,
        )
        if df_ent is None or df_ent.empty:
            continue

        ent_open_sec = _to_epoch_sec(df_ent.index)
        if last_bar_ts:
            fresh = df_ent[ent_open_sec > _parse_ts(last_bar_ts).timestamp() + 1.0]
        else:
            fresh = df_ent[(ent_open_sec + tf["entry_sec"]) > _parse_ts(opened_ts).timestamp()]
        if fresh.empty:
            continue

        spread = float(GLOBAL["spread_pts"].get(inst, 1.0))
        slip = float(GLOBAL["slippage_pts"].get(inst, 0.1))
        fee_bps = float(GLOBAL["taker_fee_bps"].get(inst, 0.0))
        orig_risk = max(abs(float(entry) - float(initial_sl)), 1e-9)
        t_dist = float(trail_dist) if trail_dist and float(trail_dist) > 0 else orig_risk * (tf["trail_atr"] / tf["sl_atr"])
        be_trig = float(tf["be_trigger_r"]) * orig_risk
        active_sl = float(sl)
        be_on = int(be_active or 0)
        tp1_hit = int(tp1_hit_val or 0)
        tp2_hit = int(tp2_hit_val or 0)
        max_fav = float(max_fav_val) if max_fav_val is not None else float(entry)
        held = int(bars_held or 0)
        max_hold = int(tf["max_hold_bars"])

        def calc_r(px: float) -> float:
            return round(
                compute_weighted_exit_r(
                    direction, float(entry), float(initial_sl), float(tp1), float(tp2),
                    px, bool(tp1_hit), bool(tp2_hit), float(tf["tp1_r"]), fee_bps,
                    manual_exit=manual_exit,
                ),
                2,
            )

        for bar_idx, bar in fresh.iterrows():
            bar_iso = bar_idx.strftime("%Y-%m-%dT%H:%M:%SZ")
            op, hi, lo, cl = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
            held += 1

            if direction == "BUY":
                bo, bl, bh, bc = op - spread / 2.0, lo - spread / 2.0, hi - spread / 2.0, cl - spread / 2.0
                if bo <= active_sl or bl <= active_sl:
                    ex = (bo - slip) if bo <= active_sl else (active_sl - slip)
                    r_res = calc_r(ex)
                    status = "CLOSED_TRAIL" if (not manual_exit and (be_on or tp1_hit)) else "CLOSED_SL"
                    conn.execute(
                        "UPDATE open_trades SET status=?, closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                        (status, now_utc_iso(), ex, r_res, round(max_fav, 4), bar_iso, held, tid),
                    )
                    conn.commit()
                    _notify_all(f"🛑 <b>{_esc(inst)} {_esc(mode)} BUY</b> {status} @ <code>{ex:.2f}</code> ({r_res:+.2f}R)")
                    break
                if bh > max_fav:
                    max_fav = bh
                if manual_exit:
                    if bh >= tp2:
                        r_res = calc_r(tp2)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TP2', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), tp2, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"🎯 <b>{_esc(inst)} {_esc(mode)} BUY</b> TP2 @ <code>{tp2:.2f}</code> ({r_res:+.2f}R)")
                        break
                    if held >= max_hold:
                        ex = max(bc - slip, active_sl - slip)
                        r_res = calc_r(ex)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TIMEOUT', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), ex, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"⏱️ <b>{_esc(inst)} {_esc(mode)} BUY</b> TIMEOUT @ <code>{ex:.2f}</code> ({r_res:+.2f}R)")
                        break
                else:
                    if not tp1_hit and bh >= tp1:
                        tp1_hit, be_on = 1, 1
                        active_sl = max(active_sl, entry + 0.08 * orig_risk)
                        conn.execute(
                            "UPDATE open_trades SET tp1_hit=1, be_active=1, sl=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (round(active_sl, 4), round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"✅ <b>{_esc(inst)} {_esc(mode)} BUY</b> TP1 50% @ <code>{tp1:.2f}</code> | BE+ locked (SL <code>{active_sl:.2f}</code>)")
                    if not tp2_hit and bh >= tp2:
                        tp2_hit, be_on = 1, 1
                        active_sl = max(active_sl, tp1)
                        conn.execute(
                            "UPDATE open_trades SET tp2_hit=1, be_active=1, sl=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (round(active_sl, 4), round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"🎯 <b>{_esc(inst)} {_esc(mode)} BUY</b> TP2 25% @ <code>{tp2:.2f}</code> | Runner SL <code>{active_sl:.2f}</code>")
                    if bh >= tp3:
                        r_res = calc_r(tp3)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TP3', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), tp3, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"🚀 <b>{_esc(inst)} {_esc(mode)} BUY</b> TP3 @ <code>{tp3:.2f}</code> ({r_res:+.2f}R)")
                        break
                    if (max_fav - entry) >= be_trig:
                        new_sl = max(active_sl, entry + 0.08 * orig_risk, max_fav - t_dist)
                        if new_sl > active_sl:
                            active_sl, be_on = new_sl, 1
                            conn.execute(
                                "UPDATE open_trades SET be_active=1, sl=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                                (round(active_sl, 4), round(max_fav, 4), bar_iso, held, tid),
                            )
                            conn.commit()
                    if held >= max_hold:
                        ex = max(bc - slip, active_sl - slip)
                        r_res = calc_r(ex)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TIMEOUT', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), ex, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"⏱️ <b>{_esc(inst)} {_esc(mode)} BUY</b> TIMEOUT @ <code>{ex:.2f}</code> ({r_res:+.2f}R)")
                        break
            else:
                ao, ah, al, ac = op + spread / 2.0, hi + spread / 2.0, lo + spread / 2.0, cl + spread / 2.0
                if ao >= active_sl or ah >= active_sl:
                    ex = (ao + slip) if ao >= active_sl else (active_sl + slip)
                    r_res = calc_r(ex)
                    status = "CLOSED_TRAIL" if (not manual_exit and (be_on or tp1_hit)) else "CLOSED_SL"
                    conn.execute(
                        "UPDATE open_trades SET status=?, closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                        (status, now_utc_iso(), ex, r_res, round(max_fav, 4), bar_iso, held, tid),
                    )
                    conn.commit()
                    _notify_all(f"🛑 <b>{_esc(inst)} {_esc(mode)} SELL</b> {status} @ <code>{ex:.2f}</code> ({r_res:+.2f}R)")
                    break
                if al < max_fav:
                    max_fav = al
                if manual_exit:
                    if al <= tp2:
                        r_res = calc_r(tp2)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TP2', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), tp2, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"🎯 <b>{_esc(inst)} {_esc(mode)} SELL</b> TP2 @ <code>{tp2:.2f}</code> ({r_res:+.2f}R)")
                        break
                    if held >= max_hold:
                        ex = min(ac + slip, active_sl + slip)
                        r_res = calc_r(ex)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TIMEOUT', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), ex, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"⏱️ <b>{_esc(inst)} {_esc(mode)} SELL</b> TIMEOUT @ <code>{ex:.2f}</code> ({r_res:+.2f}R)")
                        break
                else:
                    if not tp1_hit and al <= tp1:
                        tp1_hit, be_on = 1, 1
                        active_sl = min(active_sl, entry - 0.08 * orig_risk)
                        conn.execute(
                            "UPDATE open_trades SET tp1_hit=1, be_active=1, sl=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (round(active_sl, 4), round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"✅ <b>{_esc(inst)} {_esc(mode)} SELL</b> TP1 50% @ <code>{tp1:.2f}</code> | BE+ locked (SL <code>{active_sl:.2f}</code>)")
                    if not tp2_hit and al <= tp2:
                        tp2_hit, be_on = 1, 1
                        active_sl = min(active_sl, tp1)
                        conn.execute(
                            "UPDATE open_trades SET tp2_hit=1, be_active=1, sl=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (round(active_sl, 4), round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"🎯 <b>{_esc(inst)} {_esc(mode)} SELL</b> TP2 25% @ <code>{tp2:.2f}</code> | Runner SL <code>{active_sl:.2f}</code>")
                    if al <= tp3:
                        r_res = calc_r(tp3)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TP3', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), tp3, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"🚀 <b>{_esc(inst)} {_esc(mode)} SELL</b> TP3 @ <code>{tp3:.2f}</code> ({r_res:+.2f}R)")
                        break
                    if (entry - max_fav) >= be_trig:
                        new_sl = min(active_sl, entry - 0.08 * orig_risk, max_fav + t_dist)
                        if new_sl < active_sl:
                            active_sl, be_on = new_sl, 1
                            conn.execute(
                                "UPDATE open_trades SET be_active=1, sl=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                                (round(active_sl, 4), round(max_fav, 4), bar_iso, held, tid),
                            )
                            conn.commit()
                    if held >= max_hold:
                        ex = min(ac + slip, active_sl + slip)
                        r_res = calc_r(ex)
                        conn.execute(
                            "UPDATE open_trades SET status='CLOSED_TIMEOUT', closed_ts=?, exit_price=?, r_result=?, max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                            (now_utc_iso(), ex, r_res, round(max_fav, 4), bar_iso, held, tid),
                        )
                        conn.commit()
                        _notify_all(f"⏱️ <b>{_esc(inst)} {_esc(mode)} SELL</b> TIMEOUT @ <code>{ex:.2f}</code> ({r_res:+.2f}R)")
                        break

            conn.execute(
                "UPDATE open_trades SET max_fav=?, last_bar_ts=?, bars_held=? WHERE id=?",
                (round(max_fav, 4), bar_iso, held, tid),
            )
            conn.commit()


def correlation_cap_ok(conn: sqlite3.Connection, inst: str, new_risk_usd: float) -> bool:
    bucket = INSTRUMENTS[inst]["corr_bucket"]
    same_bucket = [k for k, v in INSTRUMENTS.items() if v["corr_bucket"] == bucket]
    placeholders = ",".join("?" for _ in same_bucket)
    open_rows = conn.execute(
        f"SELECT COALESCE(SUM(risk_usd), 0) FROM open_trades WHERE status='OPEN' AND instrument IN ({placeholders})",
        tuple(same_bucket),
    ).fetchone()
    open_risk_usd = float(open_rows[0] or 0.0)
    bal = effective_balance(conn)
    max_bucket_usd = bal * (float(ACCOUNT["max_corr_bucket_risk"]) / 100.0)
    return (open_risk_usd + new_risk_usd) <= (max_bucket_usd + 1e-6)


def portfolio_heat_ok(conn: sqlite3.Connection, new_risk_usd: float) -> bool:
    open_row = conn.execute("SELECT COALESCE(SUM(risk_usd), 0) FROM open_trades WHERE status='OPEN'").fetchone()
    total_open = float(open_row[0] or 0.0)
    bal = effective_balance(conn)
    max_heat_usd = bal * (float(ACCOUNT["max_total_heat_pct"]) / 100.0)
    return (total_open + new_risk_usd) <= (max_heat_usd + 1e-6)


def cooldown_ok(conn: sqlite3.Connection, inst: str, mode: str, direction: str, bar_ts: str, risk_usd: float) -> Tuple[bool, str]:
    if conn.execute("SELECT COUNT(*) FROM open_trades WHERE instrument=? AND mode=? AND status='OPEN'", (inst, mode)).fetchone()[0] > 0:
        return False, "open_trade"
    if conn.execute("SELECT COUNT(*) FROM signals WHERE instrument=? AND mode=? AND bar_ts=?", (inst, mode, bar_ts)).fetchone()[0] > 0:
        return False, "duplicate_bar"
    if not correlation_cap_ok(conn, inst, risk_usd):
        logging.info(f"[corr-cap] skip {inst} {mode}: correlation bucket exposure would exceed cap")
        return False, "portfolio"
    if not portfolio_heat_ok(conn, risk_usd):
        logging.info(f"[heat-cap] skip {inst} {mode}: total portfolio heat cap reached")
        return False, "portfolio"
    row = conn.execute("SELECT direction, last_ts, last_bar_ts FROM cooldown WHERE instrument=? AND mode=?", (inst, mode)).fetchone()
    if not row:
        return True, "ok"
    last_dir, last_ts, last_bar = row
    if last_bar and last_bar == bar_ts:
        return False, "cooldown"
    tf = TIMEFRAMES[mode]
    age_min = (now_utc() - _parse_ts(last_ts)).total_seconds() / 60.0
    if age_min < (tf["cooldown_same_min"] if last_dir == direction else tf["cooldown_flip_min"]):
        return False, "cooldown"
    return True, "ok"


def run_live(conn: sqlite3.Connection) -> None:
    retry_pending_notifications(conn)
    monitor_open_trades(conn)
    check_circuit_breaker(conn)
    update_weekly_lock(conn)
    GLOBAL["live_risk_scale"] = early_warning_update(conn)
    if hibernation_active(conn):
        logging.warning("[safe-mode] hibernation active: live signal generation skipped")
        return
    if weekly_drawdown_locked(conn):
        logging.warning("[weekly-lock] active: live signal generation skipped")
        return

    if calibration_config_stale():
        logging.info(f"[cal-bootstrap] {PARAMS_PATH} hilang/usang vs config ({calibration_config_sig()}) — menjalankan kalibrasi walk-forward")
        run_daily_calibration_if_due(conn)

    calibrated = load_calibrated_params()
    committee = load_committee_params() if USE_COMMITTEE else {}
    bal_now = effective_balance(conn)
    candidates: List[Dict[str, Any]] = []

    for inst in INSTRUMENTS:
        for mode in ("SCALPING", "SWING"):
            if mode == "SCALPING" and not ENABLE_SCALPING:
                note_reject("scalping_off")
                continue
            if not market_open(inst, for_monitoring=False, mode=mode):
                continue
            try:
                sig = evaluate_signal(inst, mode, calibrated, bal_override=bal_now)
                if sig is None and USE_COMMITTEE:
                    sig = evaluate_committee_signal(inst, mode, committee, bal_override=bal_now)
                if sig is not None:
                    candidates.append(sig)
            except Exception as e:
                logging.exception(f"[eval] {inst} {mode}: {e}")

    candidates.sort(key=lambda s: (int(s["score"]), float(s["adx"])), reverse=True)

    for sig in candidates:
        inst, mode = sig["instrument"], sig["mode"]
        cd_ok, cd_reason = cooldown_ok(conn, inst, mode, sig["direction"], sig["bar_ts"], sig["risk_usd"])
        if not cd_ok:
            note_reject(cd_reason)
            continue

        bar_close_ts, _, max_age_min = compute_signal_expiry(sig)
        # Signal age is measured from candle CLOSE (actionable trigger), not candle OPEN!
        sig_age_min = (now_utc() - _parse_ts(bar_close_ts)).total_seconds() / 60.0
        micro_now = fetch_live_microstructure(inst, use_cache=True)
        sl_dist_abs = max(abs(float(sig["entry"]) - float(sig["sl"])), 1e-9)
        drift_vs_sl = 0.0
        if micro_now.get("price"):
            sp_eff = float(micro_now.get("spread_pts") or GLOBAL["spread_pts"].get(inst, 0.0))
            slip_eff = float(GLOBAL["slippage_pts"].get(inst, 0.0))
            live_exec = (float(micro_now["price"]) + sp_eff / 2.0 + slip_eff) if sig["direction"] == "BUY" else (float(micro_now["price"]) - sp_eff / 2.0 - slip_eff)
            drift_vs_sl = abs(live_exec - float(sig["entry"])) / sl_dist_abs
        if sig_age_min > float(max_age_min) or drift_vs_sl > float(MAX_ENTRY_DRIFT_FRAC):
            logging.warning(
                f"[stale-skip] {inst} {mode} {sig['direction']} close={bar_close_ts} "
                f"age={sig_age_min:.1f}m (max {max_age_min:.0f}m) drift_vs_sl={drift_vs_sl*100:.1f}% — not actionable, skipped"
            )
            note_reject("stale")
            continue

        signal_id = make_signal_id(inst, mode, sig["bar_ts"], sig["direction"])
        if conn.execute("SELECT 1 FROM signals WHERE signal_id=? LIMIT 1", (signal_id,)).fetchone():
            logging.info(f"[dedup] {inst} {mode} {sig['direction']} bar={sig['bar_ts']} already signaled ({signal_id})")
            continue
        msg = format_signal_message(sig)
        monitor_bar_ts = sig.get("monitor_bar_ts") or sig["bar_ts"]
        with conn:
            cur = conn.execute(
                "INSERT INTO signals(ts,bar_ts,bar_close_ts,instrument,mode,direction,entry,sl,tp1,tp2,tp3,lot,risk_usd,score,setup,regime,source,message,notified,signal_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)",
                (
                    sig["ts"], sig["bar_ts"], bar_close_ts, inst, mode, sig["direction"], sig["entry"], sig["sl"],
                    sig["tp1"], sig["tp2"], sig["tp3"], sig["lot"], sig["risk_usd"], sig["score"],
                    sig["setup"], sig["regime"], sig["source"], msg, signal_id,
                ),
            )
            sig_id = cur.lastrowid
            conn.execute(
                "INSERT INTO open_trades(opened_ts,instrument,mode,direction,entry,initial_sl,sl,tp1,tp2,tp3,lot,risk_usd,max_fav,trail_dist,last_bar_ts,bars_held,source,signal_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    sig["ts"], inst, mode, sig["direction"], sig["entry"], sig["sl"], sig["sl"],
                    sig["tp1"], sig["tp2"], sig["tp3"], sig["lot"], sig["risk_usd"], sig["entry"],
                    sig["trail_dist"], monitor_bar_ts, 0, sig["source"], signal_id,
                ),
            )
            conn.execute(
                "INSERT INTO cooldown(instrument,mode,direction,last_ts,last_bar_ts) VALUES(?,?,?,?,?) "
                "ON CONFLICT(instrument,mode) DO UPDATE SET direction=excluded.direction, last_ts=excluded.last_ts, last_bar_ts=excluded.last_bar_ts",
                (inst, mode, sig["direction"], sig["ts"], sig["bar_ts"]),
            )
        tg_ok, dc_ok = _notify_all(msg)
        if tg_ok or dc_ok:
            conn.execute("UPDATE signals SET notified=1 WHERE id=?", (sig_id,))
            conn.commit()


# ==============================================================================
# SHADOW LAB & FORENSIC AUDIT
# ==============================================================================
def _replay_signal_manual(
    df_ent: Any,
    bar_ts: str,
    direction: str,
    entry: float,
    sl: float,
    tp: float,
    spread: float = 0.0,
    slip: float = 0.0,
    fee_bps: float = 0.0,
    max_hold_bars: Optional[int] = None,
) -> Optional[float]:
    try:
        sec = _to_epoch_sec(df_ent.index)
        start = _parse_ts(bar_ts).timestamp() + 1.0
        risk = abs(float(entry) - float(sl))
        if risk <= 0:
            return None
        held = 0
        for i in range(len(df_ent)):
            if sec[i] <= start:
                continue
            held += 1
            bar = df_ent.iloc[i]
            op, hi, lo, cl = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
            if direction == "BUY":
                bo, bl, bh, bc = op - spread / 2.0, lo - spread / 2.0, hi - spread / 2.0, cl - spread / 2.0
                if bo <= sl:
                    return compute_weighted_exit_r("BUY", entry, sl, tp, tp, bo - slip, False, False, 1.0, fee_bps, manual_exit=True)
                if bl <= sl:
                    return compute_weighted_exit_r("BUY", entry, sl, tp, tp, sl - slip, False, False, 1.0, fee_bps, manual_exit=True)
                if bh >= tp:
                    return compute_weighted_exit_r("BUY", entry, sl, tp, tp, tp, False, False, 1.0, fee_bps, manual_exit=True)
                if max_hold_bars is not None and held >= max_hold_bars:
                    ex = max(bc - slip, sl - slip)
                    return compute_weighted_exit_r("BUY", entry, sl, tp, tp, ex, False, False, 1.0, fee_bps, manual_exit=True)
            else:
                ao, ah, al, ac = op + spread / 2.0, hi + spread / 2.0, lo + spread / 2.0, cl + spread / 2.0
                if ao >= sl:
                    return compute_weighted_exit_r("SELL", entry, sl, tp, tp, ao + slip, False, False, 1.0, fee_bps, manual_exit=True)
                if ah >= sl:
                    return compute_weighted_exit_r("SELL", entry, sl, tp, tp, sl + slip, False, False, 1.0, fee_bps, manual_exit=True)
                if al <= tp:
                    return compute_weighted_exit_r("SELL", entry, sl, tp, tp, tp, False, False, 1.0, fee_bps, manual_exit=True)
                if max_hold_bars is not None and held >= max_hold_bars:
                    ex = min(ac + slip, sl + slip)
                    return compute_weighted_exit_r("SELL", entry, sl, tp, tp, ex, False, False, 1.0, fee_bps, manual_exit=True)
        return None
    except Exception:
        return None


def _make_shadow_allow(
    cfg: Dict[str, Any],
    hurst_at: Callable[[int], Optional[float]],
    ry_delta_at: Callable[[int], Optional[float]],
) -> Optional[Callable[[int, str], bool]]:
    hmin = cfg.get("hurst_min")
    macro = bool(cfg.get("macro_yield"))
    if hmin is None and not macro:
        return None

    def allow(i: int, direction: str) -> bool:
        if hmin is not None:
            h = hurst_at(i)
            if h is None or h < float(hmin):
                return False
        if macro:
            dy = ry_delta_at(i)
            if dy is None:
                return False
            if direction == "BUY" and dy > 0:
                return False
            if direction == "SELL" and dy < 0:
                return False
        return True

    return allow


def _shadow_eval_cache(
    conn: sqlite3.Connection,
    inst: str,
    mode: str,
    strat: str,
    sc: Optional[List[Optional[Tuple[str, float]]]],
    df_ent: Any,
    ent_a: Dict[str, Any],
    ent_dts: List[datetime],
    ent_open_ts: Any,
    sl_mult: float,
    tp_mult: float,
    since_ts: float,
    spr: float,
    slp: float,
    now_iso: str,
    base_pf: float,
    allow: Optional[Callable[[int, str], bool]] = None,
) -> Optional[str]:
    if sc is None:
        return None
    tf = TIMEFRAMES[mode]
    fee_bps = float(GLOBAL["taker_fee_bps"].get(inst, 0.0))
    n = len(df_ent)
    for i in range(80, n - 2):
        if ent_open_ts[i] <= since_ts or sc[i] is None:
            continue
        direction0, _ = sc[i]
        if allow is not None and not allow(i, str(direction0)):
            continue
        bar_ts = ent_dts[i].strftime("%Y-%m-%dT%H:%M:%SZ")
        dup = conn.execute(
            "SELECT 1 FROM shadow_signals WHERE instrument=? AND mode=? AND strategy=? AND bar_ts=?",
            (inst, mode, strat, bar_ts),
        ).fetchone()
        if dup:
            continue
        direction, atr = sc[i]
        atr = float(atr)
        sl_dist = sl_mult * atr
        if direction == "BUY":
            fill = float(ent_a["Open"][i + 1]) + spr / 2.0 + slp
            sl_p, tp_p = fill - sl_dist, fill + tp_mult * atr
        else:
            fill = float(ent_a["Open"][i + 1]) - spr / 2.0 - slp
            sl_p, tp_p = fill + sl_dist, fill - tp_mult * atr
        r = _replay_signal_manual(
            df_ent, bar_ts, direction, fill, sl_p, tp_p,
            spread=spr, slip=slp, fee_bps=fee_bps, max_hold_bars=int(tf["max_hold_bars"]),
        )
        outcome = "OPEN" if r is None else ("WIN" if r > 0 else "LOSS")
        conn.execute(
            "INSERT OR IGNORE INTO shadow_signals(ts,instrument,mode,strategy,direction,bar_ts,entry,sl,tp,outcome,r_result) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (now_iso, inst, mode, strat, direction, bar_ts, round(fill, 4), round(sl_p, 4), round(tp_p, 4), outcome, r),
        )
    open_rows = conn.execute(
        "SELECT id, direction, bar_ts, entry, sl, tp FROM shadow_signals "
        "WHERE instrument=? AND mode=? AND strategy=? AND outcome='OPEN'",
        (inst, mode, strat),
    ).fetchall()
    for rid, d, bts, e, s, t in open_rows:
        r = _replay_signal_manual(
            df_ent, bts, d, float(e), float(s), float(t),
            spread=spr, slip=slp, fee_bps=fee_bps, max_hold_bars=int(tf["max_hold_bars"]),
        )
        if r is not None:
            conn.execute("UPDATE shadow_signals SET outcome=?, r_result=? WHERE id=?", ("WIN" if r > 0 else "LOSS", r, rid))
    conn.commit()
    res = conn.execute(
        "SELECT r_result FROM shadow_signals WHERE instrument=? AND mode=? AND strategy=? AND r_result IS NOT NULL",
        (inst, mode, strat),
    ).fetchall()
    n_res = len(res)
    if n_res == 0:
        return None
    rs_ = [float(x[0]) for x in res]
    gw = sum(r for r in rs_ if r > 0)
    gl = abs(sum(r for r in rs_ if r < 0))
    pf = (gw / gl) if gl > 1e-9 else (999.0 if gw > 0 else 0.0)
    verdict = ""
    if n_res >= 20 and pf > 1.0 and (base_pf <= 0 or pf >= base_pf):
        verdict = " → KANDIDAT PROMOSI"
    elif n_res >= 20:
        verdict = " → TIDAK DIPROMOSIKAN"
    pf_disp = "tanpa-loss(n-min)" if (gl <= 1e-9 and gw > 0) else f"{pf:.2f}"
    line = f"🧬 {inst} {mode} shadow[{strat}]: n={n_res} PF={pf_disp} (baseline {base_pf:.2f}){verdict}"
    logging.info(f"[shadow] {inst} {mode} {strat} n={n_res} pf={pf:.2f}")
    return line


def run_shadow_evaluation(conn: sqlite3.Connection, preloaded_data: Optional[Dict[Tuple[str, str], Tuple[Any, Any]]] = None) -> List[str]:
    logging.info("[shadow] evaluation start")
    cal = load_calibrated_params()
    last = state_get(conn, "last_shadow_ts")
    since_dt = _parse_ts(last) if last else (now_utc() - timedelta(days=2))
    since_ts = since_dt.timestamp()
    report: List[str] = []
    now_iso = now_utc_iso()

    for key, base in sorted(cal.items()):
        if ":" not in key or not isinstance(base, dict) or (not base.get("enabled", False) and key not in SHADOW_FORCE):
            continue
        inst, mode = key.split(":", 1)
        try:
            if preloaded_data and (inst, mode) in preloaded_data and len(preloaded_data[(inst, mode)][1]) >= 400:
                df_htf, df_ent = preloaded_data[(inst, mode)]
            else:
                df_htf, df_ent, _ = fetch_pair_locked(inst, mode, history=True)
            if df_htf is None or df_ent is None or len(df_ent) < 400:
                continue
            df_htf, df_ent = compute_indicators(df_htf), compute_indicators(df_ent)
            htf_a, ent_a = extract_arrays(df_htf), extract_arrays(df_ent)
            htf_sh, htf_sl = extract_causal_swings(df_htf, lookback=int(GLOBAL["swing_lookback"]))
            tf = TIMEFRAMES[mode]
            htf_close_ts = _to_epoch_sec(df_htf.index) + tf["htf_sec"]
            ent_open_ts = _to_epoch_sec(df_ent.index)
            ent_close_ts = ent_open_ts + tf["entry_sec"]
            ent_dts = [ts.to_pydatetime() for ts in df_ent.index]
            base_th = int(base.get("threshold", 66) or 66)
            base_sl = float(base.get("sl_mult", 2.3) or 2.3)
            base_tp = float(base.get("tp_mult", 4.8) or 4.8)
            base_pf = float(base.get("oos_pf") or 0.0)
            spr = float(GLOBAL["spread_pts"].get(inst, 1.0))
            slp = float(GLOBAL["slippage_pts"].get(inst, 0.1))

            hurst_memo: Dict[int, Optional[float]] = {}

            def _hurst_at(i: int) -> Optional[float]:
                if i not in hurst_memo:
                    hurst_memo[i] = _hurst_exponent(ent_a["Close"][max(0, i - 299) : i + 1])
                return hurst_memo[i]

            ry_rows: List[Tuple[str, float]] = []
            if inst == "XAUUSD":
                try:
                    ry_rows = _fred_series("DFII10")
                except Exception:
                    ry_rows = []

            def _ry_delta_at(i: int) -> Optional[float]:
                if not ry_rows:
                    return None
                bar_date = ent_dts[i].strftime("%Y-%m-%d")
                past = [v for d, v in ry_rows if d < bar_date]
                if len(past) < 6:
                    return None
                return round(past[-1] - past[-6], 3)

            cands = dict(SHADOW_CANDIDATES)
            if inst == "XAUUSD" and ry_rows:
                cands["rydn"] = {"macro_yield": True}

            for strat, cfg in cands.items():
                th = base_th + int(cfg.get("threshold_delta", 0))
                tp_mult = float(cfg.get("tp_override", base_tp))
                sl_mult = float(cfg.get("sl_override", base_sl))
                sc = precompute_signals_for_threshold(htf_a, htf_sh, htf_sl, htf_close_ts, ent_a, ent_close_ts, ent_dts, inst, mode, th)
                has_rows = conn.execute(
                    "SELECT 1 FROM shadow_signals WHERE instrument=? AND mode=? AND strategy=? LIMIT 1",
                    (inst, mode, strat),
                ).fetchone()
                eff_since = since_ts if has_rows else 0.0
                line = _shadow_eval_cache(
                    conn, inst, mode, strat, sc, df_ent, ent_a, ent_dts, ent_open_ts,
                    sl_mult, tp_mult, eff_since, spr, slp, now_iso, base_pf,
                    allow=_make_shadow_allow(cfg, _hurst_at, _ry_delta_at),
                )
                if line:
                    report.append(line)

            if key in SHADOW_FORCE and not base.get("enabled", False):
                for fam, variants in COMMITTEE_VARIANTS.items():
                    for var in variants:
                        strat = f"{fam}/{var['name']}"
                        sc2 = _committee_sig_cache(fam, ent_a, ent_dts, inst, mode, var)
                        line = _shadow_eval_cache(
                            conn, inst, mode, strat, sc2, df_ent, ent_a, ent_dts, ent_open_ts,
                            float(tf["sl_atr"]), float(tf["tp_atr"][1]), since_ts, spr, slp, now_iso, base_pf,
                        )
                        if line:
                            report.append(line)
        except Exception as e:
            logging.error(f"[shadow] {inst} {mode}: {e}")
    state_set(conn, "last_shadow_ts", now_utc_iso())
    logging.info("[shadow] done")
    return report


def run_audit(conn: sqlite3.Connection) -> None:
    logging.info("[audit] forensic audit start")
    monitor_open_trades(conn)
    check_circuit_breaker(conn)
    update_weekly_lock(conn)
    hibernating = hibernation_active(conn)

    run_daily_calibration_if_due(conn)
    early_warning_update(conn)

    last = state_get(conn, "last_audit_ts")
    since_iso = last or (now_utc() - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Audit uses reconciled closed trades from open_trades (covering manual & staged parity)
    # rather than skipping unresolved signals forever when last_audit_ts advances.
    closed_rows = conn.execute(
        "SELECT instrument, mode, r_result FROM open_trades "
        "WHERE status!='OPEN' AND r_result IS NOT NULL AND closed_ts > ? ORDER BY closed_ts ASC",
        (since_iso,),
    ).fetchall()
    by_key_r: Dict[Tuple[str, str], List[float]] = {}
    for inst, mode, rr in closed_rows:
        by_key_r.setdefault((str(inst), str(mode)), []).append(float(rr))

    total_n, total_r = 0, 0.0
    wins = 0
    streak, max_streak = 0, 0
    decay_flags: List[str] = []
    lines = [f"🔎 <b>Bot {BOT_VERSION} Audit Forensik</b> | {now_utc_iso()}"]
    try:
        ng = news_gate_status("XAUUSD")
        _mode_txt = {
            "live": "feed langsung",
            "cache": (f"cache {ng['age_h']:.1f}j" if ng["age_h"] is not None else "cache"),
            "none": "TANPA kalender (gate nonaktif)",
        }.get(ng["mode"], ng["mode"])
        _flag = ""
        if ng["fail_closed"]:
            _flag = " ⛔ USANG → fail-closed (sinyal ditahan)"
        elif ng["stale"]:
            _flag = " ⚠️ USANG → fail-open (sinyal tetap jalan)"
        elif ng["mode"] == "none":
            _flag = " ⚠️ gate nonaktif"
        lines.append(f"📰 News gate USD: {_mode_txt}{_flag} | blackout={'AKTIF' if ng['blackout'] else 'tidak'}")
    except Exception:
        pass
    if hibernating:
        lines.append("⚠️ Status: SAFE MODE (hibernasi aktif)")

    cal = load_calibrated_params()
    for (inst, mode), rs in sorted(by_key_r.items()):
        base = cal.get(f"{inst}:{mode}") or {}
        baseline_pf = float(base.get("oos_pf") or 0.0)
        n = len(rs)
        w = sum(1 for r in rs if r > 0)
        s_r = sum(rs)
        gross_win = sum(r for r in rs if r > 0)
        gross_loss = abs(sum(r for r in rs if r < 0))
        for r in rs:
            total_n += 1
            total_r += r
            if r > 0:
                wins += 1
                streak = 0
            else:
                streak += 1
                max_streak = max(max_streak, streak)

        pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (999.0 if gross_win > 0 else 0.0)
        verdict = "OK"
        if baseline_pf > 0 and n >= 3 and pf < 0.8 * baseline_pf:
            verdict = "PERLU KALIBRASI ULANG"
        if max_streak >= HIBERNATE_SL_STREAK:
            verdict = "PERLU KALIBRASI ULANG"
        if verdict != "OK":
            decay_flags.append(f"{inst} {mode}")
        pf_disp = "tanpa-loss(n-min)" if (gross_loss <= 1e-9 and gross_win > 0) else f"{pf:.2f}"
        lines.append(f"• {inst} {mode}: n={n} WR={100.0*w/n:.0f}% PF={pf_disp} (baseline OOS PF={baseline_pf:.2f}) sumR={s_r:+.2f} → {verdict}")
        logging.info(f"[audit] {inst} {mode} n={n} wr={100.0*w/max(n,1):.1f} pf={pf:.2f} verdict={verdict}")

    if total_n > 0:
        lines.append(f"Total: {total_n} trade tertutup | winrate={100.0*wins/total_n:.0f}% | total R={total_r:+.2f}R | SL beruntun maks={max_streak}")
    else:
        open_cnt = conn.execute("SELECT COUNT(*) FROM open_trades WHERE status='OPEN'").fetchone()[0]
        lines.append(f"Total: 0 trade tertutup sejak audit terakhir (posisi berjalan: {open_cnt})")
    if decay_flags:
        lines.append("⚠️ <b>PERLU KALIBRASI ULANG</b>: " + ", ".join(decay_flags))

    try:
        rej = json.loads(state_get(conn, "reject_counts") or "{}")
    except Exception:
        rej = {}
    if rej:
        top = ", ".join(f"{k}={v}" for k, v in sorted(rej.items(), key=lambda kv: -kv[1])[:8])
        lines.append(f"Alasan penolakan (akumulasi): {top}")

    wk = now_utc().isocalendar()
    week_key = f"{wk[0]}-W{wk[1]:02d}"
    if now_utc().weekday() == 0 and state_get(conn, "last_weekly_report") != week_key:
        open_cnt = conn.execute("SELECT COUNT(*) FROM open_trades WHERE status='OPEN'").fetchone()[0]
        lines.insert(1, f"📅 <b>Laporan Mingguan {week_key}</b> | posisi terbuka: {open_cnt}")
        state_set(conn, "last_weekly_report", week_key)

    if hibernating:
        lines.append("🛑 Bot dalam SAFE MODE — tidak mengirim sinyal baru sampai hibernasi berakhir.")
    try:
        lines.extend(run_shadow_evaluation(conn))
    except Exception as e:
        logging.error(f"[shadow] failed: {e}")

    scale = float(state_get(conn, "risk_scale", "1.0") or 1.0)
    if scale < 1.0:
        lines.append("⚠️ Risiko per trade diturunkan 50% (mode WASPADA aktif).")
    _notify_all("\n".join(lines))
    state_set(conn, "last_audit_ts", now_utc_iso())
    logging.info("[audit] done")


def run_check(conn: sqlite3.Connection) -> None:
    open_cnt = conn.execute("SELECT COUNT(*) FROM open_trades WHERE status='OPEN'").fetchone()[0]
    bal_now = effective_balance(conn)
    lines = [
        f"🩺 <b>Bot {BOT_VERSION} Check</b> | Open Trades: <code>{open_cnt}</code> | "
        f"Style: <code>{EXIT_STYLE}</code> | Bal: <code>${bal_now:,.2f}</code>"
    ]
    for inst in INSTRUMENTS:
        micro = fetch_live_microstructure(inst, use_cache=False)
        px = f"{micro['price']:.2f}" if micro["price"] else "feed-fallback"
        venue_info = f" vs {micro['cross_venue']}" if micro["cross_ok"] else ""
        line = f"• {inst}: px={px} spread={micro['spread_pts']:.2f} div={micro['div_bps']:.1f}bps ({micro['source']}{venue_info})"
        logging.info(f"[check] {line}")
        lines.append(line)

    if "XAUUSD" in INSTRUMENTS:
        try:
            raw = fetch_paxg("PAXGUSDT", 3, max_batches=1)
            raw_close = float(raw["Close"].iloc[-1]) if raw is not None and len(raw) else None
        except Exception:
            raw_close = None
        spot = _fetch_spot_xau()
        if raw_close and spot and spot.get("mid"):
            off = float(spot["mid"]) - raw_close
            cal_line = (
                f"Kalibrasi XAU: raw_paxg={raw_close:.2f} | spot_mid={float(spot['mid']):.2f} "
                f"| offset={off:+.2f} (cap ±0.5%)"
            )
        else:
            cal_line = "Kalibrasi XAU: n/a (feed spot/raw gagal)"
        logging.info(f"[check] {cal_line}")
        lines.append(cal_line)

    ry = _fred_last("DFII10", obs_lookback=6)
    dx = _fred_last("DTWEXBGS", obs_lookback=6)
    ry_s = f"real10y={ry[0]:.2f}% (6-obs {ry[1]:+.2f})" if ry else "real10y=n/a"
    dx_s = f"DXY_broad={dx[0]:.1f} (6-obs {dx[1]:+.2f})" if dx else "DXY_broad=n/a"
    macro_line = f"Makro (info, FRED keyless): {ry_s} | {dx_s}"
    logging.info(f"[check] {macro_line}")
    lines.append(macro_line)
    _notify_all("\n".join(lines))


# ==============================================================================
# OFFLINE DETERMINISTIC SELF-TEST
# ==============================================================================
def run_self_test() -> None:
    """Offline forensic regression suite validating core invariants without network."""
    assert validate_price_order({
        "direction": "BUY", "entry": 2650.0, "sl": 2635.0,
        "tp1": 2665.0, "tp2": 2680.0, "tp3": 2700.0,
    })
    assert not validate_price_order({
        "direction": "BUY", "entry": 2650.0, "sl": 2655.0,
        "tp1": 2665.0, "tp2": 2680.0, "tp3": 2700.0,
    })
    lot, risk_u, _, rej = calc_lot(10000.0, 0.75, 15.0, INSTRUMENTS["XAUUSD"]["contract"])
    assert lot == 0.05 and risk_u == 75.0 and not rej, f"unexpected lot={lot}, risk={risk_u}"

    r_man = compute_weighted_exit_r("BUY", 2650.0, 2635.0, 2665.0, 2680.0, 2680.0, True, True, 1.0, 0.0, manual_exit=True)
    assert math.isclose(r_man, 2.0, rel_tol=1e-6)

    r_stg = compute_weighted_exit_r("BUY", 2650.0, 2635.0, 2665.0, 2680.0, 2680.0, True, True, 1.0, 0.0, manual_exit=False)
    assert math.isclose(r_stg, 0.5 * 1.0 + 0.25 * 2.0 + 0.25 * 2.0, rel_tol=1e-6)

    assert make_signal_id("XAUUSD", "SWING", "2026-12-12T00:00:00Z", "BUY") == make_signal_id(
        "XAUUSD", "SWING", "2026-12-12T00:00:00Z", "BUY"
    )

    # Verify MM-DD-YYYY ForexFactory XML parsing
    dt_mm = _parse_ff_datetime("12-12-2026", "1:30pm")
    assert dt_mm is not None and dt_mm.year == 2026 and dt_mm.month == 12 and dt_mm.day == 12 and dt_mm.hour == 13

    # Verify bar_close_ts expiry calculation (fixes SCALPING 15m immediate stale bug)
    close_ts, exp_iso, lim = compute_signal_expiry({"mode": "SCALPING", "bar_ts": "2026-12-12T10:00:00Z"})
    assert close_ts == "2026-12-12T10:15:00Z" and exp_iso == "2026-12-12T10:27:00Z" and lim == 12

    # Verify weekend gap window (Sunday 18:30 NY blocked; Monday 00:30 NY allowed)
    sun_gap = datetime(2026, 12, 13, 18, 30, tzinfo=NY_TZ)
    mon_asia = datetime(2026, 12, 14, 0, 30, tzinfo=NY_TZ)
    assert weekend_gap_blackout("XAUUSD", sun_gap) is True
    assert weekend_gap_blackout("XAUUSD", mon_asia) is False

    # Verify zero-volume spot score normalization and message chunking
    assert normalize_signal_score(66, False, False) == 73
    assert normalize_signal_score(66, True, True) == 66
    assert len(_chunk_lines("a\n" * 60, 40)) > 1

    # Verify v5.1.0 multi-venue median outlier resistance, purged WF splits, tier scaling & analytics
    cons = consensus_mid_quote(
        [("coinbase", 90000.0, 89995.0, 90005.0), ("kraken", 90010.0, 90005.0, 90015.0), ("okx", 99000.0, 98990.0, 99010.0)],
        default_spread=12.0,
    )
    assert cons is not None and math.isclose(cons["price"], 90010.0, rel_tol=1e-6) and cons["cross_ok"]

    folds4, req4 = build_walkforward_folds(5000, min_bars_4fold=4500, purge_bars=12)
    assert len(folds4) == 4 and req4 == 2 and folds4[0][1] - folds4[0][0] == 12

    assert compute_signal_tier_scale(86, "TREND", True) == 1.15
    assert compute_signal_tier_scale(66, "RANGE", True) == 0.85
    an = compute_signal_analytics({"instrument": "XAUUSD", "entry": 2650.0, "sl": 2635.0, "tp2": 2680.0}, drift_frac=0.30)
    assert an["sl_pts"] == 15.0 and an["rr_tp2"] == 2.0 and an["entry_zone_low"] == 2645.5

    logging.info("[self-test] ALL ASSERTIONS PASSED")


# ==============================================================================
# ENTRYPOINT
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=f"Auto Trading Signal Bot ({BOT_VERSION})")
    parser.add_argument(
        "--mode",
        choices=["live", "backtest", "both", "check", "audit", "committee", "self-test"],
        default="live",
    )
    args = parser.parse_args()
    setup_logging()

    if args.mode == "self-test":
        run_self_test()
        return

    require_core_dependencies()

    lock = InstanceLock(f"{DB_PATH}.lock")
    if args.mode != "check" and not lock.acquire():
        logging.warning(f"[lock] another instance holds {DB_PATH}.lock — exiting cleanly")
        return

    try:
        _specs = ", ".join(
            f"{k}:pip={v['contract']['pip_value_per_lot']:g},minlot={v['contract']['min_lot']:g}"
            for k, v in INSTRUMENTS.items()
        )
        logging.info(f"[startup] spesifikasi kontrak (cocokkan dgn broker MT5 Anda!): {_specs}")
    except Exception:
        pass

    logging.info(f"[run] {BOT_VERSION} mode={args.mode} exit_style={EXIT_STYLE} start={now_utc_iso()}")
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    db_init(conn)
    _state_conn_ref["conn"] = conn
    try:
        if args.mode == "check":
            run_check(conn)
        if args.mode == "audit":
            run_audit(conn)
        if args.mode == "committee":
            run_committee_calibration("SWING")
        if args.mode in ("backtest", "both"):
            run_calibration("SWING", plot_chart=True)
            if ENABLE_SCALPING:
                run_calibration("SCALPING", plot_chart=False)
            if USE_COMMITTEE:
                run_committee_calibration("SWING")
            state_set(conn, "last_cal_ts", now_utc_iso())
        if args.mode in ("live", "both"):
            run_live(conn)
            export_machine_signals(conn)
    except Exception as e:
        logging.error(f"[fatal] {e}\n{traceback.format_exc()}")
        _notify_all(f"⚠️ <b>Bot {BOT_VERSION} Error</b>\n<code>{_esc(str(e)[:300])}</code>")
        sys.exit(1)
    finally:
        try:
            if _REJECTS:
                try:
                    raw = conn.execute("SELECT value FROM state WHERE key='reject_counts'").fetchone()
                    cur = json.loads(raw[0]) if raw else {}
                except Exception:
                    cur = {}
                for k, v in _REJECTS.items():
                    cur[k] = int(cur.get(k, 0)) + int(v)
                state_set(conn, "reject_counts", json.dumps(cur))
        except Exception:
            pass
        conn.close()
        lock.release()
        logging.info(f"[run] {BOT_VERSION} end={now_utc_iso()}")


if __name__ == "__main__":
    main()
