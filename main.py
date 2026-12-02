#!/usr/bin/env python3
"""
Quantitative Multi-Asset Dual-Mode Trading Signal Engine (v2.0 Forensic Precision Edition)
Instruments: XAUUSD, NAS100, BTCUSD, ETHUSD
Modes: SCALP & SWING
Fixes Applied:
  - QF-01: Closed-bar timestamp shift on HTF->LTF alignment (zero look-ahead leakage)
  - QF-02: Synchronized confluence & regime engine between live & backtest + exact partial-TP accounting
  - QF-03: OOS-dominant walk-forward optimization (0.30 IS / 0.70 OOS) + EMA warmup + OOS quality gate
  - QF-04: Realistic XAUUSD/ETHUSD spreads, NQ=F futures primary, and HTF/LTF source locking
  - QF-05: Coinbase 4h via paginated 1h resampling; CoinGecko capped at days=30 (true 4h candles)
  - QF-06: Strict bar-close completion guard (zero unclosed candle repainting) + full 4h bucket validation
  - QF-07: Unified chop filter (ER < min OR ADX < min) + honest regime tagging
  - QF-08: Lagged out-of-sample Z-score, SMA-seeded Wilder ATR/ADX, fixed EMA macro span, active rel_vol
  - QF-09: Worst-case slippage + spread included in lot sizing risk distance
  - QF-10: UTC-safe SQLite cooldown (with opposite-direction anti-whipsaw), honest audit suppression, safe delivery guard
  - QF-11: Incremental Telegram offset persistence & explicit unknown-symbol feedback on /check
  - QF-12: Dual-horizon SCALP/SWING subplots in performance chart
"""

import os
import sys
import html
import time
import math
import sqlite3
import logging
import traceback
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ==============================================================================
# 1. LOGGING & GLOBAL CONFIGURATION (STRICT UTC)
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [UTC] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.Formatter.converter = time.gmtime
logger = logging.getLogger("QuantSignalEngineV2")

DB_PATH = os.getenv("DB_PATH", "trading_signals.db")
CHART_PATH = os.getenv("CHART_PATH", "backtest_performance.png")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()

ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "10000.0"))
RISK_PER_TRADE_SCALP = float(os.getenv("RISK_PER_TRADE_SCALP", "0.0075"))  # 0.75%
RISK_PER_TRADE_SWING = float(os.getenv("RISK_PER_TRADE_SWING", "0.0125"))  # 1.25%

NAS100_PRICE_MULTIPLIER = float(os.getenv("NAS100_PRICE_MULTIPLIER", "1.0"))
NAS100_PRICE_OFFSET = float(os.getenv("NAS100_PRICE_OFFSET", "0.0"))
XAUUSD_PRICE_MULTIPLIER = float(os.getenv("XAUUSD_PRICE_MULTIPLIER", "1.0"))
XAUUSD_PRICE_OFFSET = float(os.getenv("XAUUSD_PRICE_OFFSET", "0.0"))
XAUUSD_SPOT_SPREAD_OFFSET = float(os.getenv("XAUUSD_SPOT_SPREAD_OFFSET", "0.0"))

FORCE_MARKET_OPEN = os.getenv("FORCE_MARKET_OPEN", "false").strip().lower() in ("1", "true", "yes", "on")
MAX_ENTRY_Z_EXTENSION = float(os.getenv("MAX_ENTRY_Z_EXTENSION", "1.55"))
MIN_BACKTEST_PF = float(os.getenv("MIN_BACKTEST_PF", "1.15"))
MIN_OOS_PF = float(os.getenv("MIN_OOS_PF", "1.05"))
MAX_BACKTEST_DD_PCT = float(os.getenv("MAX_BACKTEST_DD_PCT", "12.0"))
MIN_BACKTEST_TRADES = int(os.getenv("MIN_BACKTEST_TRADES", "4"))

REQUEST_TIMEOUT = 15
API_SLEEP_SEC = 0.65

INTERVAL_MINUTES = {
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    display_name: str
    asset_class: str  # "METALS", "INDEX", "CRYPTO"
    primary_tickers: List[str]
    coinbase_product: Optional[str]
    cryptocompare_fsym: Optional[str]
    coingecko_id: Optional[str]
    price_decimals: int
    contract_size: float
    pip_size: float
    spread_points: float
    slippage_points: float
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 50.0
    price_multiplier: float = 1.0
    price_offset: float = 0.0
    active_hours_utc: Optional[Tuple[int, int]] = None  # None = 24/7


INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD",
        display_name="XAUUSD",
        asset_class="METALS",
        primary_tickers=["GC=F"],
        coinbase_product=None,
        cryptocompare_fsym=None,
        coingecko_id=None,
        price_decimals=2,
        contract_size=100.0,
        pip_size=0.10,
        spread_points=3.0,   # 3.0 * 0.10 = $0.30 realistic XAUUSD spread
        slippage_points=1.0, # 1.0 * 0.10 = $0.10 realistic slippage
        price_multiplier=XAUUSD_PRICE_MULTIPLIER,
        price_offset=XAUUSD_PRICE_OFFSET + XAUUSD_SPOT_SPREAD_OFFSET,
        active_hours_utc=(6, 21),
    ),
    "NAS100": InstrumentSpec(
        symbol="NAS100",
        display_name="NAS100",
        asset_class="INDEX",
        primary_tickers=["NQ=F", "^NDX"],  # NQ=F has consistent 23h intraday 15m/1h bars
        coinbase_product=None,
        cryptocompare_fsym=None,
        coingecko_id=None,
        price_decimals=2,
        contract_size=1.0,
        pip_size=1.0,
        spread_points=1.80,
        slippage_points=0.85,
        price_multiplier=NAS100_PRICE_MULTIPLIER,
        price_offset=NAS100_PRICE_OFFSET,
        active_hours_utc=(12, 21),
    ),
    "BTCUSD": InstrumentSpec(
        symbol="BTCUSD",
        display_name="BTCUSD",
        asset_class="CRYPTO",
        primary_tickers=["BTC-USD"],
        coinbase_product="BTC-USD",
        cryptocompare_fsym="BTC",
        coingecko_id="bitcoin",
        price_decimals=2,
        contract_size=1.0,
        pip_size=1.0,
        spread_points=18.0,
        slippage_points=8.0,
        price_multiplier=1.0,
        price_offset=0.0,
        active_hours_utc=None,
    ),
    "ETHUSD": InstrumentSpec(
        symbol="ETHUSD",
        display_name="ETHUSD",
        asset_class="CRYPTO",
        primary_tickers=["ETH-USD"],
        coinbase_product="ETH-USD",
        cryptocompare_fsym="ETH",
        coingecko_id="ethereum",
        price_decimals=2,
        contract_size=1.0,
        pip_size=0.10,
        spread_points=15.0,  # 15.0 * 0.10 = $1.50 realistic ETHUSD spread
        slippage_points=6.0, # 6.0 * 0.10 = $0.60 slippage
        price_multiplier=1.0,
        price_offset=0.0,
        active_hours_utc=None,
    ),
}


@dataclass(frozen=True)
class ModeConfig:
    mode: str
    htf_interval: str
    htf_period: str
    ltf_interval: str
    ltf_period: str
    atr_period: int
    sl_atr_mult: float
    tp1_r: float
    tp2_r: float
    tp3_r: float
    min_score: int
    min_efficiency_ratio: float
    min_adx: float
    cooldown_minutes: int
    risk_pct: float


MODE_CONFIGS: Dict[str, ModeConfig] = {
    "SCALP": ModeConfig(
        mode="SCALP",
        htf_interval="1h",
        htf_period="30d",
        ltf_interval="15m",
        ltf_period="14d",
        atr_period=14,
        sl_atr_mult=1.65,
        tp1_r=1.15,
        tp2_r=1.90,
        tp3_r=2.75,
        min_score=68,
        min_efficiency_ratio=0.25,
        min_adx=16.0,
        cooldown_minutes=45,
        risk_pct=RISK_PER_TRADE_SCALP,
    ),
    "SWING": ModeConfig(
        mode="SWING",
        htf_interval="1d",
        htf_period="365d",
        ltf_interval="4h",
        ltf_period="90d",
        atr_period=14,
        sl_atr_mult=1.90,
        tp1_r=1.40,
        tp2_r=2.40,
        tp3_r=3.60,
        min_score=70,
        min_efficiency_ratio=0.28,
        min_adx=18.0,
        cooldown_minutes=240,
        risk_pct=RISK_PER_TRADE_SWING,
    ),
}


@dataclass
class SignalCandidate:
    symbol: str
    mode: str
    direction: str  # "BUY", "SELL", or "NO_SIGNAL"
    entry: float = 0.0
    sl: float = 0.0
    tp1: float = 0.0
    tp2: float = 0.0
    tp3: float = 0.0
    lot_size: float = 0.01
    score: int = 0
    regime: str = "NEUTRAL"
    efficiency_ratio: float = 0.0
    adx: float = 0.0
    z_score: float = 0.0
    atr: float = 0.0
    candle_ts: str = ""
    reason: str = ""
    best_params: Dict[str, Any] = field(default_factory=dict)
    backtest_stats: Dict[str, float] = field(default_factory=dict)


# ==============================================================================
# 2. SQLITE PERSISTENCE LAYER (UTC-SAFE & WHIPSAW GUARDED)
# ==============================================================================

def _parse_utc_iso(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SignalDatabase:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=20.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    entry REAL NOT NULL,
                    sl REAL NOT NULL,
                    tp1 REAL NOT NULL,
                    tp2 REAL NOT NULL,
                    tp3 REAL NOT NULL,
                    lot_size REAL NOT NULL,
                    score INTEGER NOT NULL,
                    regime TEXT NOT NULL,
                    efficiency_ratio REAL NOT NULL,
                    z_score REAL NOT NULL,
                    candle_ts TEXT NOT NULL,
                    status TEXT DEFAULT 'ACTIVE'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS run_audits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    regime TEXT NOT NULL,
                    win_rate REAL NOT NULL,
                    profit_factor REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    total_trades INTEGER NOT NULL,
                    note TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_signals_lookup
                ON signals(symbol, mode, created_at_utc)
            """)
            conn.commit()

    def get_state(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM bot_state WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO bot_state(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
            conn.commit()

    def is_duplicate_or_in_cooldown(
        self, symbol: str, mode: str, direction: str, candle_ts: str, cooldown_minutes: int
    ) -> Tuple[bool, str]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT direction, candle_ts, created_at_utc
                FROM signals
                WHERE symbol = ? AND mode = ?
                ORDER BY id DESC LIMIT 1
                """,
                (symbol, mode),
            ).fetchone()

            if not row:
                return False, "OK"

            if row["candle_ts"] == candle_ts:
                return True, f"Duplikat candle_ts ({candle_ts})"

            last_time = _parse_utc_iso(row["created_at_utc"])
            elapsed_min = (datetime.now(timezone.utc) - last_time).total_seconds() / 60.0

            if row["direction"] == direction and elapsed_min < cooldown_minutes:
                return True, f"Cooldown searah {direction} ({elapsed_min:.1f}/{cooldown_minutes}m)"

            # Anti-whipsaw cooldown on opposite direction reversals
            flip_cooldown = max(15.0, cooldown_minutes * 0.5)
            if row["direction"] != direction and elapsed_min < flip_cooldown:
                return True, f"Anti-whipsaw cooldown ({elapsed_min:.1f}/{flip_cooldown:.0f}m)"

            return False, "OK"

    def save_signal(self, sig: SignalCandidate) -> None:
        now_utc = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO signals (
                    created_at_utc, symbol, mode, direction, entry, sl, tp1, tp2, tp3,
                    lot_size, score, regime, efficiency_ratio, z_score, candle_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc, sig.symbol, sig.mode, sig.direction, sig.entry, sig.sl,
                    sig.tp1, sig.tp2, sig.tp3, sig.lot_size, sig.score, sig.regime,
                    sig.efficiency_ratio, sig.z_score, sig.candle_ts,
                ),
            )
            conn.commit()

    def save_audit(self, sig: SignalCandidate) -> None:
        now_utc = datetime.now(timezone.utc).isoformat()
        stats = sig.backtest_stats or {}
        bp = sig.best_params or {}
        param_tag = (
            f" [EMA {bp.get('ema_fast', 21)}/{bp.get('ema_slow', 55)}, Z<={bp.get('z_thresh', MAX_ENTRY_Z_EXTENSION)}]"
            if bp else ""
        )
        note_text = f"{sig.reason}{param_tag}"[:240]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_audits (
                    run_at_utc, symbol, mode, outcome, score, regime,
                    win_rate, profit_factor, max_drawdown_pct, total_trades, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc, sig.symbol, sig.mode, sig.direction, sig.score, sig.regime,
                    float(stats.get("win_rate", 0.0)),
                    float(stats.get("profit_factor", 0.0)),
                    float(stats.get("max_dd_pct", 0.0)),
                    int(stats.get("total_trades", 0)),
                    note_text,
                ),
            )
            conn.commit()


# ==============================================================================
# 3. MULTI-SOURCE DATA ENGINE & SANITY GUARD (ZERO REPAINT / ZERO SCALE MIX)
# ==============================================================================

def _flatten_yfinance_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    df.columns = [str(c).strip().capitalize() for c in df.columns]
    return df


def _ensure_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
        df = df[~df.index.isna()]
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df[~df.index.duplicated(keep="last")].sort_index()


def _resample_to_4h(df_1h: pd.DataFrame, is_crypto: bool) -> pd.DataFrame:
    if df_1h.empty:
        return df_1h
    df_1h = _ensure_utc_index(df_1h)
    grouped = df_1h.resample("4h")
    out = grouped.agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    })
    counts = grouped["Close"].count()
    min_bucket_bars = 4 if is_crypto else 2
    out = out[counts >= min_bucket_bars].dropna(subset=["Open", "High", "Low", "Close"])
    return out


def _fetch_coinbase_candles(product_id: str, interval: str) -> pd.DataFrame:
    # Coinbase Exchange API supports {60, 300, 900, 3600, 21600, 86400} ONLY (no 14400)
    if interval == "4h":
        pages = []
        now_dt = datetime.now(timezone.utc)
        for page in range(2):
            end_dt = now_dt - timedelta(hours=page * 295)
            start_dt = end_dt - timedelta(hours=295)
            url = f"https://api.exchange.coinbase.com/products/{product_id}/candles"
            params = {"granularity": 3600, "start": start_dt.isoformat(), "end": end_dt.isoformat()}
            headers = {"User-Agent": "QuantSignalBotV2/2.0", "Accept": "application/json"}
            resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            raw = resp.json()
            if isinstance(raw, list):
                pages.extend(raw)
            time.sleep(0.25)
        rows = [
            {
                "Datetime": pd.to_datetime(int(item[0]), unit="s", utc=True),
                "Low": float(item[1]),
                "High": float(item[2]),
                "Open": float(item[3]),
                "Close": float(item[4]),
                "Volume": float(item[5]),
            }
            for item in pages if len(item) >= 6
        ]
        if not rows:
            return pd.DataFrame()
        df_1h = pd.DataFrame(rows).set_index("Datetime").sort_index()
        return _resample_to_4h(df_1h, is_crypto=True)

    granularity_map = {"15m": 900, "1h": 3600, "1d": 86400}
    gran = granularity_map.get(interval)
    if not gran:
        return pd.DataFrame()

    now_dt = datetime.now(timezone.utc)
    start_dt = now_dt - timedelta(seconds=gran * 295)
    url = f"https://api.exchange.coinbase.com/products/{product_id}/candles"
    params = {"granularity": gran, "start": start_dt.isoformat(), "end": now_dt.isoformat()}
    headers = {"User-Agent": "QuantSignalBotV2/2.0", "Accept": "application/json"}
    resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    raw = resp.json()
    if not raw or not isinstance(raw, list):
        return pd.DataFrame()

    rows = [
        {
            "Datetime": pd.to_datetime(int(item[0]), unit="s", utc=True),
            "Low": float(item[1]),
            "High": float(item[2]),
            "Open": float(item[3]),
            "Close": float(item[4]),
            "Volume": float(item[5]),
        }
        for item in raw if len(item) >= 6
    ]
    return pd.DataFrame(rows).set_index("Datetime").sort_index() if rows else pd.DataFrame()


def _fetch_cryptocompare_ohlc(fsym: str, interval: str, limit: int = 200) -> pd.DataFrame:
    endpoint_map = {
        "15m": ("histominute", 15, min(limit, 300)),
        "1h": ("histohour", 1, min(limit, 300)),
        "4h": ("histohour", 4, min(limit, 300)),
        "1d": ("histoday", 1, max(limit, 220)),
    }
    cfg = endpoint_map.get(interval)
    if not cfg:
        return pd.DataFrame()

    endpoint, agg_n, req_limit = cfg
    url = f"https://min-api.cryptocompare.com/data/v2/{endpoint}"
    params = {"fsym": fsym, "tsym": "USD", "limit": req_limit, "aggregate": agg_n}
    headers = {"User-Agent": "QuantSignalBotV2/2.0", "Accept": "application/json"}
    resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = ((resp.json() or {}).get("Data") or {}).get("Data") or []
    if not data:
        return pd.DataFrame()

    rows = []
    for item in data:
        ts = int(item.get("time", 0))
        o, h, l, c = float(item.get("open", 0)), float(item.get("high", 0)), float(item.get("low", 0)), float(item.get("close", 0))
        v = float(item.get("volumeto", 0))
        if ts > 0 and o > 0 and h > 0 and l > 0 and c > 0:
            rows.append({
                "Datetime": pd.to_datetime(ts, unit="s", utc=True),
                "Open": o, "High": h, "Low": l, "Close": c, "Volume": v,
            })
    return pd.DataFrame(rows).set_index("Datetime").sort_index() if rows else pd.DataFrame()


def _fetch_coingecko_ohlc(coin_id: str, interval: str) -> pd.DataFrame:
    # CoinGecko /ohlc returns 4h candles ONLY for days <= 30; days > 30 returns 4-day candles
    if interval not in ("1h", "4h"):
        return pd.DataFrame()

    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/ohlc"
    params = {"vs_currency": "usd", "days": "30"}
    headers = {"User-Agent": "QuantSignalBotV2/2.0", "Accept": "application/json"}
    resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    raw = resp.json()
    if not raw or not isinstance(raw, list):
        return pd.DataFrame()

    rows = [
        {
            "Datetime": pd.to_datetime(int(item[0]), unit="ms", utc=True),
            "Open": float(item[1]), "High": float(item[2]),
            "Low": float(item[3]), "Close": float(item[4]), "Volume": 1.0,
        }
        for item in raw if len(item) >= 5
    ]
    return pd.DataFrame(rows).set_index("Datetime").sort_index() if rows else pd.DataFrame()


def _sanitize_ohlcv(
    df: pd.DataFrame,
    spec: InstrumentSpec,
    interval: str,
    apply_price_calibration: bool = True,
) -> Tuple[pd.DataFrame, str]:
    if df is None or df.empty:
        return pd.DataFrame(), "Empty DataFrame"

    df = _flatten_yfinance_columns(df.copy())
    required = ["Open", "High", "Low", "Close"]
    if not all(col in df.columns for col in required):
        return pd.DataFrame(), f"Missing OHLC columns: {list(df.columns)}"

    if "Volume" not in df.columns:
        df["Volume"] = 1.0

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
    df = df[df["High"] >= df["Low"]]
    df = _ensure_utc_index(df)

    min_bars = 60
    if len(df) < min_bars:
        return pd.DataFrame(), f"Insufficient bars ({len(df)} < {min_bars})"

    if apply_price_calibration:
        for col in ["Open", "High", "Low", "Close"]:
            df[col] = df[col] * spec.price_multiplier + spec.price_offset

    bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
    med_range = bar_range.rolling(25, min_periods=5).median().bfill().ffill()
    body_ratio = (df["Close"] - df["Open"]).abs() / (bar_range + 1e-8)
    intraday_bad_tick = (df["High"] / df["Low"] > 1.35) if interval in ("15m", "1h", "4h") else pd.Series(False, index=df.index)
    # Only drop corrupt feed spikes (massive >25x range snapping back with <8% body, or impossible >35% intraday wick)
    spike_mask = ((bar_range > (med_range * 25.0)) & (body_ratio < 0.08)) | intraday_bad_tick
    if spike_mask.any():
        logger.warning(f"[{spec.symbol} {interval}] Removing {int(spike_mask.sum())} corrupt tick outlier bars.")
        df = df[~spike_mask]

    if len(df) < min_bars:
        return pd.DataFrame(), "Insufficient bars after spike filter"

    now_utc = datetime.now(timezone.utc)
    last_ts = df.index[-1].to_pydatetime()
    interval_minutes = INTERVAL_MINUTES.get(interval, 60)

    # Strict closed-candle guard: drop any candle whose close deadline has not passed
    if interval == "1d" and spec.asset_class in ("METALS", "INDEX"):
        if last_ts.date() >= now_utc.date() and now_utc.hour < 21:
            df = df.iloc[:-1]
    else:
        close_deadline = last_ts + timedelta(minutes=interval_minutes, seconds=5)
        if now_utc < close_deadline and len(df) > (min_bars + 2):
            df = df.iloc[:-1]

    last_closed_ts = df.index[-1].to_pydatetime()
    age_hours = (now_utc - last_closed_ts).total_seconds() / 3600.0
    max_stale_hours = 96.0 if spec.asset_class in ("METALS", "INDEX") else (48.0 if interval == "1d" else 12.0)
    if age_hours > max_stale_hours:
        return pd.DataFrame(), f"Stale feed: last closed bar {last_closed_ts.isoformat()} ({age_hours:.1f}h ago)"

    return df, "OK"


def fetch_market_data(
    spec: InstrumentSpec,
    interval: str,
    period: str,
    preferred_ticker: Optional[str] = None,
) -> Tuple[pd.DataFrame, str, Optional[str]]:
    yf_interval = "1h" if interval == "4h" else interval
    yf_period = "120d" if interval == "4h" else period

    tickers = [preferred_ticker] if preferred_ticker in spec.primary_tickers else spec.primary_tickers
    last_error = "No data source available"

    for ticker in tickers:
        if not ticker:
            continue
        try:
            time.sleep(API_SLEEP_SEC)
            raw = yf.download(
                tickers=ticker,
                period=yf_period,
                interval=yf_interval,
                progress=False,
                auto_adjust=False,
                threads=False,
                timeout=REQUEST_TIMEOUT,
            )
            df = _flatten_yfinance_columns(raw)
            if interval == "4h" and not df.empty:
                df = _resample_to_4h(df, is_crypto=(spec.asset_class == "CRYPTO"))

            clean_df, status = _sanitize_ohlcv(df, spec, interval, apply_price_calibration=True)
            if not clean_df.empty:
                return clean_df, f"yfinance:{ticker}", ticker
            last_error = f"{ticker}: {status}"
        except Exception as exc:
            last_error = f"{ticker} error: {exc}"
            logger.warning(f"[{spec.symbol} {interval}] Fetch {ticker} failed: {exc}")

    if spec.coinbase_product:
        try:
            time.sleep(API_SLEEP_SEC)
            cb_df = _fetch_coinbase_candles(spec.coinbase_product, interval)
            clean_df, status = _sanitize_ohlcv(cb_df, spec, interval, apply_price_calibration=True)
            if not clean_df.empty:
                return clean_df, f"coinbase:{spec.coinbase_product}", None
            last_error = f"coinbase: {status}"
        except Exception as exc:
            last_error = f"coinbase error: {exc}"

    if spec.cryptocompare_fsym:
        try:
            time.sleep(API_SLEEP_SEC)
            cc_df = _fetch_cryptocompare_ohlc(spec.cryptocompare_fsym, interval, limit=200)
            clean_df, status = _sanitize_ohlcv(cc_df, spec, interval, apply_price_calibration=True)
            if not clean_df.empty:
                return clean_df, f"cryptocompare:{spec.cryptocompare_fsym}", None
            last_error = f"cryptocompare: {status}"
        except Exception as exc:
            last_error = f"cryptocompare error: {exc}"

    if spec.coingecko_id:
        try:
            time.sleep(API_SLEEP_SEC)
            cg_df = _fetch_coingecko_ohlc(spec.coingecko_id, interval)
            clean_df, status = _sanitize_ohlcv(cg_df, spec, interval, apply_price_calibration=True)
            if not clean_df.empty:
                return clean_df, f"coingecko:{spec.coingecko_id}", None
            last_error = f"coingecko: {status}"
        except Exception as exc:
            last_error = f"coingecko error: {exc}"

    return pd.DataFrame(), last_error, None


# ==============================================================================
# 4. QUANTITATIVE INDICATORS, STRUCTURE & REGIME FILTER
# ==============================================================================

def _wilder_sma_seeded(series: pd.Series, period: int) -> pd.Series:
    vals = series.to_numpy(dtype=float)
    out = np.zeros_like(vals)
    if len(vals) == 0:
        return pd.Series(out, index=series.index)
    if len(vals) <= period:
        return series.ewm(alpha=1.0 / period, adjust=False).mean()
    out[:period] = np.cumsum(vals[:period]) / np.arange(1, period + 1)
    out[period - 1] = np.mean(vals[:period])
    alpha = 1.0 / period
    for i in range(period, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return pd.Series(out, index=series.index)


def compute_indicators(df: pd.DataFrame, ema_fast: int = 21, ema_slow: int = 55, atr_period: int = 14) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    open_ = out["Open"]
    vol = out["Volume"].replace(0, np.nan).fillna(1.0)

    out["ema_fast"] = close.ewm(span=ema_fast, adjust=False).mean()
    out["ema_slow"] = close.ewm(span=ema_slow, adjust=False).mean()
    out["ema_macro"] = close.ewm(span=min(200, max(55, len(out))), adjust=False).mean()

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_series = _wilder_sma_seeded(tr.fillna(high - low), atr_period)
    out["atr"] = atr_series

    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=out.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=out.index)

    smooth_plus = _wilder_sma_seeded(plus_dm, atr_period)
    smooth_minus = _wilder_sma_seeded(minus_dm, atr_period)
    plus_di = 100.0 * smooth_plus / (atr_series + 1e-8)
    minus_di = 100.0 * smooth_minus / (atr_series + 1e-8)
    dx = 100.0 * ((plus_di - minus_di).abs() / ((plus_di + minus_di) + 1e-8))
    out["adx"] = _wilder_sma_seeded(dx.fillna(0.0), atr_period)

    # Lagged out-of-sample Z-score (excludes current bar from mean/std to prevent spike compression)
    z_win = 20
    roll_mean = close.shift(1).rolling(z_win, min_periods=10).mean()
    roll_std = close.shift(1).rolling(z_win, min_periods=10).std(ddof=1)
    out["z_score"] = ((close - roll_mean) / (roll_std + 1e-8)).fillna(0.0)

    delta = close.diff().fillna(0.0)
    gain = _wilder_sma_seeded(delta.clip(lower=0.0), 14)
    loss = _wilder_sma_seeded((-delta).clip(lower=0.0), 14)
    rs = gain / (loss + 1e-8)
    out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    er_win = 14
    net_change = (close - close.shift(er_win)).abs()
    volatility_sum = close.diff().abs().rolling(er_win, min_periods=er_win).sum()
    out["er"] = (net_change / (volatility_sum + 1e-8)).fillna(0.0)

    full_range = (high - low) + 1e-8
    body = (close - open_).abs()
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low

    out["body_ratio"] = body / full_range
    out["upper_wick_ratio"] = upper_wick / full_range
    out["lower_wick_ratio"] = lower_wick / full_range

    vol_ma = vol.rolling(20, min_periods=5).mean()
    out["rel_vol"] = (vol / (vol_ma + 1e-8)).fillna(1.0)

    swing_lookback = 8
    out["prev_swing_high"] = high.shift(1).rolling(swing_lookback, min_periods=4).max()
    out["prev_swing_low"] = low.shift(1).rolling(swing_lookback, min_periods=4).min()

    return out


def _compute_htf_bias_series(htf_df: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    ind = compute_indicators(htf_df, ema_fast=21, ema_slow=55, atr_period=14)
    ema_fast_prev = ind["ema_fast"].shift(1).bfill()

    bull_pts = (
        np.where(ind["ema_fast"] > ind["ema_slow"], 1.5, 0.0)
        + np.where(ind["Close"] > ind["ema_fast"], 1.0, 0.0)
        + np.where(ind["Close"] > ind["ema_macro"], 0.5, 0.0)
        + np.where(ind["ema_fast"] > ema_fast_prev, 0.5, 0.0)
    )
    bear_pts = (
        np.where(ind["ema_fast"] < ind["ema_slow"], 1.5, 0.0)
        + np.where(ind["Close"] < ind["ema_fast"], 1.0, 0.0)
        + np.where(ind["Close"] <= ind["ema_macro"], 0.5, 0.0)
        + np.where(ind["ema_fast"] < ema_fast_prev, 0.5, 0.0)
    )

    bias_vals = np.where(
        (bull_pts >= 2.0) & (bull_pts >= bear_pts + 0.5),
        "BULLISH",
        np.where((bear_pts >= 2.0) & (bear_pts >= bull_pts + 0.5), "BEARISH", "NEUTRAL"),
    )
    return pd.Series(bias_vals, index=ind.index), ind


def detect_htf_bias(htf_df: pd.DataFrame) -> Tuple[str, float]:
    bias_series, ind = _compute_htf_bias_series(htf_df)
    return str(bias_series.iloc[-1]), float(ind.iloc[-1]["er"])


def check_session_and_regime(
    spec: InstrumentSpec,
    mode_cfg: ModeConfig,
    ltf_ind: pd.DataFrame,
    htf_bias: str,
) -> Tuple[bool, str, str]:
    now_utc = datetime.now(timezone.utc)
    hour_utc = now_utc.hour
    weekday = now_utc.weekday()

    market_closed = False
    if spec.asset_class in ("METALS", "INDEX"):
        if weekday == 5 or (weekday == 6 and hour_utc < 22) or (weekday == 4 and hour_utc >= 22):
            market_closed = True
    if mode_cfg.mode == "SCALP" and spec.active_hours_utc is not None:
        start_h, end_h = spec.active_hours_utc
        if not (start_h <= hour_utc <= end_h):
            market_closed = True

    if market_closed and not FORCE_MARKET_OPEN:
        return False, "OFF_SESSION", "Outside active market / liquidity window"

    last = ltf_ind.iloc[-1]
    er = float(last["er"])
    adx_val = float(last["adx"])
    atr_pct = float(last["atr"] / (last["Close"] + 1e-8))
    atr_pct_median = float((ltf_ind["atr"] / (ltf_ind["Close"] + 1e-8)).tail(60).median())

    if atr_pct < atr_pct_median * 0.40:
        return False, "DEAD_VOL", "Volatility too low (tight consolidation)"
    if atr_pct > atr_pct_median * 3.50:
        return False, "EXTREME_SPIKE", "Extreme volatility spike (slippage risk)"

    if er < mode_cfg.min_efficiency_ratio or adx_val < mode_cfg.min_adx:
        return False, "CHOPPY", f"Choppy or weak trend (ER={er:.2f}, ADX={adx_val:.1f})"

    if htf_bias == "NEUTRAL":
        return False, "CONFLICT_MTF", "HTF trend bias is neutral/conflicted"

    regime_tag = "TREND_FORCED" if (FORCE_MARKET_OPEN and market_closed) else "TREND"
    return True, regime_tag, "OK"


# ==============================================================================
# 5. UNIFIED SCORING, WALK-FORWARD BACKTEST & SLIPPAGE-AWARE LOT SIZING
# ==============================================================================

def score_bar_confluence(
    row: pd.Series,
    prev: pd.Series,
    htf_bias: str,
    z_cap: float,
    min_adx: float,
) -> Tuple[int, int]:
    bull_score = 0
    bear_score = 0

    if htf_bias == "BULLISH":
        bull_score += 30
    elif htf_bias == "BEARISH":
        bear_score += 30

    if row["Close"] > row["ema_fast"] > row["ema_slow"] and row["ema_fast"] > prev["ema_fast"]:
        bull_score += 25
    elif row["Close"] < row["ema_fast"] < row["ema_slow"] and row["ema_fast"] < prev["ema_fast"]:
        bear_score += 25

    z_val = float(row["z_score"])
    rsi_val = float(row["rsi"])
    rel_vol = float(row["rel_vol"])
    has_real_vol = float(row["Volume"]) > 1.0

    # Pullback bounce gets full 20 pts; breakout only gets full 20 pts with volume confirmation & non-exhausted Z
    bull_pullback = prev["Low"] <= (prev["ema_fast"] * 1.0015) and row["Close"] > prev["High"]
    bull_breakout = row["Close"] > row["prev_swing_high"]
    if bull_pullback:
        bull_score += 20
    elif bull_breakout:
        vol_ok = (not has_real_vol) or (rel_vol >= 1.0)
        bull_score += 20 if (vol_ok and z_val <= 1.25) else 10

    bear_pullback = prev["High"] >= (prev["ema_fast"] * 0.9985) and row["Close"] < prev["Low"]
    bear_breakout = row["Close"] < row["prev_swing_low"]
    if bear_pullback:
        bear_score += 20
    elif bear_breakout:
        vol_ok = (not has_real_vol) or (rel_vol >= 1.0)
        bear_score += 20 if (vol_ok and z_val >= -1.25) else 10

    if -0.35 <= z_val <= z_cap and 50.0 <= rsi_val <= 72.0:
        bull_score += 15
    elif -z_cap <= z_val <= 0.35 and 28.0 <= rsi_val <= 50.0:
        bear_score += 15

    bull_candle_ok = row["Close"] > row["Open"] and row["upper_wick_ratio"] <= 0.38
    bear_candle_ok = row["Close"] < row["Open"] and row["lower_wick_ratio"] <= 0.38

    if bull_candle_ok and row["body_ratio"] >= 0.42:
        bull_score += 10
    elif bear_candle_ok and row["body_ratio"] >= 0.42:
        bear_score += 10

    penalty = 0
    if abs(z_val) > (z_cap * 0.85):
        penalty += 5
    if float(row["adx"]) < min_adx:
        penalty += 5
    if rel_vol < 0.75 and has_real_vol:
        penalty += 5

    # Hard directional candle & rejection wick gate: never BUY a bearish/shooting-star bar or SELL a bullish/hammer bar
    final_bull = max(0, bull_score - penalty) if bull_candle_ok else 0
    final_bear = max(0, bear_score - penalty) if bear_candle_ok else 0
    return final_bull, final_bear


def calculate_position_lot(
    spec: InstrumentSpec,
    balance: float,
    risk_pct: float,
    entry: float,
    sl: float,
) -> float:
    sl_distance = abs(entry - sl)
    if sl_distance <= 0:
        return spec.min_lot

    exec_cost_price = (spec.spread_points * 0.5 + spec.slippage_points) * spec.pip_size
    effective_distance = sl_distance + exec_cost_price

    risk_amount = balance * risk_pct
    loss_per_standard_lot = effective_distance * spec.contract_size
    if loss_per_standard_lot <= 0:
        return spec.min_lot

    raw_lot = risk_amount / loss_per_standard_lot
    stepped_lot = math.floor(raw_lot / spec.lot_step) * spec.lot_step
    return max(spec.min_lot, min(spec.max_lot, round(stepped_lot, 2)))


def _align_htf_bias(ltf_df: pd.DataFrame, htf_df: pd.DataFrame, htf_interval: str) -> pd.Series:
    htf_trend, _ = _compute_htf_bias_series(htf_df)

    # Shift to candle CLOSE timestamp so LTF bars only read already-closed HTF candles
    htf_delta = pd.Timedelta(minutes=INTERVAL_MINUTES.get(htf_interval, 60))
    htf_known = htf_trend.copy()
    htf_known.index = htf_known.index + htf_delta
    return htf_known.reindex(ltf_df.index, method="ffill").fillna("NEUTRAL")


def run_realistic_backtest(
    df_ind: pd.DataFrame,
    spec: InstrumentSpec,
    mode_cfg: ModeConfig,
    htf_bias_series: pd.Series,
    ema_fast: int,
    ema_slow: int,
    z_thresh: float,
    start_pos: Optional[int] = None,
    end_pos: Optional[int] = None,
) -> Tuple[Dict[str, float], pd.Series]:
    ind = compute_indicators(df_ind, ema_fast=ema_fast, ema_slow=ema_slow, atr_period=mode_cfg.atr_period)
    cost_price = (spec.spread_points * 0.5 + spec.slippage_points) * spec.pip_size
    z_cap = min(float(z_thresh), MAX_ENTRY_Z_EXTENSION)
    cooldown_bars = max(1, mode_cfg.cooldown_minutes // INTERVAL_MINUTES.get(mode_cfg.ltf_interval, 15))

    equity = ACCOUNT_BALANCE
    peak_equity = equity
    max_dd_pct = 0.0
    equity_curve = []

    wins = 0
    losses = 0
    gross_profit = 0.0
    gross_loss = 0.0

    in_pos = False
    pos_dir = ""
    entry_p = 0.0
    sl_p = 0.0
    tp1_p = 0.0
    tp2_p = 0.0
    tp1_hit = False
    risk_dollars = 0.0
    last_entry_bar = -999

    warmup = max(ema_slow, 35)
    lo = start_pos if start_pos is not None else min(warmup, max(15, len(ind) // 3))
    hi = end_pos if end_pos is not None else len(ind)
    lo = max(1, min(lo, len(ind) - 1))
    hi = max(lo + 1, min(hi, len(ind)))

    for i in range(lo, hi):
        row = ind.iloc[i]
        prev = ind.iloc[i - 1]
        ts = ind.index[i]
        bias = htf_bias_series.iloc[i] if i < len(htf_bias_series) else "NEUTRAL"

        if in_pos:
            if pos_dir == "BUY":
                if row["Low"] <= sl_p:
                    if tp1_hit:
                        pnl = -(risk_dollars * 0.5 * 0.05)
                        equity += pnl
                        wins += 1
                    else:
                        pnl = -risk_dollars
                        equity += pnl
                        losses += 1
                        gross_loss += abs(pnl)
                    in_pos = False
                else:
                    if not tp1_hit and row["High"] >= tp1_p:
                        tp1_hit = True
                        tp1_partial = risk_dollars * 0.5 * mode_cfg.tp1_r
                        equity += tp1_partial
                        gross_profit += tp1_partial
                        sl_p = entry_p + (cost_price * 0.5)
                    if in_pos and row["High"] >= tp2_p:
                        tp2_partial = risk_dollars * 0.5 * mode_cfg.tp2_r
                        equity += tp2_partial
                        gross_profit += tp2_partial
                        if not tp1_hit:
                            tp1_partial = risk_dollars * 0.5 * mode_cfg.tp1_r
                            equity += tp1_partial
                            gross_profit += tp1_partial
                        wins += 1
                        in_pos = False
            else:
                if row["High"] >= sl_p:
                    if tp1_hit:
                        pnl = -(risk_dollars * 0.5 * 0.05)
                        equity += pnl
                        wins += 1
                    else:
                        pnl = -risk_dollars
                        equity += pnl
                        losses += 1
                        gross_loss += abs(pnl)
                    in_pos = False
                else:
                    if not tp1_hit and row["Low"] <= tp1_p:
                        tp1_hit = True
                        tp1_partial = risk_dollars * 0.5 * mode_cfg.tp1_r
                        equity += tp1_partial
                        gross_profit += tp1_partial
                        sl_p = entry_p - (cost_price * 0.5)
                    if in_pos and row["Low"] <= tp2_p:
                        tp2_partial = risk_dollars * 0.5 * mode_cfg.tp2_r
                        equity += tp2_partial
                        gross_profit += tp2_partial
                        if not tp1_hit:
                            tp1_partial = risk_dollars * 0.5 * mode_cfg.tp1_r
                            equity += tp1_partial
                            gross_profit += tp1_partial
                        wins += 1
                        in_pos = False

        if not in_pos and i < hi - 1:
            cooldown_ok = (i - last_entry_bar) >= cooldown_bars
            regime_ok = (row["er"] >= mode_cfg.min_efficiency_ratio) and (row["adx"] >= mode_cfg.min_adx)
            atr_val = float(row["atr"])
            if cooldown_ok and regime_ok and atr_val > 0 and abs(float(row["z_score"])) <= MAX_ENTRY_Z_EXTENSION:
                bull_s, bear_s = score_bar_confluence(row, prev, bias, z_cap, mode_cfg.min_adx)
                enter_dir = ""
                if bull_s >= mode_cfg.min_score and bear_s < 30:
                    enter_dir = "BUY"
                elif bear_s >= mode_cfg.min_score and bull_s < 30:
                    enter_dir = "SELL"

                if enter_dir:
                    in_pos = True
                    pos_dir = enter_dir
                    tp1_hit = False
                    last_entry_bar = i
                    sl_dist = atr_val * mode_cfg.sl_atr_mult
                    if enter_dir == "BUY":
                        entry_p = float(row["Close"] + cost_price)
                        sl_p = entry_p - sl_dist
                        tp1_p = entry_p + sl_dist * mode_cfg.tp1_r
                        tp2_p = entry_p + sl_dist * mode_cfg.tp2_r
                    else:
                        entry_p = float(row["Close"] - cost_price)
                        sl_p = entry_p + sl_dist
                        tp1_p = entry_p - sl_dist * mode_cfg.tp1_r
                        tp2_p = entry_p - sl_dist * mode_cfg.tp2_r
                    risk_dollars = equity * mode_cfg.risk_pct

        peak_equity = max(peak_equity, equity)
        dd_pct = ((peak_equity - equity) / (peak_equity + 1e-8)) * 100.0
        max_dd_pct = max(max_dd_pct, dd_pct)
        equity_curve.append((ts, equity))

    total_trades = wins + losses
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        pseudo_loss = max(1e-8, ACCOUNT_BALANCE * mode_cfg.risk_pct)
        profit_factor = min(2.5, gross_profit / pseudo_loss)
    else:
        profit_factor = 0.0

    net_return_pct = ((equity - ACCOUNT_BALANCE) / ACCOUNT_BALANCE) * 100.0
    consistency_bonus = 1.5 if (win_rate >= 48.0 and profit_factor >= 1.20) else 0.0
    stability_score = net_return_pct - (max_dd_pct * 1.60) + (min(profit_factor, 3.5) * 2.5) + consistency_bonus
    if total_trades < 4:
        stability_score -= 12.0

    stats = {
        "total_trades": total_trades,
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "net_return_pct": round(net_return_pct, 2),
        "stability_score": round(stability_score, 3),
    }
    eq_series = pd.Series(
        data=[v for _, v in equity_curve],
        index=pd.DatetimeIndex([t for t, _ in equity_curve]),
    )
    return stats, eq_series


def optimize_parameters(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    spec: InstrumentSpec,
    mode_cfg: ModeConfig,
    aligned_htf_bias: Optional[pd.Series] = None,
) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, float], pd.Series]:
    if aligned_htf_bias is None:
        aligned_htf_bias = _align_htf_bias(ltf_df, htf_df, mode_cfg.htf_interval)

    param_grid = [
        {"ema_fast": 13, "ema_slow": 34, "z_thresh": 1.35},
        {"ema_fast": 21, "ema_slow": 55, "z_thresh": 1.55},
        {"ema_fast": 21, "ema_slow": 89, "z_thresh": 1.55},
    ]

    split_idx = max(55, int(len(ltf_df) * 0.65))
    best_params = param_grid[1]
    best_oos_stats: Dict[str, float] = {}
    best_wf_score = -999999.0

    for params in param_grid:
        warmup = max(params["ema_slow"], 35)
        is_stats, _ = run_realistic_backtest(
            df_ind=ltf_df, spec=spec, mode_cfg=mode_cfg, htf_bias_series=aligned_htf_bias,
            ema_fast=params["ema_fast"], ema_slow=params["ema_slow"], z_thresh=params["z_thresh"],
            start_pos=min(warmup, max(20, split_idx - 10)), end_pos=split_idx,
        )
        oos_stats, _ = run_realistic_backtest(
            df_ind=ltf_df, spec=spec, mode_cfg=mode_cfg, htf_bias_series=aligned_htf_bias,
            ema_fast=params["ema_fast"], ema_slow=params["ema_slow"], z_thresh=params["z_thresh"],
            start_pos=split_idx, end_pos=len(ltf_df),
        )
        # OOS-dominant Walk-Forward objective
        wf_score = (0.30 * is_stats["stability_score"]) + (0.70 * oos_stats["stability_score"])
        if wf_score > best_wf_score:
            best_wf_score = wf_score
            best_params = params
            best_oos_stats = oos_stats

    full_stats, full_eq = run_realistic_backtest(
        df_ind=ltf_df, spec=spec, mode_cfg=mode_cfg, htf_bias_series=aligned_htf_bias,
        ema_fast=best_params["ema_fast"], ema_slow=best_params["ema_slow"], z_thresh=best_params["z_thresh"],
    )
    return best_params, full_stats, best_oos_stats, full_eq


# ==============================================================================
# 6. SIGNAL GENERATOR & STRICT PRICE VALIDATION
# ==============================================================================

def validate_price_levels(
    direction: str, entry: float, sl: float, tp1: float, tp2: float, tp3: float, atr: float
) -> Tuple[bool, str]:
    if any(math.isnan(x) or math.isinf(x) or x <= 0 for x in [entry, sl, tp1, tp2, tp3, atr]):
        return False, "Non-finite or non-positive price/ATR"
    sl_dist = abs(entry - sl)
    if sl_dist < (0.4 * atr) or sl_dist > (4.5 * atr):
        return False, f"SL distance ({sl_dist:.4f}) outside [0.4, 4.5] ATR band ({atr:.4f})"
    if direction == "BUY" and not (sl < entry < tp1 < tp2 < tp3):
        return False, "Invalid BUY price ladder"
    if direction == "SELL" and not (sl > entry > tp1 > tp2 > tp3):
        return False, "Invalid SELL price ladder"
    return True, "OK"


def evaluate_instrument_mode(spec: InstrumentSpec, mode_cfg: ModeConfig) -> Tuple[SignalCandidate, pd.Series]:
    htf_df, htf_src, used_ticker = fetch_market_data(spec, mode_cfg.htf_interval, mode_cfg.htf_period)
    if htf_df.empty:
        return SignalCandidate(symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL", reason=f"HTF failed ({htf_src})"), pd.Series(dtype=float)

    # Lock LTF to the same primary ticker when applicable so HTF & LTF never mix scale
    ltf_df, ltf_src, _ = fetch_market_data(spec, mode_cfg.ltf_interval, mode_cfg.ltf_period, preferred_ticker=used_ticker)
    if ltf_df.empty:
        return SignalCandidate(symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL", reason=f"LTF failed ({ltf_src})"), pd.Series(dtype=float)

    htf_bias, _ = detect_htf_bias(htf_df)
    base_ltf_ind = compute_indicators(ltf_df, ema_fast=21, ema_slow=55, atr_period=mode_cfg.atr_period)
    regime_ok, regime_label, regime_reason = check_session_and_regime(spec, mode_cfg, base_ltf_ind, htf_bias)

    last_base = base_ltf_ind.iloc[-1]
    candle_ts = base_ltf_ind.index[-1].isoformat()
    aligned_bias = _align_htf_bias(ltf_df, htf_df, mode_cfg.htf_interval)

    if not regime_ok:
        baseline_stats, baseline_eq = run_realistic_backtest(
            df_ind=ltf_df, spec=spec, mode_cfg=mode_cfg, htf_bias_series=aligned_bias,
            ema_fast=21, ema_slow=55, z_thresh=MAX_ENTRY_Z_EXTENSION,
        )
        prev_base = base_ltf_ind.iloc[-2]
        diag_bull, diag_bear = score_bar_confluence(last_base, prev_base, htf_bias, MAX_ENTRY_Z_EXTENSION, mode_cfg.min_adx)
        return SignalCandidate(
            symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL",
            score=max(diag_bull, diag_bear),
            regime=regime_label, efficiency_ratio=round(float(last_base["er"]), 3),
            adx=round(float(last_base["adx"]), 1), z_score=round(float(last_base["z_score"]), 2),
            atr=float(last_base["atr"]), candle_ts=candle_ts, reason=regime_reason,
            best_params={"ema_fast": 21, "ema_slow": 55, "z_thresh": MAX_ENTRY_Z_EXTENSION},
            backtest_stats=baseline_stats,
        ), baseline_eq

    best_params, bt_stats, oos_stats, eq_series = optimize_parameters(ltf_df, htf_df, spec, mode_cfg, aligned_bias)
    ltf_ind = compute_indicators(ltf_df, ema_fast=best_params["ema_fast"], ema_slow=best_params["ema_slow"], atr_period=mode_cfg.atr_period)

    last = ltf_ind.iloc[-1]
    prev = ltf_ind.iloc[-2]
    adx_val = float(last["adx"])
    z_val = float(last["z_score"])
    z_cap = min(float(best_params["z_thresh"]), MAX_ENTRY_Z_EXTENSION)
    bull_score, bear_score = score_bar_confluence(last, prev, htf_bias, z_cap, mode_cfg.min_adx)

    if abs(z_val) > MAX_ENTRY_Z_EXTENSION:
        return SignalCandidate(
            symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL",
            score=max(bull_score, bear_score),
            regime=regime_label, efficiency_ratio=round(float(last["er"]), 3),
            adx=round(adx_val, 1), z_score=round(z_val, 2), atr=float(last["atr"]),
            candle_ts=candle_ts, reason=f"Overextended entry (|Z|={abs(z_val):.2f} > {MAX_ENTRY_Z_EXTENSION:.2f})",
            best_params=best_params, backtest_stats=bt_stats,
        ), eq_series

    if bull_score >= mode_cfg.min_score and bear_score >= 30:
        return SignalCandidate(
            symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL",
            score=max(bull_score, bear_score), regime=regime_label,
            efficiency_ratio=round(float(last["er"]), 3), adx=round(adx_val, 1),
            z_score=round(z_val, 2), atr=float(last["atr"]), candle_ts=candle_ts,
            reason="Bullish vs bearish indicator conflict",
            best_params=best_params, backtest_stats=bt_stats,
        ), eq_series

    if bull_score >= mode_cfg.min_score:
        direction, final_score = "BUY", bull_score
    elif bear_score >= mode_cfg.min_score:
        direction, final_score = "SELL", bear_score
    else:
        return SignalCandidate(
            symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL",
            score=max(bull_score, bear_score), regime=regime_label,
            efficiency_ratio=round(float(last["er"]), 3), adx=round(adx_val, 1),
            z_score=round(z_val, 2), atr=float(last["atr"]), candle_ts=candle_ts,
            reason=f"Insufficient confluence (Bull={bull_score}, Bear={bear_score} < {mode_cfg.min_score})",
            best_params=best_params, backtest_stats=bt_stats,
        ), eq_series

    bt_pf = float(bt_stats.get("profit_factor", 0.0))
    bt_dd = float(bt_stats.get("max_dd_pct", 999.0))
    bt_n = int(bt_stats.get("total_trades", 0))
    oos_pf = float(oos_stats.get("profit_factor", 0.0))
    oos_n = int(oos_stats.get("total_trades", 0))

    if bt_n < MIN_BACKTEST_TRADES or bt_pf < MIN_BACKTEST_PF or bt_dd > MAX_BACKTEST_DD_PCT or (oos_n >= 2 and oos_pf < MIN_OOS_PF):
        return SignalCandidate(
            symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL",
            score=final_score, regime=regime_label,
            efficiency_ratio=round(float(last["er"]), 3), adx=round(adx_val, 1),
            z_score=round(z_val, 2), atr=float(last["atr"]), candle_ts=candle_ts,
            reason=f"Quality gate rejected (PF={bt_pf:.2f}, OOS_PF={oos_pf:.2f}, DD={bt_dd:.1f}%, N={bt_n})",
            best_params=best_params, backtest_stats=bt_stats,
        ), eq_series

    atr_val = float(last["atr"])
    close_price = float(last["Close"])
    half_spread = (spec.spread_points * spec.pip_size) * 0.5
    sl_dist = atr_val * mode_cfg.sl_atr_mult

    if direction == "BUY":
        entry = round(close_price + half_spread, spec.price_decimals)
        sl = round(entry - sl_dist, spec.price_decimals)
        tp1 = round(entry + sl_dist * mode_cfg.tp1_r, spec.price_decimals)
        tp2 = round(entry + sl_dist * mode_cfg.tp2_r, spec.price_decimals)
        tp3 = round(entry + sl_dist * mode_cfg.tp3_r, spec.price_decimals)
    else:
        entry = round(close_price - half_spread, spec.price_decimals)
        sl = round(entry + sl_dist, spec.price_decimals)
        tp1 = round(entry - sl_dist * mode_cfg.tp1_r, spec.price_decimals)
        tp2 = round(entry - sl_dist * mode_cfg.tp2_r, spec.price_decimals)
        tp3 = round(entry - sl_dist * mode_cfg.tp3_r, spec.price_decimals)

    valid_prices, price_msg = validate_price_levels(direction, entry, sl, tp1, tp2, tp3, atr_val)
    if not valid_prices:
        return SignalCandidate(
            symbol=spec.symbol, mode=mode_cfg.mode, direction="NO_SIGNAL",
            score=final_score, regime=regime_label,
            efficiency_ratio=round(float(last["er"]), 3), adx=round(adx_val, 1),
            z_score=round(z_val, 2), atr=atr_val, candle_ts=candle_ts,
            reason=f"Price validation failed: {price_msg}",
            best_params=best_params, backtest_stats=bt_stats,
        ), eq_series

    lot_size = calculate_position_lot(spec, ACCOUNT_BALANCE, mode_cfg.risk_pct, entry, sl)
    return SignalCandidate(
        symbol=spec.symbol, mode=mode_cfg.mode, direction=direction,
        entry=entry, sl=sl, tp1=tp1, tp2=tp2, tp3=tp3, lot_size=lot_size,
        score=final_score, regime=regime_label,
        efficiency_ratio=round(float(last["er"]), 3), adx=round(adx_val, 1),
        z_score=round(z_val, 2), atr=atr_val, candle_ts=candle_ts,
        reason=f"Valid ({htf_src} + {ltf_src})",
        best_params=best_params, backtest_stats=bt_stats,
    ), eq_series


# ==============================================================================
# 7. DUAL-HORIZON PERFORMANCE CHARTING (SEPARATE SCALP & SWING AXES)
# ==============================================================================

def generate_performance_chart(
    equity_curves: Dict[str, pd.Series],
    results: List[SignalCandidate],
    output_path: str = CHART_PATH,
) -> None:
    fig, (ax_scalp, ax_swing, ax_wr) = plt.subplots(
        3, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1.5, 1.5, 1.0]}
    )
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax_scalp, ax_swing, ax_wr):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    palette = ["#38bdf8", "#f59e0b", "#10b981", "#a855f7"]
    scalp_curves = [(k, v) for k, v in equity_curves.items() if k.endswith("-SCALP")]
    swing_curves = [(k, v) for k, v in equity_curves.items() if k.endswith("-SWING")]

    for ax, group, title in [
        (ax_scalp, scalp_curves, "SCALP Strategy Equity Curves (14d Horizon)"),
        (ax_swing, swing_curves, "SWING Strategy Equity Curves (90d Horizon)"),
    ]:
        plotted = 0
        for idx, (label, series) in enumerate(group):
            if series is not None and not series.empty and len(series) >= 2:
                ax.plot(series.index, series.values, label=label, color=palette[idx % len(palette)], linewidth=1.6)
                plotted += 1
        if plotted == 0:
            now = datetime.now(timezone.utc)
            ax.plot([now - timedelta(hours=1), now], [ACCOUNT_BALANCE, ACCOUNT_BALANCE], color="#38bdf8", label="Baseline")
        ax.axhline(ACCOUNT_BALANCE, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("Equity ($)", color="#cbd5e1", fontsize=9)
        ax.grid(True, color="#334155", linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", ncol=4, fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    labels = [f"{r.symbol}\n{r.mode}" for r in results]
    win_rates = [r.backtest_stats.get("win_rate", 0.0) for r in results]
    bar_colors = ["#10b981" if r.direction in ("BUY", "SELL") else "#64748b" for r in results]
    if labels:
        bars = ax_wr.bar(labels, win_rates, color=bar_colors, width=0.55)
        ax_wr.axhline(50.0, color="#f59e0b", linestyle="--", linewidth=1.0, alpha=0.7)
        for bar, wr in zip(bars, win_rates):
            ax_wr.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.5, f"{wr:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8)
    ax_wr.set_ylim(0, 105)
    ax_wr.set_ylabel("Backtest Win Rate (%)", color="#cbd5e1", fontsize=9)
    ax_wr.grid(True, axis="y", color="#334155", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"Performance chart saved to {output_path}")


# ==============================================================================
# 8. TELEGRAM & DISCORD NOTIFIER + COMMAND HANDLER
# ==============================================================================

def _http_post_with_backoff(url: str, payload: Dict[str, Any], max_retries: int = 4) -> bool:
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                return True
            if resp.status_code == 429:
                retry_after = 2 ** attempt
                try:
                    retry_after = int(resp.json().get("parameters", {}).get("retry_after", retry_after))
                except Exception:
                    pass
                time.sleep(retry_after + 0.5)
                continue
            logger.warning(f"HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:
            logger.warning(f"Network error ({attempt + 1}/{max_retries}): {exc}")
        time.sleep((2 ** attempt) + 0.5)
    return False


def send_telegram_message(text: str, chat_id: Optional[str] = None) -> bool:
    target_chat = (chat_id or TELEGRAM_CHAT_ID).strip()
    if not TELEGRAM_BOT_TOKEN or not target_chat:
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    return _http_post_with_backoff(url, {
        "chat_id": target_chat,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    })


def send_discord_message(text: str) -> bool:
    if not DISCORD_WEBHOOK_URL:
        return False
    clean_text = (
        html.unescape(text)
        .replace("<b>", "**").replace("</b>", "**")
        .replace("<code>", "`").replace("</code>", "`")
    )
    return _http_post_with_backoff(DISCORD_WEBHOOK_URL, {"content": clean_text})


def format_signal_telegram(sig: SignalCandidate) -> str:
    dec = INSTRUMENTS[sig.symbol].price_decimals
    now_hhmm = datetime.now(timezone.utc).strftime("%H:%M UTC")
    trail_note = "Active @ TP1 (BE)" if sig.mode == "SCALP" else "Active @ TP1 (BE) + ATR Trail"
    wr = sig.backtest_stats.get("win_rate", 0.0)
    pf = sig.backtest_stats.get("profit_factor", 0.0)

    return (
        f"⚡ <b>{html.escape(sig.symbol)} | {html.escape(sig.mode)} | {html.escape(sig.direction)}</b>\n"
        f"🎯 Entry: <code>{sig.entry:.{dec}f}</code> | 🛑 SL: <code>{sig.sl:.{dec}f}</code>\n"
        f"✅ TP1: <code>{sig.tp1:.{dec}f}</code> | TP2: <code>{sig.tp2:.{dec}f}</code> | TP3: <code>{sig.tp3:.{dec}f}</code>\n"
        f"📐 Lot: <code>{sig.lot_size:.2f}</code> | Score: <code>{sig.score}/100</code> | Regime: <code>{html.escape(sig.regime)}</code>\n"
        f"🔄 Trail: {html.escape(trail_note)} | 🕒 <code>{now_hhmm}</code>\n"
        f"📊 ER: <code>{sig.efficiency_ratio:.2f}</code> | ADX: <code>{sig.adx:.1f}</code> | Z: <code>{sig.z_score:+.2f}</code> | BT WR: <code>{wr:.0f}%</code> (PF {pf:.2f})"
    )


def process_telegram_commands(db: SignalDatabase, latest_results: List[SignalCandidate]) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return

    last_update_str = db.get_state("last_telegram_update_id", "0")
    max_update_id = int(last_update_str) if last_update_str.isdigit() else 0
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"

    try:
        while True:
            params: Dict[str, Any] = {"timeout": 2, "limit": 100, "allowed_updates": ["message"]}
            if max_update_id > 0:
                params["offset"] = max_update_id + 1

            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code != 200:
                break
            data = resp.json()
            updates = data.get("result", []) if data.get("ok") else []
            if not updates:
                break

            for upd in updates:
                upd_id = int(upd.get("update_id", 0))
                msg = upd.get("message") or {}
                chat_id = str((msg.get("chat") or {}).get("id", "")).strip()
                text = (msg.get("text") or "").strip()

                if chat_id == TELEGRAM_CHAT_ID and text.startswith("/"):
                    parts = text.upper().split()
                    cmd = parts[0].split("@")[0]
                    if cmd in ("/CHECK", "/STATUS"):
                        filter_tokens = set(parts[1:])
                        filtered = latest_results
                        unknown_note = ""
                        if filter_tokens:
                            matched = [r for r in latest_results if r.symbol in filter_tokens or r.mode in filter_tokens]
                            if matched:
                                filtered = matched
                            else:
                                unknown_note = f"\n⚠️ Filter unknown ({html.escape(' '.join(sorted(filter_tokens)))}). Valid: {', '.join(INSTRUMENTS.keys())}"

                        now_hhmm = datetime.now(timezone.utc).strftime("%H:%M UTC")
                        lines = [f"📡 <b>ON-DEMAND SCAN ({now_hhmm})</b>{unknown_note}"]
                        for r in filtered:
                            if r.direction in ("BUY", "SELL"):
                                dec = INSTRUMENTS[r.symbol].price_decimals
                                lines.append(
                                    f"• <b>{html.escape(r.symbol)} {html.escape(r.mode)}</b>: <b>{html.escape(r.direction)}</b> @ <code>{r.entry:.{dec}f}</code> "
                                    f"(SL <code>{r.sl:.{dec}f}</code> | TP1 <code>{r.tp1:.{dec}f}</code> | Score {r.score})"
                                )
                            else:
                                lines.append(
                                    f"• <b>{html.escape(r.symbol)} {html.escape(r.mode)}</b>: <code>NO_SIGNAL</code> ({html.escape(r.regime)}, Score {r.score})"
                                )
                        send_telegram_message("\n".join(lines), chat_id=chat_id)

                if upd_id > max_update_id:
                    max_update_id = upd_id
                    db.set_state("last_telegram_update_id", str(max_update_id))

            if len(updates) < 100:
                break
    except Exception as exc:
        logger.warning(f"Failed to process Telegram commands: {exc}")


# ==============================================================================
# 9. FORENSIC AUDIT LOG & ORCHESTRATOR
# ==============================================================================

def forensic_audit_log(results: List[SignalCandidate]) -> None:
    print("\n" + "=" * 106)
    print(f"FORENSIC AUDIT LOG v2.0 | UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print("=" * 106)
    header = (
        f"{'SYMBOL':<8} | {'MODE':<6} | {'OUTCOME':<9} | {'SCORE':<5} | {'REGIME':<12} | "
        f"{'ER':<5} | {'ADX':<5} | {'Z-SCR':<6} | {'BT_WR':<6} | {'PF':<5} | {'DD%':<5} | NOTE"
    )
    print(header)
    print("-" * 106)
    for r in results:
        st = r.backtest_stats or {}
        print(
            f"{r.symbol:<8} | {r.mode:<6} | {r.direction:<9} | {r.score:<5d} | {r.regime:<12} | "
            f"{r.efficiency_ratio:<5.2f} | {r.adx:<5.1f} | {r.z_score:<+6.2f} | {st.get('win_rate', 0.0):<5.1f}% | "
            f"{st.get('profit_factor', 0.0):<5.2f} | {st.get('max_dd_pct', 0.0):<5.1f} | {r.reason}"
        )
    print("=" * 106 + "\n")


def main() -> None:
    db = SignalDatabase(DB_PATH)
    results: List[SignalCandidate] = []
    equity_curves: Dict[str, pd.Series] = {}
    sent_count = 0
    has_notifier = bool((TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID) or DISCORD_WEBHOOK_URL)

    for symbol, spec in INSTRUMENTS.items():
        for mode_name, mode_cfg in MODE_CONFIGS.items():
            try:
                sig, eq_series = evaluate_instrument_mode(spec, mode_cfg)

                if sig.direction in ("BUY", "SELL"):
                    is_dup, dup_reason = db.is_duplicate_or_in_cooldown(
                        symbol=sig.symbol,
                        mode=sig.mode,
                        direction=sig.direction,
                        candle_ts=sig.candle_ts,
                        cooldown_minutes=mode_cfg.cooldown_minutes,
                    )
                    if is_dup:
                        logger.info(f"[{sig.symbol} {sig.mode}] Suppressed {sig.direction}: {dup_reason}")
                        sig.direction = "NO_SIGNAL"
                        sig.reason = f"Suppressed ({dup_reason})"
                    else:
                        msg = format_signal_telegram(sig)
                        tg_ok = send_telegram_message(msg)
                        dc_ok = send_discord_message(msg)
                        if tg_ok or dc_ok or not has_notifier:
                            db.save_signal(sig)
                            sent_count += 1
                            logger.info(f"[{sig.symbol} {sig.mode}] SIGNAL SENT: {sig.direction} @ {sig.entry}")
                        else:
                            logger.error(f"[{sig.symbol} {sig.mode}] Notification delivery failed; skipped DB commit for retry.")
                            sig.reason = "Delivery failed (will retry next cycle)"

                db.save_audit(sig)
                results.append(sig)
                equity_curves[f"{symbol}-{mode_name}"] = eq_series
            except Exception as item_exc:
                err_msg = f"Evaluation error {symbol} {mode_name}: {item_exc}"
                logger.error(err_msg)
                results.append(SignalCandidate(symbol=symbol, mode=mode_name, direction="NO_SIGNAL", reason=err_msg[:180]))

    forensic_audit_log(results)
    generate_performance_chart(equity_curves, results, CHART_PATH)
    process_telegram_commands(db, results)
    logger.info(f"Done. Total new signals dispatched: {sent_count}")


if __name__ == "__main__":
    try:
        main()
    except Exception as fatal_exc:
        tb = traceback.format_exc()
        logger.critical(f"FATAL ENGINE ERROR:\n{tb}")
        try:
            send_telegram_message(
                f"🚨 <b>QUANT BOT ENGINE ERROR</b>\n"
                f"🕒 <code>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</code>\n"
                f"<code>{html.escape(str(fatal_exc)[:350])}</code>"
            )
        except Exception:
            pass
        sys.exit(1)
