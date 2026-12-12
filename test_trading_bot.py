import json
import math
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone

import trading_bot as bot


class ForensicHardeningTests(unittest.TestCase):
    def test_scalping_bar_close_expiry_not_immediately_stale(self) -> None:
        # 15m bar opened at 10:00Z closes at 10:15Z -> expires at 10:27Z (not 10:12Z!).
        close_ts, exp_iso, lim = bot.compute_signal_expiry(
            {"mode": "SCALPING", "bar_ts": "2026-12-12T10:00:00Z"}
        )
        self.assertEqual(close_ts, "2026-12-12T10:15:00Z")
        self.assertEqual(exp_iso, "2026-12-12T10:27:00Z")
        self.assertEqual(lim, 12)

    def test_swing_bar_close_expiry_gives_full_90m_after_close(self) -> None:
        close_ts, exp_iso, lim = bot.compute_signal_expiry(
            {"mode": "SWING", "bar_ts": "2026-12-12T13:00:00Z"}
        )
        self.assertEqual(close_ts, "2026-12-12T14:00:00Z")
        self.assertEqual(exp_iso, "2026-12-12T15:30:00Z")
        self.assertEqual(lim, 90)

    def test_forexfactory_mm_dd_yyyy_and_xxe_guard(self) -> None:
        dt = bot._parse_ff_datetime("12-12-2026", "1:30pm")
        self.assertIsNotNone(dt)
        assert dt is not None
        self.assertEqual(dt, datetime(2026, 12, 12, 13, 30, tzinfo=timezone.utc))

        xml_valid = b"""<?xml version="1.0" encoding="UTF-8"?>
        <weeklyevents>
          <event>
            <title>Non-Farm Employment Change</title>
            <country>USD</country>
            <date>12-12-2026</date>
            <time>1:30pm</time>
            <impact>High</impact>
          </event>
          <event>
            <title>Bank Holiday</title>
            <country>USD</country>
            <date>12-13-2026</date>
            <time>All Day</time>
            <impact>High</impact>
          </event>
        </weeklyevents>"""
        ok, events = bot._parse_ff_xml(xml_valid)
        self.assertTrue(ok)
        self.assertEqual(events, [("2026-12-12T13:30:00Z", "Non-Farm Employment Change")])

        xml_unsafe = b"<!DOCTYPE foo [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]><weeklyevents/>"
        ok_unsafe, events_unsafe = bot._parse_ff_xml(xml_unsafe)
        self.assertFalse(ok_unsafe)
        self.assertEqual(events_unsafe, [])

    def test_weekend_gap_blackout_windows(self) -> None:
        sun_open = datetime(2026, 12, 13, 18, 30, tzinfo=bot.NY_TZ)
        sun_late = datetime(2026, 12, 13, 21, 0, tzinfo=bot.NY_TZ)
        mon_asia = datetime(2026, 12, 14, 0, 30, tzinfo=bot.NY_TZ)
        fri_close = datetime(2026, 12, 11, 16, 50, tzinfo=bot.NY_TZ)

        self.assertTrue(bot.weekend_gap_blackout("XAUUSD", sun_open))
        self.assertFalse(bot.weekend_gap_blackout("XAUUSD", sun_late))
        self.assertFalse(bot.weekend_gap_blackout("XAUUSD", mon_asia))
        self.assertTrue(bot.weekend_gap_blackout("XAUUSD", fri_close))
        self.assertFalse(bot.weekend_gap_blackout("BTCUSD", sun_open))

    def test_calc_lot_and_overshoot_guard(self) -> None:
        lot, risk_u, warn, reject = bot.calc_lot(
            10000.0, 0.75, 15.0, bot.INSTRUMENTS["XAUUSD"]["contract"]
        )
        self.assertEqual(lot, 0.05)
        self.assertEqual(risk_u, 75.0)
        self.assertFalse(warn)
        self.assertFalse(reject)

        # Tiny balance where 0.01 lot exceeds max_risk_overshoot (1.5x of $3.75 = $5.625)
        lot2, risk_u2, warn2, reject2 = bot.calc_lot(
            500.0, 0.75, 20.0, bot.INSTRUMENTS["XAUUSD"]["contract"]
        )
        self.assertEqual(lot2, 0.01)
        self.assertEqual(risk_u2, 20.0)
        self.assertTrue(warn2)
        self.assertTrue(reject2)

    def test_basis_group_isolation_for_xauusd_monitoring(self) -> None:
        groups = bot.INSTRUMENTS["XAUUSD"]["source_groups"]
        spot_groups = [g["name"] for g in groups if g.get("basis_group") == "spot_xau"]
        fut_groups = [g["name"] for g in groups if g.get("basis_group") == "comex_gcf"]
        self.assertIn("binance_paxg", spot_groups)
        self.assertIn("twelvedata_xau", spot_groups)
        self.assertNotIn("yahoo_gcf", spot_groups)
        self.assertEqual(fut_groups, ["yahoo_gcf"])

    def test_weighted_exit_parity_manual_and_staged(self) -> None:
        r_man = bot.compute_weighted_exit_r(
            "SELL", 2650.0, 2665.0, 2635.0, 2620.0, 2620.0, False, False, 1.0, 0.0, manual_exit=True
        )
        self.assertTrue(math.isclose(r_man, 2.0, rel_tol=1e-6))

        r_stg = bot.compute_weighted_exit_r(
            "BUY", 2650.0, 2635.0, 2665.0, 2680.0, 2700.0, True, True, 1.0, 0.0, manual_exit=False
        )
        expected = 0.50 * 1.0 + 0.25 * 2.0 + 0.25 * (50.0 / 15.0)
        self.assertTrue(math.isclose(r_stg, expected, rel_tol=1e-4))

    def test_corrupt_calibrated_params_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = os.path.join(tmp, "bad_params.json")
            with open(bad_path, "w", encoding="utf-8") as f:
                f.write("{broken json")
            orig = bot.PARAMS_PATH
            try:
                bot.PARAMS_PATH = bad_path
                loaded = bot.load_calibrated_params()
                self.assertFalse(loaded["XAUUSD:SWING"]["enabled"])
                self.assertEqual(loaded["XAUUSD:SWING"]["reason"], "corrupt_calibrated_params")
            finally:
                bot.PARAMS_PATH = orig

    def test_db_init_and_cooldown_portfolio_caps(self) -> None:
        conn = sqlite3.connect(":memory:")
        bot.db_init(conn)
        conn.execute(
            "INSERT INTO open_trades(opened_ts,instrument,mode,direction,entry,initial_sl,sl,tp1,tp2,tp3,lot,risk_usd,status) "
            "VALUES('2026-12-12T00:00:00Z','BTCUSD','SWING','BUY',90000,88000,88000,92000,94000,96000,0.04,80.0,'OPEN')"
        )
        conn.commit()
        # CRYPTO_BETA bucket cap is 1.00% of $10,000 = $100; 80 + 50 > 100 -> rejected as portfolio.
        ok, reason = bot.cooldown_ok(conn, "ETHUSD", "SWING", "BUY", "2026-12-12T01:00:00Z", 50.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "portfolio")
        conn.close()

    def test_fetch_pair_locked_prefers_deep_history_over_short_feed(self) -> None:
        class FakeDf:
            def __init__(self, n: int) -> None:
                self._n = n

            def __len__(self) -> int:
                return self._n

        orig_fetch = bot._fetch_from_src
        try:
            def fake_fetch(src, instrument, mode, history, min_bars_override=None):
                if src["name"] == "twelvedata_xau":
                    return FakeDf(450), FakeDf(1799)
                if src["name"] == "binance_paxg":
                    return FakeDf(1250), FakeDf(5000)
                return None, None

            bot._fetch_from_src = fake_fetch  # type: ignore[assignment]
            _, df_ent_hist, src_hist = bot.fetch_pair_locked("XAUUSD", "SWING", history=True)
            self.assertEqual(src_hist, "binance_paxg:PAXGUSDT")
            self.assertEqual(len(df_ent_hist), 5000)

            _, df_ent_live, src_live = bot.fetch_pair_locked("XAUUSD", "SWING", history=False)
            self.assertEqual(src_live, "twelvedata_xau:XAU/USD")
            self.assertEqual(len(df_ent_live), 1799)
        finally:
            bot._fetch_from_src = orig_fetch  # type: ignore[assignment]

    def test_min_oos_trades_allows_high_quality_19_trade_setup(self) -> None:
        self.assertLessEqual(bot.GLOBAL["bt_min_oos_trades"], 12)

    def test_zero_volume_score_normalization_and_chunking(self) -> None:
        # 66/90 on zero-volume spot XAU/USD scales fairly to 73/100; full-volume stays 66.
        self.assertEqual(bot.normalize_signal_score(66, False, False), 73)
        self.assertEqual(bot.normalize_signal_score(90, False, False), 100)
        self.assertEqual(bot.normalize_signal_score(66, True, True), 66)
        self.assertEqual(bot.normalize_signal_score(0, False, False), 0)

        chunks = bot._chunk_lines("\n".join(f"line-{i}" for i in range(40)), 50)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 50 for c in chunks))

    def test_export_machine_signals_idempotent_when_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sig_path = os.path.join(tmp, "latest_signals.json")
            conn = sqlite3.connect(":memory:")
            bot.db_init(conn)
            orig = bot.LATEST_SIGNALS_PATH
            try:
                bot.LATEST_SIGNALS_PATH = sig_path
                bot.export_machine_signals(conn)
                self.assertTrue(os.path.exists(sig_path))
                first_mtime = os.path.getmtime(sig_path)
                # Ensure identical payload skips rewriting timestamp-only diffs
                bot.export_machine_signals(conn)
                self.assertEqual(os.path.getmtime(sig_path), first_mtime)
            finally:
                bot.LATEST_SIGNALS_PATH = orig
                conn.close()

    def test_circuit_breaker_deterministic_same_second_tiebreak(self) -> None:
        conn = sqlite3.connect(":memory:")
        bot.db_init(conn)
        ts_same = "2026-12-12T10:00:00Z"
        # Older losing trade, then newer winning trade closed in the exact same second (higher id wins).
        conn.execute(
            "INSERT INTO open_trades(opened_ts,instrument,mode,direction,entry,initial_sl,sl,tp1,tp2,tp3,lot,risk_usd,status,closed_ts,r_result) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts_same, "XAUUSD", "SWING", "BUY", 2650, 2635, 2635, 2665, 2680, 2700, 0.05, 75.0, "CLOSED_SL", ts_same, -1.0),
        )
        conn.execute(
            "INSERT INTO open_trades(opened_ts,instrument,mode,direction,entry,initial_sl,sl,tp1,tp2,tp3,lot,risk_usd,status,closed_ts,r_result) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts_same, "BTCUSD", "SWING", "BUY", 90000, 88000, 88000, 92000, 94000, 96000, 0.04, 75.0, "CLOSED_SL", ts_same, -1.0),
        )
        conn.execute(
            "INSERT INTO open_trades(opened_ts,instrument,mode,direction,entry,initial_sl,sl,tp1,tp2,tp3,lot,risk_usd,status,closed_ts,r_result) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts_same, "ETHUSD", "SWING", "BUY", 3000, 2900, 2900, 3100, 3200, 3300, 0.5, 75.0, "CLOSED_TP2", ts_same, 2.0),
        )
        conn.commit()
        bot.check_circuit_breaker(conn)
        self.assertFalse(bot.hibernation_active(conn))
        conn.close()

    def test_stale_calibrated_params_triggers_recalibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_path = os.path.join(tmp, "cal.json")
            orig = bot.PARAMS_PATH
            try:
                bot.PARAMS_PATH = p_path
                # Old file written without _meta.config_sig (e.g., before BOT_MIN_OOS_TRADES=12)
                with open(p_path, "w", encoding="utf-8") as f:
                    json.dump({"BTCUSD:SWING": {"enabled": False, "oos_trades": 19}}, f)
                self.assertTrue(bot.calibration_config_stale())

                # Writing via _write_calibrated_with_meta marks it fresh for current config_sig
                bot._write_calibrated_with_meta({"BTCUSD:SWING": {"enabled": True, "oos_trades": 19}})
                self.assertFalse(bot.calibration_config_stale())
            finally:
                bot.PARAMS_PATH = orig

    def test_consensus_mid_quote_resists_single_venue_flash_outlier(self) -> None:
        quotes = [
            ("coinbase:BTC-USD", 90000.0, 89995.0, 90005.0),
            ("kraken", 90010.0, 90004.0, 90016.0),
            ("okx", 99000.0, 98980.0, 99020.0),
        ]
        cons = bot.consensus_mid_quote(quotes, default_spread=12.0)
        self.assertIsNotNone(cons)
        assert cons is not None
        self.assertAlmostEqual(cons["price"], 90010.0, places=4)
        self.assertTrue(cons["cross_ok"])
        self.assertGreater(cons["div_bps"], 500.0)

    def test_purged_walkforward_folds_enforce_purge_gap(self) -> None:
        folds4, req4 = bot.build_walkforward_folds(5000, min_bars_4fold=4500, purge_bars=12)
        self.assertEqual(len(folds4), 4)
        self.assertEqual(req4, 2)
        for is_end, oos_start, oos_end in folds4:
            self.assertEqual(oos_start - is_end, 12)
            self.assertLess(oos_start, oos_end)

    def test_signal_tier_scale_analytics_and_enriched_export(self) -> None:
        self.assertEqual(bot.compute_signal_tier_scale(88, "TREND", True), 1.15)
        self.assertEqual(bot.compute_signal_tier_scale(81, "RANGE", True), 1.05)
        self.assertEqual(bot.compute_signal_tier_scale(72, "TREND", True), 1.00)
        self.assertEqual(bot.compute_signal_tier_scale(66, "RANGE", True), 0.85)
        self.assertEqual(bot.compute_signal_tier_scale(88, "TREND", False), 1.0)

        sig = {
            "instrument": "XAUUSD", "mode": "SWING", "direction": "BUY", "setup": "BREAKOUT",
            "entry": 2650.0, "sl": 2635.0, "tp1": 2665.0, "tp2": 2680.0, "tp3": 2700.0,
            "lot": 0.05, "risk_usd": 75.0, "risk_warn": False, "score": 82, "regime": "TREND",
            "source": "twelvedata_xau", "adx": 28.4, "rsi": 58.0, "bar_ts": "2026-12-12T12:00:00Z",
        }
        an = bot.compute_signal_analytics(sig, drift_frac=0.30)
        self.assertEqual(an["sl_pts"], 15.0)
        self.assertEqual(an["rr_tp2"], 2.0)
        self.assertEqual(an["entry_zone_low"], 2645.5)
        self.assertEqual(an["entry_zone_high"], 2654.5)
        msg = bot.format_signal_message(sig)
        self.assertIn("zona valid", msg)
        self.assertIn("1:2.00", msg)

    def test_committee_fallback_skips_when_disabled_or_empty(self) -> None:
        self.assertIsNone(bot.evaluate_committee_signal("BTCUSD", "SWING", {}))
        self.assertIsNone(
            bot.evaluate_committee_signal(
                "BTCUSD", "SWING",
                {"BTCUSD:SWING:pantulan": {"enabled": False, "champion": "rev1"}},
            )
        )

    def test_blank_env_vars_fall_back_safely_without_valueerror(self) -> None:
        orig_int = os.environ.get("BOT_WF_PURGE_BARS")
        orig_flt = os.environ.get("BOT_BALANCE")
        orig_str = os.environ.get("BOT_EXIT_STYLE")
        orig_bool = os.environ.get("BOT_USE_COMMITTEE")
        try:
            os.environ["BOT_WF_PURGE_BARS"] = "   "
            os.environ["BOT_BALANCE"] = ""
            os.environ["BOT_EXIT_STYLE"] = "  "
            os.environ["BOT_USE_COMMITTEE"] = ""
            self.assertEqual(bot._env_int("BOT_WF_PURGE_BARS", 12), 12)
            self.assertEqual(bot._env_float("BOT_BALANCE", 10000.0), 10000.0)
            self.assertEqual(bot._env_str("BOT_EXIT_STYLE", "manual"), "manual")
            self.assertTrue(bot._env_bool("BOT_USE_COMMITTEE", True))
        finally:
            for k, old in (
                ("BOT_WF_PURGE_BARS", orig_int),
                ("BOT_BALANCE", orig_flt),
                ("BOT_EXIT_STYLE", orig_str),
                ("BOT_USE_COMMITTEE", orig_bool),
            ):
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

    def test_enriched_export_and_array_signal_engine_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sig_path = os.path.join(tmp, "latest_signals.json")
            conn = sqlite3.connect(":memory:")
            bot.db_init(conn)
            now_s = bot.now_utc_iso()
            bar_s = now_s
            sid = bot.make_signal_id("BTCUSD", "SWING", bar_s, "BUY")
            conn.execute(
                "INSERT INTO signals(ts,bar_ts,bar_close_ts,instrument,mode,direction,entry,sl,tp1,tp2,tp3,lot,risk_usd,score,setup,regime,source,message,notified,signal_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)",
                (now_s, bar_s, now_s, "BTCUSD", "SWING", "BUY", 90000.0, 88500.0, 91500.0, 93000.0, 94500.0, 0.05, 75.0, 74, "COMMITTEE_PANTULAN_REV1", "RANGE", "coinbase_btc:BTC-USD", "msg", sid),
            )
            conn.execute(
                "INSERT INTO open_trades(opened_ts,instrument,mode,direction,entry,initial_sl,sl,tp1,tp2,tp3,lot,risk_usd,status,signal_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,'OPEN',?)",
                (now_s, "BTCUSD", "SWING", "BUY", 90000.0, 88500.0, 88500.0, 91500.0, 93000.0, 94500.0, 0.05, 75.0, sid),
            )
            conn.commit()
            orig_path = bot.LATEST_SIGNALS_PATH
            try:
                bot.LATEST_SIGNALS_PATH = sig_path
                bot.export_machine_signals(conn)
                with open(sig_path, "r", encoding="utf-8") as f:
                    exported = json.load(f)
                self.assertEqual(exported["schema"], "bot-signals-v2")
                self.assertEqual(len(exported["signals"]), 1)
                row = exported["signals"][0]
                self.assertEqual(row["setup"], "COMMITTEE_PANTULAN_REV1")
                self.assertEqual(row["rr_tp2"], 2.0)
                self.assertEqual(row["trade_status"], "OPEN")
                self.assertEqual(row["session"], "CRYPTO 24/7")
            finally:
                bot.LATEST_SIGNALS_PATH = orig_path
                conn.close()

        # Pure-Python ndarray shim verifying evaluate_bar_pair_arrays, _eval_committee_bar & backtest_mtf_fast
        class MiniArr(list):
            def __getitem__(self, item):
                res = super().__getitem__(item)
                return MiniArr(res) if isinstance(item, slice) else res

            def __truediv__(self, other):
                if isinstance(other, (list, tuple)):
                    return MiniArr(a / b for a, b in zip(self, other))
                return MiniArr(a / other for a in self)

            def __sub__(self, other):
                if isinstance(other, (list, tuple)):
                    return MiniArr(a - b for a, b in zip(self, other))
                return MiniArr(a - other for a in self)

            def __abs__(self):
                return MiniArr(abs(a) for a in self)

        class MiniNp:
            @staticmethod
            def asarray(vals, dtype=float):
                return MiniArr(float(x) for x in vals)

            @staticmethod
            def diff(vals):
                return MiniArr(vals[i] - vals[i - 1] for i in range(1, len(vals)))

            @staticmethod
            def maximum(a, b):
                return MiniArr(max(x, b) for x in a)

            @staticmethod
            def max(vals):
                return max(vals)

            @staticmethod
            def min(vals):
                return min(vals)

            @staticmethod
            def median(vals):
                s = sorted(vals)
                m = len(s)
                return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])

            @staticmethod
            def abs(vals):
                return MiniArr(abs(x) for x in vals)

            @staticmethod
            def std(vals, ddof=0):
                if len(vals) <= ddof:
                    return 0.0
                mu = sum(vals) / len(vals)
                return math.sqrt(sum((x - mu) ** 2 for x in vals) / (len(vals) - ddof))

        orig_np = bot.np
        orig_hurst = bot._hurst_exponent
        try:
            bot.np = MiniNp  # type: ignore[assignment]
            bot._hurst_exponent = lambda prices, max_lag=20: 0.58  # type: ignore[assignment]
            n = 140
            closes = [2500.0 + i * 1.2 for i in range(n)]
            opens = [c - 1.0 for c in closes]
            highs = [c + 1.5 for c in closes]
            lows = [c - 2.0 for c in closes]
            # Trigger fresh Donchian breakout on last bar (index n - 1)
            opens[-1] = closes[-2]
            closes[-1] = highs[-2] + 6.0
            highs[-1] = closes[-1] + 0.5
            lows[-1] = opens[-1] - 0.5

            htf_a = {
                "Open": opens[:], "High": highs[:], "Low": lows[:], "Close": closes[:],
                "ema20": [c - 4.0 for c in closes], "ema50": [c - 12.0 for c in closes],
                "ema200": [c - 35.0 for c in closes], "atr14": [10.0] * n,
                "adx14": [29.0] * n, "er20": [0.45] * n, "atr_pct_rank": [0.65] * n,
                "plus_di": [30.0] * n, "minus_di": [12.0] * n,
            }
            ent_a = {
                **htf_a,
                "Volume": [0.0] * n,
                "rsi14": [58.0] * n,
                "mad_zscore20": [1.1] * n,
                "slope20": [1.5] * n,
                "vol_ratio": [1.0] * n,
                "vwap": [float("nan")] * n,
                "vwap_z": [0.0] * n,
                "squeeze_ratio": [1.2] * n,
            }
            htf_sh = [2550.0] * n
            htf_sl = [2450.0] * n
            htf_sh[n - 3] = 2590.0
            htf_sh[n - 1] = 2800.0

            res, diag = bot.evaluate_bar_pair_arrays(
                htf_a, htf_sh, htf_sl, n - 1, ent_a, n - 1, 68, instrument="XAUUSD"
            )
            self.assertIsNotNone(res, diag)
            assert res is not None
            self.assertEqual(res[0], "BUY")
            self.assertEqual(res[3], "BREAKOUT")

            # Verify _eval_committee_bar pantulan SELL signal and backtest_mtf_fast execution
            ent_rev = {
                **ent_a,
                "Open": [2655.0] * n, "High": [2660.0] * n, "Low": [2640.0] * n, "Close": [2642.0] * n,
                "rsi14": [72.0] * n, "mad_zscore20": [2.4] * n, "atr14": [12.0] * n,
            }
            hit = bot._eval_committee_bar(
                "pantulan", {"rsi_hi": 68.0, "rsi_lo": 32.0, "z_min": 2.2},
                ent_rev, n - 1, instrument="XAUUSD",
            )
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit[0], "SELL")

            sig_cache = [None] * n
            sig_cache[85] = ("BUY", 10.0)
            bt = bot.backtest_mtf_fast(
                ent_a, [1_700_000_000.0 + i * 3600.0 for i in range(n)],
                sig_cache, "XAUUSD", "SWING", 2.0, 3.0, min_trades=1, start_idx=80, end_idx=n,
            )
            self.assertEqual(bt["trades"], 1)
        finally:
            bot.np = orig_np  # type: ignore[assignment]
            bot._hurst_exponent = orig_hurst  # type: ignore[assignment]


if __name__ == "__main__":
    unittest.main()
