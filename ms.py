import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import uuid
import csv
import shutil
import threading
import time
from pathlib import Path
from zoneinfo import ZoneInfo
from fyers_apiv3 import fyersModel
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

# ==============================================================================
# KISHOR LIVE SMC PREDICTOR V31 — 1M PRECISION / QUALITY REVALIDATION
# Preserves FYERS integration, paper-trading state and backtest workflows
# ==============================================================================

def setup_actionability(direction, trigger, ltp, atr, far_atr=1.00, near_atr=0.35, late_atr=1.15):
    """Classify distance using the setup timeframe ATR; never moves the original trigger."""
    try:
        gap = (float(trigger) - float(ltp)) * int(direction)
        atr = float(atr)
        if not np.isfinite(gap) or not np.isfinite(atr) or atr <= 0:
            return "ATR UNAVAILABLE", np.nan, np.nan
        gap_atr = gap / atr
        if gap_atr > far_atr:
            label = "FAR — NOT ACTIONABLE"
        elif gap_atr > near_atr:
            label = "APPROACHING"
        elif gap_atr >= -0.15:
            label = "NEAR / AT TRIGGER"
        elif gap_atr >= -late_atr:
            label = "TRIGGER CROSSED — CONFIRMATION REQUIRED"
        else:
            label = "LATE — DO NOT CHASE"
        return label, float(gap), float(gap_atr)
    except Exception:
        return "ATR UNAVAILABLE", np.nan, np.nan


def is_structurally_invalidated(direction, invalidation, close, atr=np.nan, buffer_atr=0.05):
    """Invalidate on a completed candle CLOSE beyond structure, not on an intrabar wick."""
    try:
        d, level, c = int(direction), float(invalidation), float(close)
        a = float(atr)
        buffer = max(0.0, float(buffer_atr)) * a if np.isfinite(a) and a > 0 else 0.0
        return bool(c < level - buffer) if d == 1 else bool(c > level + buffer)
    except Exception:
        return False



def build_confirmed_entry_plan(state, closed):
    """Build an executable underlying-index plan at the completed 1m entry close.

    The original structural stop is immutable. T1 must meet the configured minimum
    reward/risk after the latest known obstacle is considered; never squeeze T1 below
    that minimum to manufacture a trade. T2 remains a runner objective beyond T1.
    """
    try:
        d = int(state.get("dir", 1))
        entry = float(closed.get("close", np.nan))
        trigger = float(state.get("trigger", np.nan))
        atr = float(state.get("confirm_atr", np.nan))
        plan0 = state.get("armed_plan") if isinstance(state.get("armed_plan"), dict) else {}
        stop = float(plan0.get("stop", np.nan))
        if not np.isfinite(stop):
            anchor = float(state.get("armed_anchor", np.nan))
            atr0 = float(state.get("armed_atr", atr))
            buffer = float(state.get("armed_stop_buffer_atr", 0.35))
            if not (np.isfinite(anchor) and np.isfinite(atr0) and atr0 > 0):
                return None, "No original structural anchor/ATR was retained; cannot calculate a defensible stop."
            stop = anchor - d * max(buffer * atr0, 1.0)
        if not all(np.isfinite(x) for x in (entry, trigger, stop)):
            return None, "Entry, trigger or structural stop is not finite."
        risk = (entry - stop) * d
        if risk <= 0:
            return None, "At the actual entry close, the original structural stop is no longer protective."
        if np.isfinite(atr) and atr > 0:
            chase_atr = ((entry - trigger) * d) / atr
            if chase_atr > 1.15:
                return None, f"Entry close is {chase_atr:.2f} ATR beyond the original trigger; skip rather than chase."

        t1_r = float(state.get("armed_t1_r", plan0.get("t1_r", 1.5)))
        t2_r = float(state.get("armed_t2_r", plan0.get("t2_r", max(2.5, t1_r + 0.5))))
        min_t1_r = float(state.get("armed_min_t1_r", t1_r))
        # Refresh obstacle room from the latest scan while retaining the original stop.
        obstacles = state.get("armed_obstacles", []) or []
        ahead = []
        for item in obstacles:
            try:
                price, label = float(item[0]), str(item[1])
                distance = (price - entry) * d
                if np.isfinite(price) and distance > 0:
                    ahead.append((distance, label, price))
            except (TypeError, ValueError, IndexError):
                continue
        ahead.sort(key=lambda x: x[0])
        nearest = ahead[0] if ahead else None
        notes = list(plan0.get("notes", []))
        if nearest:
            room_r = nearest[0] / risk
            if room_r + 1e-9 < min_t1_r:
                return None, (f"Latest obstacle {nearest[1]} at {nearest[2]:,.2f} leaves {room_r:.2f}R; "
                              f"minimum T1 is {min_t1_r:.2f}R. No entry; wait for a clean break/retest or a new setup.")
            if room_r < t1_r:
                t1_r = min(t1_r, room_r * 0.95)
                if t1_r + 1e-9 < min_t1_r:
                    return None, f"Obstacle clearance cannot preserve the minimum {min_t1_r:.2f}R T1."
                notes.append(f"T1 set before {nearest[1]} while preserving {min_t1_r:.2f}R minimum")
            if room_r < t2_r:
                notes.append(f"T2 is beyond {nearest[1]}; treat T2 as a runner objective only after acceptance above/below that level")
        return {
            "entry": entry, "stop": stop, "target1": float(entry + d * t1_r * risk),
            "target2": float(entry + d * t2_r * risk), "risk": float(risk),
            "risk_atr": float(risk / atr) if np.isfinite(atr) and atr > 0 else np.nan,
            "risk_pct": float(100.0 * risk / entry) if entry else np.nan,
            "t1_r": float(t1_r), "t2_r": float(t2_r), "rr": float(t2_r),
            "stop_mode": "ORIGINAL STRUCTURAL STOP — FROZEN", "notes": notes,
            "nearest_obstacle": (f"{nearest[1]} {nearest[2]:,.2f} ({nearest[0] / risk:.2f}R away)" if nearest else "none nearby"),
            "nearest_obstacle_price": float(nearest[2]) if nearest else np.nan,
        }, ""
    except Exception as exc:
        return None, f"Entry-plan calculation failed safely: {str(exc)[:180]}"

def directional_setup_guard(candidate, ctx):
    """Block clear countertrend setups unless a structural reversal is evidenced."""
    d = int(candidate.get("dir", 0))
    votes = [int(ctx.get(k, 0) or 0) for k in ("htf_dir", "ema_dir", "trend", "structure_direction")]
    opposing = sum(1 for v in votes if v == -d)
    aligned = sum(1 for v in votes if v == d)
    choch = int(ctx.get("fresh_choch_dir", 0) or 0) == d
    sweep = int(ctx.get("sweep_direction", 0) or 0) == d
    candle = int(ctx.get("candle_direction", 0) or 0) == d
    momentum = int(ctx.get("momentum_direction", 0) or 0) == d
    structural_reversal = choch or sweep
    reversal_confirmed = structural_reversal and candle and (momentum or aligned >= 1)
    strong_opposition = opposing >= 3 and aligned <= 1
    if strong_opposition and not reversal_confirmed:
        side = "BUY" if d == 1 else "SELL"
        dominant = "bearish" if d == 1 else "bullish"
        missing = []
        if not structural_reversal: missing.append("fresh CHoCH or same-side liquidity sweep")
        if not candle: missing.append("directional candle close")
        if not momentum: missing.append("supportive momentum")
        return False, False, (f"{side} blocked: {opposing}/4 trend/structure votes oppose this setup ({dominant} market). "
                              f"A countertrend reversal needs {', '.join(missing)}.")
    countertrend = opposing > aligned
    return True, countertrend, ("Countertrend reversal evidence present; treat as higher-risk" if countertrend else "Trend direction acceptable")


def evaluate_one_minute_precision(direction, trigger, invalidation, candle, atr1=np.nan, prior=None):
    """Completed-1m precision check: directional rejection/reclaim plus micro-structure.

    Original higher-timeframe trigger and structural invalidation remain unchanged.
    A micro break/reclaim can confirm timing; it never overrides invalidation or risk gates.
    """
    ok, failures, invalidated = evaluate_one_minute_confirmation(direction, trigger, invalidation, candle, atr1)
    if invalidated:
        return False, failures, True, {"micro_bos": False, "strong_rejection": False}
    d = int(direction)
    o, h, l, c = [float(candle[k]) for k in ("Open", "High", "Low", "Close")]
    rng = max(h-l, 1e-9)
    body = abs(c-o)/rng
    close_loc = (c-l)/rng
    prior = prior if prior is not None else pd.DataFrame()
    micro_bos = False
    if len(prior) >= 3:
        micro_bos = c > float(prior["High"].tail(3).max()) if d == 1 else c < float(prior["Low"].tail(3).min())
    # A strong rejection/reclaim is an alternative timing signature, not a directional override.
    strong_rejection = (c > o and close_loc >= .68 and body >= .42) if d == 1 else (c < o and close_loc <= .32 and body >= .42)
    # Require trigger hold OR micro-BOS/rejection after the 5m parent setup is confirmed.
    trigger_hold = c >= float(trigger) if d == 1 else c <= float(trigger)
    timing_structure = bool(micro_bos or strong_rejection)
    precision_ok = bool((ok or (timing_structure and (c > o if d == 1 else c < o)
                            and ((close_loc >= .55) if d == 1 else (close_loc <= .45))
                            and body >= .25)) and (trigger_hold or timing_structure))
    meta = {"micro_bos": bool(micro_bos), "strong_rejection": bool(strong_rejection),
            "trigger_hold": bool(trigger_hold), "body_ratio": float(body), "close_location": float(close_loc)}
    out_failures = list(failures)
    if not precision_ok and not timing_structure:
        out_failures.append("no 1m micro-BOS or strong rejection/reclaim")
    if not precision_ok and not trigger_hold:
        out_failures.append("1m close neither held parent trigger nor formed a fresh micro-structure confirmation")
    return precision_ok, list(dict.fromkeys(out_failures)), False, meta


def evaluate_one_minute_confirmation(direction, trigger, invalidation, candle, atr1=np.nan):
    """Balanced completed-1m entry candle check; a wick through invalidation is not enough."""
    d = int(direction)
    o, h, l, c = [float(candle[k]) for k in ("Open", "High", "Low", "Close")]
    invalidated = is_structurally_invalidated(d, invalidation, c, atr1, 0.0)
    if invalidated:
        return False, ["structural invalidation touched"], True
    rng = max(h - l, 1e-9)
    body = abs(c - o) / rng
    close_loc = (c - l) / rng
    direction_ok = c > o if d == 1 else c < o
    location_ok = close_loc >= .55 if d == 1 else close_loc <= .45
    hold_ok = c >= float(trigger) if d == 1 else c <= float(trigger)
    size_ok = not (np.isfinite(float(atr1)) and float(atr1) > 0 and rng > 2.8 * float(atr1))
    failures = []
    if not direction_ok: failures.append("wrong 1m candle direction")
    if not location_ok: failures.append("weak 1m close location")
    if not hold_ok: failures.append("1m close did not hold beyond trigger")
    if body < .25: failures.append("1m body below 25%")
    if not size_ok: failures.append("1m range exceeded 2.8 x 1m ATR")
    return not failures, failures, False


# ------------------------------------------------------------------------------
# FYERS LIVE DATA SOCKET + TRIGGER STATE MACHINE
# One cached socket per app process; callback thread never touches Streamlit state.
# ------------------------------------------------------------------------------
class LiveTickMonitor:
    """Thread-safe FYERS index tick monitor with persistent swing triggers and completed 5m confirmation audit."""
    def __init__(self, app_id, access_token):
        self.app_id, self.access_token = app_id, access_token
        self.lock = threading.RLock()
        self.socket = None
        self.started = False
        self.connected = False
        self.error = ""
        self.last_message_time = None
        self.ticks = {}
        self.previous = {}
        self.watch = {}
        self.states = {}
        self.events = []
        self.five_min_bars = {}
        self.thread = None

    def _event(self, key, rec, status, reason, ltp=None, tick_time=None, bar=None):
        row = {"event_time_ist": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
               "symbol": rec.get("symbol", ""), "timeframe": rec.get("timeframe", "5m"),
               "setup": rec.get("setup", ""), "side": "BUY" if int(rec.get("dir", 1)) == 1 else "SELL",
               "trigger": rec.get("trigger"), "invalidation": rec.get("invalidation"),
               "ltp": ltp, "tick_time": tick_time, "status": status, "reason": reason,
               "armed_quality_score": rec.get("armed_score"), "quality_threshold": rec.get("quality_threshold"),
               "quality_gate_passed": rec.get("armed_quality_ok"),
               "planned_entry": (rec.get("armed_plan") or {}).get("entry"),
               "planned_stop": (rec.get("armed_plan") or {}).get("stop"),
               "planned_target1": (rec.get("armed_plan") or {}).get("target1"),
               "planned_target2": (rec.get("armed_plan") or {}).get("target2"),
               "plan_rejection_reason": rec.get("armed_plan_reason", ""),
               "pre_entry_gate_reasons": " | ".join(rec.get("armed_gate_reasons", [])),
               "nearest_obstacle": (rec.get("armed_plan") or {}).get("nearest_obstacle", ""),
               "entry_timing_tf": rec.get("entry_timing_tf", "1m"),
               "actionability": rec.get("actionability", "WAITING FOR PRICE") }
        if bar and str(bar.get("source", "")).endswith("1M OHLC"):
            row.update({"confirm_1m_start": bar.get("start"), "confirm_1m_open": bar.get("open"),
                        "confirm_1m_high": bar.get("high"), "confirm_1m_low": bar.get("low"),
                        "confirm_1m_close": bar.get("close"), "confirm_1m_body_ratio": bar.get("body_ratio"),
                        "confirm_1m_close_location": bar.get("close_location"), "confirm_1m_micro_bos": bar.get("micro_bos"),
                        "confirm_1m_volume_ratio": bar.get("volume_ratio"), "confirm_1m_entry_confluence": bar.get("entry_confluence")})
        elif bar:
            row.update({"confirm_5m_start": bar.get("start"), "confirm_5m_open": bar.get("open"),
                        "confirm_5m_high": bar.get("high"), "confirm_5m_low": bar.get("low"),
                        "confirm_5m_close": bar.get("close"), "confirm_5m_body_ratio": bar.get("body_ratio"),
                        "confirm_5m_close_location": bar.get("close_location")})
        self.events.append(row)
        self.events = self.events[-300:]
        try:
            p = Path("kishor_live_trigger_events_v25.csv")
            pd.DataFrame([row]).to_csv(p, mode="a", header=not p.exists(), index=False)
        except Exception:
            pass
        prior = self.states.get(key, {})
        self.states[key] = {**prior, **rec, "status": status, "reason": reason,
                            "last_ltp": ltp, "event_time": row["event_time_ist"], "tick_time": tick_time}
        if bar and bar.get("bucket") is not None and not str(status).startswith("TRIGGER TOUCHED") and not str(bar.get("source", "")).endswith("1M OHLC"):
            self.states[key]["last_confirmation_bucket"] = int(bar["bucket"])

    def set_watchlist(self, symbol_name, symbol, rows):
        with self.lock:
            keep = {}
            for w in rows:
                try:
                    if str(w.get("strategy", "SWING")).upper() != "SWING":
                        continue
                    tf_name = str(w.get("timeframe", "5m"))
                    key = "|".join([symbol_name, tf_name, "SWING", str(w.get("setup")),
                                    str(w.get("dir")), str(w.get("since"))])
                    age_minutes = {"5m": 25, "15m": 60, "30m": 90, "60m": 180}.get(tf_name, 60)
                    rec = {"key": key, "symbol_name": symbol_name, "symbol": symbol,
                           "timeframe": tf_name, "strategy": "SWING", "setup": w.get("setup"),
                           "dir": int(w.get("dir", 1)), "trigger": float(w.get("trigger")),
                           "invalidation": float(w.get("inv_level")), "since": str(w.get("since", "")),
                           "armed_score": float(w.get("armed_score", np.nan)),
                           "quality_threshold": float(w.get("quality_threshold", np.nan)),
                           "armed_quality_ok": bool(w.get("armed_quality_ok", False)),
                           "armed_plan": w.get("armed_plan"), "armed_plan_reason": str(w.get("armed_plan_reason", "")),
                           "armed_items": w.get("armed_items", []), "armed_gate_reasons": w.get("armed_gate_reasons", []),
                           "armed_anchor": float(w.get("armed_anchor", np.nan)), "armed_atr": float(w.get("armed_atr", np.nan)),
                           "actionability_atr": float(w.get("armed_atr", np.nan)),
                           "armed_obstacles": w.get("armed_obstacles", []),
                           "armed_stop_buffer_atr": float(w.get("armed_stop_buffer_atr", 0.35)),
                           "armed_t1_r": float(w.get("armed_t1_r", 1.5)), "armed_t2_r": float(w.get("armed_t2_r", 2.5)),
                           "armed_min_t1_r": float(w.get("armed_t1_r", 1.5)),
                           "last_entry_time": str(w.get("last_entry_time", "14:45")),
                           "open_block_min": int(w.get("open_block_min", 15)),
                           "created_epoch": time.time(), "max_age_seconds": age_minutes * 60,
                           "confirm_atr": float(w.get("confirm_atr", np.nan)),
                           "last_reconciled_bar": None, "last_confirmation_bucket": -1,
                           "last_confirmation_1m_bucket": -1, "entry_timing_tf": "1m", "actionability": "WAITING FOR PRICE"}
                    keep[key] = rec
                    if key not in self.states:
                        self.states[key] = {**rec, "status": "ARMED", "reason": "Waiting for live trigger crossing; completed 5-minute FYERS candles are also reconciled as a fallback.",
                                            "last_reconciled_bar": None, "last_confirmation_bucket": -1,
                           "last_confirmation_1m_bucket": -1, "entry_timing_tf": "1m", "actionability": "WAITING FOR PRICE"}
                        tick = self.ticks.get(symbol)
                        if tick:
                            ltp = float(tick["ltp"]); d = rec["dir"]; trig = rec["trigger"]
                            already_beyond = (d == 1 and ltp >= trig) or (d == -1 and ltp <= trig)
                            if already_beyond:
                                self.states[key]["first_observed_beyond"] = True
                                self.states[key]["reason"] = "First available tick was already beyond trigger; checking completed 5m candles for an eligible post-arm crossing before classifying late."
                    else:
                        # Refresh soft quality/geometry diagnostics on every detector pass.
                        # Keep the original trigger, invalidation, creation time and lifecycle status immutable.
                        prior = self.states[key]
                        immutable = {k: prior.get(k) for k in ("trigger", "invalidation", "created_epoch", "max_age_seconds",
                                    "status", "reason", "last_confirmation_bucket", "last_reconciled_bar", "touch_bucket", "touch_source",
                                    "armed_plan", "armed_plan_reason", "armed_anchor", "armed_atr",
                                    "armed_stop_buffer_atr", "armed_t1_r", "armed_t2_r", "armed_min_t1_r")}
                        for field in ("armed_score", "quality_threshold", "armed_quality_ok",
                                      "armed_items", "armed_gate_reasons", "confirm_atr",
                                      "actionability_atr", "armed_obstacles", "last_entry_time", "open_block_min"):
                            prior[field] = rec.get(field, prior.get(field))
                        prior.update({k: v for k, v in immutable.items() if v is not None})
                        prior["last_watch_refresh_epoch"] = time.time()
                        if prior.get("status") in ("ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)", "NOT REDETECTED — AUDITED"):
                            self._event(key, prior, "ARMED", "The detector re-detected this setup. Original trigger/invalidation are preserved; quality and geometry diagnostics have been refreshed.")
                except Exception:
                    continue
            # A fresh same-direction setup supersedes an older detector instance; retain the
            # old record in the audit trail instead of letting multiple stale triggers compete.
            for key, old in list(self.states.items()):
                if old.get("symbol") != symbol or key in keep or not str(old.get("status", "")).startswith(("ARMED", "WATCHLIST")):
                    continue
                replacement = next((v for v in keep.values()
                                    if v.get("symbol") == symbol
                                    and v.get("timeframe") == old.get("timeframe")
                                    and int(v.get("dir", 0)) == int(old.get("dir", 0))), None)
                if replacement:
                    self._event(key, old, "REPLACED — FRESH SAME-DIRECTION SETUP",
                                f"A newer {replacement.get('setup')} {('BUY' if int(replacement.get('dir', 0)) > 0 else 'SELL')} setup replaced this older trigger. The old trigger is no longer actionable; the new setup has its own lifecycle.")
                elif old.get("status") == "ARMED":
                    self._event(key, old, "ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)",
                                "The detector no longer displays this setup. Its original trigger remains monitored only until structural invalidation or the setup-specific expiry; a fresh same-direction setup will replace it.")
            self.watch = keep

    def _parse_message(self, message):
        """Normalize FYERS SymbolUpdate payloads without assuming one envelope shape."""
        pending = list(message) if isinstance(message, list) else [message]
        while pending:
            item = pending.pop(0)
            if isinstance(item, list):
                pending[0:0] = item
                continue
            if not isinstance(item, dict):
                continue
            # Some SDK versions wrap updates in a data/payload member.
            nested = item.get("data") or item.get("payload")
            if isinstance(nested, (dict, list)):
                pending.insert(0, nested)
            symbol = item.get("symbol") or item.get("smb")
            ltp = item.get("ltp")
            if ltp is None:
                ltp = item.get("lp")
            if symbol and ltp is not None:
                try:
                    ts = item.get("exch_feed_time")
                    if ts is None:
                        ts = item.get("last_traded_time")
                    if ts is None:
                        ts = item.get("timestamp")
                    if ts is None:
                        ts = time.time()
                    epoch = float(ts)
                    # Guard against millisecond timestamps from alternate wrappers.
                    if epoch > 10_000_000_000:
                        epoch /= 1000.0
                    price = float(ltp)
                    if np.isfinite(price) and price > 0:
                        yield str(symbol), price, epoch
                except (TypeError, ValueError, OverflowError):
                    continue

    @staticmethod
    def _epoch_from_ist_index(value):
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("Asia/Kolkata")
        else:
            ts = ts.tz_convert("Asia/Kolkata")
        return int(ts.timestamp())

    @staticmethod
    def _revalidate_plan_at_confirmation(state, closed):
        """Use the frozen structural stop and latest obstacle map at actual entry."""
        return build_confirmed_entry_plan(state, closed)

    def _evaluate_closed_bar(self, key, state, closed, ltp=None, tick_time=None):
        """Apply the same completed-5m confirmation rules to socket and REST candles."""
        bucket = int(closed["bucket"])
        if bucket <= int(state.get("last_confirmation_bucket", -1)):
            return
        if not closed.get("complete", True):
            return
        d = int(state.get("dir", 1))
        trig = float(state.get("trigger"))
        inv = float(state.get("invalidation"))
        # A wick can sweep an invalidation level and recover; only a completed close
        # beyond the structural level ends the setup.
        invalid_close = is_structurally_invalidated(d, inv, closed["close"], state.get("confirm_atr", np.nan), 0.05)
        trigger_touched = (closed["high"] >= trig) if d == 1 else (closed["low"] <= trig)
        wick_through = (closed["low"] <= inv) if d == 1 else (closed["high"] >= inv)
        if invalid_close:
            self._event(key, state, "INVALIDATED — 5M CLOSE BEYOND STRUCTURE",
                        f"The completed 5-minute candle closed beyond structural invalidation {inv:,.2f} (with a small ATR noise buffer). A wick alone does not invalidate; this close did.",
                        ltp, tick_time, closed)
            return
        if wick_through and not state.get("invalidation_wick_warned", False):
            state["invalidation_wick_warned"] = True
            state["invalidation_wick_note"] = "A 5m wick crossed the invalidation level but the candle closed back inside structure; setup remains under observation."

        status = str(state.get("status", "ARMED"))
        if status.startswith("ARMED"):
            # If the candle opened already beyond the trigger, the cross predates this
            # observed candle segment; do not backdate an executable fill.
            opened_beyond = (closed["open"] >= trig) if d == 1 else (closed["open"] <= trig)
            open_gap = (float(closed["open"]) - trig) * d
            confirm_atr = float(state.get("confirm_atr", np.nan))
            open_gap_atr = open_gap / confirm_atr if np.isfinite(confirm_atr) and confirm_atr > 0 else 0.0
            if opened_beyond and open_gap_atr > 1.15:
                self._event(key, state, "LATE — 5M CANDLE OPENED TOO FAR BEYOND TRIGGER",
                            f"The first eligible completed 5-minute candle opened {open_gap_atr:.2f} x 5m ATR beyond the trigger. Too extended to chase; wait for a fresh retest.",
                            ltp, tick_time, closed)
                return
            if not trigger_touched and not opened_beyond:
                return
            self._event(key, state, "TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE",
                        "A completed 5-minute candle crossed the trigger after the setup became eligible. Exact intrabar touch time is unavailable; confirmation is evaluated from this candle's OHLC.",
                        ltp, tick_time, {**closed, "source": closed.get("source", "FYERS REST OHLC")})
            self.states[key]["touch_bucket"] = bucket
            self.states[key]["touch_source"] = closed.get("source", "FYERS REST OHLC")
            state = self.states[key]
            status = state["status"]

        # A trigger-touch candle, or the next permitted candle, may confirm.
        if status not in ("TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE",
                          "TRIGGER TOUCHED — WAITING FOR 5M",
                          "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED",
                          "WAITING FOR SECOND 5M CONFIRMATION"):
            return
        touch_bucket = int(state.get("touch_bucket", bucket))
        if bucket < touch_bucket:
            return
        if bucket == touch_bucket and state.get("last_confirmation_bucket") == bucket:
            return

        rng = max(float(closed["high"]) - float(closed["low"]), 1e-9)
        body_ratio = abs(float(closed["close"]) - float(closed["open"])) / rng
        close_location = (float(closed["close"]) - float(closed["low"])) / rng
        direction_ok = closed["close"] > closed["open"] if d == 1 else closed["close"] < closed["open"]
        location_ok = close_location >= 0.55 if d == 1 else close_location <= 0.45
        confirm_atr = float(state.get("confirm_atr", np.nan))
        touch_tolerance = 0.10 * confirm_atr if np.isfinite(confirm_atr) and confirm_atr > 0 else 0.0
        trigger_ok = closed["close"] >= trig - touch_tolerance if d == 1 else closed["close"] <= trig + touch_tolerance
        body_ok = body_ratio >= 0.25
        size_ok = not (np.isfinite(confirm_atr) and confirm_atr > 0 and rng > 2.2 * confirm_atr)
        checklist_5m = {"directional_close": "PASS" if direction_ok else "FAIL", "close_location": "PASS" if location_ok else "FAIL", "held_trigger": "PASS" if trigger_ok else "FAIL", "body_at_least_25pct": "PASS" if body_ok else "FAIL", "range_not_over_2_2_atr": "PASS" if size_ok else "FAIL"}
        closed = {**closed, "body_ratio": body_ratio, "close_location": close_location, "confirmation_checklist_5m": checklist_5m}
        self.states[key]["confirmation_checklist_5m"] = checklist_5m
        self.states[key]["confirmation_next_step"] = "WAIT FOR COMPLETED 1M CANDLE" if all(v == "PASS" for v in checklist_5m.values()) else "ONE MORE 5M CANDLE ALLOWED" if status in ("TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE", "TRIGGER TOUCHED — WAITING FOR 5M") else "FAILED — SETUP CLOSED"
        if direction_ok and location_ok and trigger_ok and body_ok and size_ok:
            close_dt = datetime.fromtimestamp(bucket + 300, ZoneInfo("Asia/Kolkata"))
            close_minute = close_dt.hour * 60 + close_dt.minute
            try:
                _lh, _lm = [int(v) for v in str(state.get("last_entry_time", "14:45")).split(":", 1)]
                last_entry_minute = _lh * 60 + _lm
            except Exception:
                last_entry_minute = 14 * 60 + 45
            open_block_end = 9 * 60 + 15 + int(state.get("open_block_min", 15))
            if close_minute < open_block_end or close_minute > last_entry_minute:
                self._event(key, state, "5M CONFIRMED — ENTRY WINDOW CLOSED",
                            f"The 5-minute candle confirmed direction, but the configured entry window was closed at {close_dt:%H:%M} IST. No entry issued.", ltp, tick_time, closed)
            else:
                # A soft rejection calculated when the setup first armed must not be treated
                # as permanent. The latest detector pass refreshes its quality score/plan;
                # hard session and volatility gates remain hard stops.
                fresh_at = float(state.get("last_watch_refresh_epoch", state.get("created_epoch", 0.0)))
                diagnostics_stale = (time.time() - fresh_at) > 180.0
                hard_reasons = [x for x in state.get("armed_gate_reasons", [])
                                if not any(k in str(x).lower() for k in ("quality score", "insufficient clean space", "no valid structural stop", "late entry"))]
                if diagnostics_stale:
                    self._event(key, state, "5M CONFIRMED — REVALIDATION STALE",
                                "The setup's quality/geometry diagnostics were not refreshed recently. No entry is issued from stale diagnostics; refresh the higher-timeframe scan and review again.", ltp, tick_time, closed)
                elif hard_reasons:
                    self._event(key, state, "5M CONFIRMED — HARD SESSION/VOLATILITY GATE",
                                "The 5-minute candle confirmed direction, but a hard session/data/volatility gate remains active: " + "; ".join(hard_reasons), ltp, tick_time, closed)
                elif (not bool(state.get("armed_quality_ok", False)) and
                      float(state.get("armed_score", -999) or -999) < float(state.get("quality_threshold", 5.2) or 5.2) - 3.0):
                    self._event(key, state, "5M CONFIRMED — QUALITY FLOOR BLOCKED",
                                f"Score {state.get('armed_score')} is more than 3.0 points below threshold {state.get('quality_threshold')}; even a 1m timing candle cannot promote this setup. Review factor breakdown.", ltp, tick_time, closed)
                else:
                    # V26: 5m confirms the setup direction; a subsequent completed 1m
                    # candle times the entry. Do not issue the swing entry from 5m alone.
                    pending = dict(state)
                    pending["pending_5m_bar"] = dict(closed)
                    pending["pending_1m_from_epoch"] = int(bucket + 300)
                    pending["last_confirmation_1m_bucket"] = -1
                    pending["one_min_weak_seen"] = False
                    self._event(key, pending, "5M CONFIRMED — WAITING FOR 1M ENTRY TIMING",
                                "The completed 5-minute setup confirmation passed. Waiting for a fresh completed 1-minute candle in the same direction to time entry; no entry is issued yet.", ltp, tick_time, closed)
        else:
            fails = []
            if not direction_ok: fails.append("wrong candle direction")
            if not location_ok: fails.append("weak close location")
            if not trigger_ok: fails.append("close did not hold beyond trigger")
            if not body_ok: fails.append("body smaller than 25% of range")
            if not size_ok: fails.append("confirmation candle range exceeded 2.2 × 5m ATR")
            if status in ("TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE", "TRIGGER TOUCHED — WAITING FOR 5M"):
                self._event(key, state, "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED",
                            "The first completed 5-minute candle did not qualify (" + "; ".join(fails) + "). One more completed 5-minute candle is allowed if invalidation remains untouched.", ltp, tick_time, closed)
            else:
                self._event(key, state, "5M CONFIRMATION FAILED",
                            "No entry: the permitted second completed 5-minute confirmation also failed — " + "; ".join(fails) + ". Setup closed.", ltp, tick_time, closed)

    def reconcile_completed_bars(self, symbol_name, symbol, df5):
        """Reconcile missed WebSocket crossings from FYERS completed 5m OHLC on each rerun."""
        if df5 is None or len(df5) == 0:
            return
        required = {"Open", "High", "Low", "Close"}
        if not required.issubset(set(df5.columns)):
            return
        with self.lock:
            matching = [(k, dict(v)) for k, v in self.states.items()
                        if v.get("symbol") == symbol and v.get("status") in (
                            "ARMED", "ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)",
                            "TRIGGER TOUCHED — WAITING FOR 5M",
                            "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED",
                            "WAITING FOR SECOND 5M CONFIRMATION",
                            "TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE",
                            "5M CONFIRMED — WAITING FOR 1M ENTRY TIMING") ]
            for key, state in matching:
                try:
                    if time.time() - float(state.get("created_epoch", time.time())) > float(state.get("max_age_seconds", 3600)):
                        self._event(key, state, "EXPIRED", "Setup exceeded its configured monitoring lifetime without a valid completed 5-minute confirmation.")
                        continue
                    # Only inspect fully completed 5m bars that began at/after the
                    # monitor first armed this immutable setup. The detector's ref candle
                    # can predate the time this setup became actionable.
                    armed_epoch = float(state.get("created_epoch", time.time()))
                    eligible_epoch = int((armed_epoch + 299) // 300) * 300
                    eligible_after = pd.Timestamp(datetime.fromtimestamp(eligible_epoch, ZoneInfo("Asia/Kolkata")).replace(tzinfo=None))
                    last_done = state.get("last_reconciled_bar")
                    last_done_ts = pd.Timestamp(last_done) if last_done else None
                    for ts, row in df5.iterrows():
                        bar_ts = pd.Timestamp(ts)
                        if bar_ts < eligible_after or (last_done_ts is not None and bar_ts <= last_done_ts):
                            continue
                        bucket = self._epoch_from_ist_index(bar_ts)
                        bar = {"bucket": bucket, "start": bar_ts.isoformat(),
                               "open": float(row["Open"]), "high": float(row["High"]),
                               "low": float(row["Low"]), "close": float(row["Close"]),
                               "partial": False, "complete": True, "source": "FYERS REST COMPLETED 5M OHLC"}
                        rng = max(bar["high"] - bar["low"], 1e-9)
                        bar["body_ratio"] = abs(bar["close"] - bar["open"]) / rng
                        bar["close_location"] = (bar["close"] - bar["low"]) / rng
                        current = self.states.get(key, state)
                        self._evaluate_closed_bar(key, current, bar, bar["close"], bucket + 300)
                        if key in self.states:
                            self.states[key]["last_reconciled_bar"] = bar_ts.isoformat()
                        current_status = self.states.get(key, {}).get("status", "")
                        if current_status not in (
                            "ARMED", "ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)",
                            "TRIGGER TOUCHED — WAITING FOR 5M",
                            "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED",
                            "WAITING FOR SECOND 5M CONFIRMATION",
                            "TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE"):
                            break
                    # If the first live tick arrived beyond the trigger and no eligible
                    # completed candle proved the crossing, never leave the row stuck ARMED.
                    current = self.states.get(key, state)
                    tick = self.ticks.get(symbol, {})
                    if current.get("status", "").startswith("ARMED") and tick:
                        d, trig = int(current.get("dir", 1)), float(current.get("trigger"))
                        ltp = float(tick.get("ltp", np.nan))
                        beyond = (d == 1 and ltp >= trig) or (d == -1 and ltp <= trig)
                        if beyond and bool(current.get("first_observed_beyond")):
                            self._event(key, current, "LATE — PRICE ALREADY BEYOND TRIGGER; OHLC TOUCH NOT VERIFIED",
                                        "Live price was already beyond the trigger when this setup entered the monitor, and no eligible completed 5-minute candle established a post-arm crossing. No chase entry is issued.", ltp, tick.get("epoch"))
                except Exception as ex:
                    self.error = f"5m candle reconciliation error: {str(ex)[:240]}"

    def reconcile_completed_1m_bars(self, symbol_name, symbol, df1):
        """V26: use completed FYERS 1m candles to time entries after 5m setup confirmation."""
        if df1 is None or len(df1) == 0:
            return
        required = {"Open", "High", "Low", "Close"}
        if not required.issubset(set(df1.columns)):
            return
        if "ATR" not in df1.columns:
            prev_close = df1["Close"].shift(1)
            tr = pd.concat([(df1["High"]-df1["Low"]).abs(), (df1["High"]-prev_close).abs(), (df1["Low"]-prev_close).abs()], axis=1).max(axis=1)
            df1 = df1.copy()
            df1["ATR"] = tr.rolling(14, min_periods=5).mean()
        with self.lock:
            pending = [(k, dict(v)) for k, v in self.states.items()
                       if v.get("symbol") == symbol and v.get("status") in ("5M CONFIRMED — WAITING FOR 1M ENTRY TIMING", "FIRST 1M ENTRY CANDLE WEAK — ONE MORE ALLOWED")]
            for key, state in pending:
                try:
                    if time.time() - float(state.get("created_epoch", time.time())) > float(state.get("max_age_seconds", 3600)):
                        self._event(key, state, "EXPIRED — 1M ENTRY TIMING", "The setup expired while waiting for a completed 1-minute entry-timing candle.")
                        continue
                    from_epoch = int(state.get("pending_1m_from_epoch", 0))
                    last_bucket = int(state.get("last_confirmation_1m_bucket", -1))
                    d, trigger, invalidation = int(state.get("dir", 1)), float(state.get("trigger")), float(state.get("invalidation"))
                    inspected = 0
                    for ts, row in df1.iterrows():
                        bucket = self._epoch_from_ist_index(ts)
                        if bucket < from_epoch or bucket <= last_bucket:
                            continue
                        o,h,l,c = [float(row[k]) for k in ("Open","High","Low","Close")]
                        atr1=float(row.get("ATR", np.nan)) if "ATR" in df1.columns else np.nan
                        _pos = df1.index.get_loc(ts)
                        _prior1 = df1.iloc[max(0, int(_pos)-5):int(_pos)]
                        ok_1m, fails_1m, invalidated_1m, _precision = evaluate_one_minute_precision(d, trigger, invalidation, row, atr1, _prior1)
                        rng=max(h-l,1e-9); body=abs(c-o)/rng; close_loc=(c-l)/rng
                        checklist_1m = {"directional_close": "PASS" if ((c > o) if d == 1 else (c < o)) else "FAIL", "close_location": "PASS" if ((close_loc >= .55) if d == 1 else (close_loc <= .45)) else "FAIL", "held_trigger": "PASS" if ((c >= trigger) if d == 1 else (c <= trigger)) else "FAIL", "body_at_least_25pct": "PASS" if body >= .25 else "FAIL", "range_not_over_2_8_atr": "PASS" if not (np.isfinite(atr1) and atr1 > 0 and rng > 2.8 * atr1) else "FAIL"}
                        self.states[key]["confirmation_checklist_1m"] = checklist_1m
                        self.states[key]["confirmation_next_step"] = "ENTRY PLAN REVALIDATION" if ok_1m else "ONE MORE 1M CANDLE ALLOWED" if not bool(self.states[key].get("one_min_weak_seen",False)) else "FAILED — SETUP CLOSED"
                        _micro_bos = bool(_precision.get("micro_bos", False))
                        _vol_ratio = np.nan
                        if "Volume" in df1.columns and len(df1.iloc[max(0, int(_pos)-10):int(_pos)]) >= 5:
                            _vbase = float(df1.iloc[max(0, int(_pos)-10):int(_pos)]["Volume"].median())
                            _vol_ratio = float(row.get("Volume", np.nan)) / _vbase if _vbase > 0 else np.nan
                        bar={"bucket":bucket,"start":str(ts),"open":o,"high":h,"low":l,"close":c,
                             "body_ratio":body,"close_location":close_loc,"complete":True,"source":"FYERS REST COMPLETED 1M OHLC",
                             "micro_bos":_micro_bos,"volume_ratio":_vol_ratio,
                             "entry_confluence":"micro BOS" if _micro_bos else "no 3-bar micro BOS; candle confirmation only"}
                        self.states[key]["last_confirmation_1m_bucket"] = bucket
                        inspected += 1
                        if invalidated_1m:
                            self._event(key, state, "INVALIDATED — 1M CLOSE BEYOND STRUCTURE", "The completed 1-minute candle closed beyond structural invalidation. A wick through the level with a recovery close is not treated as invalidation.", c, bucket+60, bar)
                            break
                        if ok_1m:
                            _score = float(state.get("armed_score", -999) or -999)
                            _threshold = float(state.get("quality_threshold", 5.2) or 5.2)
                            _quality_promoted = bool(state.get("armed_quality_ok", False))
                            _timing_override = bool(_precision.get("micro_bos") or _precision.get("strong_rejection"))
                            if not _quality_promoted and not (_timing_override and _score >= _threshold - 3.0):
                                self._event(key, state, "1M CONFIRMED — QUALITY NOT PROMOTED",
                                    f"1m timing passed, but score {_score:.1f} is below the conditional floor {_threshold-3.0:.1f} and no qualifying microstructure override was present. Micro-BOS={_precision.get('micro_bos')}; strong rejection={_precision.get('strong_rejection')}.", c, bucket+60, bar)
                                break
                            close_dt=datetime.fromtimestamp(bucket+60,ZoneInfo("Asia/Kolkata"))
                            minute=close_dt.hour*60+close_dt.minute
                            try:
                                hh,mm=[int(v) for v in str(state.get("last_entry_time","14:45")).split(":",1)]
                                last_entry=hh*60+mm
                            except Exception: last_entry=14*60+45
                            if minute < 9*60+15+int(state.get("open_block_min",15)) or minute > last_entry:
                                self._event(key,state,"1M CONFIRMED — ENTRY WINDOW CLOSED","The 1-minute entry candle confirmed direction, but the configured entry window is closed.",c,bucket+60,bar)
                                break
                            live_plan, plan_reason=self._revalidate_plan_at_confirmation(state,bar)
                            if live_plan is None:
                                self._event(key,state,"1M CONFIRMED — LIVE PLAN BLOCKED","The 1-minute entry candle confirmed, but live structural-stop/obstacle geometry blocked entry: "+plan_reason,c,bucket+60,bar)
                            else:
                                live_state=dict(state,armed_plan=live_plan,entry_timing_tf="1m",actionability="1M CONFIRMED")
                                self._event(key,live_state,"1M CONFIRMED — SWING ENTRY SIGNAL",
                                    f"A completed 5-minute setup confirmation was followed by a completed 1-minute entry-timing candle. Micro BOS: {'present' if bar.get('micro_bos') else 'not present'}; precision timing accepted only with trigger hold or fresh microstructure. 1m volume ratio vs prior median: {bar.get('volume_ratio', np.nan):.2f}x when available. Entry and targets were recalculated at the 1-minute close while retaining the structural stop. Verify the actual CE/PE contract, premium and spread separately.",c,bucket+60,bar)
                            break
                        else:
                            fails = fails_1m
                            if not bool(self.states[key].get("one_min_weak_seen",False)):
                                self.states[key]["one_min_weak_seen"]=True
                                self._event(key,self.states[key],"FIRST 1M ENTRY CANDLE WEAK — ONE MORE ALLOWED",
                                    "First completed 1-minute entry candle failed: "+"; ".join(fails)+". One more completed 1m candle is allowed if structural invalidation remains untouched.",c,bucket+60,bar)
                                state=self.states[key]
                            else:
                                self._event(key,state,"1M ENTRY TIMING FAILED","The next completed 1-minute candle also failed: "+"; ".join(fails)+". No entry issued.",c,bucket+60,bar)
                                break
                    if inspected == 0:
                        self.states[key]["entry_timing_status"]="WAITING FOR FIRST COMPLETED 1M CANDLE AFTER 5M CONFIRMATION"
                except Exception as ex:
                    self.error = f"1m entry timing error: {str(ex)[:220]}"

    def _on_message(self, message):
        now = time.time()
        with self.lock:
            self.last_message_time = now
            for symbol, ltp, epoch in self._parse_message(message):
                prev = self.previous.get(symbol)
                self.ticks[symbol] = {"ltp": ltp, "epoch": epoch, "received": now,
                                      "type": message.get("type") if isinstance(message, dict) else ""}
                bucket = int(epoch // 300) * 300
                bar = self.five_min_bars.get(symbol)
                if bar is None:
                    # First socket bar may start mid-candle; mark it partial and never use it as confirmation.
                    self.five_min_bars[symbol] = {"bucket": bucket, "start": datetime.fromtimestamp(bucket, ZoneInfo("Asia/Kolkata")).isoformat(),
                                                  "open": ltp, "high": ltp, "low": ltp, "close": ltp, "partial": True}
                elif bucket == bar["bucket"]:
                    bar["high"] = max(bar["high"], ltp); bar["low"] = min(bar["low"], ltp); bar["close"] = ltp
                elif bucket > bar["bucket"]:
                    closed = dict(bar)
                    rng = max(closed["high"] - closed["low"], 1e-9)
                    closed["body_ratio"] = abs(closed["close"] - closed["open"]) / rng
                    closed["close_location"] = (closed["close"] - closed["low"]) / rng
                    closed["complete"] = not bool(closed.get("partial", True))
                    # Confirm only from a completed socket candle; REST reconciliation below
                    # fills gaps when the socket missed ticks or started mid-candle.
                    for key, state in list(self.states.items()):
                        if state.get("symbol") != symbol or state.get("status") not in (
                            "TRIGGER TOUCHED — WAITING FOR 5M", "WAITING FOR SECOND 5M CONFIRMATION",
                            "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED"):
                            continue
                        if not closed["complete"] or closed["bucket"] < int(state.get("touch_bucket", closed["bucket"])):
                            continue
                        closed["source"] = "FYERS WEBSOCKET COMPLETED 5M"
                        self._evaluate_closed_bar(key, state, closed, ltp, epoch)
                    self.five_min_bars[symbol] = {"bucket": bucket, "start": datetime.fromtimestamp(bucket, ZoneInfo("Asia/Kolkata")).isoformat(),
                                                  "open": ltp, "high": ltp, "low": ltp, "close": ltp, "partial": False}
                # Process each live tick against every retained setup for this symbol.
                for key, rec in list(self.states.items()):
                    if rec.get("symbol") != symbol:
                        continue
                    state = self.states.get(key, rec)
                    status = state.get("status", "ARMED")
                    # V26: stale/far setups remain in the audit trail but are not presented as actionable.
                    atr_now = float(state.get("actionability_atr", state.get("armed_atr", np.nan)))
                    if not np.isfinite(atr_now) or atr_now <= 0:
                        atr_now = float(state.get("confirm_atr", np.nan))
                    label, signed_gap, gap_atr = setup_actionability(state.get("dir", 1), state.get("trigger", np.nan), ltp, atr_now)
                    self.states[key]["actionability"] = label
                    self.states[key]["last_ltp"] = float(ltp)
                    self.states[key]["trigger_distance_points"] = signed_gap
                    self.states[key]["trigger_distance_atr"] = gap_atr
                    # Distant setups are watchlist ideas, not actionable armed orders.
                    if status.startswith("ARMED") and label == "FAR — NOT ACTIONABLE":
                        self.states[key]["status"] = "WATCHLIST — FAR FROM TRIGGER"
                        self.states[key]["reason"] = f"Trigger is {signed_gap:,.1f} points ({gap_atr:.2f} setup ATR) away; watchlist only until price approaches within 1.0 ATR."
                        status = self.states[key]["status"]
                    elif status == "WATCHLIST — FAR FROM TRIGGER" and label != "FAR — NOT ACTIONABLE":
                        self.states[key]["status"] = "ARMED"
                        self.states[key]["reason"] = f"Price approached trigger to {gap_atr:.2f} setup ATR; setup is now actionable, pending completed 5m and 1m confirmation."
                        status = "ARMED"
                    active = ("ARMED", "ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)", "WATCHLIST — FAR FROM TRIGGER", "TRIGGER TOUCHED — WAITING FOR 5M", "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED", "WAITING FOR SECOND 5M CONFIRMATION")
                    if status == "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED":
                        self.states[key]["status"] = "WAITING FOR SECOND 5M CONFIRMATION"
                        status = "WAITING FOR SECOND 5M CONFIRMATION"
                    if status not in active:
                        continue
                    if now - float(state.get("created_epoch", now)) > float(state.get("max_age_seconds", 3600)):
                        self._event(key, state, "EXPIRED", "Setup expired before a valid 5-minute confirmation; no entry was created.", ltp, epoch)
                        continue
                    d = int(rec["dir"]); trig = float(rec["trigger"]); inv = float(rec["invalidation"])
                    if status in ("ARMED", "ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)"):
                        if label == "LATE — DO NOT CHASE":
                            self._event(key, state, "LATE — DO NOT CHASE", f"Price is {abs(signed_gap):,.1f} points ({abs(gap_atr):.2f} setup ATR) beyond the original trigger. Close this setup and wait for a fresh pullback/retest continuation.", ltp, epoch)
                            continue
                        # If the first available tick is already beyond the trigger, explicitly report
                        # that the crossing was not observed; never leave the setup silently ARMED.
                        already_beyond = (d == 1 and ltp >= trig) or (d == -1 and ltp <= trig)
                        if prev is None and already_beyond:
                            # Do not terminally reject yet: completed FYERS 5m OHLC
                            # reconciliation may establish a post-arm crossing safely.
                            self.states[key]["first_observed_beyond"] = True
                            self.states[key]["reason"] = "First live tick was already beyond trigger; awaiting completed 5m OHLC reconciliation before classifying late."
                            continue
                        # Detect ambiguous jumps across both trigger and invalidation without guessing tick order.
                        if prev is not None:
                            old = float(prev["ltp"])
                            ambiguous = ((d == 1 and old <= inv and ltp >= trig) or (d == 1 and old >= trig and ltp <= inv) or
                                         (d == -1 and old >= inv and ltp <= trig) or (d == -1 and old <= trig and ltp >= inv))
                            if ambiguous:
                                self._event(key, rec, "AMBIGUOUS TICK GAP", "One observed tick jump crossed both trigger and invalidation; the order of prices is unknowable, so no entry is issued.", ltp, epoch)
                                continue
                        if (d == 1 and ltp <= inv) or (d == -1 and ltp >= inv):
                            self.states[key]["invalidation_wick_warning"] = True
                            self.states[key]["invalidation_wick_note"] = "Live price touched beyond invalidation intrabar; waiting for completed 5m close to decide whether structure actually failed."
                        if prev is not None and ((d == 1 and float(prev["ltp"]) < trig <= ltp) or (d == -1 and float(prev["ltp"]) > trig >= ltp)):
                            self._event(key, {**rec, "touch_bucket": bucket, "touch_epoch": epoch},
                                        "TRIGGER TOUCHED — WAITING FOR 5M", "Live tick crossed the swing trigger. Waiting for this 5-minute candle to close; no entry is assumed from a wick alone.", ltp, epoch)
                            self.states[key]["touch_bucket"] = bucket
                            self.states[key]["touch_epoch"] = epoch
                    elif status in ("TRIGGER TOUCHED — WAITING FOR 5M", "TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE", "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED", "WAITING FOR SECOND 5M CONFIRMATION"):
                        if (d == 1 and ltp <= inv) or (d == -1 and ltp >= inv):
                            self.states[key]["invalidation_wick_warning"] = True
                            self.states[key]["invalidation_wick_note"] = "Price wicked through invalidation while confirmation was pending; completed 5m close decides invalidation."
                self.previous[symbol] = {"ltp": ltp, "epoch": epoch}

    def _on_connect(self):
        try:
            self.connected = True
            self.socket.subscribe(symbols=["NSE:NIFTY50-INDEX", "BSE:SENSEX-INDEX"], data_type="SymbolUpdate")
            self.socket.keep_running()
        except Exception as ex:
            with self.lock:
                self.connected = False
                self.error = f"Subscribe error: {ex}"

    def _on_error(self, message):
        with self.lock:
            self.error = str(message)[:500]
            self.connected = False

    def _on_close(self, message):
        with self.lock:
            self.connected = False
            self.error = f"Socket closed: {message}"[:500]

    def start(self):
        if self.started:
            return
        try:
            from fyers_apiv3.FyersWebsocket import data_ws
            self.socket = data_ws.FyersDataSocket(
                access_token=f"{self.app_id}:{self.access_token}", log_path="", litemode=False,
                write_to_file=False, reconnect=True, on_connect=self._on_connect,
                on_close=self._on_close, on_error=self._on_error, on_message=self._on_message,
                reconnect_retry=10)
            self.thread = threading.Thread(target=self.socket.connect, name="KishorFYERSDataSocket", daemon=True)
            self.thread.start()
            self.started = True
        except Exception as ex:
            self.error = f"Could not start FYERS Data WebSocket: {ex}"

    def snapshot(self, symbol):
        with self.lock:
            tick = dict(self.ticks.get(symbol, {}))
            day_start = datetime.now(ZoneInfo("Asia/Kolkata")).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            states = [dict(v) for v in self.states.values()
                      if v.get("symbol") == symbol and float(v.get("created_epoch", 0) or 0) >= day_start]
            events = [dict(v) for v in self.events[-60:]
                      if v.get("symbol") == symbol and str(v.get("event_time_ist", "")).startswith(datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat())]
            return {"connected": self.connected, "error": self.error, "tick": tick,
                    "last_message_time": self.last_message_time,
                    "states": states, "events": events}


@st.cache_resource(show_spinner=False)
def get_live_tick_monitor(app_id, access_token):
    return LiveTickMonitor(app_id, access_token)


st.set_page_config(
    page_title="Kishor Live SMC Predictor V31",
    page_icon="📈",
    layout="wide"
)

SYMBOLS = {
    "Nifty 50": "NSE:NIFTY50-INDEX",
    "SENSEX": "BSE:SENSEX-INDEX"
}
PERIOD = {"1m": "5d", "5m": "5d", "15m": "1mo", "30m": "1mo", "60m": "3mo", "1d": "1y"}
FYERS_RESOLUTIONS = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "60m": "60", "1d": "D"}

# ---------------- Sidebar Configuration ----------------
# ---------------- Trade-frequency profiles: these move the quality gates TOGETHER ----------------
PROFILES = {
    "Balanced Plus (research, more setups)": dict(min_quality=5.9, floor_quality=4.9, daily_target=0,
                                   swing_room_r=0.50, scalp_room_r=0.55,
                                   zone_max_entry_dist_atr=2.8, swing_max_risk_atr=2.0,
                                   scalp_max_risk_atr=1.7, strict_confirm=False),
    "Selective (A+ only)": dict(min_quality=7.5, floor_quality=7.0, daily_target=0,
                                swing_room_r=1.00, scalp_room_r=0.90,
                                zone_max_entry_dist_atr=1.5, swing_max_risk_atr=1.5,
                                scalp_max_risk_atr=1.3, strict_confirm=True),
    "Balanced (recommended)": dict(min_quality=5.8, floor_quality=4.8, daily_target=0,
                                   swing_room_r=0.50, scalp_room_r=0.55,
                                   zone_max_entry_dist_atr=2.8, swing_max_risk_atr=2.2,
                                   scalp_max_risk_atr=1.6, strict_confirm=False),
    "Active (more setups)": dict(min_quality=5.2, floor_quality=4.5, daily_target=0,
                                 swing_room_r=0.45, scalp_room_r=0.50,
                                 zone_max_entry_dist_atr=3.0, swing_max_risk_atr=2.3,
                                 scalp_max_risk_atr=1.8, strict_confirm=False),
    "Research (collect samples)": dict(min_quality=5.5, floor_quality=4.5, daily_target=0,
                                       swing_room_r=0.55, scalp_room_r=0.50,
                                       zone_max_entry_dist_atr=3.0, swing_max_risk_atr=2.2,
                                       scalp_max_risk_atr=1.8, strict_confirm=False),
}

if st.runtime.exists():
    st.sidebar.title("Kishor Live SMC Predictor V31 | Adaptive Swing SMC")
    name = st.sidebar.selectbox("Index", list(SYMBOLS), key="sb_index")
    tf = st.sidebar.selectbox("Primary setup timeframe", ["5m", "15m", "30m"], index=0, key="sb_timeframe_v21", help="60m is context only; executable swing setups are scanned on 5m, 15m and 30m.")
    refresh = st.sidebar.slider("Auto-refresh (sec)", 5, 120, 15, key="sb_refresh")
    swing_n = st.sidebar.slider("External Swing Sensitivity (bars each side)", 2, 10, 4, key="sb_swing_ext")
    swing_int_n = st.sidebar.slider("Internal Swing Sensitivity (minor structure)", 1, 5, 2, key="sb_swing_int")
    view = st.sidebar.slider("Candles shown on chart", 40, 400, 100, key="sb_view")
    show_macd = st.sidebar.checkbox("Chart: show MACD panel", value=False, key="sb_show_macd")
    show_all_levels = st.sidebar.checkbox("Chart: show all reference levels (weekly, CPR, value area) and EMA200", value=False, key="sb_show_all_levels")
    scan_tfs = st.sidebar.multiselect("Swing timeframes to scan", ["5m", "15m", "30m"], default=["5m", "15m", "30m"], key="sb_scan_tfs_v21",
                                      help="Executable swing setups are scanned on 5m/15m/30m. The 60m chart is used as higher-timeframe context for 30m, not as a standalone entry timeframe. 15m/30m/5m setup is confirmed on a completed 5m candle, then a completed 1m candle times the entry.")
    paper_all_tf = st.sidebar.checkbox("Paper-trade swing signals from every scanned timeframe", value=True, key="sb_paper_all_tf_v21",
                                       help="Paper-trade only the swing engine. Daily risk limits are shared across timeframes and same-direction positions are not stacked.")

    st.sidebar.divider()
    st.sidebar.subheader("Strategy & Risk Controls")
    require_mtf = False
    min_rr = st.sidebar.selectbox("Minimum planned reward/risk (STANDARD targets)", [1.5, 2.0, 2.5], index=0, key="sb_min_rr_v21")
    vix_regime_setting = st.sidebar.selectbox("India VIX Regime Context", ["Auto / Normal (13 - 18)", "Low Volatility (< 13)", "High Volatility (> 18)"], index=0, key="sb_vix_regime")
    orb_volume_mult = st.sidebar.slider("ORB Breakout Volume Threshold (x avg)", 1.0, 3.0, 1.5, 0.1, key="sb_orb_vol")

    st.sidebar.divider()
    st.sidebar.subheader("Paper Trading & Execution")
    paper_enabled = st.sidebar.toggle("Enable automatic paper trading", value=True, key="sb_paper_enabled")
    paper_slippage = st.sidebar.number_input("Simulated slippage (index points per side)", min_value=0.0, value=1.0, step=0.5, key="sb_slippage")
    paper_cost = st.sidebar.number_input("Estimated round-trip costs (index points)", min_value=0.0, value=2.0, step=0.5, key="sb_costs")

    st.sidebar.divider()
    st.sidebar.subheader("Entry Confirmation & Quality Gate")
    profile_name = st.sidebar.selectbox("Swing signal quality profile", list(PROFILES) + ["Custom"], index=list(PROFILES).index("Active (more setups)"), key="sb_profile_v21",
                                        help="Balanced is the default. Selective is stricter. Research is for collecting test samples, not live execution. No daily trade quota is forced.")
    if profile_name == "Custom":
        prof = dict(PROFILES.get("Balanced Plus (research, more setups)", PROFILES["Balanced (recommended)"]))
        prof["min_quality"] = st.sidebar.slider("Minimum setup quality score (rule score, max 13)", 4.0, 11.0, 7.0, 0.5, key="sb_min_quality",
                                                help="A swing trade needs confirmation, quality and risk checks. This is a rule checklist, not a probability.")
        prof["daily_target"] = 0
        prof["floor_quality"] = st.sidebar.slider("Quality floor (never trade below this score)", 5.0, 8.0, 6.0, 0.5, key="sb_floor_quality")
        prof["strict_confirm"] = st.sidebar.checkbox("Strict confirmation candles (body 50%+, strong close, not climactic)", value=False, key="sb_strict")
    else:
        prof = dict(PROFILES[profile_name])
    min_quality, floor_quality, daily_target = prof["min_quality"], prof["floor_quality"], prof["daily_target"]
    st.sidebar.caption(f"Swing quality >= {min_quality} (floor {floor_quality}) | no forced daily quota | clean room >= {prof['swing_room_r']}R | late-entry limit {prof['zone_max_entry_dist_atr']} ATR")
    ALL_SETUPS = ["OB_RETEST", "FVG_RETEST", "PULLBACK_RETEST", "SWEEP_RECLAIM", "EMA_RETEST", "ORB_RETEST", "CONTINUATION_BREAK", "MOMENTUM_CONTINUATION"]
    allowed_setups = st.sidebar.multiselect("Setups to trade", ALL_SETUPS, default=list(ALL_SETUPS), key="sb_setups",
                                            help="OB, FVG, pullback and sweep setups are all enabled by default. You can disable a setup if your own out-of-sample results show it is unhelpful.")
    target_style = st.sidebar.selectbox("Target style", ["STANDARD (swing 1.5R / 2.5R)", "QUICK (swing 0.8R / 1.4R)"], index=0, key="sb_target_style_v26",
                                        help="QUICK raises the win rate by taking profit sooner but each win pays less. The backtest compares both on identical signals - judge by Total R and Avg R, not win rate alone.")
    use_learned = st.sidebar.checkbox("Use learned filters (blocks buckets that lost in your backtests)", value=False, key="sb_use_learned_v21",
                                      help="Created by the 'Learn filters' button in the Backtest tab. Stored in kishor_learned_filters.json.")
    lab_setups = st.sidebar.multiselect("Lab: simple baseline strategies (off by default)", ["LAB_ORB_BREAK", "LAB_EMA_TREND", "LAB_PDH_BREAK"], default=[], key="sb_lab",
                                        help="Plain, frequent rules (opening-range break, EMA20 trend pullback, previous-day high/low break) traded with the same stops and targets. Use them to benchmark the SMC setups: if a simple baseline beats them on your data, the SMC rules are not adding value.")
    entry_mode = st.sidebar.selectbox("Entry method", ["TRIGGER_BREAK (cross the setup trigger)", "MARKET (next candle open)", "STOP_BREAK (break confirmation candle)", "LIMIT_RETEST (retest trigger)"],
                                      index=0, key="sb_entry_mode_v14",
                                      help="Recommended starting mode: place a simulated stop at the setup trigger for the next 2 candles. It can fill if the next candle opens beyond the trigger or crosses it intrabar. Stop-first ordering is used if the stop and trigger are both touched in one candle. Compare all methods in the Backtest Lab before relying on one.")
    open_block_min = st.sidebar.slider("No entries in first N minutes after the open", 0, 60, 15, 5, key="sb_open_block")
    last_entry_time = st.sidebar.selectbox("Last entry time (IST)", ["13:30", "14:00", "14:30", "14:45", "15:00"], index=3, key="sb_last_entry")
    fail_exit_candles = st.sidebar.slider("Failed-follow-through exit: candles", 0, 4, 2, 1, key="sb_fail_exit",
                                          help="If a trade has not reached Target 1 and a candle closes back through the confirmation trigger within this many candles, exit at that close instead of waiting for the stop. 0 = off. Compare on/off in the backtest.")
    max_daily_loss_r = st.sidebar.number_input("Daily loss limit (R) - stop entering after this", min_value=0.5, max_value=10.0, value=2.0, step=0.5, key="sb_daily_loss_r")
    st.sidebar.caption("Signal detection is independent of your capital and lot sizing. The model reports index-level entries, structural invalidation and targets; check the actual CE/PE premium, spread and lot details separately before any trade.")
    max_trades_day = st.sidebar.number_input("Max paper trades per day (all strategies combined)", min_value=1, max_value=10, value=4, step=1, key="sb_max_trades_day")
    max_consec_losses = st.sidebar.number_input("Lock a strategy after N consecutive losses (per day)", min_value=1, max_value=5, value=2, step=1, key="sb_max_consec_losses")

    pause_refresh = st.sidebar.checkbox("Pause auto-refresh (use for long backtests)", value=False, key="sb_pause_refresh",
                                        help="Stops the refresh timer completely. Backtests are resumable and survive refreshes, but pausing makes long runs finish fastest.")
    smart_refresh = st.sidebar.checkbox("Smart refresh near candle close (faster signals)", value=True, key="sb_smart_refresh",
                                        help="Refreshes every 5 s for about 45 s after each candle closes (when a new signal can appear) and at your normal rate otherwise; slows to 30 s outside market hours.")

else:
    name = "Nifty 50"
    tf = "5m"
    refresh = 15
    swing_n = 4
    swing_int_n = 2
    view = 100
    show_macd = False
    show_all_levels = False
    scan_tfs = []
    paper_all_tf = False
    require_mtf = False
    min_rr = 2.0
    vix_regime_setting = "Auto / Normal (13 - 18)"
    orb_volume_mult = 1.5
    paper_enabled = True
    paper_slippage = 1.0
    paper_cost = 2.0
    profile_name = "Active (more setups)"
    prof = dict(PROFILES[profile_name])
    min_quality, floor_quality, daily_target = prof["min_quality"], prof["floor_quality"], prof["daily_target"]
    open_block_min = 15
    last_entry_time = "14:45"
    ALL_SETUPS = ["OB_RETEST", "FVG_RETEST", "PULLBACK_RETEST", "SWEEP_RECLAIM", "EMA_RETEST", "ORB_RETEST", "CONTINUATION_BREAK", "MOMENTUM_CONTINUATION"]
    allowed_setups = list(ALL_SETUPS)
    entry_mode = "TRIGGER_BREAK (cross the setup trigger)"
    lab_setups = []
    target_style = "STANDARD"
    use_learned = False
    smart_refresh = False
    pause_refresh = False
    fail_exit_candles = 2
    max_daily_loss_r = 2.0
    max_trades_day = 4
    max_consec_losses = 2

# ---------------- Engine configuration (read by analyse / backtest / paper trader) ----------------
CFG = dict(
    min_quality=float(min_quality), scalp_quality_offset=0.5, min_rr=float(min_rr),
    min_t1_rr=(0.8 if str(target_style).split(" ")[0].upper() == "QUICK" else 1.5),
    open_block_min=int(open_block_min), last_entry=str(last_entry_time),
    swing_min_risk_atr=0.8, swing_max_risk_atr=float(prof["swing_max_risk_atr"]), scalp_min_risk_atr=0.6, scalp_max_risk_atr=float(prof["scalp_max_risk_atr"]),
    fail_exit_candles=int(fail_exit_candles), max_daily_loss_r=float(max_daily_loss_r),
    allowed_setups=list(allowed_setups), entry_mode=str(entry_mode), trigger_break_candles=3, stop_break_candles=3, limit_retest_candles=3,
    lab_setups=list(lab_setups), strict_confirm=bool(prof.get("strict_confirm", False)), target_style=str(target_style).split(" ")[0].upper(), learned_rules=[],
    stop_buffer_atr=0.35, sweep_lookback=5, zone_touch_lookback=6, zone_max_age=100,
    continuation_base_bars=6, continuation_max_base_atr=3.2, continuation_max_extension_atr=1.15,
    continuation_arm_distance_atr=0.45, continuation_room_r=0.45,
    momentum_lookback=6, momentum_min_move_atr=0.75, momentum_arm_distance_atr=0.35,
    momentum_max_extension_atr=1.65, momentum_min_body=0.30, momentum_min_close_loc=0.62,
    zone_max_entry_dist_atr=float(prof["zone_max_entry_dist_atr"]), fvg_min_atr=0.25, swing_room_r=float(prof["swing_room_r"]), scalp_room_r=float(prof["scalp_room_r"]),
    orb_volume_mult=float(orb_volume_mult), orb_min_score=6.0,
    vix_regime="LOW" if "Low" in str(vix_regime_setting) else "HIGH" if "High" in str(vix_regime_setting) else "NORMAL",
    max_trades_day=int(max_trades_day), max_consec_losses=int(max_consec_losses), oi_orb_support=None,
    daily_target=int(daily_target), floor_quality=float(floor_quality), relax_after="11:00", relax_step=1.0,
    trades_today=0, require_hold=False,
)


# ==============================================================================
# DATA INGESTION & VALIDATION (FYERS API v3)
# ==============================================================================
class FyersHistoryGuard:
    """Shared per-process request pacing and temporary cooldown after FYERS throttling."""
    def __init__(self):
        self.lock = threading.RLock()
        self.last_request = 0.0
        self.cooldown_until = 0.0
        self.request_times = []

    def before_request(self):
        with self.lock:
            now = time.time()
            if now < self.cooldown_until:
                wait = int(self.cooldown_until - now) + 1
                raise ValueError(f"FYERS history is in a safety cooldown after rate limiting. Retry in about {wait} seconds; live WebSocket monitoring can continue meanwhile.")
            self.request_times = [t for t in self.request_times if now - t < 60]
            if len(self.request_times) >= 42:
                wait = int(60 - (now - self.request_times[0])) + 1
                raise ValueError(f"Local FYERS history safety limit reached (42 requests/minute). Retry in about {wait} seconds.")
            # Small spacing avoids bursts when several timeframes refresh together.
            delay = 1.25 - (now - self.last_request)
            if delay > 0:
                time.sleep(delay)
                now = time.time()
            self.last_request = now
            self.request_times.append(now)

    def rate_limited(self):
        with self.lock:
            self.cooldown_until = max(self.cooldown_until, time.time() + 60)


@st.cache_resource(show_spinner=False)
def get_fyers_history_guard():
    return FyersHistoryGuard()


@st.cache_data(ttl=30)
def load(sym, interval, period):
    """Fetch historical OHLCV candles through the FYERS API v3."""
    try:
        client_id = st.secrets.get("FYERS_APP_ID", "").strip()
        access_token = st.secrets.get("FYERS_ACCESS_TOKEN", "").strip()
    except Exception:
        client_id, access_token = "", ""

    if not client_id or not access_token:
        raise ValueError(
            "FYERS credentials missing. Add FYERS_APP_ID and FYERS_ACCESS_TOKEN "
            "to .streamlit/secrets.toml. FYERS_APP_ID is the App ID/Client ID; "
            "FYERS_ACCESS_TOKEN is the generated access token."
        )

    fyers = fyersModel.FyersModel(
        client_id=client_id,
        token=access_token,
        is_async=False,
        log_path="",
    )

    days = {"5d": 5, "1mo": 30, "3mo": 90, "1y": 365}.get(period, 5)
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    start_date = today - timedelta(days=days)
    request = {
        "symbol": str(sym),
        "resolution": FYERS_RESOLUTIONS[interval],
        "date_format": "1",
        "range_from": start_date.strftime("%Y-%m-%d"),
        "range_to": today.strftime("%Y-%m-%d"),
        "cont_flag": "1",
    }
    _history_guard = get_fyers_history_guard()
    _history_guard.before_request()
    response = fyers.history(data=request)
    if not isinstance(response, dict) or response.get("s") != "ok":
        message = response.get("message", str(response)) if isinstance(response, dict) else str(response)
        if "limit" in str(message).lower() or "request/minute" in str(message).lower():
            _history_guard.rate_limited()
        raise ValueError(f"FYERS history request failed for {sym} ({interval}): {message}")

    candles = response.get("candles", [])
    if not candles:
        raise ValueError(
            f"FYERS returned no candles for {sym} ({interval}). Check the symbol, "
            "market hours, access token, and API permissions."
        )

    df = pd.DataFrame(candles, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.set_index("Date").sort_index()
    required = ["Open", "High", "Low", "Close", "Volume"]
    df = df[required].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Reject invalid OHLC rows before calculating indicators
    bad = (df["High"] < df[["Open", "Close", "Low"]].max(axis=1)) | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
    df = df.loc[~bad]
    if df.empty:
        raise ValueError("FYERS returned no valid OHLC candles after validation.")

    # Completed candle filter: exclude forming/unfinished candle to prevent flickering
    now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    if interval == "1d":
        df = df.loc[df.index.date < now.date()]
    else:
        bar_minutes = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60}[interval]
        if len(df) and df.index[-1] + timedelta(minutes=bar_minutes) > now:
            df = df.iloc[:-1]
    if len(df) < 60:
        raise ValueError(f"Only {len(df)} completed candles are available for {sym} ({interval}); wait for more data or choose a shorter history/timeframe.")
    return df


def _clean_candles(candles, interval):
    """Shared candle cleaning used by the extended-history loader (same rules as load())."""
    df = pd.DataFrame(candles, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.set_index("Date").sort_index()
    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    bad = (df["High"] < df[["Open", "Close", "Low"]].max(axis=1)) | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
    df = df.loc[~bad]
    now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    if interval == "1d":
        df = df.loc[df.index.date < now.date()]
    else:
        bar_minutes = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60}[interval]
        if len(df) and df.index[-1] + timedelta(minutes=bar_minutes) > now:
            df = df.iloc[:-1]
    return df


@st.cache_data(ttl=600)
def load_history_days(sym, interval, days):
    """Extended FYERS history for backtesting only (fetched in chunks; runs only when you press the button).
    Uses the same FYERS credentials as load(); nothing is logged or displayed."""
    try:
        client_id = st.secrets.get("FYERS_APP_ID", "").strip()
        access_token = st.secrets.get("FYERS_ACCESS_TOKEN", "").strip()
    except Exception:
        client_id, access_token = "", ""
    if not client_id or not access_token:
        raise ValueError("FYERS credentials missing (FYERS_APP_ID / FYERS_ACCESS_TOKEN in .streamlit/secrets.toml).")
    fyers = fyersModel.FyersModel(client_id=client_id, token=access_token, is_async=False, log_path="")
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    chunk = 300 if interval == "1d" else 60
    end = today
    start_all = today - timedelta(days=int(days))
    frames = []
    while end > start_all:
        start = max(start_all, end - timedelta(days=chunk))
        request = {"symbol": str(sym), "resolution": FYERS_RESOLUTIONS[interval], "date_format": "1",
                   "range_from": start.strftime("%Y-%m-%d"), "range_to": end.strftime("%Y-%m-%d"), "cont_flag": "1"}
        response = fyers.history(data=request)
        if isinstance(response, dict) and response.get("s") == "ok" and response.get("candles"):
            frames.append(pd.DataFrame(response["candles"], columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]))
        end = start - timedelta(days=1)
    if not frames:
        raise ValueError(f"FYERS returned no candles for {sym} ({interval}) in the requested range.")
    df = _clean_candles(pd.concat(frames).drop_duplicates("timestamp").values.tolist(), interval)
    if len(df) < 300:
        raise ValueError(f"Only {len(df)} candles returned - need at least 300 for a meaningful backtest.")
    return df



# ==============================================================================
# TECHNICAL INDICATORS & PRICE ACTION METRICS
# ==============================================================================
def indicators(df):
    """Add technical indicators, volume metrics, and candle psychology attributes."""
    df = df.copy()

    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    o = df["Open"]
    v = df["Volume"].fillna(0)

    # Moving averages
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    df["EMA200"] = c.ewm(span=200, adjust=False).mean()

    # Volume moving average
    df["VOL_MA20"] = v.rolling(20, min_periods=1).mean()
    df["VolRatio"] = v / v.rolling(20, min_periods=5).mean().shift(1).replace(0, np.nan)

    # RSI (Wilder-style smoothing)
    d = c.diff()
    gain = d.clip(lower=0)
    loss = -d.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain.div(avg_loss.replace(0, np.nan))
    df["RSI"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100
    df.loc[(avg_loss == 0) & (avg_gain == 0), "RSI"] = 50

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["SIG"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["HIST"] = df["MACD"] - df["SIG"]

    # ATR (Wilder)
    prev_close = c.shift(1)
    true_range = pd.concat(
        [(h - l), (h - prev_close).abs(), (l - prev_close).abs()], axis=1
    ).max(axis=1)
    df["ATR"] = true_range.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    # Session VWAP (resets each calendar day)
    typical_price = (h + l + c) / 3
    session = pd.Index(df.index.date)
    cum_pv = (typical_price * v).groupby(session).cumsum()
    cum_volume = v.groupby(session).cumsum().replace(0, np.nan)
    df["VWAP"] = cum_pv / cum_volume
    # Equal-weight session mean of typical price: fallback alignment reference when the feed has no volume (index data)
    df["VWAP_EQ"] = typical_price.groupby(session).cumsum() / (typical_price.groupby(session).cumcount() + 1)

    # Candle psychology attributes
    candle_range = (h - l).clip(lower=1e-9)
    body = (c - o).abs()
    df["CandleRange"] = candle_range
    df["BodyRatio"] = body / candle_range
    df["CloseLocation"] = (c - l) / candle_range
    df["UpperWick"] = h - df[["Open", "Close"]].max(axis=1)
    df["LowerWick"] = df[["Open", "Close"]].min(axis=1) - l
    df["BuyerControlPct"] = ((c - l) / candle_range * 100).clip(0, 100)

    return df


# ==============================================================================
# ADVANCED MARKET STRUCTURE ENGINE (INTERNAL & EXTERNAL STRUCTURE)
# ==============================================================================
def extract_swings(df, n):
    """
    Identifies swing highs and lows with an n-bar confirmation delay (no look-ahead bias).
    Also classifies swings into Higher Highs (HH), Higher Lows (HL), Lower Highs (LH), Lower Lows (LL).
    """
    H, L, C = df.High.values, df.Low.values, df.Close.values
    hi = df.High.rolling(2 * n + 1, center=True).max().values
    lo = df.Low.rolling(2 * n + 1, center=True).min().values
    is_sh, is_sl = (H == hi), (L == lo)

    events = []
    trend = 0  # 1 = Bullish, -1 = Bearish
    last_h = None  # (index, price, label)
    last_l = None  # (index, price, label)
    swing_points = []  # list of dicts: {idx, type: 'SH'/'SL', label: 'HH'/'LH'/'HL'/'LL', price}

    prev_sh_price = None
    prev_sl_price = None

    for i in range(len(df)):
        j = i - n  # Swing confirmed n bars later
        if j >= 0:
            if is_sh[j]:
                sh_price = H[j]
                label = "HH" if (prev_sh_price is None or sh_price > prev_sh_price) else "LH"
                prev_sh_price = sh_price
                last_h = (j, sh_price, label)
                swing_points.append({"idx": j, "type": "SH", "label": label, "price": sh_price, "bar_time": df.index[j]})
            if is_sl[j]:
                sl_price = L[j]
                label = "HL" if (prev_sl_price is None or sl_price > prev_sl_price) else "LL"
                prev_sl_price = sl_price
                last_l = (j, sl_price, label)
                swing_points.append({"idx": j, "type": "SL", "label": label, "price": sl_price, "bar_time": df.index[j]})

        # Structure break confirmation (Close beyond confirmed swing)
        if last_h and C[i] > last_h[1]:
            kind = "BOS" if trend >= 0 else "CHoCH"
            events.append({
                "s": last_h[0], "b": i, "lvl": last_h[1], "dir": 1,
                "kind": kind, "label": f"Bullish {kind}",
                "swing_label": last_h[2], "break_bar_time": df.index[i]
            })
            trend = 1
            last_h = None
        elif last_l and C[i] < last_l[1]:
            kind = "BOS" if trend <= 0 else "CHoCH"
            events.append({
                "s": last_l[0], "b": i, "lvl": last_l[1], "dir": -1,
                "kind": kind, "label": f"Bearish {kind}",
                "swing_label": last_l[2], "break_bar_time": df.index[i]
            })
            trend = -1
            last_l = None

    sh_indices = [p["idx"] for p in swing_points if p["type"] == "SH"]
    sl_indices = [p["idx"] for p in swing_points if p["type"] == "SL"]
    return sh_indices, sl_indices, events, trend, swing_points


def structure(df, n_ext=4, n_int=2):
    """
    Computes both External (Major) and Internal (Minor) market structure.
    """
    sh_ext, sl_ext, events_ext, trend_ext, swings_ext = extract_swings(df, n_ext)
    sh_int, sl_int, events_int, trend_int, swings_int = extract_swings(df, n_int)

    return {
        "sh_ext": sh_ext, "sl_ext": sl_ext, "events_ext": events_ext, "trend_ext": trend_ext, "swings_ext": swings_ext,
        "sh_int": sh_int, "sl_int": sl_int, "events_int": events_int, "trend_int": trend_int, "swings_int": swings_int,
        "sh": sh_ext, "sl": sl_ext, "events": events_ext, "trend": trend_ext
    }


# ==============================================================================
# ADVANCED ORDER BLOCK ENGINE
# ==============================================================================
def find_obs(df, events, atr_val=None):
    """
    Detects Bullish and Bearish Order Blocks with quality assessment:
    - Displacement strength (impulse magnitude relative to ATR)
    - Candle body strength
    - Volume expansion confirmation
    - Freshness, mitigation and invalidation tracking
    """
    O, C, H, L, V = df.Open.values, df.Close.values, df.High.values, df.Low.values, df.Volume.values
    vol_ma = df["VOL_MA20"].values if "VOL_MA20" in df else np.zeros(len(df))
    obs = []
    atr = float(atr_val) if atr_val and np.isfinite(atr_val) else 10.0

    for e in events:
        s, b, d = e["s"], e["b"], e["dir"]
        idx = [k for k in range(s, b) if (C[k] < O[k] if d == 1 else C[k] > O[k])]
        if not idx:
            continue
        k = idx[-1]

        ob_top = float(H[k])
        ob_bot = float(L[k])
        ob_candle_range = max(ob_top - ob_bot, 1e-9)
        ob_body = abs(float(C[k] - O[k]))
        body_ratio = ob_body / ob_candle_range

        displacement_points = abs(float(C[b] - C[k]))
        displacement_ratio = displacement_points / max(atr, 1e-9)

        disp_vol = V[k + 1: b + 1]
        vol_avg = vol_ma[b] if vol_ma[b] > 0 else 1.0
        max_vol_disp = np.max(disp_vol) if len(disp_vol) else 0.0
        volume_confirmed = bool(max_vol_disp >= 1.2 * vol_avg) if vol_avg > 0 else False

        later_c = C[b + 1:]
        later_h = H[b + 1:]
        later_l = L[b + 1:]

        invalidated = False
        mitigated = False
        tested_count = 0

        if len(later_c):
            if d == 1:
                invalidated = bool((later_c < ob_bot).any())
                taps = (later_l <= ob_top) & (later_h >= ob_bot)
                tested_count = int(np.sum(taps))
                mitigated = bool(tested_count > 0)
            else:
                invalidated = bool((later_c > ob_top).any())
                taps = (later_h >= ob_bot) & (later_l <= ob_top)
                tested_count = int(np.sum(taps))
                mitigated = bool(tested_count > 0)

        quality_score = 1
        if displacement_ratio >= 1.5:
            quality_score += 1
        if displacement_ratio >= 2.5:
            quality_score += 1
        if body_ratio >= 0.50:
            quality_score += 1
        if volume_confirmed:
            quality_score += 1
        if e.get("kind") == "BOS":
            quality_score += 1

        strength = "STRONG" if quality_score >= 4 else "MODERATE" if quality_score >= 3 else "WEAK"

        obs.append({
            "i": k,
            "top": ob_top,
            "bot": ob_bot,
            "dir": d,
            "type": "Bullish OB" if d == 1 else "Bearish OB",
            "bar_time": df.index[k],
            "break_time": df.index[b],
            "kind": e.get("kind", "BOS"),
            "displacement_ratio": displacement_ratio,
            "body_ratio": body_ratio,
            "volume_confirmed": volume_confirmed,
            "strength": strength,
            "quality_score": min(5, quality_score),
            "fresh": not mitigated and not invalidated,
            "mitigated": mitigated and not invalidated,
            "invalidated": invalidated,
            "tested_count": tested_count,
            "b": b,
            "valid": bool(quality_score >= 3 or displacement_ratio >= 1.0)
        })

    return obs


# ==============================================================================
# ADVANCED FAIR VALUE GAP (FVG) ENGINE
# ==============================================================================
def find_fvgs(df, atr_val=None):
    """
    Detects Bullish and Bearish Fair Value Gaps in O(N) time with status tracking:
    - Fresh (untouched)
    - Partially filled
    - Fully mitigated
    - Invalidated
    - Displacement & gap size relative to ATR
    """
    H = df.High.to_numpy(dtype=float)
    L = df.Low.to_numpy(dtype=float)
    C = df.Close.to_numpy(dtype=float)
    O = df.Open.to_numpy(dtype=float)
    n = len(df)
    if n < 3:
        return []

    atr = float(atr_val) if atr_val and np.isfinite(atr_val) else 10.0
    suffix_min_low = np.minimum.accumulate(L[::-1])[::-1]
    suffix_max_high = np.maximum.accumulate(H[::-1])[::-1]
    out = []

    for i in range(2, n):
        gap = None
        if L[i] > H[i - 2]:
            gap = dict(i=i - 1, top=float(L[i]), bot=float(H[i - 2]), dir=1, type="Bullish FVG")
        elif H[i] < L[i - 2]:
            gap = dict(i=i - 1, top=float(L[i - 2]), bot=float(H[i]), dir=-1, type="Bearish FVG")

        if gap is None:
            continue

        gap_points = gap["top"] - gap["bot"]
        gap["gap_points"] = gap_points
        gap["gap_atr_ratio"] = gap_points / max(atr, 1e-9)
        gap["bar_time"] = df.index[gap["i"]]
        _mid = gap["i"]
        _mid_rng = max(H[_mid] - L[_mid], 1e-9)
        gap["disp_ratio"] = float(_mid_rng / max(atr, 1e-9))
        gap["mid_body_ratio"] = float(abs(C[_mid] - O[_mid]) / _mid_rng)

        later_start = i + 1
        if later_start < n:
            later_closes = C[later_start:]
            if gap["dir"] == 1:
                gap["mitigated"] = bool(suffix_min_low[later_start] <= gap["top"])
                gap["filled"] = bool(suffix_min_low[later_start] <= gap["bot"])
                gap["invalidated"] = bool((later_closes < gap["bot"]).any())
            else:
                gap["mitigated"] = bool(suffix_max_high[later_start] >= gap["bot"])
                gap["filled"] = bool(suffix_max_high[later_start] >= gap["top"])
                gap["invalidated"] = bool((later_closes > gap["top"]).any())

            gap["fresh"] = not gap["mitigated"] and not gap["invalidated"]
            gap["partially_filled"] = gap["mitigated"] and not gap["filled"] and not gap["invalidated"]
        else:
            gap["filled"] = gap["mitigated"] = gap["invalidated"] = False
            gap["fresh"] = True
            gap["partially_filled"] = False

        out.append(gap)

    return out


# ==============================================================================
# LIQUIDITY INTELLIGENCE (EQH, EQL, BSL, SSL, SWEEPS & STOP HUNTS)
# ==============================================================================
def detect_liquidity(df, sh_indices, sl_indices, atr_val=None):
    """
    Identifies liquidity pools:
    - Equal Highs (EQH) / Double & Triple Tops (Buy-side liquidity BSL)
    - Equal Lows (EQL) / Double & Triple Bottoms (Sell-side liquidity SSL)
    - Major session & daily liquidity levels
    - Confirmed liquidity sweeps & reclaim events
    """
    atr = float(atr_val) if atr_val and np.isfinite(atr_val) else 10.0
    eq_tol = max(0.18 * atr, 1.0)

    eq_highs = []
    eq_lows = []

    # Detect Equal Highs
    for a_idx in range(len(sh_indices)):
        for b_idx in range(a_idx + 1, min(a_idx + 6, len(sh_indices))):
            i1, i2 = sh_indices[a_idx], sh_indices[b_idx]
            h1, h2 = float(df.High.iloc[i1]), float(df.High.iloc[i2])
            if abs(h1 - h2) <= eq_tol:
                eq_highs.append({
                    "price": (h1 + h2) / 2.0, "i1": i1, "i2": i2,
                    "time1": df.index[i1], "time2": df.index[i2],
                    "type": "EQH (Buy-Side Liquidity Pool)"
                })

    # Detect Equal Lows
    for a_idx in range(len(sl_indices)):
        for b_idx in range(a_idx + 1, min(a_idx + 6, len(sl_indices))):
            i1, i2 = sl_indices[a_idx], sl_indices[b_idx]
            l1, l2 = float(df.Low.iloc[i1]), float(df.Low.iloc[i2])
            if abs(l1 - l2) <= eq_tol:
                eq_lows.append({
                    "price": (l1 + l2) / 2.0, "i1": i1, "i2": i2,
                    "time1": df.index[i1], "time2": df.index[i2],
                    "type": "EQL (Sell-Side Liquidity Pool)"
                })

    last_candle = df.iloc[-1]
    prev_candle = df.iloc[-2]

    confirmed_sh_prices = [float(df.High.iloc[k]) for k in sh_indices if k < len(df) - 2]
    confirmed_sl_prices = [float(df.Low.iloc[k]) for k in sl_indices if k < len(df) - 2]

    bullish_sweeps = []
    bearish_sweeps = []
    sweep_buffer = max(0.04 * atr, 0.5)

    for check_bar in [prev_candle, last_candle]:
        b_high = float(check_bar.High)
        b_low = float(check_bar.Low)
        b_close = float(check_bar.Close)

        for shp in confirmed_sh_prices[-5:]:
            if b_high > (shp + sweep_buffer) and b_close < shp:
                bearish_sweeps.append({"level": shp, "wick": b_high, "type": "Buy-Side Liquidity Sweep (Bearish Rejection)"})

        for slp in confirmed_sl_prices[-5:]:
            if b_low < (slp - sweep_buffer) and b_close > slp:
                bullish_sweeps.append({"level": slp, "wick": b_low, "type": "Sell-Side Liquidity Sweep (Bullish Reclaim)"})

    return {
        "eq_highs": eq_highs,
        "eq_lows": eq_lows,
        "bullish_sweeps": bullish_sweeps,
        "bearish_sweeps": bearish_sweeps,
        "has_bullish_sweep": len(bullish_sweeps) > 0,
        "has_bearish_sweep": len(bearish_sweeps) > 0
    }


# ==============================================================================
# CANDLE PSYCHOLOGY & PRICE ACTION PATTERNS
# ==============================================================================
def candle_patterns(df):
    """
    Candle psychology engine (supports a trade decision - never generates an entry on its own):
    - Bullish / Bearish Engulfing (body engulfs previous body)
    - Hammer / Shooting Star / Pin Bar, wick rejection
    - Strong displacement (marubozu-like) and momentum candles (range vs ATR)
    - Indecision (doji / spinning top)
    - Three-candle consecutive buyer / seller sequences
    Returns a list of (pattern name, direction) with direction +1 / -1 / 0.
    """
    if len(df) < 4:
        return []

    c1, c2, c3 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    o1, h1, l1, cl1 = float(c1.Open), float(c1.High), float(c1.Low), float(c1.Close)
    o2, cl2 = float(c2.Open), float(c2.Close)
    o3, cl3 = float(c3.Open), float(c3.Close)

    rng1 = max(h1 - l1, 1e-9)
    body1 = abs(cl1 - o1)
    body2 = abs(cl2 - o2)
    body_ratio1 = body1 / rng1
    close_pos1 = (cl1 - l1) / rng1
    lower_wick1 = min(o1, cl1) - l1
    upper_wick1 = h1 - max(o1, cl1)
    atr = float(df.ATR.iloc[-1]) if "ATR" in df and pd.notna(df.ATR.iloc[-1]) else np.nan

    out = []

    if body_ratio1 <= 0.12:
        out.append(("Doji / Indecision", 0))
    elif body_ratio1 <= 0.30 and lower_wick1 >= 0.30 * rng1 and upper_wick1 >= 0.30 * rng1:
        out.append(("Spinning Top / Indecision", 0))

    if lower_wick1 >= 2.0 * body1 and upper_wick1 <= 0.25 * rng1 and close_pos1 >= 0.60:
        out.append(("Hammer / Bullish Pin Bar", 1))
    elif lower_wick1 >= 0.55 * rng1 and close_pos1 >= 0.55:
        out.append(("Bullish Wick Rejection", 1))

    if upper_wick1 >= 2.0 * body1 and lower_wick1 <= 0.25 * rng1 and close_pos1 <= 0.40:
        out.append(("Shooting Star / Bearish Pin Bar", -1))
    elif upper_wick1 >= 0.55 * rng1 and close_pos1 <= 0.45:
        out.append(("Bearish Wick Rejection", -1))

    if cl2 < o2 and cl1 > o1 and cl1 >= o2 and o1 <= cl2 and body1 > body2:
        out.append(("Bullish Engulfing", 1))
    if cl2 > o2 and cl1 < o1 and cl1 <= o2 and o1 >= cl2 and body1 > body2:
        out.append(("Bearish Engulfing", -1))

    if cl1 > o1 and body_ratio1 >= 0.70 and close_pos1 >= 0.80:
        out.append(("Bullish Displacement (Strong Buyer Control)", 1))
    elif cl1 < o1 and body_ratio1 >= 0.70 and close_pos1 <= 0.20:
        out.append(("Bearish Displacement (Strong Seller Control)", -1))

    if np.isfinite(atr) and atr > 0 and rng1 >= 1.2 * atr and body_ratio1 >= 0.60:
        out.append(("Bullish Momentum Candle" if cl1 > o1 else "Bearish Momentum Candle", 1 if cl1 > o1 else -1))

    if cl1 > o1 and cl2 > o2 and cl3 > o3:
        out.append(("Three Consecutive Bullish Candles", 1))
    elif cl1 < o1 and cl2 < o2 and cl3 < o3:
        out.append(("Three Consecutive Bearish Candles", -1))

    return out


# ==============================================================================
# OPTIONS & OPEN-INTEREST INTELLIGENCE (FYERS API)
# ==============================================================================
@st.cache_data(ttl=30, show_spinner=False)
def load_option_chain(sym, strikecount=12, expiry_timestamp=""):
    """Fetch FYERS option chain with full strike details and Greeks."""
    try:
        client_id = st.secrets.get("FYERS_APP_ID", "").strip()
        access_token = st.secrets.get("FYERS_ACCESS_TOKEN", "").strip()
        if not client_id or not access_token:
            return None
        fyers = fyersModel.FyersModel(client_id=client_id, token=access_token, is_async=False, log_path="")
        request = {
            "symbol": str(sym),
            "strikecount": int(strikecount),
            "timestamp": str(expiry_timestamp or ""),
            "greeks": "1"
        }
        response = fyers.optionchain(data=request)
        if isinstance(response, dict) and response.get("s") == "ok":
            return response.get("data", {})
    except Exception:
        pass
    return None


def analyze_option_chain(chain_data, underlying_price):
    """
    Calculates key Open Interest intelligence:
    - Put-Call Ratio (PCR)
    - Max Pain Strike
    - Major Call OI Strike (Resistance)
    - Major Put OI Strike (Support)
    """
    if not chain_data or "optionsChain" not in chain_data:
        return {
            "available": False,
            "pcr": np.nan, "pcr_bias": "Data unavailable",
            "total_call_oi": 0, "total_put_oi": 0,
            "max_call_oi_strike": np.nan, "max_put_oi_strike": np.nan,
            "max_pain": np.nan
        }

    options = chain_data.get("optionsChain", [])
    call_oi_map = {}
    put_oi_map = {}
    strikes = set()

    for item in options:
        opt_type = str(item.get("option_type", "")).upper()
        strike = float(item.get("strike_price") or 0)
        oi = float(item.get("oi") or 0)
        if strike <= 0:
            continue
        strikes.add(strike)
        if opt_type == "CE":
            call_oi_map[strike] = call_oi_map.get(strike, 0) + oi
        elif opt_type == "PE":
            put_oi_map[strike] = put_oi_map.get(strike, 0) + oi

    total_call_oi = sum(call_oi_map.values())
    total_put_oi = sum(put_oi_map.values())
    pcr = (total_put_oi / total_call_oi) if total_call_oi > 0 else np.nan

    if np.isnan(pcr):
        pcr_bias = "Unavailable"
    elif pcr > 1.25:
        pcr_bias = f"Bullish (PCR {pcr:.2f} > 1.25)"
    elif pcr < 0.75:
        pcr_bias = f"Bearish (PCR {pcr:.2f} < 0.75)"
    else:
        pcr_bias = f"Neutral / Balanced (PCR {pcr:.2f})"

    max_call_strike = max(call_oi_map, key=call_oi_map.get) if call_oi_map else np.nan
    max_put_strike = max(put_oi_map, key=put_oi_map.get) if put_oi_map else np.nan

    sorted_strikes = sorted(strikes)
    min_loss = float("inf")
    max_pain = np.nan
    for s_test in sorted_strikes:
        total_payout = 0.0
        for s_c, oi_c in call_oi_map.items():
            if s_test > s_c:
                total_payout += (s_test - s_c) * oi_c
        for s_p, oi_p in put_oi_map.items():
            if s_test < s_p:
                total_payout += (s_p - s_test) * oi_p
        if total_payout < min_loss:
            min_loss = total_payout
            max_pain = s_test

    return {
        "available": True,
        "pcr": pcr,
        "pcr_bias": pcr_bias,
        "total_call_oi": total_call_oi,
        "total_put_oi": total_put_oi,
        "max_call_oi_strike": max_call_strike,
        "max_put_oi_strike": max_put_strike,
        "max_pain": max_pain,
        "call_oi_map": call_oi_map,
        "put_oi_map": put_oi_map
    }


def select_option_contract(chain_data, option_type, underlying_price):
    """Selects the best near-ATM contract shortlist based on Delta, spread %, and active OI."""
    if not chain_data or "optionsChain" not in chain_data:
        return None

    candidates = []
    for item in chain_data.get("optionsChain", []):
        if str(item.get("option_type", "")).upper() != option_type:
            continue
        bid, ask, ltp = (float(item.get(k) or 0) for k in ("bid", "ask", "ltp"))
        volume, oi = float(item.get("volume") or 0), float(item.get("oi") or 0)
        strike = float(item.get("strike_price") or 0)

        if bid <= 0 or ask < bid or ltp <= 0 or volume <= 0 or oi <= 0 or strike <= 0:
            continue

        mid = (bid + ask) / 2
        spread_pct = ((ask - bid) / mid * 100) if mid > 0 else float("inf")
        if spread_pct > 3.5:
            continue

        greeks = item.get("greeks") or {}
        delta = greeks.get("delta")
        delta_distance = abs(abs(float(delta)) - 0.50) if delta is not None else 0.25
        moneyness_distance = abs(strike - float(underlying_price)) / max(float(underlying_price), 1)

        rank = delta_distance * 3.0 + spread_pct * 0.20 + moneyness_distance * 10.0 - np.log1p(volume) * 0.01
        candidates.append((rank, item, spread_pct))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    rank, selected, spread_pct = candidates[0]
    return {"contract": selected, "spread_pct": spread_pct, "rank": rank}


# ==============================================================================
# OPTIONS OI HISTORY (timestamped snapshots -> OI change & buildup classification)
# ==============================================================================
OI_HISTORY_PATH = Path("kishor_oi_history.csv")


def record_oi_snapshot(symbol_name, expiry_key, summary, price, min_gap_seconds=170):
    """Append a timestamped per-strike OI snapshot (throttled; survives dashboard refreshes and restarts)."""
    try:
        if not summary or not summary.get("available") or not summary.get("call_oi_map"):
            return False
        now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        if OI_HISTORY_PATH.exists():
            old = pd.read_csv(OI_HISTORY_PATH)
            same = old[(old["symbol"] == symbol_name) & (old["expiry"].astype(str) == str(expiry_key))]
            if len(same) and (now - pd.to_datetime(same["timestamp"].iloc[-1])).total_seconds() < min_gap_seconds:
                return False
        row = {"timestamp": now.strftime("%Y-%m-%d %H:%M:%S"), "symbol": symbol_name, "expiry": str(expiry_key),
               "price": float(price), "call_oi_json": json.dumps({str(k): float(v) for k, v in summary["call_oi_map"].items()}),
               "put_oi_json": json.dumps({str(k): float(v) for k, v in summary["put_oi_map"].items()})}
        pd.DataFrame([row]).to_csv(OI_HISTORY_PATH, mode="a", header=not OI_HISTORY_PATH.exists(), index=False)
        return True
    except Exception:
        return False


def oi_change_summary(symbol_name, expiry_key, current_summary, current_price, lookback_min=15):
    """OI change on strikes present in BOTH snapshots, with price change over the same interval.
    Buildup labels use the index-option OI proxy (call+put OI), NOT futures OI."""
    out = {"available": False, "note": "Data unavailable - OI history is still building (needs >= 2 snapshots a few minutes apart in the same session).",
           "orb_support": {1: None, -1: None}}
    try:
        if not OI_HISTORY_PATH.exists() or not current_summary or not current_summary.get("call_oi_map"):
            return out
        now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        h = pd.read_csv(OI_HISTORY_PATH)
        h = h[(h["symbol"] == symbol_name) & (h["expiry"].astype(str) == str(expiry_key))].copy()
        h["ts"] = pd.to_datetime(h["timestamp"], errors="coerce")
        h = h[h["ts"].dt.date == now.date()]
        h = h[(now - h["ts"]).dt.total_seconds() >= 5 * 60]
        if h.empty:
            return out
        target = now - pd.Timedelta(minutes=lookback_min)
        base = h.iloc[(h["ts"] - target).abs().argsort().iloc[0]]
        old_c, old_p = json.loads(base["call_oi_json"]), json.loads(base["put_oi_json"])
        cur_c = {str(k): float(v) for k, v in current_summary["call_oi_map"].items()}
        cur_p = {str(k): float(v) for k, v in current_summary["put_oi_map"].items()}
        common_c, common_p = sorted(set(old_c) & set(cur_c)), sorted(set(old_p) & set(cur_p))
        if not common_c or not common_p:
            return out
        call_chg = sum(cur_c[k] - float(old_c[k]) for k in common_c)
        put_chg = sum(cur_p[k] - float(old_p[k]) for k in common_p)
        old_total = sum(float(old_c[k]) for k in common_c) + sum(float(old_p[k]) for k in common_p)
        total_chg = call_chg + put_chg
        pct = 100.0 * total_chg / old_total if old_total > 0 else 0.0
        mins = (now - base["ts"]).total_seconds() / 60.0
        price_chg = float(current_price) - float(base["price"])
        price_pct = 100.0 * price_chg / float(base["price"]) if float(base["price"]) else 0.0
        if abs(pct) < 0.5 or abs(price_pct) < 0.03:
            label = "No significant OI / price change"
        elif price_chg > 0 and total_chg > 0:
            label = "Long buildup (price up, OI up)"
        elif price_chg < 0 and total_chg > 0:
            label = "Short buildup (price down, OI up)"
        elif price_chg < 0 and total_chg < 0:
            label = "Long unwinding (price down, OI down)"
        else:
            label = "Short covering (price up, OI down)"
        old_pcr = sum(float(old_p[k]) for k in common_p) / max(sum(float(old_c[k]) for k in common_c), 1.0)
        new_pcr = sum(cur_p[k] for k in common_p) / max(sum(cur_c[k] for k in common_c), 1.0)
        out.update(available=True, note="", minutes=float(mins), call_change=float(call_chg), put_change=float(put_chg),
                   total_change_pct=float(pct), price_change=float(price_chg), pcr_change=float(new_pcr - old_pcr),
                   buildup=label, base_time=str(base["ts"]), strikes_compared=int(min(len(common_c), len(common_p))))
        out["orb_support"] = {1: bool(call_chg < 0 and put_chg > 0), -1: bool(put_chg < 0 and call_chg > 0)}
    except Exception:
        pass
    return out


# ==============================================================================
# SESSION CONTEXT, CPR, ORB & VOLUME PROFILE PROXY
# ==============================================================================
def session_strategy_context(df):
    """
    Computes Indian-session market levels:
    - 15-minute Opening Range (ORH, ORL)
    - Prior-session CPR (Pivot, BC, TC) & CPR width
    - Volume Profile proxy (POC, VAH, VAL, HVN, LVN)
    """
    out = {
        "orb_direction": 0, "orb_high": np.nan, "orb_low": np.nan,
        "cpr_direction": 0, "cpr_pivot": np.nan, "cpr_bc": np.nan, "cpr_tc": np.nan, "cpr_width_pct": np.nan,
        "vp_direction": 0, "vp_poc": np.nan, "vp_vah": np.nan, "vp_val": np.nan,
        "vp_hvn": np.nan, "vp_lvn": np.nan, "vp_location": "UNAVAILABLE",
        "volume_profile_available": False, "session_note": "", "vp_hvn_levels": [], "vp_lvn_levels": []
    }
    if df.empty:
        return out

    dates = pd.Index(df.index.date)
    today = dates[-1]
    today_df = df.loc[dates == today]
    previous_dates = sorted(set(dates))

    opening = today_df.between_time("09:15", "09:29")
    if len(opening) >= 1:
        out["orb_high"] = float(opening.High.max())
        out["orb_low"] = float(opening.Low.min())
        px = float(today_df.Close.iloc[-1])
        if px > out["orb_high"]:
            out["orb_direction"] = 1
        elif px < out["orb_low"]:
            out["orb_direction"] = -1

    if len(previous_dates) >= 2:
        prev_day = df.loc[dates == previous_dates[-2]]
        ph, pl, pc = float(prev_day.High.max()), float(prev_day.Low.min()), float(prev_day.Close.iloc[-1])
        pivot = (ph + pl + pc) / 3.0
        bc = (ph + pl) / 2.0
        tc = 2.0 * pivot - bc
        bc_val, tc_val = min(bc, tc), max(bc, tc)
        width_pct = ((tc_val - bc_val) / pivot * 100) if pivot > 0 else 0.0

        out.update(cpr_pivot=pivot, cpr_bc=bc_val, cpr_tc=tc_val, cpr_width_pct=width_pct)
        px = float(today_df.Close.iloc[-1])
        out["cpr_direction"] = 1 if px > tc_val else -1 if px < bc_val else 0

    vol = today_df.Volume.fillna(0).astype(float)
    if len(today_df) >= 5 and float(vol.sum()) > 0 and int((vol > 0).sum()) >= 5:
        typical = ((today_df.High + today_df.Low + today_df.Close) / 3.0).astype(float)
        bins = max(12, min(40, int(np.sqrt(len(today_df)) * 2)))
        edges = np.linspace(float(typical.min()), float(typical.max()) + 1e-9, bins + 1)
        bucket = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
        hist = np.bincount(bucket, weights=vol.to_numpy(), minlength=bins)
        centers = (edges[:-1] + edges[1:]) / 2.0

        poc_idx = int(np.argmax(hist))
        poc = float(centers[poc_idx])
        total = float(hist.sum())

        # Standard value-area construction: expand from the POC toward the heavier neighbour until 70% of volume.
        lo_i = hi_i = poc_idx
        acc = float(hist[poc_idx])
        while acc < 0.70 * total and (lo_i > 0 or hi_i < bins - 1):
            below = float(hist[lo_i - 1]) if lo_i > 0 else -1.0
            above = float(hist[hi_i + 1]) if hi_i < bins - 1 else -1.0
            if above >= below:
                hi_i += 1
                acc += max(above, 0.0)
            else:
                lo_i -= 1
                acc += max(below, 0.0)

        nz = hist[hist > 0]
        mean_nz = float(nz.mean()) if len(nz) else 0.0
        hvn_idx = [i for i in range(bins)
                   if hist[i] >= 1.25 * mean_nz and hist[i] >= (hist[i - 1] if i > 0 else 0) and hist[i] >= (hist[i + 1] if i < bins - 1 else 0)]
        hvn_idx = sorted(hvn_idx, key=lambda i: hist[i], reverse=True)[:3]
        lvn_idx = [i for i in range(1, bins - 1)
                   if lo_i <= i <= hi_i and hist[i] <= 0.55 * mean_nz and hist[i] < hist[i - 1] and hist[i] < hist[i + 1]]
        lvn_idx = sorted(lvn_idx, key=lambda i: hist[i])[:3]

        px = float(today_df.Close.iloc[-1])
        hvn_levels = [float(centers[i]) for i in hvn_idx]
        lvn_levels = [float(centers[i]) for i in lvn_idx]
        non_poc_hvn = [v for v in hvn_levels if abs(v - poc) > 1e-9]

        out["vp_poc"] = poc
        out["vp_val"] = float(edges[lo_i])
        out["vp_vah"] = float(edges[hi_i + 1])
        out["vp_hvn_levels"] = hvn_levels
        out["vp_lvn_levels"] = lvn_levels
        out["vp_hvn"] = min(non_poc_hvn, key=lambda v: abs(v - px)) if non_poc_hvn else poc
        out["vp_lvn"] = min(lvn_levels, key=lambda v: abs(v - px)) if lvn_levels else np.nan
        out["vp_direction"] = 1 if px > poc else -1 if px < poc else 0
        out["vp_location"] = "ABOVE_VALUE" if px > out["vp_vah"] else "BELOW_VALUE" if px < out["vp_val"] else "INSIDE_VALUE"
        out["volume_profile_available"] = True
        out["session_note"] = "ESTIMATE: candle-volume profile (typical price bucketed by candle volume), not tick/exchange volume profile."
    else:
        out["session_note"] = "Volume Profile unavailable: current-session volume is zero or unavailable (typical for index feeds)."

    return out


# ==============================================================================
# ADVANCED MARKET REGIME CLASSIFICATION
# ==============================================================================
def _regime_core(df, structure_info=None, session_ctx=None):
    """
    Regime classification WITH supporting evidence (returns label, evidence list).
    Accumulation / Distribution are only assigned with evidence: compressed range + recent CHoCH in that
    direction + price location inside the range. Other sideways markets stay CONSOLIDATION.
    """
    ev = []
    if len(df) < 30:
        return "INSUFFICIENT DATA", ["Fewer than 30 candles available"]

    x = df.iloc[-30:]
    atr = float(df.ATR.iloc[-1]) if pd.notna(df.ATR.iloc[-1]) else 0.0
    atr_med = float(df.ATR.iloc[-60:-1].median()) if len(df) >= 60 else float(df.ATR.iloc[-30:-1].median())
    efficiency = abs(float(x.Close.iloc[-1] - x.Close.iloc[0])) / max(float((x.High - x.Low).sum()), 1e-9)
    rng_hi, rng_lo = float(x.High.max()), float(x.Low.min())
    rng = max(rng_hi - rng_lo, 1e-9)
    loc = (float(x.Close.iloc[-1]) - rng_lo) / rng
    ev.append(f"Efficiency ratio {efficiency:.2f} (trend >= 0.38, range <= 0.18)")
    ev.append(f"30-bar range {rng / max(atr, 1e-9):.1f} ATR; price at {loc:.0%} of that range")

    if atr_med > 0:
        ev.append(f"ATR is {atr / atr_med:.2f}x its recent median (high-volatility flag >= 1.60x)")
        if atr / atr_med >= 1.60:
            return "HIGH VOLATILITY / UNCERTAIN", ev

    if session_ctx:
        px = float(df.Close.iloc[-1])
        orb_h = session_ctx.get("orb_high", np.nan)
        orb_l = session_ctx.get("orb_low", np.nan)
        if np.isfinite(orb_h) and px > orb_h and efficiency >= 0.35:
            ev.append(f"Price above opening-range high {orb_h:,.1f} with directional efficiency")
            return "BREAKOUT", ev
        if np.isfinite(orb_l) and px < orb_l and efficiency >= 0.35:
            ev.append(f"Price below opening-range low {orb_l:,.1f} with directional efficiency")
            return "BREAKDOWN", ev

    if structure_info:
        events = structure_info.get("events_ext", [])
        trend = structure_info.get("trend_ext", 0)
        n_now = len(df) - 1
        recent_events = [e for e in events[-3:] if n_now - int(e.get("b", -10**6)) <= 30]    # CHoCH must be within the last 30 candles
        has_bull_choch = any(e.get("kind") == "CHoCH" and e.get("dir") == 1 for e in recent_events)
        has_bear_choch = any(e.get("kind") == "CHoCH" and e.get("dir") == -1 for e in recent_events)
        compressed = rng <= 7.0 * max(atr, 1e-9)

        if has_bull_choch and efficiency <= 0.32 and compressed and loc <= 0.65:
            ev.append("Bullish CHoCH inside a compressed range, price in the lower part of the range")
            return "ACCUMULATION", ev
        if has_bear_choch and efficiency <= 0.32 and compressed and loc >= 0.35:
            ev.append("Bearish CHoCH inside a compressed range, price in the upper part of the range")
            return "DISTRIBUTION", ev
        if (has_bull_choch or has_bear_choch) and efficiency <= 0.32:
            ev.append("Sideways after a CHoCH, but range/location evidence for accumulation or distribution is missing")
        if (has_bull_choch and trend == 1) or (has_bear_choch and trend == -1):
            ev.append("Recent CHoCH has flipped the external trend")
            return "TREND REVERSAL", ev

    if efficiency >= 0.38:
        return "TREND CONTINUATION", ev
    if efficiency <= 0.18:
        return "CONSOLIDATION", ev
    return "MIXED / TRANSITION", ev


def classify_market_regime(df, structure_info=None, session_ctx=None):
    """Label-only wrapper (kept for compatibility). Use _regime_core for the supporting evidence."""
    return _regime_core(df, structure_info, session_ctx)[0]


# ==============================================================================
# CONFIRMATION ENGINE — NO ENTRY WITHOUT A SETUP *AND* A CLOSED CONFIRMATION CANDLE
# ==============================================================================
# Every trade (SCALP or SWING) must pass four steps:
#   1. SETUP    : price interacts with a meaningful place (liquidity sweep, OB/FVG retest,
#                 EMA20 pullback, opening-range retest). This only ARMS a setup (watchlist).
#   2. CONFIRM  : a LATER, fully closed candle must reach the trigger and either close beyond it
#                 or hold within 0.10 ATR, with directional body / close-location checks.
#   3. QUALITY  : a transparent rule-based score must reach the configured threshold.
#   4. GEOMETRY : structural stop (+ATR protection), bounded risk, room to the next obstacle,
#                 entry window (no first-minutes / late-day entries), volatility guard.
# The score is a rule-based checklist, NOT a statistical probability.
# ==============================================================================
def _bar_minutes(df):
    """Infer candle length in minutes (1440 for daily data)."""
    if len(df) < 3:
        return 5
    gaps = df.index.to_series().diff().dropna()
    intraday = gaps[gaps <= pd.Timedelta(hours=6)]
    if intraday.empty:
        return 1440
    return max(1, int(round(intraday.median().total_seconds() / 60.0)))


def _hhmm_to_min(txt, default=14 * 60 + 45):
    try:
        h, m = str(txt).split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return default


def entry_window_status(ts, bar_min, cfg):
    """(allowed, quality_points, note) for a signal produced by the candle that opened at `ts`."""
    if bar_min >= 1440:
        return True, 0.5, "Daily candle - intraday session window not applicable"
    close_t = pd.Timestamp(ts) + pd.Timedelta(minutes=bar_min)
    mins = close_t.hour * 60 + close_t.minute
    start = 9 * 60 + 15 + int(cfg.get("open_block_min", 15))
    end = _hhmm_to_min(cfg.get("last_entry", "14:45"))
    if mins < start:
        return False, 0.0, f"Inside first {int(cfg.get('open_block_min', 15))} min after the open (entries blocked)"
    if mins > end:
        return False, 0.0, f"After last entry time {cfg.get('last_entry', '14:45')}"
    prime = (mins <= 11 * 60 + 30) or (mins >= 13 * 60 + 45)
    return True, (1.0 if prime else 0.0), ("Prime session window" if prime else "Midday window (lower follow-through)")


def htf_direction_proxy(df, n_ext):
    """Higher-timeframe bias estimated from the SAME candles (no extra API call):
    EMA50 vs EMA200, price vs EMA200 and a coarse (3x sensitivity) structure trend."""
    last = df.iloc[-1]
    votes = 0
    if pd.notna(last.EMA50) and pd.notna(last.EMA200):
        votes += 1 if last.EMA50 > last.EMA200 else -1 if last.EMA50 < last.EMA200 else 0
        votes += 1 if last.Close > last.EMA200 else -1 if last.Close < last.EMA200 else 0
    try:
        votes += int(extract_swings(df, max(3 * int(n_ext), 6))[3])
    except Exception:
        pass
    return 1 if votes >= 2 else -1 if votes <= -2 else 0


def htf_direction_from_context(htf_ctx):
    """Direction from a real higher-timeframe context (e.g. 15m EMA + structure)."""
    if not htf_ctx:
        return None
    s = int(htf_ctx.get("ema_direction", 0)) + int(htf_ctx.get("structure_direction", 0))
    return 1 if s > 0 else -1 if s < 0 else 0


def _runs(idx_list):
    """Group sorted indices into runs of consecutive bars."""
    runs = []
    for t in sorted(idx_list):
        if runs and t == runs[-1][-1] + 1:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def confirmation_check(df, d, trigger, atr, idx=-1):
    """Is the candle at `idx` (default: the LAST CLOSED candle) a directional confirmation candle that closes beyond `trigger`?"""
    bar = df.iloc[idx]
    o, h, l, c = float(bar.Open), float(bar.High), float(bar.Low), float(bar.Close)
    rng = max(h - l, 1e-9)
    body_ratio = abs(c - o) / rng
    close_loc = (c - l) / rng
    fails = []
    # A trigger can qualify either by a close beyond the level OR by a clean touch-and-hold
    # very close to it. This prevents a strong breakout/rejection candle being discarded only
    # because its close is a few ticks on the wrong side of the exact trigger.
    touch_tolerance = 0.10 * max(float(atr), 1e-9)
    if d == 1:
        if h < trigger:
            fails.append(f"high {h:,.1f} did not reach trigger {trigger:,.1f}")
        if c < trigger - touch_tolerance:
            fails.append(f"close {c:,.1f} finished more than 0.10 ATR below trigger {trigger:,.1f}")
        if c <= o:
            fails.append("confirmation candle did not close bullish")
        if close_loc < 0.55:
            fails.append(f"close is not in the upper 45% ({close_loc:.0%} of range)")
    else:
        if l > trigger:
            fails.append(f"low {l:,.1f} did not reach trigger {trigger:,.1f}")
        if c > trigger + touch_tolerance:
            fails.append(f"close {c:,.1f} finished more than 0.10 ATR above trigger {trigger:,.1f}")
        if c >= o:
            fails.append("confirmation candle did not close bearish")
        if close_loc > 0.45:
            fails.append(f"close is not in the lower 45% ({close_loc:.0%} of range)")
    if body_ratio < 0.25:
        fails.append(f"very small candle body ({body_ratio:.0%}); needs 25%+ of range")
    if rng > 2.2 * atr:
        fails.append("oversized candle (chasing risk)")
    sub = df if idx == -1 else df.iloc[:(idx + 1 if idx >= 0 else len(df) + idx + 1)]
    tags = [name for name, pts in candle_patterns(sub) if pts == d]
    strong = any(k in t for t in tags for k in ("Engulfing", "Displacement", "Pin Bar", "Momentum"))
    strength = 1.0 if strong and body_ratio >= 0.40 else 0.75 if body_ratio >= 0.30 and (close_loc >= 0.65 if d == 1 else close_loc <= 0.35) else 0.5
    confirm_type = "BREAKOUT_CLOSE" if ((d == 1 and c >= trigger) or (d == -1 and c <= trigger)) else "TOUCH_AND_HOLD"
    return dict(ok=not fails, fails=fails, tags=tags, strength=float(strength), confirm_type=confirm_type,
                body_ratio=float(body_ratio), close_loc=float(close_loc), trigger=float(trigger))


def micro_trigger(df, d, rb, atr):
    """Minor-structure trigger: the extreme reached since the reaction bar `rb` (pullback low for longs, pullback high for shorts).
    Confirmation = a directional candle that reaches the trigger and closes beyond it or holds within 0.10 ATR.
    Returns (trigger, early) - early=True when an EARLIER candle already confirmed, i.e. this would be a late entry."""
    last_i = len(df) - 1
    H, L = df.High.values, df.Low.values
    for b in range(rb + 1, last_i):
        trig_b = float(max(H[rb:b])) if d == 1 else float(min(L[rb:b]))
        if confirmation_check(df, d, trig_b, atr, idx=b)["ok"]:
            return None, True
    return (float(max(H[rb:last_i])) if d == 1 else float(min(L[rb:last_i]))), False


def compute_market_levels(df):
    """Previous/current day, previous/current week and history levels (actual calculated values)."""
    dates_idx = pd.Index(df.index.date)
    unique_dates = sorted(set(dates_idx))
    today_frame = df.loc[dates_idx == unique_dates[-1]]
    previous_frame = df.loc[dates_idx == unique_dates[-2]] if len(unique_dates) >= 2 else df.iloc[0:0]
    seven_day_mask = pd.to_datetime(df.index).date >= (pd.Timestamp(unique_dates[-1]) - pd.Timedelta(days=6)).date()
    week_frame = df.loc[seven_day_mask]

    weeks = pd.DatetimeIndex(df.index).to_period("W")
    cur_w = weeks[-1]
    cur_wf = df.loc[weeks == cur_w]
    prev_wf = df.loc[weeks == (cur_w - 1)]
    pw_days = len(set(prev_wf.index.date)) if len(prev_wf) else 0

    def _mx(frame):
        return float(frame.High.max()) if len(frame) else np.nan

    def _mn(frame):
        return float(frame.Low.min()) if len(frame) else np.nan

    return {
        "current_day_high": _mx(today_frame), "current_day_low": _mn(today_frame),
        "previous_day_high": _mx(previous_frame), "previous_day_low": _mn(previous_frame),
        "previous_week_high": _mx(prev_wf), "previous_week_low": _mn(prev_wf),
        "previous_week_days": pw_days, "previous_week_complete": bool(pw_days >= 4),
        "current_week_high": _mx(cur_wf), "current_week_low": _mn(cur_wf),
        "recent_7d_high": _mx(week_frame), "recent_7d_low": _mn(week_frame),
        "available_history_high": float(df.High.max()) if len(df) else np.nan,
        "available_history_low": float(df.Low.min()) if len(df) else np.nan,
    }


def collect_liquidity_levels(df, struct, liq, market_levels, session_ctx, atr, scope="SCALP"):
    """Resting liquidity that can be swept. SWING = major levels only; SCALP adds internal swings and ORH/ORL."""
    H, L = df.High.values, df.Low.values
    dates = df.index.date
    today_pos = np.flatnonzero(dates == dates[-1])
    day_start = int(today_pos[0]) if len(today_pos) else 0
    levels = []
    for k in struct["sh_ext"]:
        levels.append(dict(price=float(H[k]), side="high", idx=int(k), kind="Swing High (external)", major=True))
    for k in struct["sl_ext"]:
        levels.append(dict(price=float(L[k]), side="low", idx=int(k), kind="Swing Low (external)", major=True))
    for e in liq.get("eq_highs", []):
        levels.append(dict(price=float(e["price"]), side="high", idx=int(max(e["i1"], e["i2"])), kind="Equal Highs (BSL)", major=True))
    for e in liq.get("eq_lows", []):
        levels.append(dict(price=float(e["price"]), side="low", idx=int(max(e["i1"], e["i2"])), kind="Equal Lows (SSL)", major=True))
    for key, side, kind in (("previous_day_high", "high", "PDH"), ("previous_day_low", "low", "PDL"),
                            ("previous_week_high", "high", "PWH"), ("previous_week_low", "low", "PWL")):
        v = market_levels.get(key, np.nan)
        if np.isfinite(v):
            levels.append(dict(price=float(v), side=side, idx=max(day_start - 1, 0), kind=kind, major=True))
    if scope == "SCALP":
        for k in struct["sh_int"]:
            levels.append(dict(price=float(H[k]), side="high", idx=int(k), kind="Swing High (internal)", major=False))
        for k in struct["sl_int"]:
            levels.append(dict(price=float(L[k]), side="low", idx=int(k), kind="Swing Low (internal)", major=False))
        orh, orl = session_ctx.get("orb_high", np.nan), session_ctx.get("orb_low", np.nan)
        if np.isfinite(orh) and np.isfinite(orl):
            mod = np.asarray(df.index.hour) * 60 + np.asarray(df.index.minute)
            or_bars = [int(p) for p in today_pos if mod[p] < 9 * 60 + 30]
            if or_bars:
                levels.append(dict(price=float(orh), side="high", idx=or_bars[-1], kind="ORH", major=True))
                levels.append(dict(price=float(orl), side="low", idx=or_bars[-1], kind="ORL", major=True))
    px = float(df.Close.iloc[-1])
    return [lv for lv in levels if abs(lv["price"] - px) <= 5.0 * atr]


def find_recent_sweeps(df, levels, atr, lookback):
    """Confirmed liquidity sweeps: wick beyond a still-unbroken level, then a CLOSE back inside.
    A sweep of a high is bearish (dir=-1); a sweep of a low is bullish (dir=+1).
    Also catches 1-bar failed breakouts (previous bar closed beyond, next bar closes back inside).
    A plain wick without a close back inside is NOT a sweep."""
    n = len(df)
    H, L, C = df.High.values, df.Low.values, df.Close.values
    rng = np.maximum(H - L, 1e-9)
    CL = (C - L) / rng
    buf = max(0.04 * atr, 0.5)
    cap = 2.5 * atr
    out = []
    for lv in levels:
        P, j, side = lv["price"], lv["idx"], lv["side"]
        for k in range(max(j + 1, 2, n - 1 - lookback), n):
            if side == "high":
                failed = bool(C[k - 1] > P and H[k - 1] > P + buf)
                exceed = bool(H[k] > P + buf) or failed
                if not (exceed and C[k] < P and CL[k] <= 0.60):
                    continue
                lo_i, hi_i = j + 1, (k - 2 if failed else k - 1)
                if hi_i >= lo_i and (H[lo_i:hi_i + 1].max() > P + buf or C[lo_i:hi_i + 1].max() > P):
                    continue
                ext = float(max(H[k], H[k - 1]) if failed else H[k])
                if ext - P > cap:
                    continue
                out.append(dict(dir=-1, idx=int(k), level=float(P), level_kind=lv["kind"], major=bool(lv["major"]),
                                wick_ext=ext, trigger=float(L[k]), failed_breakout=failed, bar_time=df.index[k]))
            else:
                failed = bool(C[k - 1] < P and L[k - 1] < P - buf)
                exceed = bool(L[k] < P - buf) or failed
                if not (exceed and C[k] > P and CL[k] >= 0.40):
                    continue
                lo_i, hi_i = j + 1, (k - 2 if failed else k - 1)
                if hi_i >= lo_i and (L[lo_i:hi_i + 1].min() < P - buf or C[lo_i:hi_i + 1].min() < P):
                    continue
                ext = float(min(L[k], L[k - 1]) if failed else L[k])
                if P - ext > cap:
                    continue
                out.append(dict(dir=1, idx=int(k), level=float(P), level_kind=lv["kind"], major=bool(lv["major"]),
                                wick_ext=ext, trigger=float(H[k]), failed_breakout=failed, bar_time=df.index[k]))
    return out


def dead_candidate(strat, setup, d, status, note, ref_idx):
    """A setup that was armed (or about to be) but ended WITHOUT a trade. It is reported with a plain-English reason instead of silently disappearing.
    status: FAILED (confirmation candle too weak) / LATE (move already started) / INVALIDATED (price closed through the setup)."""
    return dict(strategy=strat, setup=setup, dir=d, status=status, ref_idx=int(ref_idx), trigger=np.nan, anchor=np.nan, inv_level=np.nan, level=None,
                level_kind="", major=False, zone=None, zone_kind=None, zone_meta={}, prior_runs=0, entry_dist_atr=0.0, overlap=False,
                evidence=[note], confirm=None, sweep_dir=0, note=note)


def sweeps_to_candidates(df, sweeps, atr, cfg, strat):
    """Turn sweeps into SETUPS. CONFIRMED only when the last closed candle breaks the sweep candle's far extreme."""
    n = len(df)
    last_i = n - 1
    C = df.Close.values
    out, seen = [], set()
    for s in sweeps:
        k, d = s["idx"], s["dir"]
        if strat == "SWING" and not s["major"]:
            continue
        if k < last_i - int(cfg.get("sweep_lookback", 4)):
            if k == last_i - int(cfg.get("sweep_lookback", 4)) - 1:
                out.append(dead_candidate(strat, "SWEEP_RECLAIM", s["dir"], "FAILED",
                                          f"{s['level_kind']} {s['level']:,.1f} sweep: no confirmation candle within {int(cfg.get('sweep_lookback', 4))} candles - the setup expired", k))
            continue
        trigger, ext = s["trigger"], s["wick_ext"]
        between = range(k + 1, last_i)
        if d == 1:
            invalid = any(C[b] < ext for b in between) or (last_i > k and C[last_i] < ext)
            early = any(C[b] > trigger for b in between)
        else:
            invalid = any(C[b] > ext for b in between) or (last_i > k and C[last_i] > ext)
            early = any(C[b] < trigger for b in between)
        key = (d, k, round(s["level"], 1))
        if key in seen:
            continue
        seen.add(key)
        if invalid:
            out.append(dead_candidate(strat, "SWEEP_RECLAIM", d, "INVALIDATED",
                                      f"{s['level_kind']} {s['level']:,.1f} sweep: price closed beyond the sweep extreme {ext:,.1f}, so the sweep failed", k))
            continue
        if early:
            out.append(dead_candidate(strat, "SWEEP_RECLAIM", d, "LATE",
                                      f"{s['level_kind']} {s['level']:,.1f} sweep: an earlier candle already broke {trigger:,.1f} - entering now would be chasing", k))
            continue
        if k == last_i:
            status, chk = "ARMED", None
        else:
            chk = confirmation_check(df, d, trigger, atr)
            status = "CONFIRMED" if chk["ok"] else "ARMED"
        kind_txt = "failed breakout" if s["failed_breakout"] else "sweep"
        ev = [f"{s['level_kind']} {s['level']:,.1f} {kind_txt} (wick to {ext:,.1f}) and closed back inside"]
        out.append(dict(
            strategy=strat, setup="SWEEP_RECLAIM", dir=d, status=status, ref_idx=int(k), trigger=float(trigger),
            anchor=float(ext), inv_level=float(ext), level=float(s["level"]), level_kind=s["level_kind"],
            major=bool(s["major"]), zone=None, zone_kind=None, zone_meta={}, prior_runs=0, entry_dist_atr=0.0,
            overlap=False, evidence=ev, confirm=chk, sweep_dir=d))
    return out



def _pullback_zones(df, atr, struct, trend_ctx):
    """Trend-continuation pullback zones: the EMA20/EMA50 value band and the 38-70% retracement of the latest impulse leg.
    Only built when the EMA stack agrees with the direction and (higher timeframe OR external structure) agrees too."""
    zones = []
    if not trend_ctx:
        return zones
    n = len(df)
    last_i = n - 1
    H, L = df.High.values, df.Low.values
    e20, e50 = df.EMA20.values, df.EMA50.values
    for d in (1, -1):
        if trend_ctx["ema_dir"] != d or not (trend_ctx["htf_dir"] == d or trend_ctx["trend"] == d):
            continue
        lo_arr = np.minimum(e20, e50) - 0.15 * atr
        hi_arr = np.maximum(e20, e50) + 0.15 * atr
        zones.append(dict(kind="EMA_BAND", dir=d, top=float(hi_arr[-1]), bot=float(lo_arr[-1]), start=max(1, last_i - 25),
                          born=max(0, last_i - 25), obj={}, band=(lo_arr, hi_arr), label="EMA20/50 value band"))
        if d == 1 and struct["sl_ext"]:
            a0 = struct["sl_ext"][-1]
            hi_i = a0 + int(np.argmax(H[a0:]))
            hi, lo = float(H[hi_i]), float(L[a0])
            leg = hi - lo
            if leg >= 2.0 * atr and hi_i > a0 + 2 and last_i - hi_i <= 40:
                top, bot = hi - 0.382 * leg, hi - 0.705 * leg
                if top - bot > 2.5 * atr:
                    bot = top - 2.5 * atr
                zones.append(dict(kind="FIB", dir=1, top=float(top), bot=float(bot), start=hi_i + 1, born=hi_i, obj={},
                                  label=f"38-70% pullback of the {leg:,.0f}-pt up-leg"))
        if d == -1 and struct["sh_ext"]:
            a0 = struct["sh_ext"][-1]
            lo_i = a0 + int(np.argmin(L[a0:]))
            lo, hi = float(L[lo_i]), float(H[a0])
            leg = hi - lo
            if leg >= 2.0 * atr and lo_i > a0 + 2 and last_i - lo_i <= 40:
                bot, top = lo + 0.382 * leg, lo + 0.705 * leg
                if top - bot > 2.5 * atr:
                    top = bot + 2.5 * atr
                zones.append(dict(kind="FIB", dir=-1, top=float(top), bot=float(bot), start=lo_i + 1, born=lo_i, obj={},
                                  label=f"38-70% pullback of the {leg:,.0f}-pt down-leg"))
    return zones


def find_zone_setups(df, obs, fvgs, atr, cfg, struct=None, trend_ctx=None):
    """OB / FVG / trend-pullback retest setups. A zone is 'armed' when price trades back into it; it is CONFIRMED only when a
    later closed candle breaks the high/low of the whole retest and closes with strength. First confirmation only."""
    n = len(df)
    last_i = n - 1
    H, L, C = df.High.values, df.Low.values, df.Close.values
    lookback = int(cfg.get("zone_touch_lookback", 4))
    zones = []
    for ob in obs:
        if ob.get("invalidated") or not ob.get("valid", True):
            continue
        zones.append(dict(kind="OB", dir=ob["dir"], top=ob["top"], bot=ob["bot"], start=ob["b"] + 1, born=ob["b"], obj=ob))
    for g in fvgs:
        if g.get("invalidated") or g.get("filled"):
            continue
        if g["gap_atr_ratio"] < float(cfg.get("fvg_min_atr", 0.25)):
            continue
        zones.append(dict(kind="FVG", dir=g["dir"], top=g["top"], bot=g["bot"], start=g["i"] + 2, born=g["i"] + 1, obj=g))
    if struct is not None:
        zones += _pullback_zones(df, atr, struct, trend_ctx)

    out = []
    for z in zones:
        d, top, bot = z["dir"], z["top"], z["bot"]
        if last_i - z["born"] > int(cfg.get("zone_max_age", 80)) or z["start"] > last_i:
            continue
        if top - bot > 2.5 * atr:
            continue
        band = z.get("band")
        s0 = z["start"]
        if band is not None:
            mask = (L[s0:] <= band[1][s0:]) & (H[s0:] >= band[0][s0:])
        else:
            mask = (L[s0:] <= top) & (H[s0:] >= bot)
        touches = (np.flatnonzero(mask) + s0).tolist()
        if not touches:
            continue
        runs = _runs(touches)
        run = runs[-1]
        setup_name = "PULLBACK_RETEST" if z["kind"] in ("EMA_BAND", "FIB") else f"{z['kind']}_RETEST"
        if run[-1] < last_i - lookback:
            if run[-1] == last_i - lookback - 1:
                out.append(dead_candidate("SWING", setup_name, d, "FAILED",
                                          f"{z['kind']} zone {bot:,.1f}-{top:,.1f}: no confirmation candle within {lookback} candles of the retest - the setup expired", run[-1]))
            continue
        if len(run) > lookback + 2:
            if len(run) == lookback + 3:
                out.append(dead_candidate("SWING", setup_name, d, "FAILED",
                                          f"{z['kind']} zone {bot:,.1f}-{top:,.1f}: price lingered inside the zone for {len(run)} candles without confirming - the setup expired", run[-1]))
            continue
        if band is not None:
            seg = slice(run[0], last_i + 1)
            floor_ok = bool((C[seg] >= band[0][seg]).all()) if d == 1 else bool((C[seg] <= band[1][seg]).all())
        else:
            floor_ok = C[run[0]:last_i + 1].min() >= bot if d == 1 else C[run[0]:last_i + 1].max() <= top
        setup_name = "PULLBACK_RETEST" if z["kind"] in ("EMA_BAND", "FIB") else f"{z['kind']}_RETEST"
        if not floor_ok:
            out.append(dead_candidate("SWING", setup_name, d, "INVALIDATED",
                                      f"{z['kind']} zone {bot:,.1f}-{top:,.1f}: price closed through the zone, so the retest failed", run[-1]))
            continue
        run_excl = [t for t in run if t < last_i]
        if not run_excl:
            interaction = [last_i]
            trigger = float(H[last_i]) if d == 1 else float(L[last_i])
            status, chk = "ARMED", None
        else:
            interaction = run_excl
            rb = min(interaction, key=lambda t: L[t]) if d == 1 else max(interaction, key=lambda t: H[t])
            trigger, early = micro_trigger(df, d, rb, atr)
            if early:
                out.append(dead_candidate("SWING", setup_name, d, "LATE",
                                          f"{z['kind']} zone {bot:,.1f}-{top:,.1f}: an earlier candle already confirmed - entering now would be chasing", run_excl[-1]))
                continue
            chk = confirmation_check(df, d, trigger, atr)
            status = "CONFIRMED" if chk["ok"] else "ARMED"
        span = interaction + [last_i]
        mid = (top + bot) / 2.0
        if z["kind"] in ("OB", "FVG"):
            # stop beyond the reaction extreme, but never deeper than needed: at most the zone midpoint
            anchor = float(min(min(L[t] for t in span), mid)) if d == 1 else float(max(max(H[t] for t in span), mid))
        else:
            anchor = float(min(L[t] for t in span)) if d == 1 else float(max(H[t] for t in span))
        entry_dist = max(0.0, (C[last_i] - top) / atr) if d == 1 else max(0.0, (bot - C[last_i]) / atr)
        overlap = any(o is not z and o["dir"] == d and o["kind"] != z["kind"] and min(o["top"], top) >= max(o["bot"], bot) for o in zones)
        obj = z["obj"]
        if z["kind"] == "OB":
            meta = dict(quality_score=int(obj.get("quality_score", 1)), strength=obj.get("strength", "WEAK"),
                        displacement_ratio=float(obj.get("displacement_ratio", 0.0)), event_kind=obj.get("kind", "BOS"))
            ev0 = (f"{obj['type']} {bot:,.1f}-{top:,.1f} ({meta['strength']}, {meta['displacement_ratio']:.1f}x ATR displacement, "
                   f"created by {meta['event_kind']})")
        elif z["kind"] == "FVG":
            meta = dict(quality_score=1, gap_atr_ratio=float(obj["gap_atr_ratio"]), disp_ratio=float(obj.get("disp_ratio", 0.0)))
            ev0 = f"{obj['type']} {bot:,.1f}-{top:,.1f} ({meta['gap_atr_ratio']:.2f}x ATR gap, {meta['disp_ratio']:.1f}x ATR displacement candle)"
        else:
            meta = dict(quality_score=2, zone_label=z["label"])
            ev0 = f"Trend pullback into {z['label']} ({bot:,.1f}-{top:,.1f})"
        ev = [ev0, ("first retest of the zone" if len(runs) == 1 or band is not None else f"retest #{len(runs)} of the zone")]
        if overlap:
            ev.append("zone overlaps another OB / FVG / pullback zone (confluence)")
        out.append(dict(
            strategy="SWING", setup="PULLBACK_RETEST" if z["kind"] in ("EMA_BAND", "FIB") else f"{z['kind']}_RETEST", dir=d,
            status=status, ref_idx=int(interaction[0]), trigger=trigger, anchor=anchor,
            inv_level=float(bot if d == 1 else top), level=None, level_kind=z["kind"], major=True,
            zone=(float(bot), float(top)), zone_kind=z["kind"], zone_meta=meta,
            prior_runs=0 if band is not None else len(runs) - 1, entry_dist_atr=float(entry_dist), overlap=bool(overlap),
            evidence=ev, confirm=chk, sweep_dir=0))
    return out


def continuation_candidates(df, atr, cfg, trend_ctx):
    """Detect a fresh trend-continuation range break as a separate setup family.

    This engine is deliberately independent of OB/FVG retests: a failed or missed
    pullback does not prevent a later, separately formed compression breakout.
    It only arms near a pre-existing range boundary or confirms a fresh close
    through it; it does not chase a move that is already extended.
    """
    n = len(df)
    lookback = int(cfg.get("continuation_base_bars", 6))
    if n < max(30, lookback + 5) or not np.isfinite(atr) or atr <= 0:
        return []
    H, L, C, O = (df[k].to_numpy(dtype=float) for k in ("High", "Low", "Close", "Open"))
    base_end = n - 1
    base_start = max(0, base_end - lookback)
    max_base_width = float(cfg.get("continuation_max_base_atr", 3.2)) * atr
    # Expand backward while the same compact base remains intact. This keeps the
    # setup identity stable across refreshes instead of creating a new setup ID
    # every time the rolling six-bar window advances by one candle.
    search_floor = max(0, base_end - int(cfg.get("continuation_identity_lookback", 18)))
    for candidate_start in range(base_start - 1, search_floor - 1, -1):
        candidate_width = float(np.max(H[candidate_start:base_end]) - np.min(L[candidate_start:base_end]))
        if candidate_width <= max_base_width:
            base_start = candidate_start
        else:
            break
    base_hi = float(np.max(H[base_start:base_end]))
    base_lo = float(np.min(L[base_start:base_end]))
    base_width = base_hi - base_lo
    base_bars = base_end - base_start
    if not np.isfinite(base_width) or base_width <= 0 or base_width > max_base_width:
        return []
    last = n - 1
    e20 = float(df.EMA20.iloc[-1]) if "EMA20" in df else np.nan
    e50 = float(df.EMA50.iloc[-1]) if "EMA50" in df else np.nan
    htf = int(trend_ctx.get("htf_dir", 0))
    trend = int(trend_ctx.get("trend", 0))
    out = []
    for d in (1, -1):
        ema_aligned = np.isfinite(e20) and np.isfinite(e50) and ((e20 > e50 and C[-1] >= e20) if d == 1 else (e20 < e50 and C[-1] <= e20))
        structure_aligned = trend == d or htf == d
        if not (ema_aligned and structure_aligned):
            continue
        trigger = base_hi if d == 1 else base_lo
        anchor = base_lo if d == 1 else base_hi
        crossed_close = C[-1] > trigger if d == 1 else C[-1] < trigger
        distance_atr = max(0.0, ((C[-1] - trigger) * d) / atr)
        if crossed_close:
            # Do not create a late continuation entry after a large expansion.
            if distance_atr > float(cfg.get("continuation_max_extension_atr", 1.15)):
                continue
            chk = confirmation_check(df, d, trigger, atr)
            if not chk.get("ok"):
                continue
            status = "CONFIRMED"
            evidence = [f"Fresh {('bullish' if d == 1 else 'bearish')} range break from a {lookback}-bar base ({base_width / atr:.2f} ATR wide)",
                        f"EMA20/EMA50 and higher-timeframe or structural trend aligned", "Breakout candle closed beyond the base boundary"]
        else:
            # Arm only when price is approaching the boundary, not while it is far away.
            approach = ((trigger - C[-1]) * d) / atr
            if approach < 0 or approach > float(cfg.get("continuation_arm_distance_atr", 0.45)):
                continue
            chk = None
            status = "ARMED"
            evidence = [f"Trend-aligned {base_bars}-bar compression base ({base_width / atr:.2f} ATR wide)",
                        f"Price is {approach:.2f} ATR from the {'high' if d == 1 else 'low'} boundary; waiting for a clean break"]
        out.append(dict(strategy="SWING", setup="CONTINUATION_BREAK", dir=d, status=status,
                        ref_idx=int(base_start), trigger=float(trigger), anchor=float(anchor),
                        inv_level=float(anchor), level=float(trigger), level_kind="RANGE_BOUNDARY", major=True,
                        zone=(base_lo, base_hi), zone_kind="BASE_RANGE",
                        zone_meta={"base_width_atr": float(base_width / atr), "base_bars": base_bars},
                        prior_runs=0, entry_dist_atr=float(distance_atr), overlap=False,
                        evidence=evidence, confirm=chk, sweep_dir=0))
    return out



def momentum_continuation_candidates(df, atr, cfg, trend_ctx):
    """V26: detect directional expansion without requiring a compact consolidation base.

    A setup may arm just before a prior swing/range boundary is broken, or qualify
    on the latest completed candle after a fresh breakout. Large extensions are
    not chased; the detector waits for a new pause/retest instead.
    """
    n = len(df)
    lookback = int(cfg.get("momentum_lookback", 6))
    if n < max(35, lookback + 5) or not np.isfinite(atr) or atr <= 0:
        return []
    H, L, C, O = (df[k].to_numpy(dtype=float) for k in ("High", "Low", "Close", "Open"))
    last = n - 1
    prior_hi = float(np.max(H[last-lookback:last]))
    prior_lo = float(np.min(L[last-lookback:last]))
    rng = max(float(H[last] - L[last]), 1e-9)
    body = abs(float(C[last] - O[last])) / rng
    close_loc = (float(C[last]) - float(L[last])) / rng
    recent_move = abs(float(C[last]) - float(C[max(0, last-3)])) / atr
    e20 = float(df.EMA20.iloc[-1]) if "EMA20" in df else np.nan
    e50 = float(df.EMA50.iloc[-1]) if "EMA50" in df else np.nan
    trend, htf = int(trend_ctx.get("trend", 0)), int(trend_ctx.get("htf_dir", 0))
    out = []
    for d, boundary, anchor in ((1, prior_hi, float(np.min(L[last-lookback:last]))),
                                (-1, prior_lo, float(np.max(H[last-lookback:last])))):
        aligned = ((np.isfinite(e20) and np.isfinite(e50) and
                    ((e20 >= e50 and C[last] >= e20) if d == 1 else (e20 <= e50 and C[last] <= e20)))
                   or trend == d or htf == d)
        if not aligned:
            continue
        crossed = C[last] > boundary if d == 1 else C[last] < boundary
        extension = max(0.0, ((float(C[last]) - boundary) * d) / atr)
        directional_candle = (C[last] > O[last] and close_loc >= float(cfg.get("momentum_min_close_loc", .62))) if d == 1 else (C[last] < O[last] and close_loc <= 1.0-float(cfg.get("momentum_min_close_loc", .62)))
        if crossed:
            if extension > float(cfg.get("momentum_max_extension_atr", 1.65)):
                continue
            if recent_move < float(cfg.get("momentum_min_move_atr", .75)) or body < float(cfg.get("momentum_min_body", .30)) or not directional_candle:
                continue
            chk = confirmation_check(df, d, boundary, atr)
            if not chk.get("ok"):
                continue
            status = "CONFIRMED"
            evidence = [f"Fresh {('bullish' if d == 1 else 'bearish')} momentum expansion beyond the prior {lookback}-bar boundary",
                        f"Recent {recent_move:.2f} ATR directional movement; candle body {body:.0%}, close location {close_loc:.0%}",
                        "Independent momentum path: no compact-base requirement"]
        else:
            approach = ((boundary - float(C[last])) * d) / atr
            if approach < 0 or approach > float(cfg.get("momentum_arm_distance_atr", .35)):
                continue
            # Early heads-up only when price is moving toward the boundary; final
            # 5m confirmation remains mandatory in the live trigger monitor.
            directional_pressure = (C[last] >= O[last] and close_loc >= .50) if d == 1 else (C[last] <= O[last] and close_loc <= .50)
            if not directional_pressure:
                continue
            status, chk = "ARMED", None
            evidence = [f"Price approaching prior {lookback}-bar {'high' if d == 1 else 'low'} with directional pressure",
                        f"Boundary is {approach:.2f} ATR away; waiting for a completed 5-minute confirmation"]
        out.append(dict(strategy="SWING", setup="MOMENTUM_CONTINUATION", dir=d, status=status,
                        ref_idx=int(last-lookback + (int(np.argmax(H[last-lookback:last])) if d == 1 else int(np.argmin(L[last-lookback:last])))), trigger=float(boundary), anchor=float(anchor),
                        inv_level=float(anchor), level=float(boundary), level_kind="MOMENTUM_BOUNDARY", major=True,
                        zone=None, zone_kind="MOMENTUM_RANGE", zone_meta={"lookback": lookback, "recent_move_atr": float(recent_move), "extension_atr": float(extension)},
                        prior_runs=0, entry_dist_atr=float(extension if crossed else max(0.0, ((boundary-float(C[last]))*d)/atr)),
                        overlap=False, evidence=evidence, confirm=chk, sweep_dir=0))
    return out

def ema_retest_candidates(df, atr, cfg):
    """SCALP: pullback to a rising/falling EMA20 inside an EMA20>EMA50 trend. The touch candle only ARMS the setup;
    the NEXT closed candle must confirm."""
    n = len(df)
    out = []
    if n < 60:
        return out
    last_i = n - 1
    H, L, C = df.High.values, df.Low.values, df.Close.values
    e20, e50 = df.EMA20.values, df.EMA50.values
    rng = np.maximum(H - L, 1e-9)
    CL = (C - L) / rng
    extended = abs(C[last_i] - e20[last_i]) > 1.25 * atr
    for d in (1, -1):
        for k in (last_i - 1, last_i):
            if d == 1:
                stack = e20[k] > e50[k] and C[k] > e50[k]
                touch = L[k] <= e20[k] + 0.15 * atr and C[k] >= e20[k] and CL[k] >= 0.45
            else:
                stack = e20[k] < e50[k] and C[k] < e50[k]
                touch = H[k] >= e20[k] - 0.15 * atr and C[k] <= e20[k] and CL[k] <= 0.55
            if not (stack and touch and (e20[k] - e20[k - 3]) * d > 0):
                continue
            trigger = float(H[k]) if d == 1 else float(L[k])
            if extended:
                if k == last_i - 1:
                    out.append(dead_candidate("SCALP", "EMA_RETEST", d, "LATE",
                                              f"EMA20 pullback ({e20[k]:,.1f}): price closed {abs(C[last_i] - e20[last_i]) / atr:.1f} ATR away from the EMA20 (limit 1.25) - the move is already extended, so entering now would be chasing", k))
                continue
            if k == last_i:
                status, chk = "ARMED", None
            else:
                chk = confirmation_check(df, d, trigger, atr)
                if not chk["ok"]:
                    out.append(dead_candidate("SCALP", "EMA_RETEST", d, "FAILED",
                                              f"EMA20 pullback ({e20[k]:,.1f}): the confirmation candle was too weak - " + "; ".join(chk["fails"]), k))
                    continue
                status = "CONFIRMED"
            anchor = float(min(L[k], L[last_i])) if d == 1 else float(max(H[k], H[last_i]))
            out.append(dict(
                strategy="SCALP", setup="EMA_RETEST", dir=d, status=status, ref_idx=int(k), trigger=trigger,
                anchor=anchor, inv_level=float(e50[last_i]), level=float(e20[k]), level_kind="EMA20", major=False,
                zone=None, zone_kind=None, zone_meta={}, prior_runs=0, entry_dist_atr=0.0, overlap=False,
                evidence=[f"EMA20 ({e20[k]:,.1f}) pullback rejected inside an EMA20/EMA50 {'up' if d == 1 else 'down'}trend"],
                confirm=chk, sweep_dir=0))
    return out


def analyse_orb(df, session_ctx, atr, cfg, struct, recent_sweeps, bar_min):
    """15-minute Opening-Range Breakout research setup with TRANSPARENT scoring.
    A trade needs: close beyond the range -> retest that holds -> a later confirmation candle."""
    info = dict(available=False, state="UNAVAILABLE", direction=0, orh=np.nan, orl=np.nan, items=[], score=0.0,
                max_score=11.0, threshold=np.nan, note="", vix_regime=cfg.get("vix_regime", "NORMAL"),
                status=None, breakout_time=None, retest_status="-", follow_through=0, failed_direction=0)
    orh, orl = session_ctx.get("orb_high", np.nan), session_ctx.get("orb_low", np.nan)
    if bar_min > 15:
        info["note"] = "Opening-range breakout needs a 5m / 15m chart (opening range = 09:15-09:30)."
        return info, None
    if not (np.isfinite(orh) and np.isfinite(orl)):
        info["note"] = "Opening range is not available for the latest session."
        return info, None
    info.update(available=True, orh=float(orh), orl=float(orl))
    n = len(df)
    last_i = n - 1
    H, L, C = df.High.values, df.Low.values, df.Close.values
    dates = df.index.date
    mod = np.asarray(df.index.hour) * 60 + np.asarray(df.index.minute)
    pos = [int(p) for p in np.flatnonzero(dates == dates[-1]) if mod[p] >= 9 * 60 + 30]
    tol = 0.25 * atr
    brk, failed = None, None
    for p in pos:
        c = C[p]
        if brk is not None:
            if brk[1] == 1 and c < orh - tol:
                failed, brk = (p, 1), None
            elif brk[1] == -1 and c > orl + tol:
                failed, brk = (p, -1), None
        if brk is None:
            if c > orh:
                brk = (p, 1)
            elif c < orl:
                brk = (p, -1)
    thr = float(cfg.get("orb_min_score", 6.0))
    vix = cfg.get("vix_regime", "NORMAL")
    thr += 1.0 if vix == "HIGH" else 0.5 if vix == "LOW" else 0.0
    info["threshold"] = thr
    vix_note = {"HIGH": "India VIX > 18: whipsaw risk, threshold raised by 1.0",
                "LOW": "India VIX < 13: breakouts often lack follow-through, threshold raised by 0.5",
                "NORMAL": "India VIX 13-18: normal regime"}.get(vix, "")
    info["note"] = vix_note
    if brk is None:
        if failed is not None and failed[0] >= last_i - 6:
            info["state"] = f"FAILED BREAKOUT {'UP' if failed[1] == 1 else 'DOWN'} - closed back inside the range"
            info["failed_direction"] = failed[1]
        else:
            info["state"] = "INSIDE OPENING RANGE / NO ACTIVE BREAKOUT"
        return info, None

    bp, d = brk
    info["direction"] = d
    info["breakout_time"] = str(df.index[bp])
    lvl = orh if d == 1 else orl
    after = list(range(bp + 1, n))
    beyond = [p for p in after if (C[p] > lvl if d == 1 else C[p] < lvl)]
    info["follow_through"] = len(beyond)
    touches = [p for p in after if (L[p] <= lvl + tol if d == 1 else H[p] >= lvl - tol)]
    name = "UP" if d == 1 else "DOWN"
    status, chk, trigger, run_excl, interaction = None, None, np.nan, [], []
    if not touches:
        info["state"] = f"BREAKOUT {name} - AWAITING RETEST"
        info["retest_status"] = "Not yet retested"
    else:
        runs = _runs(touches)
        run = runs[-1]
        if run[-1] < last_i - 6:
            info["state"] = f"BREAKOUT {name} - retest older than 6 bars, no fresh entry"
            info["retest_status"] = "Stale retest"
        else:
            run_excl = [t for t in run if t < last_i]
            if not run_excl:
                interaction = [last_i]
                trigger = float(H[last_i]) if d == 1 else float(L[last_i])
                status = "ARMED"
                info["state"] = f"BREAKOUT {name} - RETEST IN PROGRESS, awaiting confirmation candle"
                info["retest_status"] = "Retesting now"
            else:
                interaction = run_excl
                rb = min(run_excl, key=lambda t: L[t]) if d == 1 else max(run_excl, key=lambda t: H[t])
                trigger, early = micro_trigger(df, d, rb, atr)
                if early:
                    info["state"] = f"BREAKOUT {name} - confirmation already happened earlier (no chasing)"
                    info["retest_status"] = "Held, move already started"
                else:
                    chk = confirmation_check(df, d, trigger, atr)
                    status = "CONFIRMED" if chk["ok"] else "ARMED"
                    info["state"] = (f"BREAKOUT {name} - RETEST HELD, CONFIRMED" if chk["ok"]
                                     else f"BREAKOUT {name} - RETEST HELD, awaiting confirmation candle")
                    info["retest_status"] = "Held"
    info["status"] = status

    # ---- transparent ORB score ----
    items = []

    def put(label, pts, mx, note=""):
        items.append(dict(label=label, pts=float(pts), max=float(mx), note=note))

    body = abs(C[bp] - df.Open.values[bp]) / max(H[bp] - L[bp], 1e-9)
    cl = (C[bp] - L[bp]) / max(H[bp] - L[bp], 1e-9)
    put("Close beyond opening range", 1, 1, f"breakout candle {df.index[bp]:%H:%M} closed {C[bp]:,.1f}")
    strong = body >= 0.5 and (cl >= 0.65 if d == 1 else cl <= 0.35)
    put("Breakout candle body strength", 1 if strong else 0, 1, f"body {body:.0%}, close at {cl:.0%} of range")
    vr = float(df["VolRatio"].iloc[bp]) if "VolRatio" in df else np.nan
    mult = float(cfg.get("orb_volume_mult", 1.5))
    if np.isfinite(vr) and float(df.Volume.iloc[bp]) > 0:
        put(f"Volume > {mult:.1f}x 20-bar average", 1 if vr >= mult else 0, 1, f"{vr:.2f}x")
    else:
        put(f"Volume > {mult:.1f}x 20-bar average", 0, 1, "n/a - volume unavailable for this instrument")
    vw = df.VWAP.iloc[-1]
    put("VWAP alignment", 1 if (pd.notna(vw) and ((C[last_i] > vw) if d == 1 else (C[last_i] < vw))) else 0, 1, "price vs session VWAP")
    e20, e50 = df.EMA20.iloc[-1], df.EMA50.iloc[-1]
    ema_ok = (C[last_i] > e20 > e50) if d == 1 else (C[last_i] < e20 < e50)
    put("EMA alignment (price / EMA20 / EMA50)", 1 if ema_ok else 0, 1)
    sw = [s for s in recent_sweeps if s["dir"] == d and bp - 12 <= s["idx"] <= bp + 1]
    put("Liquidity sweep before breakout", 1 if sw else 0, 1, sw[0]["level_kind"] if sw else "none found")
    evs = struct["events_ext"][-4:] + struct["events_int"][-6:]
    put("Market-structure confirmation (BOS/CHoCH)", 1 if any(e["dir"] == d and e["b"] >= bp - 1 for e in evs) else 0, 1)
    put("Retest of breakout level held", 1 if touches and status is not None else 0, 1, info["retest_status"])
    put("Confirmation candle after retest", 1 if status == "CONFIRMED" else 0, 1)
    put("Follow-through closes beyond level (>=2)", 1 if len(beyond) >= 2 else 0, 1, f"{len(beyond)} close(s)")
    oi = (cfg.get("oi_orb_support") or {}).get(d) if isinstance(cfg.get("oi_orb_support"), dict) else None
    if oi is None:
        put("Option OI supports breakout (optional)", 0, 1, "n/a - needs timestamped OI history")
    else:
        put("Option OI supports breakout (optional)", 1 if oi else 0, 1, "call OI falling & put OI rising" if d == 1 else "put OI falling & call OI rising")
    info["items"] = items
    info["score"] = float(sum(i["pts"] for i in items))

    cand = None
    if status is not None:
        span = interaction + [last_i]
        anchor = float(min(L[t] for t in span)) if d == 1 else float(max(H[t] for t in span))
        cand = dict(
            strategy="SCALP", setup="ORB_RETEST", dir=d, status=status, ref_idx=int(interaction[0]), trigger=float(trigger),
            anchor=anchor, inv_level=float(lvl - tol if d == 1 else lvl + tol), level=float(lvl),
            level_kind="ORH" if d == 1 else "ORL", major=True, zone=None, zone_kind=None, zone_meta={}, prior_runs=0,
            entry_dist_atr=0.0, overlap=False, confirm=chk, sweep_dir=0,
            evidence=[f"Opening-range {'high' if d == 1 else 'low'} {lvl:,.1f} broken at {df.index[bp]:%H:%M}, retested and held",
                      f"ORB evidence score {info['score']:.0f}/{info['max_score']:.0f} (needs {thr:.1f})"])
        if info["score"] < thr:
            cand["extra_reject"] = f"ORB evidence score {info['score']:.0f} < {thr:.1f}"
    return info, cand


def lab_candidates(df, atr, cfg, session_ctx, market_levels, bar_min):
    """BASELINE strategies (simple, frequent, no zones): used to benchmark the SMC setups on your real data.
    LAB_ORB_BREAK  - first close beyond the 15-minute opening range (09:30-11:30)
    LAB_EMA_TREND  - pullback to EMA20 inside an EMA20/EMA50 trend, resumed by a close beyond the previous candle
    LAB_PDH_BREAK  - first close beyond the previous-day high / low (09:45-13:30)
    They are traded as SCALP setups with the same stop / target / room / risk gates, but WITHOUT the quality-score threshold."""
    names = set(cfg.get("lab_setups") or [])
    out = []
    n = len(df)
    if not names or n < 60:
        return out
    last_i = n - 1
    H, L, C, O = df.High.values, df.Low.values, df.Close.values, df.Open.values
    ts = df.index[-1]
    mod_close = ts.hour * 60 + ts.minute + bar_min
    today_pos = np.flatnonzero(df.index.date == df.index.date[-1])
    mod = np.asarray(df.index.hour) * 60 + np.asarray(df.index.minute)
    rng_ok = (H[last_i] - L[last_i]) <= 2.0 * atr

    def mk(setup, d, trigger, anchor, inv, level, label, ev):
        return dict(strategy="SCALP", setup=setup, dir=d, status="CONFIRMED", ref_idx=max(last_i - 1, 0), trigger=float(trigger),
                    anchor=float(anchor), inv_level=float(inv), level=float(level), level_kind=label, major=False, zone=None, zone_kind=None,
                    zone_meta={}, prior_runs=0, entry_dist_atr=0.0, overlap=False, evidence=[ev],
                    confirm=confirmation_check(df, d, trigger, atr), sweep_dir=0)

    def first_break(d, lvl, before):
        beyond_now = (C[last_i] > lvl + 0.05 * atr) if d == 1 else (C[last_i] < lvl - 0.05 * atr)
        already = any((C[p] > lvl) if d == 1 else (C[p] < lvl) for p in before)
        dir_ok = (C[last_i] > O[last_i]) if d == 1 else (C[last_i] < O[last_i])
        return beyond_now and not already and dir_ok and rng_ok

    if "LAB_ORB_BREAK" in names and bar_min <= 15 and 9 * 60 + 30 <= mod_close <= 11 * 60 + 30:
        orh, orl = session_ctx.get("orb_high", np.nan), session_ctx.get("orb_low", np.nan)
        if np.isfinite(orh) and np.isfinite(orl):
            after = [p for p in today_pos if mod[p] >= 9 * 60 + 30 and p < last_i]
            for d, lvl in ((1, orh), (-1, orl)):
                if first_break(d, lvl, after):
                    out.append(mk("LAB_ORB_BREAK", d, lvl, L[last_i] if d == 1 else H[last_i], lvl, lvl, "ORH" if d == 1 else "ORL",
                                  f"First close beyond the opening-range {'high' if d == 1 else 'low'} {lvl:,.1f}"))
    if "LAB_EMA_TREND" in names:
        e20, e50 = df.EMA20.values, df.EMA50.values
        for d in (1, -1):
            trend = (e20[last_i] > e50[last_i] and C[last_i] > e50[last_i]) if d == 1 else (e20[last_i] < e50[last_i] and C[last_i] < e50[last_i])
            if not trend:
                continue
            touched = any((L[k] <= e20[k] + 0.1 * atr) if d == 1 else (H[k] >= e20[k] - 0.1 * atr) for k in range(last_i - 4, last_i))
            resume = (C[last_i] > H[last_i - 1] and C[last_i] > O[last_i] and C[last_i] > e20[last_i]) if d == 1 else \
                     (C[last_i] < L[last_i - 1] and C[last_i] < O[last_i] and C[last_i] < e20[last_i])
            fresh = (C[last_i - 1] <= H[last_i - 2]) if d == 1 else (C[last_i - 1] >= L[last_i - 2])
            if touched and resume and fresh and rng_ok:
                anchor = float(L[last_i - 4:last_i + 1].min()) if d == 1 else float(H[last_i - 4:last_i + 1].max())
                out.append(mk("LAB_EMA_TREND", d, H[last_i - 1] if d == 1 else L[last_i - 1], anchor, anchor, e20[last_i], "EMA20",
                              "Trend pullback to EMA20 resumed (close beyond the previous candle)"))
    if "LAB_PDH_BREAK" in names and 9 * 60 + 45 <= mod_close <= 13 * 60 + 30:
        before = [p for p in today_pos if p < last_i]
        for d, key in ((1, "previous_day_high"), (-1, "previous_day_low")):
            lvl = market_levels.get(key, np.nan)
            if np.isfinite(lvl) and first_break(d, lvl, before):
                out.append(mk("LAB_PDH_BREAK", d, lvl, L[last_i] if d == 1 else H[last_i], lvl, lvl, "PDH" if d == 1 else "PDL",
                              f"First close beyond the previous-day {'high' if d == 1 else 'low'} {lvl:,.1f}"))
    return out


def collect_obstacles(df, struct, liq, market_levels, session_ctx, obs, fvgs, d):
    """Opposing structure between entry and target: if it is too close, the trade has no room."""
    H, L = df.High.values, df.Low.values
    n = len(df)
    out = []
    if d == 1:
        out += [(float(H[k]), "Swing High") for k in struct["sh_ext"][-12:]]
        out += [(float(e["price"]), "EQH") for e in liq.get("eq_highs", [])[-4:]]
        for key, lbl in (("previous_day_high", "PDH"), ("previous_week_high", "PWH")):
            v = market_levels.get(key, np.nan)
            if np.isfinite(v):
                out.append((float(v), lbl))
        if np.isfinite(session_ctx.get("orb_high", np.nan)):
            out.append((float(session_ctx["orb_high"]), "ORH"))
        out += [(float(o["bot"]), "Bearish OB") for o in obs if o["dir"] == -1 and not o["invalidated"]]
        out += [(float(g["bot"]), "Bearish FVG") for g in fvgs if g["dir"] == -1 and not g["invalidated"] and not g["filled"] and g["i"] >= n - 150]
    else:
        out += [(float(L[k]), "Swing Low") for k in struct["sl_ext"][-12:]]
        out += [(float(e["price"]), "EQL") for e in liq.get("eq_lows", [])[-4:]]
        for key, lbl in (("previous_day_low", "PDL"), ("previous_week_low", "PWL")):
            v = market_levels.get(key, np.nan)
            if np.isfinite(v):
                out.append((float(v), lbl))
        if np.isfinite(session_ctx.get("orb_low", np.nan)):
            out.append((float(session_ctx["orb_low"]), "ORL"))
        out += [(float(o["top"]), "Bullish OB") for o in obs if o["dir"] == 1 and not o["invalidated"]]
        out += [(float(g["top"]), "Bullish FVG") for g in fvgs if g["dir"] == 1 and not g["invalidated"] and not g["filled"] and g["i"] >= n - 150]
    return out


def build_plan(df, cand, atr, cfg, strat, obstacles):
    """Structural stop (+buffer, ATR protection), bounded risk, targets and room check. Returns (plan, reason)."""
    d = cand["dir"]
    entry = float(df.Close.iloc[-1])
    chk = cand.get("confirm") or {}
    if chk.get("confirm_type") == "TOUCH_AND_HOLD" and np.isfinite(float(cand.get("trigger", np.nan))):
        entry = float(cand["trigger"])
    buf = max(float(cfg.get("stop_buffer_atr", 0.35)) * atr, 1.0)
    stop = cand["anchor"] - buf if d == 1 else cand["anchor"] + buf
    risk = (entry - stop) * d
    if risk <= 0:
        return None, "Structural stop is not on the protective side of entry"
    key = strat.lower()
    min_r = float(cfg[f"{key}_min_risk_atr"]) * atr
    max_r = float(cfg[f"{key}_max_risk_atr"]) * atr
    notes = []
    stop_mode = "STRUCTURAL"
    structural_atr = risk / atr
    if risk < min_r:
        # Widen a too-tight stop to the ATR noise floor; never tighten a structural stop to fit a rupee budget.
        stop, risk = entry - d * min_r, min_r
        notes.append("stop widened to the ATR-protection minimum")
    elif risk > max_r:
        # A wide but structurally valid stop is retained. Affordability is checked separately using the actual CE/PE
        # premium, current lot size, costs and the user's rupee risk budget. Do not substitute a closer candle stop.
        notes.append(f"structural stop retained at {risk / atr:.1f} ATR (profile reference {max_r / atr:.1f} ATR); check option-premium affordability separately")
    quick = str(cfg.get("target_style", "STANDARD")).upper() == "QUICK"
    if strat == "SWING":
        t1_r, t2_r = (0.8, 1.4) if quick else (1.5, max(2.5, float(cfg.get("min_rr", 2.0))))
    else:
        t1_r, t2_r = (0.6, 1.0) if quick else (1.0, 1.8)
    room_min = float(cfg.get("continuation_room_r", 0.45)) if cand.get("setup") == "CONTINUATION_BREAK" else (float(cfg.get("swing_room_r", 0.75)) if strat == "SWING" else float(cfg.get("scalp_room_r", 0.70)))
    if quick:
        room_min = min(room_min, t2_r)
    ahead = sorted(((p - entry) * d, lbl, p) for p, lbl in obstacles if (p - entry) * d > 0)
    nearest = ahead[0] if ahead else None
    if nearest:
        dist_r = nearest[0] / risk
        if dist_r < room_min:
            return None, f"Insufficient clean space: nearest {nearest[1]} at {nearest[2]:,.1f} leaves {dist_r:.2f}R; this profile requires at least {room_min:.2f}R. This is an obstacle-room filter, not the target R:R."
        if dist_r < t1_r:
            achievable_t1_r = round(dist_r * 0.95, 2)  # leave a small buffer before the obstacle
            min_t1_r = float(cfg.get("min_t1_rr", 0.8 if quick else 1.5))
            if achievable_t1_r + 1e-9 < min_t1_r:
                return None, (f"T1 reward/risk rejected: nearest {nearest[1]} at {nearest[2]:,.1f} "
                              f"allows only {achievable_t1_r:.2f}R before the obstacle; minimum is {min_t1_r:.2f}R. "
                              "The model will not shorten T1 or disguise an unfavourable trade.")
            t1_r = achievable_t1_r
            notes.append(f"T1 placed before {nearest[1]} while retaining at least {min_t1_r:.2f}R")
        if dist_r < t2_r:
            if strat == "SCALP":
                t2_r = max(t1_r + 0.2, round(dist_r * 0.98, 2))
                notes.append("T2 limited by the same obstacle (scalp)")
            else:
                notes.append(f"T2 lies beyond {nearest[1]} {nearest[2]:,.1f} (runner - trail or exit there)")
    return dict(entry=entry, stop=float(stop), target1=float(entry + d * t1_r * risk), target2=float(entry + d * t2_r * risk),
                risk=float(risk), risk_atr=float(risk / atr), risk_pct=float(100.0 * risk / entry), stop_mode=stop_mode,
                t1_r=float(t1_r), t2_r=float(t2_r), rr=float(t2_r), notes=notes,
                nearest_obstacle=(f"{nearest[1]} {nearest[2]:,.1f} ({nearest[0] / risk:.1f}R away)" if nearest else "none nearby"),
                nearest_obstacle_price=(float(nearest[2]) if nearest else np.nan),
                nearest_obstacle_distance=(float(nearest[0]) if nearest else np.nan)), ""


def score_candidate(df, cand, ctx):
    """Transparent rule-based quality checklist (max 13). NOT a probability."""
    d, strat = cand["dir"], cand["strategy"]
    n = ctx["n"]
    items = []

    def put(label, pts, mx, note=""):
        items.append(dict(label=label, pts=float(pts), max=float(mx), note=note))

    htf = ctx["htf_dir"]
    if htf == d:
        put("Higher-timeframe bias", 2, 2, f"aligned ({ctx['htf_source']})")
    elif htf == 0:
        put("Higher-timeframe bias", 0, 2, f"neutral / mixed ({ctx['htf_source']})")
    else:
        put("Higher-timeframe bias", -2 if strat == "SWING" else -1, 2, f"CONFLICT with higher timeframe ({ctx['htf_source']})")

    if cand["setup"] == "SWEEP_RECLAIM":
        put("Liquidity sweep + reclaim", 2.0 if cand["major"] else 1.0, 2, f"{cand['level_kind']} swept")
    elif cand["setup"] == "CONTINUATION_BREAK":
        put("Liquidity sweep before setup", 0.0, 2, "not required for a range-break continuation")
    else:
        rs = [s for s in ctx["recent_sweeps"] if s["dir"] == d]
        put("Liquidity sweep before setup", 1.5 if any(s["major"] for s in rs) else 1.0 if rs else 0.0, 2,
            (rs[-1]["level_kind"] + " swept recently") if rs else "no recent sweep")

    z, znote = 0.0, ""
    meta = cand["zone_meta"]
    if cand["setup"] == "OB_RETEST":
        z = (meta.get("quality_score", 1) - 1) * 0.5
        znote = f"OB quality {meta.get('quality_score', 1)}/5 ({meta.get('strength', '')})"
    elif cand["setup"] == "FVG_RETEST":
        z = 0.5 + (0.5 if meta.get("gap_atr_ratio", 0) >= 0.5 else 0.0) + (0.5 if meta.get("disp_ratio", 0) >= 1.0 else 0.0)
        znote = f"FVG {meta.get('gap_atr_ratio', 0):.2f}x ATR gap"
    elif cand["setup"] == "PULLBACK_RETEST":
        z, znote = 1.0, meta.get("zone_label", "trend pullback zone")
    elif cand["setup"] == "ORB_RETEST":
        z, znote = 1.0, "key-level retest (opening range)"
    elif cand["setup"] == "EMA_RETEST":
        z, znote = 0.5, "EMA20 retest"
    elif cand["setup"] == "SWEEP_RECLAIM" and cand.get("zone_conf"):
        z, znote = 1.0, "sweep occurred at an OB/FVG"
    elif cand["setup"] == "CONTINUATION_BREAK":
        width = float(meta.get("base_width_atr", 99.0))
        z = 1.0 if width <= 2.0 else 0.5
        znote = f"compressed base range ({width:.2f} ATR)"
    if cand.get("overlap"):
        z += 0.5
        znote += " + OB/FVG overlap"
    if cand.get("prior_runs", 0) >= 1:
        z -= 0.5
        znote += " (zone already retested before)"
    put("Zone / level quality", max(0.0, min(2.0, z)), 2, znote or "no zone")

    pts, notes = 0.0, []
    if ctx["events_ext"]:
        ev = ctx["events_ext"][-1]
        age = n - 1 - ev["b"]
        if ev["dir"] == d and age <= 40:
            pts += 1.0
            notes.append(f"{ev['label']} {age} bars ago")
        elif ev["dir"] != d and age <= 20:
            pts -= 1.0
            notes.append(f"opposing {ev['label']} {age} bars ago")
    if any(e["dir"] == d and e["b"] >= cand["ref_idx"] for e in ctx["events_int"][-6:]):
        pts += 1.0
        notes.append("internal structure shift after the setup")
    if ctx["regime"] == "CONSOLIDATION" and cand["setup"] != "SWEEP_RECLAIM":
        pts -= 1.0
        notes.append("consolidation regime")
    put("Market structure (BOS / CHoCH / MSS)", max(-1.0, min(2.0, pts)), 2, "; ".join(notes) or "no aligned structure event")

    hi, lo, px = ctx["dr_high"], ctx["dr_low"], ctx["px"]
    trend_aligned = ctx["ema_dir"] == d and (ctx["htf_dir"] == d or ctx["trend"] == d)
    if cand["setup"] == "CONTINUATION_BREAK":
        put("Continuation alignment", 1.0 if trend_aligned else 0.5, 1,
            "EMA and higher-timeframe trend aligned; continuation is evaluated separately from pullback depth")
    elif cand["setup"] != "SWEEP_RECLAIM" and trend_aligned and np.isfinite(ctx["leg_ret"].get(d, np.nan)):
        r = ctx["leg_ret"][d]          # how much of the latest impulse leg has been given back
        pts_pb = 1.0 if 0.20 <= r <= 0.80 else 0.5 if 0.10 <= r < 0.20 else 0.0
        put("Pullback depth (trend continuation)", pts_pb, 1,
            f"{r:.0%} retracement of the latest impulse" + ("" if pts_pb else " - no real pullback (chasing) or too deep"))
    elif np.isfinite(hi) and np.isfinite(lo) and hi > lo:
        pos = (px - lo) / (hi - lo)
        fav = pos <= 0.5 if d == 1 else pos >= 0.5
        put("Discount (long) / premium (short)", 1 if fav else 0, 1, f"price at {pos:.0%} of dealing range")
    else:
        put("Discount (long) / premium (short)", 0, 1, "dealing range unavailable")

    vr = ctx["vol_ratio"]
    if ctx["vol_available"] and np.isfinite(vr):
        put("Volume on confirmation candle", 1 if vr >= 1.2 else 0.5 if vr >= 1.0 else 0, 1, f"{vr:.2f}x average")
    else:
        put("Volume on confirmation candle", 0, 1, "n/a - volume unavailable (not penalised)")

    v = (0.5 if ctx["vwap_dir"] == d else 0.0) + (0.5 if ctx["ema_dir"] == d else 0.0)
    put("VWAP / EMA20-50 alignment", v, 1, f"VWAP {'ok' if ctx['vwap_dir'] == d else 'no'}, EMA {'ok' if ctx['ema_dir'] == d else 'no'}")
    put("Session window", ctx["session_pts"], 1, ctx["session_note"])
    chk = cand.get("confirm") or {}
    put("Confirmation candle strength", chk.get("strength", 0.0), 1, ", ".join(chk.get("tags", [])) or "clean directional close")
    if cand.get("countertrend"):
        put("Countertrend risk", -0.5, 0, "Reversal evidence exists, but setup opposes more timeframe votes")
    return float(sum(i["pts"] for i in items)), items


def quality_label(score, thr):
    return "STRONG" if score >= thr + 2.0 else "MODERATE" if score >= thr else "WEAK" if score >= thr - 2.0 else "NO TRADE"


def decide_strategy(df, strat, cands, ctx, cfg, obstacle_fn):
    """Run every candidate through the gates. Returns the selected signal (or None) plus full diagnostics."""
    atr = ctx["atr"]
    thr = float(cfg["min_quality"]) if strat == "SWING" else max(3.0, float(cfg["min_quality"]) - float(cfg.get("scalp_quality_offset", 0.5)))
    base_thr, relaxed = thr, False
    # Daily-target mode: if fewer trades than the daily target were taken and it is past the relax time, lower the bar a little -
    # never below the hard quality floor, so a quiet day simply gives fewer trades instead of poor ones.
    tgt = int(cfg.get("daily_target", 0))
    if tgt > 0 and int(cfg.get("trades_today", 0)) < tgt and ctx.get("close_min", 0) >= _hhmm_to_min(cfg.get("relax_after", "11:00"), 11 * 60):
        floor_s = max(3.0, float(cfg.get("floor_quality", 6.0)) - (0.0 if strat == "SWING" else float(cfg.get("scalp_quality_offset", 0.5))))
        lowered = max(floor_s, base_thr - float(cfg.get("relax_step", 1.0)))
        if lowered < base_thr:
            thr, relaxed = lowered, True
    win_ok, win_note = ctx["window_ok"], ctx["session_note"]
    passed, rejected, armed = [], [], []
    allowed = cfg.get("allowed_setups")
    for c in cands:
        if allowed is not None and c["setup"] not in allowed and not c["setup"].startswith("LAB_") and c["status"] in ("FAILED", "LATE", "INVALIDATED"):
            continue
        if c["status"] in ("FAILED", "LATE", "INVALIDATED"):
            rejected.append(dict(c, plan=None, score=-1.0, items=[], reasons=[c.get("note", c["status"])], threshold=thr, label="NO TRADE", feat={}, nontrade=True))
            continue
        direction_ok, countertrend, direction_note = directional_setup_guard(c, ctx)
        c["countertrend"] = bool(countertrend)
        c["direction_context"] = direction_note
        if not direction_ok:
            rejected.append(dict(c, plan=None, score=-2.0, items=[], reasons=[direction_note], threshold=thr,
                                 label="DIRECTION BLOCKED", feat={}, nontrade=True, status="DIRECTION_BLOCKED"))
            continue
        if c["status"] == "ARMED":
            if allowed is None or c["setup"] in allowed:
                # Pre-score armed setups so the live 5m confirmation cannot bypass quality / obstacle / risk gates.
                arm_score, arm_items = score_candidate(df, c, ctx)
                plan_c = dict(c)
                plan_c["confirm"] = {"confirm_type": "TOUCH_AND_HOLD"}
                arm_plan, arm_plan_reason = build_plan(df, plan_c, atr, cfg, strat, obstacle_fn(c["dir"]))
                arm_gate_reasons = []
                if not win_ok:
                    arm_gate_reasons.append(win_note)
                if ctx["vol_block"]:
                    arm_gate_reasons.append("Volatility expansion guard (oversized candle / ATR spike)")
                if ctx["regime"] == "HIGH VOLATILITY / UNCERTAIN":
                    arm_gate_reasons.append("Regime is HIGH VOLATILITY / UNCERTAIN")
                if c.get("extra_reject"):
                    arm_gate_reasons.append(str(c["extra_reject"]))
                if c.get("entry_dist_atr", 0.0) > float(cfg.get("zone_max_entry_dist_atr", 1.25)):
                    arm_gate_reasons.append(f"Late entry: close is {c['entry_dist_atr']:.1f} ATR away from the zone")
                if arm_plan is None:
                    arm_gate_reasons.append(arm_plan_reason or "No valid structural stop / target plan")
                if arm_score < thr:
                    arm_gate_reasons.append(f"Quality score {arm_score:.1f} below threshold {thr:.1f}")
                rules = cfg.get("learned_rules") or []
                if rules and arm_plan is not None:
                    arm_chk = c.get("confirm") or {}
                    arm_feat = dict(setup_type=c["setup"], regime=ctx["regime"], strategy=strat,
                                    side="LONG" if c["dir"] == 1 else "SHORT", signal_min=ctx.get("close_min", 0),
                                    stop_mode=arm_plan.get("stop_mode", ""), risk_atr=arm_plan.get("risk_atr", np.nan),
                                    conf_range_atr=ctx.get("conf_range_atr", np.nan), conf_close_loc=arm_chk.get("close_loc", np.nan),
                                    conf_body=arm_chk.get("body_ratio", np.nan), quality=arm_score, **_score_cols(arm_items))
                    arm_learned_hit = learned_block_reason(rules, arm_feat)
                    if arm_learned_hit:
                        arm_gate_reasons.append(arm_learned_hit)
                c["armed_score"] = float(arm_score)
                c["armed_items"] = arm_items
                c["armed_threshold"] = float(thr)
                c["armed_quality_ok"] = bool(arm_score >= thr)
                c["armed_gate_reasons"] = arm_gate_reasons
                c["armed_plan"] = arm_plan
                c["armed_plan_reason"] = arm_plan_reason
                c["armed_anchor"] = float(c.get("anchor", np.nan))
                c["armed_atr"] = float(atr)
                c["armed_obstacles"] = list(obstacle_fn(c["dir"]))
                c["armed_stop_buffer_atr"] = float(cfg.get("stop_buffer_atr", 0.35))
                c["armed_t1_r"] = 0.8 if str(cfg.get("target_style", "STANDARD")).upper() == "QUICK" else 1.5
                c["armed_t2_r"] = 1.4 if str(cfg.get("target_style", "STANDARD")).upper() == "QUICK" else max(2.5, float(cfg.get("min_rr", 2.0)))
                armed.append(c)
            continue
        reasons = []
        if allowed is not None and c["setup"] not in allowed and not c["setup"].startswith("LAB_"):
            reasons.append(f"{c['setup']} is switched off in the sidebar ('Setups to trade')")
        if not win_ok:
            reasons.append(win_note)
        if ctx["vol_block"]:
            reasons.append("Volatility expansion guard (oversized candle / ATR spike)")
        if ctx["regime"] == "HIGH VOLATILITY / UNCERTAIN":
            reasons.append("Regime is HIGH VOLATILITY / UNCERTAIN")
        if c.get("extra_reject"):
            reasons.append(c["extra_reject"])
        if c.get("entry_dist_atr", 0.0) > float(cfg.get("zone_max_entry_dist_atr", 1.25)):
            reasons.append(f"Late entry: close is {c['entry_dist_atr']:.1f} ATR away from the zone")
        plan, why_not = build_plan(df, c, atr, cfg, strat, [] if c["setup"].startswith("LAB_") else obstacle_fn(c["dir"]))   # baselines ignore SMC levels
        if plan is None:
            reasons.append(why_not)
        score, items = score_candidate(df, c, ctx)
        if score < thr and not c["setup"].startswith("LAB_"):          # baseline strategies are judged by their results, not by the score
            reasons.append(f"Quality score {score:.1f} below threshold {thr:.1f}")
        chk = c.get("confirm") or {}
        if cfg.get("strict_confirm") and chk:
            dir_close = chk["close_loc"] if c["dir"] == 1 else 1.0 - chk["close_loc"]
            rng_atr = float(ctx.get("conf_range_atr", 0.0))
            weak = []
            if chk["body_ratio"] < 0.50:
                weak.append(f"body {chk['body_ratio']:.0%} (needs 50%+)")
            if dir_close < 0.70:
                weak.append(f"close at {dir_close:.0%} of range (needs 70%+)")
            if rng_atr > 1.5:
                weak.append(f"candle {rng_atr:.1f} ATR (over 1.5 = climactic)")
            if weak:
                reasons.append("Weak confirmation candle (strict mode): " + ", ".join(weak))
        rules = cfg.get("learned_rules") or []
        frec = dict(setup_type=c["setup"], regime=ctx["regime"], strategy=strat, side="LONG" if c["dir"] == 1 else "SHORT",
                    signal_min=ctx.get("close_min", 0), stop_mode=(plan or {}).get("stop_mode", ""), risk_atr=(plan or {}).get("risk_atr", np.nan),
                    conf_range_atr=ctx.get("conf_range_atr", np.nan), conf_close_loc=chk.get("close_loc", np.nan),
                    conf_body=chk.get("body_ratio", np.nan), quality=score, **_score_cols(items))
        if rules and plan is not None:
            hit = learned_block_reason(rules, frec)
            if hit:
                reasons.append(hit)
        rec = dict(c, plan=plan, score=score, items=items, reasons=reasons, threshold=thr, label=quality_label(score, thr), feat=frec)
        (rejected if reasons else passed).append(rec)
    signal, conflict = None, False
    if passed:
        passed.sort(key=lambda r: (r["score"], r["ref_idx"]), reverse=True)
        signal = passed[0]
        opp = [r for r in passed if r["dir"] != signal["dir"]]
        if opp and abs(opp[0]["score"] - signal["score"]) < 1.0:
            conflict, signal = True, None
    return dict(signal=signal, rejected=rejected, armed=armed, threshold=thr, base_threshold=base_thr, relaxed=relaxed, conflict=conflict, passed=passed)


def evidence_text(rec):
    parts = list(rec.get("evidence", []))
    chk = rec.get("confirm") or {}
    if chk:
        parts.append(f"Confirmation candle {chk.get('confirm_type', 'reached / held near or closed beyond')} {chk['trigger']:,.1f} (body {chk['body_ratio']:.0%}, close at {chk['close_loc']:.0%} of range"
                     + (f"; {', '.join(chk['tags'])}" if chk.get("tags") else "") + ")")
    parts += [f"{i['label']} {i['pts']:+.1f}" + (f" ({i['note']})" if i.get("note") else "") for i in rec.get("items", []) if i["pts"] > 0]
    return " | ".join(parts)


def invalidation_text(rec):
    d, lvl = rec["dir"], rec["inv_level"]
    plan = rec.get("plan") or {}
    base = f"A candle close {'below' if d == 1 else 'above'} {lvl:,.1f} invalidates the setup"
    if plan:
        base += f"; hard stop {plan['stop']:,.1f} stays fixed"
    return base




# ==============================================================================
# MAIN BIAS & CONFLUENCE ANALYSIS ENGINE
# ==============================================================================
def analyse(df, n_ext=4, n_int=2, htf_ctx=None, cfg=None):
    """
    Comprehensive SMC analysis engine (V19: adaptive obstacle room, touch-and-hold confirmation and trigger-break execution) combining:
    - Internal and External Structure
    - Order Blocks & Fair Value Gaps
    - Liquidity Intelligence (EQH/EQL & Sweeps)
    - Session Context (ORB, CPR, Volume Profile)
    - Options OI Intelligence & PCR
    - Swing trading setup logic
    """
    cfg = dict(CFG if cfg is None else cfg)
    struct = structure(df, n_ext, n_int)
    sh_ext, sl_ext = struct["sh_ext"], struct["sl_ext"]
    events_ext = struct["events_ext"]
    trend_ext = struct["trend_ext"]

    atr_val = float(df.ATR.iloc[-1]) if pd.notna(df.ATR.iloc[-1]) else 10.0

    fvg = find_fvgs(df, atr_val)
    obs = find_obs(df, events_ext, atr_val)
    liq = detect_liquidity(df, sh_ext, sl_ext, atr_val)
    session_ctx = session_strategy_context(df)
    regime, regime_evidence = _regime_core(df, struct, session_ctx)

    last, prev = df.iloc[-1], df.iloc[-2]
    px = float(last.Close)

    score, maxs, why = 0, 0, []

    def add(pts, mx, label):
        nonlocal score, maxs
        score += pts
        maxs += mx
        why.append(("🟢" if pts > 0 else "🔴" if pts < 0 else "⚪") + f" {label} ({pts:+d})")

    # 1. Trend alignment (EMA stack)
    ema_bull = bool(px > last.EMA20 and last.EMA20 > last.EMA50)
    ema_bear = bool(px < last.EMA20 and last.EMA20 < last.EMA50)
    ema200_bull = bool(px > last.EMA200)
    ema200_bear = bool(px < last.EMA200)
    trend_alignment = 1 if ema_bull else -1 if ema_bear else 0
    add(2 * trend_alignment, 2, "EMA20/50 trend " + ("bullish" if ema_bull else "bearish" if ema_bear else "mixed"))
    add(1 if ema200_bull else -1 if ema200_bear else 0, 1, "EMA200 context " + ("bullish" if ema200_bull else "bearish" if ema200_bear else "neutral"))

    # 2. Market structure confirmation
    recent_event = events_ext[-1] if events_ext and (len(df) - 1 - events_ext[-1]["b"] <= max(20, 4 * n_ext)) else None
    structure_direction = int(recent_event["dir"]) if recent_event else 0
    add(2 * structure_direction, 2, "External structure: " + (f"{recent_event['label']}" if recent_event else "No recent BOS/CHoCH"))

    # 3. Momentum (RSI, MACD, VWAP)
    r = float(last.RSI) if pd.notna(last.RSI) else 50.0
    rsi_direction = 1 if 52 < r < 70 else -1 if 30 < r < 48 else 0
    add(rsi_direction, 1, f"RSI momentum ({r:.0f})")
    macd_direction = 1 if last.HIST > 0 else -1 if last.HIST < 0 else 0
    add(macd_direction, 1, "MACD histogram " + ("positive" if macd_direction == 1 else "negative" if macd_direction == -1 else "flat"))

    vwap_direction = 1 if pd.notna(last.VWAP) and px > last.VWAP else -1 if pd.notna(last.VWAP) and px < last.VWAP else 0
    if vwap_direction:
        add(vwap_direction, 1, "Price " + ("above" if vwap_direction == 1 else "below") + " session VWAP")

    # 4. Candle psychology
    candle_direction = 1 if float(last.CloseLocation) >= 0.65 and float(last.BodyRatio) >= 0.40 else -1 if float(last.CloseLocation) <= 0.35 and float(last.BodyRatio) >= 0.40 else 0
    candle_psychology = "Buyer control" if candle_direction == 1 else "Seller control" if candle_direction == -1 else "Indecision / balanced"
    add(candle_direction, 1, f"Candle psychology: {candle_psychology} (Buyer control: {last.BuyerControlPct:.0f}%)")

    patterns = candle_patterns(df)
    pattern_direction = 0
    for p_name, p_pts in patterns:
        if p_pts:
            pattern_direction = 1 if p_pts > 0 else -1
            add(pattern_direction, 1, f"Candle pattern: {p_name}")

    # 5. Volume confirmation
    vol = df["Volume"].fillna(0)
    vol_mean = float(df["VOL_MA20"].iloc[-1]) if "VOL_MA20" in df else 0.0
    curr_vol = float(vol.iloc[-1])
    vol_ratio = (curr_vol / vol_mean) if vol_mean > 0 else np.nan
    vol_available = bool(np.isfinite(vol_ratio) and vol_mean > 0)
    vol_confirmed = bool(vol_available and vol_ratio >= 1.05)
    add(candle_direction if vol_confirmed else 0, 1, f"Volume confirmation: {'Yes' if vol_confirmed else 'Weak/Unavailable'}" + (f" ({vol_ratio:.2f}x)" if vol_available else ""))

    # 6. FVG retest and rejection
    recent_bars = df.iloc[-3:]
    bullish_fvg_candidates = []
    bearish_fvg_candidates = []
    for g in fvg:
        if len(df) - 1 - g["i"] > max(15, 4 * n_ext):
            continue
        g_mid = (g["top"] + g["bot"]) / 2.0
        if g["dir"] == 1 and not g.get("invalidated"):
            touched = ((recent_bars["Low"] <= g["top"]) & (recent_bars["High"] >= g["bot"])).any()
            rejected = px > g_mid and px > float(last.Open)
            if touched and rejected:
                bullish_fvg_candidates.append(g)
        elif g["dir"] == -1 and not g.get("invalidated"):
            touched = ((recent_bars["High"] >= g["bot"]) & (recent_bars["Low"] <= g["top"])).any()
            rejected = px < g_mid and px < float(last.Open)
            if touched and rejected:
                bearish_fvg_candidates.append(g)

    bullish_zone = max(bullish_fvg_candidates, key=lambda z: z["i"]) if bullish_fvg_candidates else None
    bearish_zone = max(bearish_fvg_candidates, key=lambda z: z["i"]) if bearish_fvg_candidates else None
    fvg_direction = 1 if bullish_zone and not bearish_zone else -1 if bearish_zone and not bullish_zone else 0
    add(fvg_direction, 1, "FVG retest + rejection: " + ("Bullish confirmed" if fvg_direction == 1 else "Bearish confirmed" if fvg_direction == -1 else "None active"))

    # 7. Order block retest and rejection
    active_bull_obs = [ob for ob in obs if ob["dir"] == 1 and not ob["invalidated"]]
    active_bear_obs = [ob for ob in obs if ob["dir"] == -1 and not ob["invalidated"]]
    ob_bull_retest = any(float(last.Low) <= ob["top"] and px > ob["bot"] and px > float(last.Open) for ob in active_bull_obs[-3:])
    ob_bear_retest = any(float(last.High) >= ob["bot"] and px < ob["top"] and px < float(last.Open) for ob in active_bear_obs[-3:])
    ob_direction = 1 if ob_bull_retest and not ob_bear_retest else -1 if ob_bear_retest and not ob_bull_retest else 0
    if ob_direction:
        add(ob_direction, 1, "Order Block retest + bounce: " + ("Bullish OB" if ob_direction == 1 else "Bearish OB"))

    # 8. Liquidity sweep confirmation
    sweep_direction = 1 if liq["has_bullish_sweep"] else -1 if liq["has_bearish_sweep"] else 0
    add(2 * sweep_direction, 2, "Liquidity sweep: " + ("Sell-side sweep / Bullish reclaim" if sweep_direction == 1 else "Buy-side sweep / Bearish rejection" if sweep_direction == -1 else "No confirmed sweep"))

    # 9. Session context (ORB, CPR, Volume Profile)
    orb_dir = int(session_ctx["orb_direction"])
    cpr_dir = int(session_ctx["cpr_direction"])
    vp_dir = int(session_ctx["vp_direction"])
    add(orb_dir, 1, "Opening range (ORB): " + ("Bullish breakout" if orb_dir == 1 else "Bearish breakdown" if orb_dir == -1 else "Inside range"))
    add(cpr_dir, 1, "CPR context: " + ("Above TC (Bullish)" if cpr_dir == 1 else "Below BC (Bearish)" if cpr_dir == -1 else "Inside CPR"))
    add(vp_dir, 1, "Volume Profile vs POC: " + ("Above POC" if vp_dir == 1 else "Below POC" if vp_dir == -1 else "Neutral"))

    # 10. Fibonacci retracement levels
    fib_levels = {}
    fib_direction = 0
    confirmed_sh = [k for k in sh_ext if k <= len(df) - 1 - n_ext]
    confirmed_sl = [k for k in sl_ext if k <= len(df) - 1 - n_ext]
    prior_swing_high = float(df.High.iloc[confirmed_sh[-1]]) if confirmed_sh else np.nan
    prior_swing_low = float(df.Low.iloc[confirmed_sl[-1]]) if confirmed_sl else np.nan

    if confirmed_sh and confirmed_sl:
        hi_idx, lo_idx = confirmed_sh[-1], confirmed_sl[-1]
        sw_high = float(df.High.iloc[hi_idx])
        sw_low = float(df.Low.iloc[lo_idx])
        sw_rng = sw_high - sw_low
        if sw_rng > 0:
            if lo_idx < hi_idx:
                fib_direction = 1
                fib_levels = {
                    "38.2%": sw_high - 0.382 * sw_rng, "50.0%": sw_high - 0.50 * sw_rng,
                    "61.8%": sw_high - 0.618 * sw_rng, "78.6%": sw_high - 0.786 * sw_rng,
                    "127.2% ext": sw_high + 0.272 * sw_rng, "161.8% ext": sw_high + 0.618 * sw_rng
                }
            else:
                fib_direction = -1
                fib_levels = {
                    "38.2%": sw_low + 0.382 * sw_rng, "50.0%": sw_low + 0.50 * sw_rng,
                    "61.8%": sw_low + 0.618 * sw_rng, "78.6%": sw_low + 0.786 * sw_rng,
                    "127.2% ext": sw_low - 0.272 * sw_rng, "161.8% ext": sw_low - 0.618 * sw_rng
                }

    fib_band = [fib_levels[k] for k in ("50.0%", "61.8%", "78.6%") if k in fib_levels]
    fib_near = bool(fib_band and min(abs(px - lvl) for lvl in fib_band) <= max(0.25 * atr_val, px * 0.0004))
    fib_confluence = fib_direction if fib_near else 0
    add(fib_confluence, 1, "Fibonacci 50–78.6% confluence: " + ("Bullish golden zone" if fib_confluence == 1 else "Bearish golden zone" if fib_confluence == -1 else "Outside golden zone"))

    factors = {
        "EMA trend": (trend_alignment, 2.0),
        "Structure": (structure_direction, 2.0),
        "VWAP": (vwap_direction, 1.0),
        "Candle psychology": (candle_direction, 1.0),
        "FVG retest": (fvg_direction, 1.0),
        "OB retest": (ob_direction, 1.0),
        "Liquidity sweep": (sweep_direction, 1.5),
        "ORB": (orb_dir, 1.0),
        "CPR": (cpr_dir, 0.75),
        "Volume Profile": (vp_dir, 0.75),
        "RSI": (rsi_direction, 0.5),
        "MACD": (macd_direction, 0.5),
        "EMA200": (1 if ema200_bull else -1 if ema200_bear else 0, 0.5),
    }

    long_points = sum(weight for d, weight in factors.values() if d == 1)
    short_points = sum(weight for d, weight in factors.values() if d == -1)
    total_points = sum(weight for _, weight in factors.values())
    directional_edge = long_points - short_points
    weighted_direction = 1 if directional_edge >= 2.0 and long_points >= 4.0 else -1 if directional_edge <= -2.0 and short_points >= 4.0 else 0
    score_pct = float(np.clip(50 + 50 * (long_points - short_points) / max(total_points, 1), 0, 100))

    # Volatility Guard
    atr_series = df["ATR"].dropna()
    atr_baseline = float(atr_series.iloc[-21:-1].median()) if len(atr_series) >= 22 else atr_val
    candle_range_now = float(last.High - last.Low)
    volatility_ratio = (atr_val / atr_baseline) if atr_baseline > 0 else 1.0
    impulse_candle = bool(candle_range_now > 1.8 * atr_val)
    volatility_spike = bool(volatility_ratio > 1.8)
    volatility_block = impulse_candle or volatility_spike

    # Reversal confirmation
    ema20_slope = float(df.EMA20.iloc[-1] - df.EMA20.iloc[-4]) if len(df) >= 4 else 0.0
    bearish_checks = [px < last.EMA20, last.EMA20 < last.EMA50, last.HIST < 0, ema20_slope < 0, r < 48]
    bullish_checks = [px > last.EMA20, last.EMA20 > last.EMA50, last.HIST > 0, ema20_slope > 0, r > 52]
    fresh_bearish_choch = bool(recent_event is not None and recent_event["kind"] == "CHoCH" and recent_event["dir"] == -1 and len(df) - 1 - recent_event["b"] <= 3)
    fresh_bullish_choch = bool(recent_event is not None and recent_event["kind"] == "CHoCH" and recent_event["dir"] == 1 and len(df) - 1 - recent_event["b"] <= 3)

    bearish_reversal = bool((fresh_bearish_choch and px < last.EMA20 and last.HIST < 0 and sum(bearish_checks) >= 3) or (sum(bearish_checks) >= 4 and px < last.EMA50))
    bullish_reversal = bool((fresh_bullish_choch and px > last.EMA20 and last.HIST > 0 and sum(bullish_checks) >= 3) or (sum(bullish_checks) >= 4 and px > last.EMA50))

    bearish_long_veto = bool(candle_direction == -1 and last.HIST < 0 and structure_direction != 1 and sweep_direction != 1)
    bullish_short_veto = bool(candle_direction == 1 and last.HIST > 0 and structure_direction != -1 and sweep_direction != -1)

    long_volume_ok = bool(vol_available and (vol_ratio >= 0.80 or (vol_ratio >= 0.50 and structure_direction == 1 and candle_direction == 1)))
    short_volume_ok = bool(vol_available and (vol_ratio >= 0.80 or (vol_ratio >= 0.50 and structure_direction == -1 and candle_direction == -1)))

    dates_pa = pd.Index(df.index.date)
    today_pa = df.loc[dates_pa == dates_pa[-1]]
    prev_day_pa = df.loc[dates_pa == sorted(set(dates_pa))[-2]] if len(set(dates_pa)) >= 2 else df.iloc[0:0]
    pdh = float(prev_day_pa.High.max()) if len(prev_day_pa) else np.nan
    pdl = float(prev_day_pa.Low.min()) if len(prev_day_pa) else np.nan

    pa_sweep_bar = df.iloc[-2]
    pa_bear_sweep = bool(np.isfinite(pdh) and float(pa_sweep_bar.High) > pdh and float(pa_sweep_bar.Close) < pdh)
    pa_bull_sweep = bool(np.isfinite(pdl) and float(pa_sweep_bar.Low) < pdl and float(pa_sweep_bar.Close) > pdl)

    pa_bull_confirm = bool(pa_bull_sweep and px > float(pa_sweep_bar.High) and px > float(last.Open))
    pa_bear_confirm = bool(pa_bear_sweep and px < float(pa_sweep_bar.Low) and px < float(last.Open))

    pa_bull_cont = bool(structure_direction == 1 and fvg_direction == 1 and px > float(last.Open))
    pa_bear_cont = bool(structure_direction == -1 and fvg_direction == -1 and px < float(last.Open))

    # Legacy (V11) idea detector kept ONLY for comparison - it can no longer create a trade.
    legacy_pa_dir = 0
    legacy_pa_setup = "NONE"

    if (pa_bull_confirm or pa_bull_sweep) and px > float(last.Open) and not bearish_long_veto:
        legacy_pa_dir, legacy_pa_setup = 1, "SWEEP_REVERSAL"
    elif (pa_bear_confirm or pa_bear_sweep) and px < float(last.Open) and not bullish_short_veto:
        legacy_pa_dir, legacy_pa_setup = -1, "SWEEP_REVERSAL"
    elif pa_bull_cont and not bearish_long_veto:
        legacy_pa_dir, legacy_pa_setup = 1, "BOS_FVG_CONTINUATION"
    elif pa_bear_cont and not bullish_short_veto:
        legacy_pa_dir, legacy_pa_setup = -1, "BOS_FVG_CONTINUATION"
    elif structure_direction == 1 and candle_direction == 1 and ema_bull and not bearish_long_veto:
        legacy_pa_dir, legacy_pa_setup = 1, "STRUCTURE_CONTINUATION"
    elif structure_direction == -1 and candle_direction == -1 and ema_bear and not bullish_short_veto:
        legacy_pa_dir, legacy_pa_setup = -1, "STRUCTURE_CONTINUATION"

    # ------------------------------------------------------------------
    # CONFIRMATION-GATED SETUP ENGINE (SCALP and SWING evaluated separately)
    # A setup first ARMS a watchlist item. A completed touch-and-hold / breakout candle then needs quality + geometry.
    # ------------------------------------------------------------------
    bar_min = _bar_minutes(df)
    n_bars = len(df)
    ema20 = float(last.EMA20)
    ema20_dist_atr = abs(px - ema20) / atr_val if atr_val > 0 else 999.0
    market_levels = compute_market_levels(df)
    window_ok, session_pts, session_note = entry_window_status(df.index[-1], bar_min, cfg)

    htf_ctx_dir = htf_direction_from_context(htf_ctx)
    if htf_ctx_dir is None:
        htf_dir, htf_source = htf_direction_proxy(df, n_ext), "same-chart EMA50/200 + coarse-structure proxy"
    else:
        htf_dir, htf_source = htf_ctx_dir, "higher-timeframe EMA + structure"

    if sh_ext and sl_ext:
        _dr0 = min(sh_ext[-1], sl_ext[-1])   # current dealing range: from the earlier of the last two swings to now
        dr_high, dr_low = float(df.High.iloc[_dr0:].max()), float(df.Low.iloc[_dr0:].min())
    else:
        dr_high = dr_low = np.nan
    vw_val = last.VWAP if pd.notna(last.VWAP) else (last.VWAP_EQ if "VWAP_EQ" in df else np.nan)
    vwap_dir = 1 if (pd.notna(vw_val) and px > vw_val) else -1 if (pd.notna(vw_val) and px < vw_val) else 0
    ema_dir = 1 if ema_bull else -1 if ema_bear else 0
    ctx_vol_ratio = float(df["VolRatio"].iloc[-1]) if "VolRatio" in df and pd.notna(df["VolRatio"].iloc[-1]) else vol_ratio

    levels_scalp = collect_liquidity_levels(df, struct, liq, market_levels, session_ctx, atr_val, "SCALP")
    sweeps_all = find_recent_sweeps(df, levels_scalp, atr_val, 12)
    leg_ret = {1: np.nan, -1: np.nan}
    if sl_ext:
        _li = sl_ext[-1]
        _h, _l = float(df.High.iloc[_li:].max()), float(df.Low.iloc[_li])
        if _h - _l > 0:
            leg_ret[1] = (_h - px) / (_h - _l)
    if sh_ext:
        _hi = sh_ext[-1]
        _h, _l = float(df.High.iloc[_hi]), float(df.Low.iloc[_hi:].min())
        if _h - _l > 0:
            leg_ret[-1] = (px - _l) / (_h - _l)
    _close_ts = df.index[-1] + pd.Timedelta(minutes=bar_min)
    close_min = (_close_ts.hour * 60 + _close_ts.minute) if bar_min < 1440 else 0
    ctx = dict(conf_range_atr=float(last.CandleRange) / max(atr_val, 1e-9), close_min=close_min, trend=trend_ext, leg_ret=leg_ret, n=n_bars, atr=atr_val, htf_dir=htf_dir, htf_source=htf_source, regime=regime,
               events_ext=events_ext, events_int=struct["events_int"], dr_high=dr_high, dr_low=dr_low, px=px,
               vol_ratio=ctx_vol_ratio, vol_available=bool(vol_available), vwap_dir=vwap_dir, ema_dir=ema_dir,
               session_pts=session_pts, session_note=session_note, window_ok=window_ok,
               vol_block=bool(volatility_block), recent_sweeps=sweeps_all,
               structure_direction=int(structure_direction), candle_direction=int(candle_direction),
               sweep_direction=int(sweep_direction), fresh_choch_dir=(1 if fresh_bullish_choch else -1 if fresh_bearish_choch else 0),
               momentum_direction=int(1 if (last.HIST > 0 and r >= 50) else -1 if (last.HIST < 0 and r <= 50) else 0))

    def _zone_conf(cands):
        for c in cands:
            if c["setup"] != "SWEEP_RECLAIM" or c.get("level") is None:
                continue
            for o in obs:
                if o["dir"] == c["dir"] and not o["invalidated"] and o["bot"] - 0.3 * atr_val <= c["level"] <= o["top"] + 0.3 * atr_val:
                    c["zone_conf"] = True
            for g in fvg:
                if g["dir"] == c["dir"] and not g["invalidated"] and g["bot"] - 0.3 * atr_val <= c["level"] <= g["top"] + 0.3 * atr_val:
                    c["zone_conf"] = True
        return cands

    _trend_ctx = dict(htf_dir=htf_dir, ema_dir=ema_dir, trend=trend_ext)
    swing_cands = (_zone_conf(sweeps_to_candidates(df, sweeps_all, atr_val, cfg, "SWING"))
                   + find_zone_setups(df, obs, fvg, atr_val, cfg, struct=struct, trend_ctx=_trend_ctx)
                   + continuation_candidates(df, atr_val, cfg, _trend_ctx)
                   + momentum_continuation_candidates(df, atr_val, cfg, _trend_ctx))
    orb_info, orb_cand = analyse_orb(df, session_ctx, atr_val, cfg, struct, sweeps_all, bar_min)
    # V19 deliberately removes the separate 1m/5m scalp engine. Main/swing setups only.
    scalp_cands = []

    def obstacle_fn(direction):
        return collect_obstacles(df, struct, liq, market_levels, session_ctx, obs, fvg, direction)

    swing_dec = decide_strategy(df, "SWING", swing_cands, ctx, cfg, obstacle_fn)
    scalp_dec = dict(signal=None, rejected=[], armed=[], threshold=float(cfg.get("min_quality", 6.5)),
                     base_threshold=float(cfg.get("min_quality", 6.5)), relaxed=False, conflict=False, passed=[])
    sw, sc = swing_dec["signal"], None

    pa_dir = sw["dir"] if sw else 0
    pa_setup = sw["setup"] if sw else ("CONFLICT" if swing_dec["conflict"] else "NONE")
    pa_entry = sw["plan"]["entry"] if sw else px
    pa_stop = sw["plan"]["stop"] if sw else np.nan
    pa_risk = sw["plan"]["risk"] if sw else np.nan
    pa_target1 = sw["plan"]["target1"] if sw else np.nan
    pa_target2 = sw["plan"]["target2"] if sw else np.nan
    confirmed_signal = "LONG" if pa_dir == 1 else "SHORT" if pa_dir == -1 else "NO TRADE"

    scalp_dir = sc["dir"] if sc else 0
    scalp_setup = "DISABLED"
    scalp_signal = "REMOVED — SWING ONLY"
    scalp_entry = sc["plan"]["entry"] if sc else np.nan
    scalp_stop = sc["plan"]["stop"] if sc else np.nan
    scalp_risk = sc["plan"]["risk"] if sc else max(1.1 * atr_val, 1.0)
    scalp_t1 = sc["plan"]["target1"] if sc else np.nan
    scalp_t2 = sc["plan"]["target2"] if sc else np.nan

    confluence_factors_count = sum(1 for d_, _ in factors.values() if d_ == pa_dir)
    entry_strength = sw["label"] if sw else "NO SETUP"

    def _why_not(dec, strat_name):
        out = []
        if dec["conflict"]:
            out.append(f"{strat_name}: BUY and SELL setups both qualified with similar quality - standing aside")
        for c in dec["armed"][:3]:
            out.append(f"{strat_name} {c['setup']} {'LONG' if c['dir'] == 1 else 'SHORT'} ARMED - waiting for a closed candle to reach and hold "
                       f"{'near / above' if c['dir'] == 1 else 'near / below'} {c['trigger']:,.1f}")
        best_rej = sorted(dec["rejected"], key=lambda r: (not r.get("nontrade", False), r["score"]), reverse=True)[:3]
        for r in best_rej:
            kind = {"FAILED": "confirmation failed", "LATE": "late (move already started)", "INVALIDATED": "invalidated", "DIRECTION_BLOCKED": "blocked: wrong market direction"}.get(r["status"], "confirmed but rejected")
            out.append(f"{strat_name} {r['setup']} {'LONG' if r['dir'] == 1 else 'SHORT'} {kind}: " + "; ".join(r["reasons"]))
        if not out:
            out.append(f"{strat_name}: no liquidity sweep / zone retest / pullback setup with a confirmation candle")
        return out

    blockers = [] if sw else _why_not(swing_dec, "SWING")
    scalp_blockers = ["Scalping engine removed in V19; swing-only strategy is active."]
    if not window_ok:
        blockers.append(session_note)
        scalp_blockers.append(session_note)
    if not sw and not blockers:
        blockers.append("No confirmed setup")

    watch, seen_w = [], set()
    for strat_name, dec in (("SWING", swing_dec),):
        armed_candidates = list(dec["armed"])
        armed_sides = {int(c.get("dir", 0)) for c in armed_candidates}
        direction_conflict_note = ""
        if len(armed_sides) > 1:
            # Resolve opposing armed ideas before they reach the live monitor.
            # A documented countertrend reversal (CHoCH/sweep + directional evidence)
            # can outrank the background trend; otherwise use the dominant context and score.
            reversal = [c for c in armed_candidates if c.get("countertrend") and "reversal evidence present" in str(c.get("direction_context", "")).lower()]
            if reversal:
                winner_dir = max(reversal, key=lambda c: (float(c.get("armed_score", -999)), int(c.get("ref_idx", -1))))["dir"]
                direction_conflict_note = "Opposing candidate suppressed: an evidenced reversal setup has priority."
            else:
                context_votes = [int(htf_dir or 0), int(ema_dir or 0), int(structure_direction or 0), int(trend_ext or 0)]
                vote_sum = sum(context_votes)
                if vote_sum:
                    winner_dir = 1 if vote_sum > 0 else -1
                    direction_conflict_note = f"Opposing candidate suppressed by dominant market context ({vote_sum:+d} directional votes)."
                else:
                    side_scores = {d: max(float(c.get("armed_score", -999)) for c in armed_candidates if int(c.get("dir", 0)) == d) for d in armed_sides}
                    ordered = sorted(side_scores.items(), key=lambda item: item[1], reverse=True)
                    if len(ordered) == 2 and ordered[0][1] - ordered[1][1] >= 1.0:
                        winner_dir = ordered[0][0]
                        direction_conflict_note = "Opposing candidate suppressed by a >=1.0 point armed-quality advantage."
                    else:
                        winner_dir = 0
                        direction_conflict_note = "Opposing BUY and SELL armed setups have no clear directional edge; neither is actionable until context resolves."
            armed_candidates = [c for c in armed_candidates if int(c.get("dir", 0)) == int(winner_dir)]
            if direction_conflict_note:
                blockers.append(direction_conflict_note)
        for c in armed_candidates:
            key = (strat_name, c["setup"], c["dir"], round(c["trigger"], 1))
            if key in seen_w:
                continue
            seen_w.add(key)
            missing = (f"Higher-timeframe setup is armed. Waiting for live price to cross {c['trigger']:,.1f}, then a completed 5-minute confirmation candle; the setup timeframe candle itself does not need to close first."
                       if c.get("confirm") is None or c.get("confirm", {}).get("fails") else "Higher-timeframe context is valid; live 5-minute trigger confirmation is still required.")
            _rule = (f"5-minute entry confirmation after live touch: {'bullish' if c['dir'] == 1 else 'bearish'} close at / near / beyond {c['trigger']:,.1f}, "
                     f"body at least 25%, close in the {'upper' if c['dir'] == 1 else 'lower'} 45% of range, and range no bigger than 2.2 × 5m ATR. "
                     f"If the first 5m candle is weak, one additional 5m candle may confirm if invalidation is not hit.")
            watch.append(dict(strategy=strat_name, setup=c["setup"], dir=c["dir"], trigger=c["trigger"], inv_level=c["inv_level"],
                              detail=c["evidence"][0] if c["evidence"] else "", since=str(df.index[c["ref_idx"]]), missing=missing, rule=_rule,
                              armed_score=c.get("armed_score", np.nan), quality_threshold=c.get("armed_threshold", np.nan),
                              armed_quality_ok=c.get("armed_quality_ok", False), countertrend=c.get("countertrend", False),
                              direction_context=c.get("direction_context", ""), armed_plan=c.get("armed_plan"),
                              armed_plan_reason=c.get("armed_plan_reason", ""), armed_items=c.get("armed_items", []),
                              armed_gate_reasons=c.get("armed_gate_reasons", []), armed_anchor=c.get("armed_anchor", c.get("anchor", np.nan)),
                              armed_atr=c.get("armed_atr", atr_val), armed_obstacles=c.get("armed_obstacles", []),
                              armed_stop_buffer_atr=c.get("armed_stop_buffer_atr", cfg.get("stop_buffer_atr", 0.35)),
                              armed_t1_r=c.get("armed_t1_r", 1.5), armed_t2_r=c.get("armed_t2_r", 2.5),
                              armed_min_t1_r=c.get("armed_t1_r", 1.5),
                              last_entry_time=cfg.get("last_entry", "14:45"), open_block_min=int(cfg.get("open_block_min", 15))))

    rejections = []
    for strat_name, dec in (("SWING", swing_dec),):
        for r in dec["rejected"]:
            nt = r.get("nontrade", False)
            rejections.append(dict(strategy=strat_name, setup=r["setup"], dir=r["dir"],
                                   status={"FAILED": "CONFIRMATION FAILED", "LATE": "LATE - move already started", "INVALIDATED": "SETUP INVALIDATED", "DIRECTION_BLOCKED": "WRONG-DIRECTION SETUP BLOCKED"}.get(r["status"], "CONFIRMED but REJECTED"),
                                   score=np.nan if nt else r["score"], threshold=r["threshold"], reasons="; ".join(r["reasons"])))
        for c in dec["armed"]:
            rejections.append(dict(strategy=strat_name, setup=c["setup"], dir=c["dir"], status="ARMED (no confirmation yet)",
                                   score=np.nan, threshold=dec["threshold"],
                                   reasons=(f"needs a closed candle to reach and hold {'near / above' if c['dir'] == 1 else 'near / below'} {c['trigger']:,.1f}; last candle: "
                                            + ("; ".join(c["confirm"]["fails"]) if c.get("confirm") else "retest candle still forming"))))

    sup_zones = [z["top"] for z in fvg if z["dir"] == 1 and z["top"] < px and not z.get("invalidated")]
    res_zones = [z["bot"] for z in fvg if z["dir"] == -1 and z["bot"] > px and not z.get("invalidated")]
    r_lvls = sorted([float(df.High.iloc[k]) for k in sh_ext if float(df.High.iloc[k]) > px] + res_zones)[:3]
    s_lvls = sorted([float(df.Low.iloc[k]) for k in sl_ext if float(df.Low.iloc[k]) < px] + sup_zones, reverse=True)[:3]

    result = dict(
        prob=score_pct, why=why, fvg=fvg, obs=obs, events=events_ext, sh=sh_ext, sl=sl_ext,
        structure_details=struct, liquidity=liq,
        regime=regime, session_context=session_ctx, market_levels=market_levels,
        factors=factors, long_points=long_points, short_points=short_points,
        directional_edge=directional_edge, weighted_direction=weighted_direction,
        res=r_lvls, sup=s_lvls, atr=atr_val, px=px, trend=trend_ext,
        confirmed_signal=confirmed_signal, ema_bull=ema_bull, ema_bear=ema_bear,
        structure_direction=structure_direction, volume_confirmed=vol_confirmed,
        volume_available=vol_available, volume_ratio=vol_ratio,
        candle_direction=candle_direction, candle_psychology=candle_psychology,
        fvg_direction=fvg_direction, blockers=blockers,
        bullish_zone=bullish_zone, bearish_zone=bearish_zone,
        bearish_reversal=bearish_reversal, bullish_reversal=bullish_reversal,
        volatility_block=volatility_block, volatility_ratio=volatility_ratio,
        impulse_candle=impulse_candle, sweep_direction=sweep_direction,
        prior_swing_high=prior_swing_high, prior_swing_low=prior_swing_low,
        fib_levels=fib_levels, fib_near=fib_near, fib_direction=fib_direction,
        entry_strength=entry_strength, direction_confirmations=confluence_factors_count,
        scalp_signal=scalp_signal, scalp_direction=scalp_dir,
        scalp_entry=scalp_entry, scalp_stop=scalp_stop,
        scalp_target1=scalp_t1, scalp_target2=scalp_t2, scalp_risk=scalp_risk,
        ema20_distance_atr=ema20_dist_atr, scalp_blockers=scalp_blockers,
        fresh_bearish_choch=fresh_bearish_choch, fresh_bullish_choch=fresh_bullish_choch,
        bearish_long_veto=bearish_long_veto, bullish_short_veto=bullish_short_veto,
        long_volume_ok=long_volume_ok, short_volume_ok=short_volume_ok,
        pa_setup=pa_setup, pa_direction=pa_dir, pa_entry=pa_entry,
        pa_stop=pa_stop, pa_target1=pa_target1, pa_target2=pa_target2,
        pa_risk=pa_risk, pa_previous_day_high=pdh, pa_previous_day_low=pdl
    )
    best_swing_rej = max([r for r in swing_dec["rejected"] if not r.get("nontrade")], key=lambda r: r["score"], default=None)
    best_scalp_rej = max([r for r in scalp_dec["rejected"] if not r.get("nontrade")], key=lambda r: r["score"], default=None)
    result.update(
        engine_version="V30 CONTROLLED ENTRY / DIRECTION ARBITRATION / ALL-UNSEEN-CANDLE REPLAY", cfg_used=cfg, bar_minutes=bar_min,
        signal_swing=sw, signal_scalp=sc, watchlist=watch, rejections=rejections,
        swing_threshold=swing_dec["threshold"], scalp_threshold=scalp_dec["threshold"],
        swing_conflict=swing_dec["conflict"], scalp_conflict=scalp_dec["conflict"],
        best_swing_rejected=best_swing_rej, best_scalp_rejected=best_scalp_rej,
        swing_candidates=len(swing_cands), scalp_candidates=len(scalp_cands),
        pa_quality=sw["score"] if sw else np.nan, pa_quality_label=sw["label"] if sw else "NO TRADE",
        pa_evidence=evidence_text(sw) if sw else "", pa_invalidation=invalidation_text(sw) if sw else "",
        pa_t1_r=sw["plan"]["t1_r"] if sw else 1.5, pa_t2_r=sw["plan"]["t2_r"] if sw else 2.5,
        pa_items=sw["items"] if sw else [], pa_notes=sw["plan"]["notes"] if sw else [],
        pa_nearest_obstacle=sw["plan"]["nearest_obstacle"] if sw else "",
        scalp_setup=scalp_setup, scalp_quality=sc["score"] if sc else np.nan,
        scalp_quality_label=sc["label"] if sc else "NO TRADE",
        scalp_evidence=evidence_text(sc) if sc else "", scalp_invalidation=invalidation_text(sc) if sc else "",
        scalp_t1_r=sc["plan"]["t1_r"] if sc else 1.0, scalp_t2_r=sc["plan"]["t2_r"] if sc else 1.8,
        scalp_items=sc["items"] if sc else [], scalp_nearest_obstacle=sc["plan"]["nearest_obstacle"] if sc else "",
        legacy_pa_dir=legacy_pa_dir, legacy_pa_setup=legacy_pa_setup,
        conf_high=float(last.High), conf_low=float(last.Low), conf_body=float(last.BodyRatio), conf_close_loc=float(last.CloseLocation), conf_range_atr=float(last.CandleRange) / max(atr_val, 1e-9),
        pa_stop_mode=sw["plan"]["stop_mode"] if sw else "", scalp_stop_mode=sc["plan"]["stop_mode"] if sc else "",
        pa_risk_atr=sw["plan"]["risk_atr"] if sw else np.nan, scalp_risk_atr=sc["plan"]["risk_atr"] if sc else np.nan,
        pa_risk_pct=sw["plan"]["risk_pct"] if sw else np.nan, scalp_risk_pct=sc["plan"]["risk_pct"] if sc else np.nan,
        pa_trigger=sw["confirm"]["trigger"] if sw else np.nan, scalp_trigger=sc["confirm"]["trigger"] if sc else np.nan,
        swing_relaxed=swing_dec["relaxed"], scalp_relaxed=scalp_dec["relaxed"],
        swing_base_threshold=swing_dec["base_threshold"], scalp_base_threshold=scalp_dec["base_threshold"],
        orb=orb_info, regime_evidence=regime_evidence, htf_dir=htf_dir, htf_source=htf_source,
        entry_window_ok=window_ok, entry_window_note=session_note, dealing_range=(dr_low, dr_high),
        recent_sweeps=sweeps_all, vwap_dir=vwap_dir, ema_dir=ema_dir,
        directional_context={"htf": htf_dir, "ema": ema_dir, "structure": structure_direction, "trend": trend_ext,
                             "candle": candle_direction, "sweep": sweep_direction,
                             "fresh_choch": 1 if fresh_bullish_choch else -1 if fresh_bearish_choch else 0},
    )
    return result


# ==============================================================================
# CHRONOLOGICAL BACKTESTING & REPLAY ENGINE
# ==============================================================================
def trade_stats(trades_df, net_col="net_points", gross_col="gross_points"):
    """Win rate, average win/loss, profit factor, expectancy and max drawdown for any trades table."""
    empty = {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "net_points": 0.0, "gross_points": 0.0,
             "profit_factor": 0.0, "max_drawdown": 0.0, "expectancy": 0.0, "avg_win": 0.0, "avg_loss": 0.0}
    if trades_df is None or len(trades_df) == 0 or net_col not in trades_df:
        return empty
    net = pd.to_numeric(trades_df[net_col], errors="coerce").dropna().reset_index(drop=True)
    if net.empty:
        return empty
    wins, losses = net[net > 0], net[net < 0]
    equity = pd.concat([pd.Series([0.0]), net]).cumsum()
    drawdown = equity - equity.cummax()
    gross = float(pd.to_numeric(trades_df[gross_col], errors="coerce").sum()) if gross_col in trades_df else float("nan")
    return {
        "trades": int(len(net)), "wins": int(len(wins)), "losses": int(len(losses)),
        "win_rate": float((net > 0).mean() * 100), "net_points": float(net.sum()), "gross_points": gross,
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 0 else (float("inf") if len(wins) else 0.0),
        "max_drawdown": float(abs(drawdown.min())), "expectancy": float(net.mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0, "avg_loss": float(losses.mean()) if len(losses) else 0.0,
    }


def split_in_out_of_sample(trades_df, cutoff_time):
    """Chronological split: trades entered before cutoff = in-sample, at/after cutoff = out-of-sample."""
    if trades_df is None or len(trades_df) == 0:
        return pd.DataFrame(), pd.DataFrame()
    et = pd.to_datetime(trades_df["entry_time"], errors="coerce")
    return trades_df[et < cutoff_time].copy(), trades_df[et >= cutoff_time].copy()


def bt_init(df, swing_n=4, max_bars=240, max_hold_bars=24, slippage_points=0.5, round_trip_cost_points=2.0,
            strategy="SWING", cfg=None, window_bars=500, htf_ctx=None, oos_pct=40, symbol="", profile=""):
    """Create a RESUMABLE backtest job. The job is plain data (kept in st.session_state), positions are stored as
    timestamps, so an auto-refresh / rerun between slices can never lose progress."""
    cfg = dict(CFG if cfg is None else cfg)
    start = max(220, len(df) - int(max_bars) - 1)
    end = len(df) - 1
    cut = start + int((end - start) * (1 - oos_pct / 100.0))
    return {"i_time": df.index[start], "start_time": df.index[start], "end_time": df.index[end], "cutoff_time": df.index[cut],
            "total": max(1, end - start), "steps": 0, "trades": [], "decisions": [], "day_count": {}, "day_losses": {},
            "strategy": {"SCALP": "SCALP", "BOTH": "BOTH"}.get(str(strategy).upper(), "SWING"), "day_r": {}, "signals": [], "cfg": cfg, "swing_n": int(swing_n),
            "max_hold_bars": int(max_hold_bars), "slippage_points": float(slippage_points),
            "round_trip_cost_points": float(round_trip_cost_points), "window_bars": int(window_bars), "htf_ctx": htf_ctx,
            "oos_pct": oos_pct, "symbol": symbol, "profile": profile, "done": False, "error": ""}


def _sim_trade(df, entry_i, entry, stop, direction, t1r, t2r, trig, hold, fail_n, end, bar_min, intraday, slip, cost, fill_bar_targets=True):
    """Simulate ONE trade from its fill. Conservative intra-candle ordering (stop first). When the fill happened mid-candle
    (stop-entry / limit-entry) targets are NOT credited on the fill candle, because the candle's high may have come before the fill."""
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    target1, target2 = entry + direction * t1r * risk, entry + direction * t2r * risk
    active_stop = stop
    exit_price = exit_reason = exit_i = None
    last_i = min(end, entry_i + hold)
    target1_hit, gross, remaining = False, 0.0, 1.0
    for j in range(entry_i, last_i + 1):
        bar = df.iloc[j]
        if target1_hit and j > entry_i:
            active_stop = entry          # separate breakeven stop; the initial stop is never overwritten
        hi, lo = float(bar.High), float(bar.Low)
        allow_tgt = fill_bar_targets or j > entry_i
        stop_hit = lo <= active_stop if direction == 1 else hi >= active_stop
        t2_hit = allow_tgt and (hi >= target2 if direction == 1 else lo <= target2)
        t1_hit = allow_tgt and (hi >= target1 if direction == 1 else lo <= target1)
        close_min = df.index[j].hour * 60 + df.index[j].minute + bar_min
        session_end = intraday and (j == end or df.index[j + 1].date() != df.index[j].date() or close_min >= 15 * 60 + 25)
        if stop_hit:
            exit_price, exit_reason, exit_i = active_stop, "STOP_AFTER_T1" if target1_hit else "STOP", j
            gross += remaining * ((exit_price - entry) * direction - slip)
            remaining = 0.0
            break
        if not target1_hit and t1_hit:
            target1_hit = True
            gross += 0.5 * ((target1 - entry) * direction - slip)
            remaining = 0.5
        if t2_hit:
            exit_price, exit_reason, exit_i = target2, "TARGET_2", j
            gross += remaining * ((exit_price - entry) * direction - slip)
            remaining = 0.0
            break
        if fail_n and not target1_hit and (j - entry_i) < fail_n and np.isfinite(trig):
            if (float(bar.Close) <= trig) if direction == 1 else (float(bar.Close) >= trig):
                exit_price, exit_reason, exit_i = float(bar.Close), "FAILED_HOLD", j
                gross += remaining * ((exit_price - entry) * direction - slip)
                remaining = 0.0
                break
        if session_end or j == last_i:
            exit_price, exit_reason, exit_i = float(bar.Close), "SESSION_EXIT" if session_end else "TIME_EXIT", j
            gross += remaining * ((exit_price - entry) * direction - slip)
            remaining = 0.0
            break
    if exit_price is None:
        return None
    net = gross - cost
    return {"entry": entry, "stop": stop, "target1": target1, "target2": target2, "exit": exit_price, "exit_reason": exit_reason,
            "exit_i": exit_i, "entry_i": entry_i, "target1_hit": target1_hit, "gross": gross, "net": net, "risk": risk, "r": net / risk}


def _entry_candidates(df, i, direction, stop, trig, atr, cfg, strat_key, end, bar_min, intraday, slip, planned_entry, max_risk, t1r, t2r, hold, fail_n, cost):
    """Simulate every ENTRY METHOD on the same confirmed signal (signal candle = i):
    TRIGGER_BREAK - trigger-level stop entry when the next candle opens through or crosses the trigger
    MARKET      - next candle open
    STOP_BREAK  - buy-stop (sell-stop) just beyond the confirmation candle's high (low): enter only if momentum continues
    LIMIT_RETEST- limit at the confirmation trigger: enter on a retest of the broken level
    Returns {mode: trade dict or None}."""
    out = {"TRIGGER_BREAK": None, "MARKET": None, "STOP_BREAK": None, "LIMIT_RETEST": None, "MARKET_NO_FAILEXIT": None, "MARKET_QUICK": None, "OPPOSITE": None}
    same_day = lambda k: (not intraday) or df.index[k].date() == df.index[i].date()
    min_risk = float(cfg[f"{strat_key}_min_risk_atr"]) * atr
    H, L, O = df.High.values, df.Low.values, df.Open.values

    # --- TRIGGER_BREAK: enter when price actually crosses the setup trigger in the next N candles ---
    # Conservative OHLC handling: if the protective stop and trigger are both touched in one candle,
    # assume the stop happened first and do not count a fill.
    if np.isfinite(trig):
        for k in range(i + 1, min(i + 1 + int(cfg.get("trigger_break_candles", 2)), end) + 1):
            if not same_day(k):
                break
            o, h, l = float(O[k]), float(H[k]), float(L[k])
            stop_hit = (l <= stop) if direction == 1 else (h >= stop)
            trigger_hit = (h >= trig) if direction == 1 else (l <= trig)
            if stop_hit and trigger_hit:
                break
            if stop_hit:
                break
            if trigger_hit:
                fill = (max(o, trig) + slip) if direction == 1 else (min(o, trig) - slip)
                risk = abs(fill - stop)
                if min_risk <= risk <= max_risk and (fill - stop) * direction > 0:
                    out["TRIGGER_BREAK"] = _sim_trade(df, k, fill, stop, direction, t1r, t2r, trig, hold, fail_n, end, bar_min, intraday, slip, cost, fill_bar_targets=False)
                break

    # --- MARKET ---
    k = i + 1
    if k <= end and same_day(k):
        o = float(O[k])
        holding = True
        if cfg.get("require_hold", True) and np.isfinite(trig):
            holding = (o > trig) if direction == 1 else (o < trig)
        entry = o + (slip if direction == 1 else -slip)
        risk = abs(entry - stop)
        sig_risk = abs(planned_entry - stop)
        if holding and sig_risk > 0 and abs(entry - planned_entry) <= 0.5 * sig_risk and 0 < risk <= max_risk and (entry - stop) * direction > 0:
            out["MARKET"] = _sim_trade(df, k, entry, stop, direction, t1r, t2r, trig, hold, fail_n, end, bar_min, intraday, slip, cost)
            out["MARKET_NO_FAILEXIT"] = _sim_trade(df, k, entry, stop, direction, t1r, t2r, trig, hold, 0, end, bar_min, intraday, slip, cost)
            opp_entry = float(o) - slip if direction == 1 else float(o) + slip           # NULL TEST: the OPPOSITE trade at the same open,
            out["OPPOSITE"] = _sim_trade(df, k, opp_entry, opp_entry + direction * risk, -direction, t1r, t2r, np.nan, hold, 0, end, bar_min, intraday, slip, cost)   # with the mirrored stop / targets
            tq1, tq2 = (0.8, 1.4) if strat_key == "swing" else (0.6, 1.0)      # same signal, smaller targets: higher hit rate, smaller payoff
            out["MARKET_QUICK"] = _sim_trade(df, k, entry, stop, direction, tq1, tq2, trig, hold, fail_n, end, bar_min, intraday, slip, cost)

    # --- STOP_BREAK: wait up to N candles for price to exceed the confirmation candle's extreme ---
    level = float(H[i]) if direction == 1 else float(L[i])
    for k in range(i + 1, min(i + 1 + int(cfg.get("stop_break_candles", 2)), end) + 1):
        if not same_day(k):
            break
        if (direction == 1 and L[k] <= stop) or (direction == -1 and H[k] >= stop):
            break
        if (direction == 1 and H[k] >= level) or (direction == -1 and L[k] <= level):
            fill = (max(float(O[k]), level) + slip) if direction == 1 else (min(float(O[k]), level) - slip)
            risk = abs(fill - stop)
            if 0 < risk <= max_risk and (fill - stop) * direction > 0:
                out["STOP_BREAK"] = _sim_trade(df, k, fill, stop, direction, t1r, t2r, trig, hold, fail_n, end, bar_min, intraday, slip, cost, fill_bar_targets=False)
            break

    # --- LIMIT_RETEST: wait up to N candles for a pullback to the trigger without a close of confidence lost ---
    if np.isfinite(trig):
        for k in range(i + 1, min(i + 1 + int(cfg.get("limit_retest_candles", 3)), end) + 1):
            if not same_day(k):
                break
            o = float(O[k])
            if (direction == 1 and (o <= trig or L[k] <= stop)) or (direction == -1 and (o >= trig or H[k] >= stop)):
                break                       # opened through the trigger or hit the stop first: the confirmation failed - no entry
            if (direction == 1 and L[k] <= trig) or (direction == -1 and H[k] >= trig):
                fill = trig + (slip if direction == 1 else -slip)
                risk = abs(fill - stop)
                if min_risk <= risk <= max_risk and (fill - stop) * direction > 0:
                    out["LIMIT_RETEST"] = _sim_trade(df, k, fill, stop, direction, t1r, t2r, trig, hold, fail_n, end, bar_min, intraday, slip, cost, fill_bar_targets=False)
                break
    return out


def bt_step(df, S, budget_s=None, progress_callback=None):
    """Advance the job for at most `budget_s` seconds (None = run to the end). Progress is saved in S after every candle
    group, and no Streamlit call happens inside, so a rerun can only interrupt BETWEEN slices, never inside one.
    Chronological, no look-ahead: analysis at candle i sees only candles up to i.
    For every confirmed signal ALL entry methods are simulated on the identical signal (S['signals']) so methods can be compared
    fairly; the trades table uses the entry method selected in cfg['entry_mode'] (default MARKET)."""
    from time import perf_counter
    t0 = perf_counter()
    cfg, strategy = S["cfg"], S["strategy"]
    strategies = ("SWING", "SCALP") if strategy == "BOTH" else (strategy,)
    bar_min = _bar_minutes(df)
    intraday = bar_min < 1440
    slip, cost, base_hold = S["slippage_points"], S["round_trip_cost_points"], S["max_hold_bars"]
    fail_n = int(cfg.get("fail_exit_candles", 0))
    mode = str(cfg.get("entry_mode", "MARKET")).split(" ")[0].upper()
    if mode not in ("TRIGGER_BREAK", "MARKET", "STOP_BREAK", "LIMIT_RETEST"):
        mode = "TRIGGER_BREAK"
    day_r = S.setdefault("day_r", {})
    signals = S.setdefault("signals", [])
    try:
        i = df.index.get_loc(S["i_time"])
        end = df.index.get_loc(S["end_time"])
    except KeyError:
        S["error"], S["done"] = "The loaded candle window moved past the backtest range - please press Run again.", True
        return S
    trades, decisions = S["trades"], S["decisions"]
    day_count, day_losses = S["day_count"], S["day_losses"]

    while i < end:
        if budget_s is not None and perf_counter() - t0 > budget_s:
            S["i_time"] = df.index[i]
            return S
        step_from = i
        day = str(df.index[i].date())
        allowed_now, _, window_note = entry_window_status(df.index[i], bar_min, cfg)
        if not allowed_now:      # no entry can pass the time-window gate, so analysing this candle cannot change the outcome
            decisions.append({"signal_time": str(df.index[i]), "close": float(df.Close.iloc[i]), "strategy": strategy,
                              "decision": "NO TRADE", "blockers": window_note})
            i += 1
            S["steps"] += 1
            continue
        hist = df.iloc[max(0, i + 1 - S["window_bars"]): i + 1]
        try:
            a = analyse(hist, n_ext=S["swing_n"], n_int=2, htf_ctx=S["htf_ctx"], cfg=dict(cfg, trades_today=day_count.get(day, 0)))
        except Exception as exc:
            decisions.append({"signal_time": str(df.index[i]), "decision": "ANALYSIS_ERROR", "reason": str(exc)[:240]})
            i += 1
            S["steps"] += i - step_from
            continue

        # choose the strategy to act on: in BOTH mode the higher-quality confirmed signal wins (one position at a time)
        best = None
        for st_name in strategies:
            pre_k = "pa" if st_name == "SWING" else "scalp"
            if int(a.get(f"{pre_k}_direction", 0)):
                q_k = float(a.get(f"{pre_k}_quality", 0.0))
                if best is None or q_k > best[0]:
                    best = (q_k, st_name, pre_k)
        cur_strategy = best[1] if best else strategies[0]
        pre = best[2] if best else ("pa" if strategies[0] == "SWING" else "scalp")
        hold = min(base_hold, 12) if (strategy == "BOTH" and cur_strategy == "SCALP") else base_hold
        direction = int(a.get(f"{pre}_direction", 0))
        setup = a.get(f"{pre}_setup", "NONE")
        decision = ("LONG" if direction == 1 else "SHORT") if direction else "NO TRADE"
        note = " | ".join((a.get("blockers", []) if cur_strategy == "SWING" else a.get("scalp_blockers", [])) if not (strategy == "BOTH" and not direction)
                          else a.get("blockers", []) + a.get("scalp_blockers", []))
        if direction and (day_count.get(day, 0) >= int(cfg["max_trades_day"]) or day_losses.get(day, 0) >= int(cfg["max_consec_losses"])
                          or day_r.get(day, 0.0) <= -float(cfg.get("max_daily_loss_r", 99.0))):
            decision, note, direction = "LOCKED_DAILY_LIMIT", "Daily trade limit, consecutive-loss or daily-loss (R) lockout", 0
        signal_id = f"{df.index[i]}|{strategy}|{direction}|{i}"
        decisions.append({
            "signal_id": signal_id, "signal_time": str(df.index[i]), "close": float(df.Close.iloc[i]),
            "strategy": cur_strategy, "decision": decision, "setup_type": setup,
            "quality": a.get(f"{pre}_quality", np.nan), "quality_label": a.get(f"{pre}_quality_label", ""),
            "regime": a.get("regime", ""), "blockers": note,
            "entry_strength": a.get("entry_strength", ""), "scalp_signal": a.get("scalp_signal", ""),
            "pa_direction": a.get("pa_direction", 0), "scalp_direction": a.get("scalp_direction", 0),
        })

        if direction == 0:
            i += 1
        else:
            planned_entry = float(a.get(f"{pre}_entry", float(df.Close.iloc[i])))
            stop = float(a.get(f"{pre}_stop", np.nan))
            trig = float(a.get(f"{pre}_trigger", np.nan))
            atr_i = max(float(a.get("atr", 1.0)), 1e-9)
            max_risk = float(cfg[f"{cur_strategy.lower()}_max_risk_atr"]) * 1.15 * atr_i
            t1r, t2r = float(a.get(f"{pre}_t1_r", 1.5)), float(a.get(f"{pre}_t2_r", 2.5))
            if not np.isfinite(stop) or abs(planned_entry - stop) <= 0 or i + 1 > end:
                i += 1
            else:
                res = _entry_candidates(df, i, direction, stop, trig, atr_i, cfg, cur_strategy.lower(), end, bar_min, intraday, slip, planned_entry,
                                        max_risk, t1r, t2r, hold, fail_n, cost)
                rr = lambda k: (res[k]["r"] if res.get(k) else np.nan)
                signals.append({"signal_id": signal_id, "symbol": S.get("symbol", ""), "signal_time": str(df.index[i]), "strategy": cur_strategy,
                                "setup_type": setup, "regime": a.get("regime", ""), "side": "LONG" if direction == 1 else "SHORT",
                                "quality": a.get(f"{pre}_quality", np.nan),
                                "r_trigger_break": rr("TRIGGER_BREAK"), "r_market": rr("MARKET"), "r_stop_break": rr("STOP_BREAK"), "r_limit_retest": rr("LIMIT_RETEST"),
                                "r_market_no_failexit": rr("MARKET_NO_FAILEXIT"), "r_market_quick": rr("MARKET_QUICK"), "r_opposite": rr("OPPOSITE"),
                                "market_exit": res["MARKET"]["exit_reason"] if res.get("MARKET") else "", "sample": ""})
                actual = res.get(mode)
                if mode == "MARKET" and actual is None:
                    # explain why the market entry was cancelled (kept for the diagnostics table)
                    o_next = float(df.Open.iloc[i + 1])
                    why = ("CANCELLED_NEW_SESSION", "Next candle belongs to the next session") if (intraday and df.index[i + 1].date() != df.index[i].date()) else ("CANCELLED_NOT_HOLDING", "Entry validation failed: next candle did not open beyond the confirmation trigger") if (
                        cfg.get("require_hold", True) and np.isfinite(trig) and not ((o_next > trig) if direction == 1 else (o_next < trig))) else (
                        "CANCELLED_RISK", "Gap, or risk outside structural limits at fill")
                    decisions[-1]["decision"], decisions[-1]["blockers"] = why
                elif actual is None:
                    decisions[-1]["decision"], decisions[-1]["blockers"] = f"NOT_FILLED_{mode}", f"{mode} entry was never triggered within its window"
                if actual is None:
                    i += 1
                else:
                    net, risk, exit_i, entry_i = actual["net"], actual["risk"], actual["exit_i"], actual["entry_i"]
                    ent_day = str(df.index[entry_i].date())
                    day_count[ent_day] = day_count.get(ent_day, 0) + 1
                    day_losses[ent_day] = day_losses.get(ent_day, 0) + 1 if net < 0 else 0
                    day_r[ent_day] = day_r.get(ent_day, 0.0) + net / risk
                    lastbar = df.iloc[i]
                    trades.append({
                        "signal_id": signal_id, "fill_id": f"{signal_id}|FILL|{entry_i}", "strategy": cur_strategy,
                        "signal_time": str(df.index[i]), "entry_time": str(df.index[entry_i]),
                        "exit_time": str(df.index[exit_i]), "side": "LONG" if direction == 1 else "SHORT",
                        "entry": actual["entry"], "stop": stop, "target1": actual["target1"], "target2": actual["target2"],
                        "exit": actual["exit"], "exit_reason": actual["exit_reason"], "target1_touched": actual["target1_hit"],
                        "t1_partial_fraction": 0.5 if actual["target1_hit"] else 0.0,
                        "gross_points": actual["gross"], "net_points": net, "r_multiple": net / risk,
                        "regime": a.get("regime", ""), "setup_type": setup,
                        "quality": a.get(f"{pre}_quality", np.nan), "planned_entry": planned_entry,
                        "structural_risk": abs(planned_entry - stop), "trigger": trig,
                        "symbol": S.get("symbol", ""), "profile": S.get("profile", ""), "hold_candles": hold, "entry_mode": mode,
                        "risk_atr": abs(planned_entry - stop) / atr_i, "risk_pct": 100.0 * abs(planned_entry - stop) / planned_entry,
                        "stop_mode": a.get(f"{pre}_stop_mode", ""),
                        "conf_range_atr": float(lastbar.High - lastbar.Low) / atr_i,
                        "conf_body": float(a.get("conf_body", np.nan)), "conf_close_loc": float(a.get("conf_close_loc", np.nan)),
                        "r_trigger_break": rr("TRIGGER_BREAK"), "r_market": rr("MARKET"), "r_stop_break": rr("STOP_BREAK"), "r_limit_retest": rr("LIMIT_RETEST"),
                        "r_market_no_failexit": rr("MARKET_NO_FAILEXIT"), "r_market_quick": rr("MARKET_QUICK"), "r_opposite": rr("OPPOSITE"),
                        **_score_cols(a.get(f"{pre}_items", [])),
                    })
                    i = exit_i + 1
        S["steps"] += i - step_from
        if progress_callback and len(decisions) % 5 == 0:
            progress_callback(min(1.0, S["steps"] / S["total"]))

    S["i_time"] = S["end_time"]
    S["done"] = True
    return S


def bt_finalize(S):
    result = pd.DataFrame(S["trades"])
    return result, trade_stats(result), pd.DataFrame(S["decisions"])


def run_chronological_backtest(df, swing_n=4, max_bars=240, max_hold_bars=24,
                               slippage_points=0.5, round_trip_cost_points=2.0,
                               progress_callback=None, strategy="SWING", cfg=None,
                               window_bars=500, htf_ctx=None):
    """Chronological simulation WITHOUT look-ahead (single blocking run; the dashboard uses bt_init / bt_step / bt_finalize
    so it can be resumed after auto-refresh reruns):
    - analysis at candle i sees only candles up to and including i (rolling window)
    - a signal exists after a completed touch-and-hold / breakout confirmation; execution follows the selected entry method
    - FIXED initial stop (breakeven after T1 is a separate active stop; the initial stop is never overwritten)
    - partial booking at Target 1 (50%) then breakeven active stop
    - conservative intra-bar ordering: stop first if stop and target are touched in the same candle
    - intraday trades are closed at the session end (no overnight holding)
    - daily trade limit and consecutive-loss lockout, same as paper trading
    - strategy = "SWING" or "SCALP" (separate logic, targets and risk)
    """
    S = bt_init(df, swing_n, max_bars, max_hold_bars, slippage_points, round_trip_cost_points, strategy, cfg, window_bars, htf_ctx)
    bt_step(df, S, None, progress_callback)
    return bt_finalize(S)


# ==============================================================================
# INTERACTIVE PLOTLY CHART VISUALIZATION
# ==============================================================================
CHART_UP, CHART_DN = "#22ab94", "#f23645"
CHART_GRID, CHART_TXT = "rgba(128,128,128,0.16)", "#8b93a1"


def _spread_labels(items, lo, hi, gap_frac=0.034):
    """Place right-margin label chips so they never overlap: each keeps its own price but is nudged by the minimum amount."""
    gap = (hi - lo) * gap_frac
    items = sorted(items, key=lambda r: r["y"])
    last = -1e18
    for it in items:
        it["ly"] = max(it["y"], last + gap)
        last = it["ly"]
    if items and items[-1]["ly"] > hi:
        nxt = hi
        for it in reversed(items):
            it["ly"] = min(it["ly"], nxt)
            nxt = it["ly"] - gap
    return items


def make_chart(df, a, n_view, show_macd=False, show_all_levels=False):
    """
    Professional price chart:
    - clean candles on a continuous axis (no session gaps) with room on the right
    - y-axis fitted to visible price action (a distant EMA200 / old zone can no longer squash the candles)
    - only the nearest unmitigated Order Blocks / FVGs, key levels with non-overlapping labels
    - armed setups as trigger + invalidation lines, confirmed signals as entry / stop / target boxes
    """
    off = max(0, len(df) - int(n_view))
    d = df.iloc[off:]
    n = len(d)
    xi = np.arange(n)
    pad = 18
    xmax = n - 1 + pad
    bar_min = _bar_minutes(df)
    atr = float(a.get("atr", np.nan))
    if not np.isfinite(atr) or atr <= 0:
        atr = float((d.High - d.Low).tail(20).mean())
    px = float(d.Close.iloc[-1])
    X = lambda abs_i: int(abs_i) - off
    ts_to_x = {ts: i for i, ts in enumerate(d.index)}

    # ---------------- price range: visible candles + the active plan (NOT far-away EMAs / old zones) ----------------
    lo, hi = float(d.Low.min()), float(d.High.max())
    plan_levels = []
    for key in ("signal_swing",):
        s_ = a.get(key)
        if s_:
            plan_levels += [s_["plan"]["stop"], s_["plan"]["target2"], s_["plan"]["entry"]]
    for w_ in (a.get("watchlist") or [])[:3]:
        plan_levels += [w_["trigger"], w_["inv_level"]]
    for v in plan_levels:
        if np.isfinite(v) and lo - 3 * atr <= v <= hi + 3 * atr:
            lo, hi = min(lo, v), max(hi, v)
    span = max(hi - lo, atr)
    lo, hi = lo - 0.07 * span, hi + 0.12 * span

    rows = 3 if show_macd else 2
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=[0.62, 0.19, 0.19] if show_macd else [0.76, 0.24], vertical_spacing=0.025)

    hover = [f"<b>{ts:%a %d %b  %H:%M}</b><br>O {o:,.1f}   H {h:,.1f}<br>L {l:,.1f}   C {c:,.1f}"
             for ts, o, h, l, c in zip(d.index, d.Open, d.High, d.Low, d.Close)]
    fig.add_trace(go.Candlestick(
        x=xi, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price", showlegend=False, hovertext=hover, hoverinfo="text",
        increasing=dict(line=dict(color=CHART_UP, width=1), fillcolor=CHART_UP), decreasing=dict(line=dict(color=CHART_DN, width=1), fillcolor=CHART_DN),
        whiskerwidth=0), 1, 1)
    for p_, col, w_, dash in ((20, "#f5a524", 1.2, "solid"), (50, "#4c8dff", 1.2, "solid"), (200, "#a06bff", 1.0, "dash")):
        if p_ == 200 and not show_all_levels:
            continue
        ser = d[f"EMA{p_}"]
        if ser.notna().any() and ((ser >= lo) & (ser <= hi)).any():
            fig.add_trace(go.Scatter(x=xi, y=ser, name=f"EMA {p_}", mode="lines", line=dict(width=w_, color=col, dash=dash), hoverinfo="skip"), 1, 1)
    if d.VWAP.notna().any():
        fig.add_trace(go.Scatter(x=xi, y=d.VWAP, name="VWAP", mode="lines", line=dict(width=1.3, dash="dot", color="#14b8a6"), hoverinfo="skip"), 1, 1)

    # ---------------- session separators ----------------
    for k in range(1, n):
        if d.index[k].date() != d.index[k - 1].date():
            fig.add_shape(type="line", x0=k - 0.5, x1=k - 0.5, y0=0, y1=1, xref="x", yref="paper", line=dict(color=CHART_GRID, width=1, dash="dot"))

    # ---------------- zones: only the nearest unmitigated ones ----------------
    def nearest(items, k=2):
        rows_ = []
        for z in items:
            if z.get("invalidated") or z.get("filled") or z["top"] < lo or z["bot"] > hi:
                continue
            rows_.append((abs((z["top"] + z["bot"]) / 2 - px), z))
        rows_.sort(key=lambda r: r[0])
        return [z for _, z in rows_[:k]]
    zone_legend = {}
    for z in nearest(a.get("obs", [])) + nearest(a.get("fvg", [])):
        is_ob = "strength" in z
        up = z["dir"] == 1
        base = (59, 130, 246) if (is_ob and up) else (245, 158, 11) if is_ob else (34, 171, 148) if up else (242, 54, 69)
        x0 = max(X(z["i"]) - (0 if is_ob else 1), 0)
        fig.add_shape(type="rect", x0=x0 - 0.5, x1=n - 1 + 3, y0=z["bot"], y1=z["top"], fillcolor=f"rgba{base + (0.10,)}",
                      line=dict(color=f"rgba{base + (0.55,)}", width=1, dash="solid" if is_ob else "dot"), layer="below", row=1, col=1)
        zname = f"{'Bullish' if up else 'Bearish'} {'Order Block' if is_ob else 'FVG'}"
        if zname not in zone_legend:
            zone_legend[zname] = base
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=zname, marker=dict(symbol="square", size=10, color=f"rgba{base + (0.55,)}")), 1, 1)

    # ---------------- structure: last few BOS / CHoCH ----------------
    for e in [e for e in a.get("events", []) if e["b"] >= off][-3:]:
        col = CHART_UP if e["dir"] == 1 else CHART_DN
        fig.add_shape(type="line", x0=max(X(e["s"]), 0), x1=X(e["b"]), y0=e["lvl"], y1=e["lvl"], line=dict(width=1, dash="dash", color=col), row=1, col=1)
        fig.add_annotation(x=X(e["b"]), y=e["lvl"], text=f"<b>{e['kind']}</b>", showarrow=False, font=dict(size=9, color=col), yshift=11 if e["dir"] == 1 else -11, row=1, col=1)

    # ---------------- sweeps ----------------
    sw_ = [s for s in a.get("recent_sweeps", []) if s["idx"] >= off][-4:]
    if sw_:
        fig.add_trace(go.Scatter(x=[X(s["idx"]) for s in sw_], y=[s["wick_ext"] for s in sw_], mode="markers", showlegend=False,
                                 marker=dict(symbol=["triangle-up" if s["dir"] == 1 else "triangle-down" for s in sw_], size=9, color="#f5c542", line=dict(width=1, color="#6b5200")),
                                 hovertext=[f"Liquidity sweep: {s['level_kind']} {s['level']:,.1f}" for s in sw_], hoverinfo="text"), 1, 1)

    # ---------------- reference levels (important ones, labels spaced) ----------------
    ml, sx = a.get("market_levels", {}), a.get("session_context", {})
    liq = a.get("liquidity", {})
    levels = []
    def add_level(y, label, color, prio):
        if y is not None and np.isfinite(y) and lo <= y <= hi:
            levels.append(dict(y=float(y), label=label, color=color, prio=prio))
    add_level(ml.get("previous_day_high"), "PDH", "#e5484d", 1)
    add_level(ml.get("previous_day_low"), "PDL", "#30a46c", 1)
    add_level(sx.get("orb_high"), "ORH", "#3e63dd", 2)
    add_level(sx.get("orb_low"), "ORL", "#3e63dd", 2)
    eqh = [e for e in liq.get("eq_highs", []) if lo <= e["price"] <= hi]
    eql = [e for e in liq.get("eq_lows", []) if lo <= e["price"] <= hi]
    if eqh:
        add_level(min(eqh, key=lambda e: abs(e["price"] - px))["price"], "EQH", "#d97706", 3)
    if eql:
        add_level(min(eql, key=lambda e: abs(e["price"] - px))["price"], "EQL", "#d97706", 3)
    if show_all_levels:
        for key, lab, col in (("previous_week_high", "PWH", "#8e4ec6"), ("previous_week_low", "PWL", "#8e4ec6")):
            add_level(ml.get(key), lab, col, 4)
        for key, lab, col in (("cpr_tc", "CPR TC", "#7d8590"), ("cpr_bc", "CPR BC", "#7d8590"), ("vp_poc", "POC", "#d35400"), ("vp_vah", "VAH", "#a04000"), ("vp_val", "VAL", "#a04000")):
            add_level(sx.get(key), lab, col, 4)
    levels = sorted(levels, key=lambda r: (r["prio"], abs(r["y"] - px)))[:9 if show_all_levels else 6]
    for lv in levels:
        fig.add_shape(type="line", x0=0, x1=xmax - 6, y0=lv["y"], y1=lv["y"], line=dict(width=1, dash="dot", color=lv["color"]), opacity=0.7, row=1, col=1)

    chips = [dict(y=lv["y"], text=lv["label"], bg=lv["color"], fg="#ffffff") for lv in levels]

    # ---------------- armed setups ----------------
    seen_armed = set()
    for w_ in sorted(a.get("watchlist") or [], key=lambda w: abs(w["trigger"] - px)):
        if len(seen_armed) >= 2 or (round(w_["trigger"], 1), w_["dir"]) in seen_armed:
            continue
        seen_armed.add((round(w_["trigger"], 1), w_["dir"]))
        buy = w_["dir"] == 1
        try:
            x_ref = ts_to_x.get(pd.Timestamp(w_["since"]), max(n - 6, 0))
        except Exception:
            x_ref = max(n - 6, 0)
        fig.add_shape(type="line", x0=x_ref, x1=xmax - 6, y0=w_["trigger"], y1=w_["trigger"], line=dict(width=1.4, dash="dash", color="#f59e0b"), row=1, col=1)
        fig.add_shape(type="line", x0=x_ref, x1=xmax - 6, y0=w_["inv_level"], y1=w_["inv_level"], line=dict(width=1, dash="dot", color=CHART_DN), opacity=0.8, row=1, col=1)
        chips.append(dict(y=w_["trigger"], text=f"ARMED {'BUY' if buy else 'SELL'} · close {'above' if buy else 'below'} {w_['trigger']:,.1f}", bg="#f59e0b", fg="#1b1200"))
        chips.append(dict(y=w_["inv_level"], text=f"invalid if close {'below' if buy else 'above'} {w_['inv_level']:,.1f}", bg="rgba(242,54,69,0.85)", fg="#ffffff"))

    # ---------------- confirmed signals: entry / stop / target boxes ----------------
    x_a, x_b = n - 1, n - 1 + 10
    for key, tag in (("signal_swing", "SWING"),):
        s_ = a.get(key)
        if not s_:
            continue
        pl, buy = s_["plan"], s_["dir"] == 1
        ent = pl["entry"]
        fig.add_shape(type="rect", x0=x_a, x1=x_b, y0=ent, y1=pl["target2"], fillcolor="rgba(34,171,148,0.14)", line=dict(width=0), layer="below", row=1, col=1)
        fig.add_shape(type="rect", x0=x_a, x1=x_b, y0=ent, y1=pl["stop"], fillcolor="rgba(242,54,69,0.15)", line=dict(width=0), layer="below", row=1, col=1)
        fig.add_shape(type="line", x0=x_a, x1=x_b, y0=pl["target1"], y1=pl["target1"], line=dict(width=1, color=CHART_UP, dash="dash"), row=1, col=1)
        fig.add_shape(type="line", x0=x_a - 2, x1=x_b, y0=ent, y1=ent, line=dict(width=1.6, color="#94a3b8"), row=1, col=1)
        chips += [dict(y=pl["target2"], text=f"{tag} T2 {pl['target2']:,.1f}  (+{pl['t2_r']:.1f}R)", bg=CHART_UP, fg="#ffffff"),
                  dict(y=pl["target1"], text=f"T1 {pl['target1']:,.1f}  (+{pl['t1_r']:.1f}R)", bg="rgba(34,171,148,0.8)", fg="#ffffff"),
                  dict(y=ent, text=f"{'BUY' if buy else 'SELL'} {tag} · entry {ent:,.1f}", bg="#475569", fg="#ffffff"),
                  dict(y=pl["stop"], text=f"{tag} STOP {pl['stop']:,.1f}  (-1R)", bg=CHART_DN, fg="#ffffff")]
        fig.add_trace(go.Scatter(x=[n - 1], y=[float(d.Low.iloc[-1]) - 0.25 * atr if buy else float(d.High.iloc[-1]) + 0.25 * atr], mode="markers+text", showlegend=False,
                                 marker=dict(symbol="triangle-up" if buy else "triangle-down", size=15, color=CHART_UP if buy else CHART_DN, line=dict(width=1, color="#0b0f14")),
                                 text=["BUY" if buy else "SELL"], textposition="bottom center" if buy else "top center", textfont=dict(size=10, color=CHART_UP if buy else CHART_DN),
                                 hoverinfo="skip"), 1, 1)

    # ---------------- current price chip ----------------
    last_up = float(d.Close.iloc[-1]) >= float(d.Open.iloc[-1])
    fig.add_shape(type="line", x0=n - 1, x1=xmax - 6, y0=px, y1=px, line=dict(width=1, dash="dash", color=CHART_UP if last_up else CHART_DN), row=1, col=1)
    chips.append(dict(y=px, text=f"{px:,.1f}", bg=CHART_UP if last_up else CHART_DN, fg="#ffffff", bold=True))

    for ch in _spread_labels(chips, lo, hi):
        fig.add_annotation(x=xmax, y=ch["ly"], text=(f"<b>{ch['text']}</b>" if ch.get("bold") else ch["text"]), showarrow=False, xanchor="right", yanchor="middle",
                           font=dict(size=10, color=ch["fg"]), bgcolor=ch["bg"], borderpad=3, opacity=0.95, row=1, col=1)

    # ---------------- RSI (and optional MACD) ----------------
    fig.add_trace(go.Scatter(x=xi, y=d.RSI, name="RSI", mode="lines", line=dict(width=1.4, color="#7c5cff"), showlegend=False, hovertemplate="RSI %{y:.1f}<extra></extra>"), 2, 1)
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(128,128,128,0.07)", line_width=0, row=2, col=1)
    for lvl_ in (30, 70):
        fig.add_hline(y=lvl_, line=dict(width=1, dash="dot", color=CHART_GRID), row=2, col=1)
    fig.add_annotation(x=xmax, y=float(d.RSI.iloc[-1]), text=f"RSI {float(d.RSI.iloc[-1]):.0f}", showarrow=False, xanchor="right", font=dict(size=9, color="#ffffff"),
                       bgcolor="#7c5cff", borderpad=2, row=2, col=1)
    if show_macd:
        hist_col = [CHART_UP if v >= 0 else CHART_DN for v in d.HIST]
        fig.add_trace(go.Bar(x=xi, y=d.HIST, marker_color=hist_col, showlegend=False, hoverinfo="skip"), 3, 1)
        fig.add_trace(go.Scatter(x=xi, y=d.MACD, mode="lines", line=dict(width=1.1, color="#4c8dff"), showlegend=False, hoverinfo="skip"), 3, 1)
        fig.add_trace(go.Scatter(x=xi, y=d.SIG, mode="lines", line=dict(width=1.1, color="#f5a524"), showlegend=False, hoverinfo="skip"), 3, 1)

    # ---------------- axes / layout ----------------
    step = max(1, n // 9)
    tickvals, ticktext = [], []
    for k in range(0, n, step):
        t_ = d.index[k]
        new_day = k == 0 or d.index[k].date() != d.index[k - 1].date()
        tickvals.append(k)
        ticktext.append(f"{t_:%d %b}" if (bar_min >= 1440 or new_day) else f"{t_:%H:%M}")
    for r_ in range(1, rows + 1):
        fig.update_xaxes(range=[-1, xmax + 1], showgrid=False, zeroline=False, showspikes=True, spikemode="across", spikethickness=1,
                         spikecolor="rgba(128,128,128,0.5)", spikedash="dot", tickvals=tickvals, ticktext=ticktext, tickfont=dict(size=10), row=r_, col=1)
        fig.update_yaxes(side="right", showgrid=True, gridcolor=CHART_GRID, zeroline=False, tickfont=dict(size=10), row=r_, col=1)
    fig.update_yaxes(range=[lo, hi], tickformat=",.1f" if px < 1000 else ",.0f", row=1, col=1)
    fig.update_yaxes(range=[10, 90], tickvals=[30, 50, 70], row=2, col=1)
    title_name = globals().get("name", "")
    fig.update_layout(
        height=820 if show_macd else 700, margin=dict(l=8, r=8, t=44, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Roboto, Helvetica, Arial, sans-serif", size=11, color=CHART_TXT), hovermode="x", dragmode="pan",
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", x=0, y=1.07, font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        title=dict(text=f"<b>{title_name}</b>  ·  {bar_min if bar_min < 1440 else 'D'}{'m' if bar_min < 1440 else ''}   <span style='font-size:11px'>O {float(d.Open.iloc[-1]):,.1f}  H {float(d.High.iloc[-1]):,.1f}  "
                        f"L {float(d.Low.iloc[-1]):,.1f}  C {px:,.1f}</span>", x=0.005, y=0.985, font=dict(size=14, color=CHART_TXT)),
    )
    return fig


# ==============================================================================
# PAPER TRADING PERSISTENCE & EXECUTION ENGINE
# ==============================================================================
PAPER_STATE_PATH = Path("kishor_paper_state.json")
PAPER_TRADES_PATH = Path("kishor_paper_trades.csv")

def _load_paper_state():
    try:
        if PAPER_STATE_PATH.exists():
            data = json.loads(PAPER_STATE_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}

def _save_paper_state(state):
    PAPER_STATE_PATH.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")

def _read_paper_trades():
    """Read paper-trade history and recover rows with inconsistent CSV field counts.

    A malformed historical row should not crash the dashboard or silently disappear.
    When pandas cannot parse the file, the original is backed up and rows are repaired
    in memory. Extra unquoted comma-separated fragments are folded into the `events`
    field (the trade-event payload is the variable-length text field in this schema).
    Short rows are padded with empty values.

    Returns (dataframe, repaired_row_count).
    """
    if not PAPER_TRADES_PATH.exists() or PAPER_TRADES_PATH.stat().st_size == 0:
        return pd.DataFrame(), 0

    try:
        return pd.read_csv(PAPER_TRADES_PATH), 0
    except (pd.errors.ParserError, UnicodeDecodeError):
        pass

    backup_path = PAPER_TRADES_PATH.with_suffix(PAPER_TRADES_PATH.suffix + ".bak")
    if not backup_path.exists():
        try:
            shutil.copy2(PAPER_TRADES_PATH, backup_path)
        except OSError:
            # Continue with recovery even if the backup cannot be written.
            pass

    with PAPER_TRADES_PATH.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.reader(handle)
        try:
            headers = next(reader)
        except StopIteration:
            return pd.DataFrame(), 0

        if not headers:
            return pd.DataFrame(), 0

        expected = len(headers)
        events_idx = headers.index("events") if "events" in headers else None
        repaired = 0
        records = []
        for row in reader:
            if not row:
                continue
            if len(row) > expected:
                extra = len(row) - expected
                if events_idx is not None:
                    # Keep all columns after `events` aligned; fold surplus tokens
                    # into the event payload instead of shifting exit/P&L columns.
                    trailing_count = expected - events_idx - 1
                    event_end = len(row) - trailing_count
                    row = (row[:events_idx] + [",".join(row[events_idx:event_end])] + row[event_end:])
                else:
                    # Last-resort recovery for legacy schemas without an events field.
                    row = row[:expected - 1] + [",".join(row[expected - 1:])]
                repaired += 1
            elif len(row) < expected:
                row = row + [""] * (expected - len(row))
                repaired += 1
            records.append(row)

    frame = pd.DataFrame(records, columns=headers)
    # Rewrite a normalized copy only after the original has been backed up.
    frame.to_csv(PAPER_TRADES_PATH, index=False)
    return frame, repaired


def _append_paper_trade(row):
    """Append a closed trade while keeping the CSV schema consistent."""
    new_row = pd.DataFrame([row])
    if PAPER_TRADES_PATH.exists() and PAPER_TRADES_PATH.stat().st_size > 0:
        existing, _ = _read_paper_trades()
        # Preserve old columns and add any fields introduced by a newer version.
        all_columns = list(existing.columns)
        all_columns.extend(col for col in new_row.columns if col not in all_columns)
        existing = existing.reindex(columns=all_columns)
        new_row = new_row.reindex(columns=all_columns)
        pd.concat([existing, new_row], ignore_index=True).to_csv(PAPER_TRADES_PATH, index=False)
    else:
        new_row.to_csv(PAPER_TRADES_PATH, index=False)

def edge_verdict(trades_df, n_boot=5000):
    """Plain-language statistical verdict: is the average R per trade distinguishable from zero? (bootstrap 95% interval)"""
    out = {"n": 0, "mean_r": np.nan, "lo": np.nan, "hi": np.nan, "verdict": "No trades yet."}
    if trades_df is None or len(trades_df) == 0 or "r_multiple" not in trades_df:
        return out
    r = pd.to_numeric(trades_df["r_multiple"], errors="coerce").dropna().to_numpy()
    out["n"] = int(len(r))
    if len(r) == 0:
        return out
    rng = np.random.default_rng(0)
    boots = np.array([rng.choice(r, len(r)).mean() for _ in range(n_boot)])
    out.update(mean_r=float(r.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)))
    if len(r) < 30:
        out["verdict"] = f"Only {len(r)} trades - too few to conclude anything (need 30+, ideally 55+ to resolve a modest edge)."
    elif out["lo"] > 0:
        out["verdict"] = "Average R is positive and the 95% interval stays above zero - a possible edge, still confirm out-of-sample and forward."
    elif out["hi"] < 0:
        out["verdict"] = "Average R is negative and the 95% interval stays below zero - this configuration loses money."
    else:
        out["verdict"] = "The 95% interval includes zero - results are NOT distinguishable from luck."
    return out


def breakdown_tables(trades_df):
    """Performance by setup, regime, side, session, quality band and exit reason."""
    if trades_df is None or len(trades_df) == 0:
        return {}
    t = trades_df.copy()
    t["net_points"] = pd.to_numeric(t["net_points"], errors="coerce")
    t["r_multiple"] = pd.to_numeric(t["r_multiple"], errors="coerce")
    et = pd.to_datetime(t["entry_time"], errors="coerce")
    mins = et.dt.hour * 60 + et.dt.minute
    t["session"] = np.where(mins < 11 * 60 + 30, "1 Morning (<11:30)", np.where(mins < 13 * 60, "2 Midday (11:30-13:00)", "3 Afternoon (13:00+)"))
    if "quality" in t:
        q = pd.to_numeric(t["quality"], errors="coerce")
        t["quality_band"] = pd.cut(q, [-99, 6.99, 7.99, 8.99, 99], labels=["< 7", "7 - 7.9", "8 - 8.9", "9+"])
    out = {}
    for key, label in (("setup_type", "Setup"), ("regime", "Regime"), ("side", "Side"), ("session", "Session"),
                       ("quality_band", "Quality score"), ("exit_reason", "Exit reason")):
        if key not in t:
            continue
        g = t.groupby(key, observed=True).agg(Trades=("net_points", "size"), Wins=("net_points", lambda s: int((s > 0).sum())),
                                              Net_points=("net_points", "sum"), Avg_points=("net_points", "mean"), Avg_R=("r_multiple", "mean")).round(2)
        g.insert(2, "Win_rate_%", (100 * g["Wins"] / g["Trades"]).round(0))
        out[label] = g.reset_index().rename(columns={key: label})
    return out


def paper_trades_today_all_indices(ts):
    """Count today's paper trades across Nifty 50 and Sensex, across timeframes."""
    count = 0
    try:
        day = pd.Timestamp(ts).date()
        names = set(SYMBOLS.keys())
        p_df, _ = _read_paper_trades()
        if p_df is not None and not p_df.empty and {"symbol", "entry_time"}.issubset(p_df.columns):
            sub = p_df[p_df["symbol"].astype(str).isin(names)]
            count += int((pd.to_datetime(sub["entry_time"], errors="coerce").dt.date == day).sum())
        state = _load_paper_state()
        for key, bucket in state.items():
            if not any(str(key).startswith(f"{nm}|") or str(key).startswith(f"{nm}_") for nm in names):
                continue
            for tr in (bucket.get("open", {}) or {}).values():
                if pd.Timestamp(tr.get("entry_time")).date() == day:
                    count += 1
    except Exception:
        pass
    return count


def paper_trades_today(symbol_name, timeframe, ts):
    """Trades taken today (closed + still open) for this symbol/timeframe, all strategies combined - drives daily-target mode."""
    count = 0
    try:
        day = pd.Timestamp(ts).date()
        p_df, _ = _read_paper_trades()
        if p_df is not None and not p_df.empty and {"symbol", "timeframe", "entry_time"}.issubset(p_df.columns):
            sub = p_df[(p_df["symbol"] == symbol_name) & ((p_df["timeframe"].astype(str) == str(timeframe)) | bool(CFG.get("cap_all_timeframes")))]
            count += int((pd.to_datetime(sub["entry_time"], errors="coerce").dt.date == day).sum())
        state = _load_paper_state()
        for key in (f"{symbol_name}|{timeframe}", f"{symbol_name}_{timeframe}") if not CFG.get("cap_all_timeframes") else [k for k in state if str(k).startswith(f"{symbol_name}|")]:
            for tr in (state.get(key, {}).get("open", {}) or {}).values():
                if pd.Timestamp(tr.get("entry_time")).date() == day:
                    count += 1
    except Exception:
        pass
    return count



_SCORE_KEYS = (("Higher-timeframe", "htf"), ("Liquidity", "liquidity"), ("Zone", "zone"), ("Market structure", "structure"),
               ("Pullback depth", "pullback_or_pd"), ("Discount", "pullback_or_pd"), ("Volume", "volume"),
               ("VWAP", "vwap_ema"), ("Session", "session"), ("Confirmation candle", "confirm"))


def _score_cols(items):
    """One column per quality-score component (points awarded) so outcomes can be analysed per component."""
    out = {}
    for it in items or []:
        for prefix, key in _SCORE_KEYS:
            if str(it.get("label", "")).startswith(prefix):
                out["pts_" + key] = float(it.get("pts", 0.0))
                break
    return out


def component_effect(trades_df):
    """For every score component: average R (and win rate) when it earned points vs when it earned none / lost points.
    This is how to find out WHICH ingredients of the score actually predict outcomes (needs many trades to be meaningful)."""
    if trades_df is None or len(trades_df) == 0:
        return pd.DataFrame()
    t = trades_df.copy()
    t["r_multiple"] = pd.to_numeric(t["r_multiple"], errors="coerce")
    rows = []
    for col in [c for c in t.columns if c.startswith("pts_")]:
        pts = pd.to_numeric(t[col], errors="coerce")
        for label, mask in (("earned points", pts > 0), ("no / negative points", pts <= 0)):
            g = t[mask]
            if len(g):
                rows.append({"Component": col[4:], "Group": label, "Trades": int(len(g)), "Win rate %": round(100 * float((g["r_multiple"] > 0).mean()), 0),
                             "Avg R": round(float(g["r_multiple"].mean()), 2)})
    return pd.DataFrame(rows)


LEARNED_FILTERS_PATH = Path("kishor_learned_filters.json")


def feature_buckets(rec):
    """Turn one trade / one live candidate into categorical buckets. The SAME function is used when learning from backtest
    trades and when checking a live candidate, so learned rules mean exactly the same thing in both places."""
    b = {}
    def num(key):
        try:
            v = float(rec.get(key, np.nan))
            return v if np.isfinite(v) else None
        except Exception:
            return None
    for key, name in (("setup_type", "setup"), ("regime", "regime"), ("strategy", "strategy"), ("side", "side"), ("stop_mode", "stop_mode")):
        if rec.get(key) not in (None, "") and not (isinstance(rec.get(key), float) and np.isnan(rec.get(key))):
            b[name] = str(rec[key])
    m = num("signal_min")
    if m is not None and m > 0:
        b["session"] = "morning" if m < 11 * 60 + 30 else "midday" if m < 13 * 60 else "afternoon"
    ra = num("risk_atr")
    if ra is not None:
        b["stop_size"] = "tight (<1.0 ATR)" if ra < 1.0 else "medium (1.0-1.4 ATR)" if ra < 1.4 else "wide (1.4+ ATR)"
    cr = num("conf_range_atr")
    if cr is not None:
        b["confirm_candle_size"] = "small (<0.8 ATR)" if cr < 0.8 else "normal (0.8-1.3 ATR)" if cr < 1.3 else "large (1.3+ ATR)"
    cl = num("conf_close_loc")
    if cl is not None:
        dc = cl if str(rec.get("side", "LONG")) == "LONG" else 1.0 - cl
        b["confirm_close"] = "strong close (70%+ of range)" if dc >= 0.70 else "weaker close (<70%)"
    cb = num("conf_body")
    if cb is not None:
        b["confirm_body"] = "big body (50%+)" if cb >= 0.50 else "small body (<50%)"
    q = num("quality")
    if q is not None:
        b["quality_band"] = "score < 7" if q < 7 else "score 7-8.9" if q < 9 else "score 9+"
    for k in list(rec.keys()):
        if str(k).startswith("pts_"):
            v = num(k)
            if v is not None:
                b["score:" + str(k)[4:]] = "earned points" if v > 0 else "no points"
    return b


def learned_block_reason(rules, rec):
    """Reason string if the candidate falls in a bucket that learned rules block, else ''."""
    try:
        b = feature_buckets(rec)
        for r in rules:
            if b.get(r["feature"]) == r["bucket"]:
                return (f"Learned filter: {r['feature']} = '{r['bucket']}' lost in your backtest "
                        f"(in-sample {r['is_avg_r']:+.2f}R over {r['is_n']} trades, out-of-sample {r['oos_avg_r']:+.2f}R over {r['oos_n']})")
    except Exception:
        pass
    return ""


def learn_filters(trades_df, bar_min=5, min_trades=60, min_bucket=8, block_avg_r=-0.25):
    """Find buckets that lose in the IN-SAMPLE part AND keep losing OUT-OF-SAMPLE. Only those become block rules.
    This is a data-driven guard against false setups, not a guarantee: with few trades some buckets look bad by chance."""
    out = {"ok": False, "message": "", "candidates": pd.DataFrame(), "rules": [], "effect": {}}
    if trades_df is None or len(trades_df) < min_trades or "sample" not in trades_df:
        out["message"] = f"Need at least {min_trades} trades with an in-sample / out-of-sample split (this result has {0 if trades_df is None else len(trades_df)})."
        return out
    t = trades_df.copy().reset_index(drop=True)
    t["r_multiple"] = pd.to_numeric(t["r_multiple"], errors="coerce")
    buckets = []
    for _, r in t.iterrows():
        rec = r.to_dict()
        ts = pd.Timestamp(rec["signal_time"])
        rec["signal_min"] = ts.hour * 60 + ts.minute + int(bar_min)
        buckets.append(feature_buckets(rec))
    B = pd.DataFrame(buckets)
    is_idx = t.index[t["sample"] == "IS"]
    oos_idx = t.index[t["sample"] == "OOS"]
    rows, members = [], {}
    for feat in B.columns:
        for bucket in B[feat].dropna().unique():
            in_b = B.index[B[feat] == bucket]
            gi = t.loc[is_idx.intersection(in_b), "r_multiple"].dropna()
            ri = t.loc[is_idx.difference(in_b), "r_multiple"].dropna()           # the REST of the in-sample trades
            go = t.loc[oos_idx.intersection(in_b), "r_multiple"].dropna()
            ro = t.loc[oos_idx.difference(in_b), "r_multiple"].dropna()
            if len(gi) < min_bucket or len(ri) < min_bucket or len(gi) / max(len(is_idx), 1) > 0.60:
                continue                                                          # too small, nothing to compare against, or it is most of the sample
            m_is, m_rest = float(gi.mean()), float(ri.mean())
            se = float(np.sqrt(gi.var(ddof=1) / len(gi) + ri.var(ddof=1) / len(ri))) if len(gi) > 1 and len(ri) > 1 else np.inf
            gap = m_rest - m_is
            propose = (m_is <= block_avg_r) and (gap - 0.84 * se > 0)            # clearly worse than the rest of the trades
            validated = bool(propose and len(go) >= 3 and float(go.mean()) <= 0 and (len(ro) == 0 or float(go.mean()) < float(ro.mean())))
            rows.append({"Feature": feat, "Bucket": bucket, "IS_n": int(len(gi)), "IS_avg_R": round(m_is, 2), "IS_rest_avg_R": round(m_rest, 2),
                         "OOS_n": int(len(go)), "OOS_avg_R": round(float(go.mean()), 2) if len(go) else np.nan,
                         "OOS_rest_avg_R": round(float(ro.mean()), 2) if len(ro) else np.nan, "Proposed": bool(propose), "Validated": validated, "_gap": gap})
            members[(feat, bucket)] = set(in_b)
    cand = pd.DataFrame(rows)
    if cand.empty:
        out["message"] = "No bucket had enough trades (and a large enough comparison group) to evaluate."
        return out
    chosen = []
    for r in cand[cand["Validated"]].sort_values("_gap", ascending=False).itertuples():
        s = members[(r.Feature, r.Bucket)]
        if any(len(s & members[(c.Feature, c.Bucket)]) / max(len(s | members[(c.Feature, c.Bucket)]), 1) > 0.8 for c in chosen):
            continue                                                              # same trades as a rule already chosen
        chosen.append(r)
        if len(chosen) == 4:
            break
    out["candidates"] = cand.drop(columns=["_gap"])
    out["rules"] = [{"feature": r.Feature, "bucket": r.Bucket, "is_n": int(r.IS_n), "is_avg_r": float(r.IS_avg_R),
                     "oos_n": int(r.OOS_n), "oos_avg_r": float(r.OOS_avg_R)} for r in chosen]
    oos = t[t["sample"] == "OOS"]
    if len(oos):
        keep = [k for k in oos.index if not any(B.loc[k].get(r["feature"]) == r["bucket"] for r in out["rules"])]
        out["effect"] = {"oos_trades": int(len(oos)), "oos_avg_r_all": float(oos["r_multiple"].mean()), "oos_total_r_all": float(oos["r_multiple"].sum()),
                         "kept_trades": int(len(keep)), "oos_avg_r_kept": float(oos.loc[keep, "r_multiple"].mean()) if keep else np.nan,
                         "oos_total_r_kept": float(oos.loc[keep, "r_multiple"].sum()) if keep else 0.0}
    out["ok"] = True
    out["message"] = (f"{len(out['rules'])} rule(s) lost in-sample AND out-of-sample." if out["rules"]
                      else "No bucket was consistently bad in BOTH parts - nothing is safe to block yet. More trades are needed.")
    return out


def save_learned_rules(rules, meta=None):
    LEARNED_FILTERS_PATH.write_text(json.dumps({"created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "meta": meta or {}, "rules": rules}, indent=2), encoding="utf-8")


def load_learned_rules():
    try:
        if LEARNED_FILTERS_PATH.exists():
            return list(json.loads(LEARNED_FILTERS_PATH.read_text(encoding="utf-8")).get("rules", []))
    except Exception:
        pass
    return []


def candle_close_window(tf, now=None):
    """(in_window, seconds_since_close): True shortly before / after a candle boundary, when a new signal can appear."""
    bm = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60}.get(tf)
    if not bm:
        return False, 9999.0
    now = now or datetime.now(ZoneInfo("Asia/Kolkata"))
    mins = now.hour * 60 + now.minute + now.second / 60.0
    if not (9 * 60 + 15 <= mins <= 15 * 60 + 35):
        return False, 9999.0
    since = ((mins - (9 * 60 + 15)) % bm) * 60.0
    return bool(since <= 45 or bm * 60 - since <= 8), float(since)

def _strategy_lockout(symbol_name, timeframe, strategy, ts):
    """Daily trade limit + consecutive-loss lockout per strategy, from persistent trade history."""
    try:
        p_df, _ = _read_paper_trades()
        need = {"symbol", "timeframe", "strategy", "entry_time", "net_points"}
        if p_df is None or p_df.empty or not need.issubset(p_df.columns):
            return False, ""
        day = pd.Timestamp(ts).date()
        day_all = p_df[(p_df["symbol"] == symbol_name) & ((p_df["timeframe"].astype(str) == str(timeframe)) | bool(CFG.get("cap_all_timeframes")))].copy()
        day_all["entry_dt"] = pd.to_datetime(day_all["entry_time"], errors="coerce")
        day_all = day_all[day_all["entry_dt"].dt.date == day]
        if len(day_all) >= int(CFG["max_trades_day"]):
            return True, f"daily limit of {int(CFG['max_trades_day'])} paper trades (all strategies combined) reached"
        if "risk" in day_all and len(day_all):
            r_today = (pd.to_numeric(day_all["net_points"], errors="coerce") / pd.to_numeric(day_all["risk"], errors="coerce").replace(0, np.nan)).sum()
            if np.isfinite(r_today) and r_today <= -float(CFG.get("max_daily_loss_r", 99.0)):
                return True, f"daily loss limit reached ({r_today:+.1f}R today, limit -{float(CFG['max_daily_loss_r']):.1f}R) - no more entries today"
        sub = day_all[day_all["strategy"] == strategy].sort_values("entry_dt")
        nets = pd.to_numeric(sub["net_points"], errors="coerce").dropna().tolist()
        k = int(CFG["max_consec_losses"])
        if len(nets) >= k and all(v < 0 for v in nets[-k:]):
            return True, f"{strategy}: {k} consecutive losses today - locked until next session"
    except Exception:
        pass
    return False, ""


def remember_setup_lifecycle(analysis, df, symbol_name, timeframe):
    """Keep a session-persistent audit trail so an armed setup never silently vanishes from the UI."""
    if not hasattr(st, "session_state"):
        return []
    state = st.session_state.setdefault("kishor_setup_lifecycle", {})
    history = st.session_state.get("kishor_setup_history")
    if history is None:
        try:
            _life_path = Path("kishor_setup_lifecycle.csv")
            history = pd.read_csv(_life_path).tail(150).to_dict("records") if _life_path.exists() else []
        except Exception:
            history = []
        st.session_state["kishor_setup_history"] = history
    def _log_lifecycle_event(row):
        try:
            _life_path = Path("kishor_setup_lifecycle.csv")
            pd.DataFrame([row]).to_csv(_life_path, mode="a", header=not _life_path.exists(), index=False)
        except Exception:
            pass
    bar_ts = pd.Timestamp(df.index[-1])
    bar_min = _bar_minutes(df)
    current = {}
    for w in analysis.get("watchlist", []):
        since = str(w.get("since", bar_ts))
        ident = "|".join((str(symbol_name), str(timeframe), str(w.get("strategy")), str(w.get("setup")), str(w.get("dir")), since))
        current[ident] = w
        rec = state.get(ident)
        if rec is None:
            rec = {"id": ident, "Symbol": symbol_name, "TF": timeframe, "Strategy": w.get("strategy"),
                   "Setup": w.get("setup"), "Side": "BUY" if int(w.get("dir", 1)) == 1 else "SELL",
                   "Since": since, "Trigger": float(w.get("trigger", np.nan)), "Invalidation": float(w.get("inv_level", np.nan)),
                   "Status": "ARMED", "Reason": "Waiting for a completed candle to touch and hold near / beyond the trigger.", "Last seen": str(bar_ts)}
            state[ident] = rec
            history.append(dict(rec))
            _log_lifecycle_event(rec)
        else:
            rec["Last seen"] = str(bar_ts)
            if rec.get("Status") in ("ARMED", "NOT REDETECTED"):
                rec["Status"] = "ARMED"
                rec["Reason"] = "Still active; live tick monitor watches the original trigger and invalidation; 5m candle confirmation is required."
    # Close old active records that the current detector no longer emits, and explain why.
    for ident, rec in list(state.items()):
        if ident in current or rec.get("Status") != "ARMED":
            continue
        if not ident.startswith(f"{symbol_name}|{timeframe}|"):
            continue
        d = 1 if rec.get("Side") == "BUY" else -1
        close = float(df.Close.iloc[-1]); high = float(df.High.iloc[-1]); low = float(df.Low.iloc[-1])
        inv = float(rec.get("Invalidation", np.nan)); trig = float(rec.get("Trigger", np.nan))
        since = pd.Timestamp(rec.get("Since"))
        try:
            age_bars = int((pd.DatetimeIndex(df.index) > since).sum())
        except Exception:
            age_bars = max(0, int((bar_ts - since).total_seconds() // (bar_min * 60)))
        confirmed_trade = any(analysis.get(k) and analysis[k].get("setup") == rec.get("Setup") and int(analysis[k].get("dir", 0)) == d for k in ("signal_swing", "signal_scalp"))
        confirmed_reject = next((r for r in analysis.get("rejections", []) if r.get("setup") == rec.get("Setup") and int(r.get("dir", 0)) == d and str(r.get("status", "")).startswith("CONFIRMED")), None)
        if confirmed_trade:
            status, reason = "CONFIRMED — TRADE CREATED", "The setup passed confirmation, quality and risk checks and became a trade signal."
        elif confirmed_reject:
            status, reason = "CONFIRMED — REJECTED", str(confirmed_reject.get("reasons", "A confirmation passed but another gate rejected it."))
        elif np.isfinite(inv) and ((d == 1 and close < inv) or (d == -1 and close > inv)):
            status, reason = "INVALIDATED", f"Latest close {close:,.2f} crossed the setup invalidation level {inv:,.2f}."
        elif np.isfinite(trig) and ((d == 1 and high >= trig) or (d == -1 and low <= trig)):
            status, reason = "TRIGGER TOUCHED — NO ENTRY", f"Price reached trigger {trig:,.2f}, but the candle did not become a selected valid trade. Check close confirmation, quality score and risk/obstacle gates."
        elif age_bars >= 8:
            status, reason = "EXPIRED", f"Setup was not confirmed within 8 candles (age {age_bars}); expired instead of remaining armed indefinitely."
        else:
            status, reason = "NOT REDETECTED", "The current candle scan no longer detects this retest. Kept in history so it does not disappear without an audit trail."
        rec["Status"], rec["Reason"], rec["Last seen"] = status, reason, str(bar_ts)
        history.append(dict(rec))
        _log_lifecycle_event(rec)
    # Keep the UI and session memory bounded.
    if len(history) > 150:
        del history[:-150]
    st.session_state["kishor_setup_lifecycle"] = state
    st.session_state["kishor_setup_history"] = history
    return history[-60:]


def _update_paper_trader_one_bar(df, symbol_name, timeframe, analysis, slippage_points, round_trip_cost):
    """
    Paper trade simulator maintaining swing trades only:
    - 1-bar delayed fill at open
    - Fixed initial stop loss
    - Conservative intra-bar stop-first ordering
    - Partial booking at Target 1 with trailing breakeven
    - Auto session exit at 15:25 IST
    """
    state = _load_paper_state()
    key = f"{symbol_name}|{timeframe}"
    item = state.setdefault(key, {"last_bar": None, "pending": {}, "open": {}})
    bar_time = str(df.index[-1])
    if item.get("last_bar") == bar_time:
        return item

    bar = df.iloc[-1]
    ts = bar_time

    pending = item.get("pending", {})
    if not paper_enabled:
        pending.clear()

    interval_minutes = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60, "1d": 1440}.get(timeframe, 5)
    item["cancelled"] = {}
    still_pending = {}
    for strategy, sig in list(pending.items()):
        if strategy in item.get("open", {}):
            continue
        try:
            bars_since = int(round((pd.Timestamp(ts) - pd.Timestamp(sig["signal_time"])).total_seconds() / 60.0 / interval_minutes))
        except Exception:
            continue
        mode = str(sig.get("entry_mode", "MARKET")).upper()
        window = 1 if mode == "MARKET" else int(CFG.get("trigger_break_candles", 2)) if mode == "TRIGGER_BREAK" else int(CFG.get("stop_break_candles", 2)) if mode == "STOP_BREAK" else int(CFG.get("limit_retest_candles", 3))
        if bars_since < 1:
            continue
        if bars_since > window:
            msg = f"{strategy} {mode} order expired: dashboard next saw it after {bars_since} candles; allowed window was {window}. No fill assumed."
            item["cancelled"][strategy] = msg
            item.setdefault("cancel_history", []).append({"time": ts, "strategy": strategy, "reason": msg})
            item["cancel_history"] = item["cancel_history"][-50:]
            continue
        direction = int(sig["direction"])
        stop = float(sig.get("stop_price", np.nan))
        trig = float(sig.get("trigger", np.nan))
        planned_entry = float(sig.get("planned_entry", np.nan))
        o_, h_, l_ = float(bar.Open), float(bar.High), float(bar.Low)
        entry, mid_fill, cancel = None, False, ""
        planned_t1 = float(sig.get("planned_target1", np.nan))
        # If the move has already reached its planned T1 while the order was waiting, never chase it.
        if np.isfinite(planned_t1) and ((direction == 1 and h_ >= planned_t1) or (direction == -1 and l_ <= planned_t1)):
            cancel = "MISSED — price reached planned Target 1 before a confirmed paper fill; no chasing allowed"
        if not cancel and mode == "TRIGGER_BREAK":
            stop_hit = (l_ <= stop) if direction == 1 else (h_ >= stop)
            trigger_hit = (h_ >= trig) if direction == 1 else (l_ <= trig)
            if stop_hit and trigger_hit:
                cancel = "both trigger and protective stop traded in the same candle; conservative stop-first rule applied"
            elif stop_hit:
                cancel = "protective stop traded before the trigger entry"
            elif trigger_hit and np.isfinite(trig):
                entry = (max(o_, trig) + slippage_points) if direction == 1 else (min(o_, trig) - slippage_points)
                mid_fill = True
        elif not cancel and mode == "STOP_BREAK":
            level = float(sig.get("level", np.nan))
            if np.isfinite(stop) and ((direction == 1 and l_ <= stop) or (direction == -1 and h_ >= stop)):
                cancel = "the stop level traded before the entry triggered"
            elif np.isfinite(level) and ((direction == 1 and h_ >= level) or (direction == -1 and l_ <= level)):
                entry = (max(o_, level) + slippage_points) if direction == 1 else (min(o_, level) - slippage_points)
                mid_fill = True
        elif not cancel and mode == "LIMIT_RETEST":
            if np.isfinite(trig):
                if (direction == 1 and (o_ <= trig or (np.isfinite(stop) and l_ <= stop))) or (direction == -1 and (o_ >= trig or (np.isfinite(stop) and h_ >= stop))):
                    cancel = "price opened through the trigger or traded the stop first - the confirmation failed"
                elif (direction == 1 and l_ <= trig) or (direction == -1 and h_ >= trig):
                    entry = trig + (slippage_points if direction == 1 else -slippage_points)
                    mid_fill = True
        elif not cancel:
            entry = o_ + (slippage_points if direction == 1 else -slippage_points)

        if cancel:
            msg = f"{strategy} {mode} order cancelled: {cancel}"
            item["cancelled"][strategy] = msg
            item.setdefault("cancel_history", []).append({"time": ts, "strategy": strategy, "reason": msg})
            item["cancel_history"] = item["cancel_history"][-50:]
            continue
        if entry is None:
            if bars_since < window:
                still_pending[strategy] = sig                   # keep the resting order for the next candle
            else:
                item["cancelled"][strategy] = f"{strategy} {mode} order expired unfilled after {window} candle(s) - price never reached the entry level"
            continue

        risk = abs(entry - stop) if np.isfinite(stop) else float(sig.get("risk", np.nan))
        atr_for_chase = float(sig.get("atr", np.nan))
        if mode in ("TRIGGER_BREAK", "STOP_BREAK") and np.isfinite(trig) and np.isfinite(atr_for_chase) and atr_for_chase > 0:
            chase_distance = (entry - trig) * direction
            if chase_distance > max(0.25 * atr_for_chase, 2.0 * float(slippage_points)):
                msg = (f"MISSED — entry gapped {chase_distance:,.1f} points beyond trigger, "
                       f"over the {max(0.25 * atr_for_chase, 2.0 * float(slippage_points)):,.1f}-point chase limit")
                item["cancelled"][strategy] = msg
                item.setdefault("cancel_history", []).append({"time": ts, "strategy": strategy, "reason": msg})
                item["cancel_history"] = item["cancel_history"][-50:]
                continue
        if mode == "MARKET":
            if CFG.get("require_hold", True) and np.isfinite(trig) and not ((o_ > trig) if direction == 1 else (o_ < trig)):
                item["cancelled"][strategy] = f"{strategy} entry cancelled: next candle opened {o_:,.1f}, not beyond the confirmation trigger {trig:,.1f}"
                continue
            if not np.isfinite(risk) or risk <= 0 or abs(entry - planned_entry) > 0.5 * risk:
                msg = f"{strategy} MARKET fill skipped: gap / risk at the open was outside the planned risk tolerance."
                item["cancelled"][strategy] = msg
                item.setdefault("cancel_history", []).append({"time": ts, "strategy": strategy, "reason": msg})
                item["cancel_history"] = item["cancel_history"][-50:]
                continue
        else:
            atr_s = float(sig.get("atr", np.nan))
            k_ = strategy.lower()
            lo_r = float(CFG[f"{k_}_min_risk_atr"]) * atr_s if (mode == "LIMIT_RETEST" and np.isfinite(atr_s)) else 0.0
            hi_r = float(CFG[f"{k_}_max_risk_atr"]) * 1.15 * atr_s if np.isfinite(atr_s) else np.inf
            if not np.isfinite(risk) or risk <= 0 or (entry - stop) * direction <= 0 or not (lo_r <= risk <= hi_r):
                msg = f"{strategy} {mode} fill skipped: risk of {risk:,.1f} points at that price is outside the allowed range."
                item["cancelled"][strategy] = msg
                item.setdefault("cancel_history", []).append({"time": ts, "strategy": strategy, "reason": msg})
                item["cancel_history"] = item["cancel_history"][-50:]
                continue

        if not np.isfinite(stop):
            stop = entry - direction * risk

        t1 = entry + direction * float(sig.get("target1_r", 1.5) * risk)
        t2 = entry + direction * float(sig.get("target2_r", 2.5) * risk)

        item.setdefault("open", {})[strategy] = {
            "signal_id": sig.get("signal_id", f"{symbol_name}|{timeframe}|{sig['signal_time']}|{strategy}"),
            "fill_id": str(uuid.uuid4()),
            "symbol": symbol_name, "timeframe": timeframe, "strategy": strategy,
            "direction": direction, "side": "LONG" if direction == 1 else "SHORT",
            "signal_time": sig["signal_time"], "entry_time": ts, "entry": entry,
            "initial_stop": stop, "stop": stop, "active_stop": stop, "target1": t1, "target2": t2, "risk": risk,
            "target1_hit": False, "t1_partial_fraction": 0.0,
            "remaining_fraction": 1.0, "realized_gross_points": 0.0,
            "events": [{"event": "ENTRY_FILLED", "time": ts, "price": entry}],
            "slippage_points": slippage_points,
            "round_trip_cost_points": round_trip_cost,
            "entry_mode": mode, "mid_fill_bar": ts if mid_fill else None,
            **{k: sig[k] for k in ("setup_type", "quality", "quality_label", "evidence", "invalidation", "regime", "trigger", "stop_mode") if k in sig}
        }
    item["pending"] = still_pending

    for strategy, trade in list(item.get("open", {}).items()):
        hi, lo = float(bar.High), float(bar.Low)
        d = int(trade["direction"])

        if trade.pop("stop_to_breakeven_pending", False):
            trade["active_stop"] = float(trade["entry"])  # separate breakeven stop - the INITIAL stop (trade["stop"]) is never overwritten
            trade.setdefault("events", []).append({"event": "STOP_MOVED_TO_BREAKEVEN", "time": ts, "price": float(trade["entry"])})

        active_stop = float(trade.get("active_stop", trade["stop"]))
        stop_hit = lo <= active_stop if d == 1 else hi >= active_stop
        t2_hit = hi >= trade["target2"] if d == 1 else lo <= trade["target2"]
        t1_hit = hi >= trade["target1"] if d == 1 else lo <= trade["target1"]
        if trade.get("mid_fill_bar") == ts:     # filled mid-candle by a limit / stop order: this candle's high or low may have come BEFORE the fill
            t2_hit = t1_hit = False

        exit_price, exit_reason = None, None
        local_bar_time = pd.Timestamp(ts)
        eod_exit = (local_bar_time.weekday() < 5 and (local_bar_time.hour, local_bar_time.minute) >= (15, 25))

        remaining = float(trade.get("remaining_fraction", 1.0))
        realized = float(trade.get("realized_gross_points", 0.0))

        if eod_exit:
            exit_price, exit_reason = float(bar.Close), "SESSION_EXIT"
        elif stop_hit:
            exit_price, exit_reason = active_stop, "STOP AFTER T1" if trade.get("target1_hit") else "STOP LOSS"
        else:
            if t1_hit and not trade.get("target1_hit"):
                t1_fill = float(trade["target1"]) - d * slippage_points
                realized += 0.5 * ((t1_fill - float(trade["entry"])) * d)
                remaining = 0.5
                trade["target1_hit"] = True
                trade["t1_partial_fraction"] = 0.5
                trade["target1_time"] = ts
                trade["stop_to_breakeven_pending"] = True
                trade.setdefault("events", []).append({"event": "TARGET_1_PARTIAL_EXIT", "time": ts, "price": t1_fill, "fraction": 0.5})
            if t2_hit:
                exit_price, exit_reason = float(trade["target2"]), "TARGET 2"
            if exit_price is None and int(CFG.get("fail_exit_candles", 0)) > 0 and not trade.get("target1_hit"):
                _trg = float(trade.get("trigger", np.nan))
                _since = int(round((pd.Timestamp(ts) - pd.Timestamp(trade["entry_time"])).total_seconds() / 60.0 / interval_minutes))
                if np.isfinite(_trg) and _since < int(CFG["fail_exit_candles"]) and ((float(bar.Close) <= _trg) if d == 1 else (float(bar.Close) >= _trg)):
                    exit_price, exit_reason = float(bar.Close), "FAILED HOLD"

        if exit_price is not None:
            exit_price -= d * slippage_points
            realized += remaining * ((exit_price - float(trade["entry"])) * d)
            trade["realized_gross_points"] = realized
            trade["remaining_fraction"] = 0.0
            trade.setdefault("events", []).append({"event": "TRADE_CLOSED", "time": ts, "price": exit_price, "reason": exit_reason})
            costs = float(trade.get("round_trip_cost_points", 0.0))
            net = realized - costs
            _append_paper_trade({
                **trade, "exit_time": ts, "exit": exit_price,
                "exit_reason": exit_reason, "gross_points": realized,
                "cost_points": costs, "net_points": net,
                "result": "WIN" if net > 0 else "LOSS" if net < 0 else "BREAKEVEN"
            })
            del item["open"][strategy]
        else:
            trade["realized_gross_points"] = realized
            trade["remaining_fraction"] = remaining

    if paper_enabled and analysis is not None:
        signal_dt = pd.Timestamp(ts)
        session_open = signal_dt.weekday() < 5 and (9, 20) <= (signal_dt.hour, signal_dt.minute) <= (15, 10)
        notes = item.setdefault("notes", {})
        notes.clear()
        if session_open:
            for strat, pre, allowed in (("SWING", "pa", True),):
                if not allowed or strat in item.get("open", {}) or strat in item.get("pending", {}):
                    continue
                direction_now = int(analysis.get(f"{pre}_direction", 0))
                if not direction_now:
                    continue
                if CFG.get("cap_all_timeframes"):
                    clash = [str(k).split("|")[-1] for k, v in state.items() if str(k).startswith(f"{symbol_name}|") and k != key and
                             any(int(t_.get("direction", 0)) == direction_now for t_ in list((v.get("open") or {}).values()) + list((v.get("pending") or {}).values()))]
                    if clash:
                        notes[strat] = f"{strat}: skipped - already in / waiting for a {'BUY' if direction_now == 1 else 'SELL'} on {', '.join(clash)} (no stacking)"
                        continue
                locked, why = _strategy_lockout(symbol_name, timeframe, strat, ts)
                if locked:
                    notes[strat] = why
                    continue
                s_risk = float(analysis.get(f"{pre}_risk", np.nan))
                s_stop = float(analysis.get(f"{pre}_stop", np.nan))
                s_entry = float(analysis.get(f"{pre}_entry", np.nan))
                if np.isfinite(s_risk) and s_risk > 0 and np.isfinite(s_stop) and np.isfinite(s_entry):
                    item["pending"][strat] = {
                        "direction": direction_now, "signal_time": ts, "signal_id": str(uuid.uuid4()),
                        "decision": analysis.get("scalp_signal", "") if strat == "SCALP" else analysis.get("confirmed_signal", ""),
                        "regime": analysis.get("regime", ""), "setup_type": analysis.get(f"{pre}_setup", ""),
                        "risk": s_risk, "planned_entry": s_entry, "stop_price": s_stop,
                        "planned_target1": float(analysis.get(f"{pre}_target1", np.nan)),
                        "planned_target2": float(analysis.get(f"{pre}_target2", np.nan)),
                        "target1_r": float(analysis.get(f"{pre}_t1_r", 1.0 if strat == "SCALP" else 1.5)),
                        "target2_r": float(analysis.get(f"{pre}_t2_r", 1.8 if strat == "SCALP" else 2.5)),
                        "trigger": float(analysis.get(f"{pre}_trigger", np.nan)),
                        "stop_mode": analysis.get(f"{pre}_stop_mode", ""),
                        "entry_mode": str(CFG.get("entry_mode", "TRIGGER_BREAK")).split(" ")[0].upper(),
                        "level": float(analysis.get(f"{pre}_trigger", np.nan)) if str(CFG.get("entry_mode", "TRIGGER_BREAK")).split(" ")[0].upper() == "TRIGGER_BREAK" else (float(df.High.iloc[-1]) if direction_now == 1 else float(df.Low.iloc[-1])),
                        "atr": float(analysis.get("atr", np.nan)),
                        "quality": float(analysis.get(f"{pre}_quality", np.nan)),
                        "quality_label": analysis.get(f"{pre}_quality_label", ""),
                        "evidence": analysis.get(f"{pre}_evidence", ""),
                        "invalidation": analysis.get(f"{pre}_invalidation", ""),
                    }

    item["last_bar"] = bar_time
    _save_paper_state(state)
    return item


def update_paper_trader(df, symbol_name, timeframe, analysis, slippage_points, round_trip_cost):
    """Replay all unseen completed bars so refresh gaps do not silently expire valid pending orders."""
    if df is None or df.empty:
        return _load_paper_state().get(f"{symbol_name}|{timeframe}", {"pending": {}, "open": {}})
    state = _load_paper_state()
    key = f"{symbol_name}|{timeframe}"
    last_bar = (state.get(key) or {}).get("last_bar")
    if last_bar:
        try:
            unseen = df.loc[pd.to_datetime(df.index) > pd.Timestamp(last_bar)]
        except Exception:
            unseen = df.iloc[-1:]
    else:
        # On first run, do not fabricate historical fills; start from the latest completed candle.
        unseen = df.iloc[-1:]
    if unseen.empty:
        return state.get(key, {"pending": {}, "open": {}})
    # The loaded history normally covers only a few sessions. Cap replay work defensively.
    if len(unseen) > 1200:
        unseen = unseen.iloc[-1200:]
    result = None
    for bar_ts in unseen.index:
        frame_to_bar = df.loc[:bar_ts]
        # Analyse every unseen completed candle using only data available up to that candle.
        # This fixes the prior behaviour where only the newest candle could discover a signal.
        if bar_ts == unseen.index[-1]:
            bar_analysis = analysis
        else:
            try:
                bar_analysis = analyse(frame_to_bar, n_ext=4, n_int=2)
            except Exception:
                bar_analysis = None
        result = _update_paper_trader_one_bar(frame_to_bar, symbol_name, timeframe,
                                               bar_analysis, slippage_points, round_trip_cost)
    return result or _load_paper_state().get(key, {"pending": {}, "open": {}})


# ==============================================================================

def run_v29_diagnostic_replay(df, symbol_name, timeframe, n_ext=4, n_int=2):
    """Shadow replay: re-analyse each unseen completed candle and write diagnostics only.

    This function never changes paper state, paper trades, signals, thresholds or FYERS settings.
    It starts at the latest candle on first run (no fabricated historical replay).
    """
    if df is None or df.empty:
        return {"processed": 0, "events": 0}
    state_path = Path("kishor_v29_diagnostic_state.json")
    events_path = Path("kishor_v29_diagnostic_events_v2.csv")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    except Exception:
        state = {}
    key = f"{symbol_name}|{timeframe}"
    last = state.get(key)
    if last:
        try:
            unseen = df.loc[pd.to_datetime(df.index) > pd.Timestamp(last)]
        except Exception:
            unseen = df.iloc[-1:]
    else:
        unseen = df.iloc[-1:]
    if unseen.empty:
        return {"processed": 0, "events": 0}
    if len(unseen) > 1200:
        unseen = unseen.iloc[-1200:]
    rows = []
    for bar_ts in unseen.index:
        hist = df.loc[:bar_ts]
        if len(hist) < 40:
            rows.append({"timestamp": str(bar_ts), "symbol": symbol_name, "timeframe": timeframe,
                         "stage": "DATA_GATE", "status": "INSUFFICIENT_HISTORY",
                         "reason": f"Only {len(hist)} candles available; diagnostic analysis requires at least 40."})
            continue
        try:
            shadow = analyse(hist, n_ext=n_ext, n_int=n_int)
            common = {"timestamp": str(bar_ts), "symbol": symbol_name, "timeframe": timeframe,
                      "close": float(hist.Close.iloc[-1]), "regime": shadow.get("regime", ""),
                      "quality_threshold": CFG.get("quality_threshold", np.nan)}
            rows.append({**common, "stage": "BAR_ANALYSIS", "status": "ANALYSED",
                         "reason": "Shadow analysis on this completed candle; no trade rules were modified."})
            for w in shadow.get("watchlist", []) or []:
                rows.append({**common, "stage": "SETUP", "status": "ARMED",
                             "strategy": w.get("strategy", ""), "setup": w.get("setup", ""),
                             "side": "BUY" if int(w.get("dir", 0)) > 0 else "SELL",
                             "trigger": w.get("trigger", np.nan), "invalidation": w.get("inv_level", np.nan),
                             "quality": w.get("quality", np.nan), "reason": w.get("reason", "Watchlist candidate detected")})
            for rej in shadow.get("rejections", []) or []:
                rows.append({**common, "stage": "CONFIRMATION_OR_FILTER",
                             "status": rej.get("status", "REJECTED"), "strategy": rej.get("strategy", ""),
                             "setup": rej.get("setup", ""), "side": "BUY" if int(rej.get("dir", 0)) > 0 else "SELL",
                             "quality": rej.get("quality", np.nan),
                             "reason": str(rej.get("reasons", rej.get("reason", "Rejected; reason not supplied")))})
            for prefix, strat in (("pa", "SWING"), ("scalp", "SCALP")):
                d = int(shadow.get(f"{prefix}_direction", 0) or 0)
                if d:
                    rows.append({**common, "stage": "SIGNAL", "status": "SIGNAL_CREATED", "strategy": strat,
                                 "setup": shadow.get(f"{prefix}_setup", ""), "side": "BUY" if d > 0 else "SELL",
                                 "entry": shadow.get(f"{prefix}_entry", np.nan), "stop": shadow.get(f"{prefix}_stop", np.nan),
                                 "target1": shadow.get(f"{prefix}_target1", np.nan), "target2": shadow.get(f"{prefix}_target2", np.nan),
                                 "quality": shadow.get(f"{prefix}_quality", np.nan),
                                 "reason": "Signal returned by shadow analysis. Not submitted to paper execution."})
            if not shadow.get("watchlist") and not shadow.get("rejections") and not any(int(shadow.get(k, 0) or 0) for k in ("pa_direction", "scalp_direction")):
                rows.append({**common, "stage": "DETECTION", "status": "NO_CANDIDATE",
                             "reason": "No setup, rejection or trade signal returned on this candle."})
        except Exception as exc:
            rows.append({"timestamp": str(bar_ts), "symbol": symbol_name, "timeframe": timeframe,
                         "stage": "ANALYSIS_ERROR", "status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"})
    if rows:
        # Fixed schema prevents pandas from writing variable-width rows when optional fields differ.
        event_columns = [
            "timestamp", "symbol", "timeframe", "close", "regime", "quality_threshold",
            "stage", "status", "strategy", "setup", "side", "trigger", "invalidation",
            "entry", "stop", "target1", "target2", "quality", "reason"
        ]
        event_frame = pd.DataFrame(rows).reindex(columns=event_columns)
        event_frame.to_csv(events_path, mode="a", header=not events_path.exists(), index=False)
    state[key] = str(unseen.index[-1])
    state_path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return {"processed": len(unseen), "events": len(rows)}

# MULTI-TIMEFRAME CONFIRMATION
# ==============================================================================
def timeframe_context(symbol, interval, n_ext, n_int):
    """Fetch completed candles for secondary timeframe."""
    raw_tf = load(symbol, interval, PERIOD[interval])
    frame = indicators(raw_tf.copy())
    result = analyse(frame, n_ext, n_int)
    last = frame.iloc[-1]
    ema_dir = 1 if last.Close > last.EMA20 and last.EMA20 > last.EMA50 else -1 if last.Close < last.EMA20 and last.EMA20 < last.EMA50 else 0
    struct_dir = int(result.get("structure_direction", 0))
    return frame, result, {
        "ema_direction": ema_dir, "structure_direction": struct_dir,
        "close": float(last.Close), "bar_time": str(frame.index[-1]),
        "signal": int(result.get("scalp_direction", 0))
    }

def apply_multi_timeframe_rules(base_analysis, selected_tf, higher_context, lower_context, required=True):
    """Multi-timeframe confirmation: 15m context + 5m setup + 1m trigger."""
    if selected_tf != "5m":
        return base_analysis
    direction = int(base_analysis.get("scalp_direction", 0))
    if not direction:
        base_analysis["mtf_status"] = "WAIT — no 5m setup"
        base_analysis["mtf_blockers"] = ["5-minute setup has not triggered"]
        return base_analysis

    blockers = []
    if not higher_context:
        blockers.append("15-minute context unavailable")
    elif higher_context.get("ema_direction") != direction:
        blockers.append("15-minute EMA trend conflicts with 5m setup")

    if not higher_context or higher_context.get("structure_direction") != direction:
        blockers.append("15-minute structure must confirm same direction")

    if not lower_context or lower_context.get("signal") != direction:
        blockers.append("1-minute entry trigger has not confirmed")

    if required and blockers:
        base_analysis["scalp_direction"] = 0
        base_analysis["scalp_signal"] = "SCALP WAIT — MTF NOT CONFIRMED"
        base_analysis["scalp_entry"] = np.nan
        base_analysis["scalp_stop"] = np.nan
        base_analysis["scalp_target1"] = np.nan
        base_analysis["scalp_target2"] = np.nan
        base_analysis["scalp_setup"] = "NONE"
        base_analysis["scalp_quality_label"] = "BLOCKED BY MTF"
        base_analysis["signal_scalp"] = None
        base_analysis.setdefault("scalp_blockers", []).extend(blockers)

    base_analysis["mtf_status"] = "CONFIRMED" if not blockers else "NOT CONFIRMED"
    base_analysis["mtf_blockers"] = blockers
    return base_analysis


# ==============================================================================
# MAIN APPLICATION INTERFACE (STREAMLIT DASHBOARD)
# ==============================================================================
def _fmt(v, nd=2):
    try:
        return f"{float(v):,.{nd}f}" if pd.notna(v) and np.isfinite(float(v)) else "—"
    except Exception:
        return "—"


def _items_df(items):
    return pd.DataFrame([{"Factor": i["label"], "Points": f"{i['pts']:+.1f}", "Max": f"{i['max']:.0f}", "Evidence": i.get("note", "")} for i in items])


def _swing_labels(df, idxs, highs=True):
    vals = [float(df.High.iloc[k] if highs else df.Low.iloc[k]) for k in idxs[-5:]]
    out = []
    for prev, cur in zip(vals[:-1], vals[1:]):
        out.append(("HH" if cur > prev else "LH") if highs else ("HL" if cur > prev else "LL"))
    return out


def _render_signal(a, pre, sig_key, label, age_s=None):
    """Entry / stop / targets / R:R / evidence / invalidation / strength for one strategy (follows the selected entry method)."""
    sig = a.get(sig_key)
    if not sig:
        st.info(f"No confirmed {label} trade yet. An armed setup can confirm when a completed candle reaches the trigger and holds near / beyond it with directional strength.")
        for line in (a.get("blockers") if pre == "pa" else a.get("scalp_blockers")) or []:
            st.write(f"• {line}")
        return
    plan, d = sig["plan"], sig["dir"]
    trig, stop = sig["confirm"]["trigger"], plan["stop"]
    atr_v = float(a.get("atr", np.nan))
    mode = str(CFG.get("entry_mode", "TRIGGER_BREAK")).split(" ")[0].upper()
    key = "swing" if pre == "pa" else "scalp"
    if mode == "TRIGGER_BREAK":
        win = int(CFG.get("trigger_break_candles", 2))
        ref, ref_label = trig, "Entry trigger"
        instr = (f"📌 **TRIGGER-BREAK ENTRY:** keep a simulated buy-stop/sell-stop at **{trig:,.1f}** for the next {win} completed candles. "
                 f"If the next candle opens beyond the trigger, use the open as the fill; otherwise fill when its high/low crosses the trigger. "
                 f"Cancel if the protective stop {stop:,.1f} trades first, if trigger and stop are both touched in one candle (conservative ordering), "
                 f"or after {win} candles. Do not chase if the live price has moved too far beyond the trigger or the structural stop is no longer protective. This is a paper-entry instruction, not a live FYERS order.")
    elif mode == "LIMIT_RETEST":
        win = int(CFG.get("limit_retest_candles", 3))
        ref, ref_label = trig, "Entry (limit)"
        instr = (f"📌 **LIMIT ORDER:** place a {'buy' if d == 1 else 'sell'} limit at **{trig:,.1f}** (the confirmation trigger), valid for the next {win} candles. "
                 f"CANCEL it if a candle opens {'at or below' if d == 1 else 'at or above'} {trig:,.1f} (the confirmation failed), if price trades {'below' if d == 1 else 'above'} the stop {stop:,.1f} first, "
                 f"or if it is still unfilled after {win} candles. In backtests about half of the signals never retest and are simply skipped.")
    elif mode == "STOP_BREAK":
        win = int(CFG.get("stop_break_candles", 2))
        lvl = a.get("conf_high") if d == 1 else a.get("conf_low")
        ref, ref_label = (float(lvl) if lvl is not None else plan["entry"]), "Entry (stop order)"
        instr = (f"📌 **STOP ORDER:** place a {'buy-stop' if d == 1 else 'sell-stop'} at **{ref:,.1f}** (just beyond the confirmation candle's {'high' if d == 1 else 'low'}), valid for the next {win} candles. "
                 f"CANCEL it if price trades {'below' if d == 1 else 'above'} the stop {stop:,.1f} first or it is unfilled after {win} candles.")
    else:
        ref, ref_label = plan["entry"], "Entry (next open)"
        instr = (f"📌 **MARKET ENTRY:** enter ONLY if the next candle opens {'above' if d == 1 else 'below'} **{trig:,.1f}** (the confirmation trigger). "
                 f"If it opens at or {'below' if d == 1 else 'above'} {trig:,.1f}, CANCEL - the setup failed to hold.")
    risk_ref = abs(ref - stop)
    risk_atr_ref = risk_ref / atr_v if np.isfinite(atr_v) and atr_v > 0 else plan["risk_atr"]
    t1_ref, t2_ref = ref + d * plan["t1_r"] * risk_ref, ref + d * plan["t2_r"] * risk_ref
    side = "🟢 ▲ BUY" if d == 1 else "🔴 ▼ SELL"
    st.success(f"CONFIRMED {label} {side} — {sig['setup']} — rule score {sig['score']:.1f}/13 → {sig['label']} setup")
    k = st.columns(6)
    k[0].metric(ref_label, _fmt(ref))
    k[1].metric("FIXED Stop Loss", _fmt(stop))
    k[2].metric(f"Target 1 ({plan['t1_r']:.1f}R)", _fmt(t1_ref))
    k[3].metric(f"Target 2 ({plan['t2_r']:.1f}R)", _fmt(t2_ref))
    k[4].metric("Risk (pts)", _fmt(risk_ref))
    k[5].metric("Planned R:R (to T2)", f"1 : {plan['rr']:.1f}")
    if age_s is not None:
        if age_s <= 90:
            st.success(f"⏱ Signal age: {age_s:.0f} s since the confirmation candle closed - entry is fresh.")
        else:
            st.error(f"⏱ Signal age: {age_s:.0f} s ({age_s / 60:.1f} min) since the confirmation candle closed - CHECK that price is still beyond {trig:,.1f} and near the planned entry before acting; if it has run away, skip it.")
    st.warning(instr)
    if mode == "LIMIT_RETEST" and np.isfinite(atr_v) and risk_ref < float(CFG[f"{key}_min_risk_atr"]) * atr_v:
        st.error(f"⚠️ At the limit price the stop is only {risk_atr_ref:.2f} ATR away - tighter than the {CFG[f'{key}_min_risk_atr']} ATR minimum. "
                 "The backtest and paper trader SKIP such fills (a stop that close is inside normal noise). Skip this trade too.")
    mode_txt = "just beyond the confirmation candle (structural stop was too far)" if plan.get("stop_mode") == "SIGNAL_CANDLE" else "beyond the structural level"
    fn = int(CFG.get("fail_exit_candles", 0))
    st.info(f"🛑 **Stop distance at that entry: {risk_ref:.1f} points = {risk_atr_ref:.2f} ATR = {100 * risk_ref / ref:.2f}% of price** · placed {mode_txt}. Fixed after entry."
            + (f" If a candle closes back through {trig:,.1f} within {fn} candle(s) without reaching Target 1, the plan is to exit at that close instead of waiting for the stop." if fn > 0 else ""))
    st.caption("Capital and position sizing do not affect this signal. The levels shown are for the underlying index; confirm the actual option premium, liquidity, spread and lot details separately. Index points are not option-premium risk.\n")
    st.write(f"**Supporting evidence:** {evidence_text(sig)}")
    st.write(f"**Invalidation:** {invalidation_text(sig)}")
    st.caption(f"Nearest obstacle: {plan['nearest_obstacle']}" + (f" · {'; '.join(plan['notes'])}" if plan["notes"] else "")
               + " · Entry method is chosen in the sidebar and compared on identical signals in the Backtest tab. The initial stop is never moved; breakeven after T1 is a separate optional stop. Score is a rule checklist, not a probability.")
    with st.expander(f"{label} quality score breakdown", expanded=False):
        st.dataframe(_items_df(sig["items"]), use_container_width=True, hide_index=True)


def paper_performance_table(p_df):
    rows = []
    groups = [("ALL", p_df)] + [(s, p_df[p_df["strategy"] == s]) for s in ("SCALP", "SWING") if "strategy" in p_df]
    for nm, g in groups:
        s = trade_stats(g)
        rows.append({"Strategy": nm, "Trades": s["trades"], "Win rate %": round(s["win_rate"], 1), "Avg win": round(s["avg_win"], 2),
                     "Avg loss": round(s["avg_loss"], 2),
                     "Profit factor": round(s["profit_factor"], 2),
                     "Expectancy/trade": round(s["expectancy"], 2), "Net pts": round(s["net_points"], 2),
                     "Gross pts": round(s["gross_points"], 2) if np.isfinite(s["gross_points"]) else None,
                     "Max drawdown": round(s["max_drawdown"], 2)})
    return pd.DataFrame(rows)


def method_comparison_table(sig):
    """Compare entry methods and the failed-hold exit on IDENTICAL signals (each signal was simulated every way)."""
    if sig is None or len(sig) == 0:
        return pd.DataFrame()
    rows = []
    for label, col in (("TRIGGER_BREAK - cross the setup trigger", "r_trigger_break"), ("MARKET - next candle open", "r_market"), ("STOP_BREAK - buy-stop beyond confirmation candle", "r_stop_break"),
                       ("LIMIT_RETEST - limit at the trigger", "r_limit_retest"), ("MARKET without the failed-hold exit", "r_market_no_failexit"),
                       ("MARKET with QUICK targets (swing 0.8R/1.4R, scalp 0.6R/1.0R)", "r_market_quick"),
                       ("OPPOSITE direction (null test: mirrored stop and targets)", "r_opposite")):
        for part, g in (("All", sig), ("Out-of-sample", sig[sig["sample"] == "OOS"])):
            r = pd.to_numeric(g[col], errors="coerce").dropna() if col in g.columns else pd.Series(dtype=float)
            rows.append({"Method": label, "Sample": part, "Signals": int(len(g)), "Filled": int(len(r)),
                         "Win rate %": round(100 * float((r > 0).mean()), 0) if len(r) else None,
                         "Total R": round(float(r.sum()), 2) if len(r) else None, "Avg R": round(float(r.mean()), 2) if len(r) else None})
    return pd.DataFrame(rows)


APP_CSS = """
<style>
.block-container {padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1560px;}
.k-brand {display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; padding:14px 20px; border-radius:14px;
  background:linear-gradient(135deg, rgba(34,171,148,.16), rgba(76,141,255,.10)); border:1px solid rgba(128,128,128,.25); margin-bottom:10px;}
.k-brand .t {font-size:1.35rem; font-weight:800; letter-spacing:.2px; line-height:1.2;}
.k-brand .s {font-size:.82rem; opacity:.72; margin-top:2px;}
.k-guide {border:1px solid rgba(128,128,128,.22); border-radius:14px; padding:13px 16px; margin:10px 0 16px 0;
  background:linear-gradient(120deg, rgba(76,141,255,.07), rgba(34,171,148,.07));}
.k-guide-title {font-weight:800; font-size:1rem; margin-bottom:10px;}
.k-guide-grid {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px;}
.k-guide-grid div {padding:10px 12px; border-radius:10px; background:rgba(128,128,128,.07); min-height:68px;}
.k-guide-grid b {display:block; font-size:.78rem; letter-spacing:.2px; margin-bottom:4px;}
.k-guide-grid span {display:block; font-size:.78rem; opacity:.78; line-height:1.35;}
.k-guide-foot {font-size:.76rem; opacity:.72; margin-top:10px;}
@media (max-width: 800px) {.k-guide-grid {grid-template-columns:repeat(2,minmax(0,1fr));}}
.k-chip {display:inline-block; padding:3px 11px; border-radius:999px; font-size:.74rem; font-weight:700; margin-left:6px; border:1px solid rgba(128,128,128,.35); white-space:nowrap;}
.k-buy {background:rgba(34,171,148,.18); color:#22ab94; border-color:rgba(34,171,148,.55);}
.k-sell {background:rgba(242,54,69,.15); color:#f23645; border-color:rgba(242,54,69,.5);}
.k-arm {background:rgba(245,158,11,.18); color:#d98a06; border-color:rgba(245,158,11,.55);}
.k-none {background:rgba(128,128,128,.12);}
.k-warn {background:rgba(245,158,11,.14); color:#d98a06;}
.k-hero {border-radius:16px; padding:16px 22px; border:1px solid rgba(128,128,128,.28); margin:6px 0 14px 0;}
.k-hero.buy {background:linear-gradient(90deg, rgba(34,171,148,.20), rgba(34,171,148,.03)); border-color:rgba(34,171,148,.55);}
.k-hero.sell {background:linear-gradient(90deg, rgba(242,54,69,.18), rgba(242,54,69,.03)); border-color:rgba(242,54,69,.5);}
.k-hero.mixed {background:linear-gradient(90deg, rgba(76,141,255,.18), rgba(76,141,255,.03));}
.k-hero.arm {background:linear-gradient(90deg, rgba(245,158,11,.18), rgba(245,158,11,.03)); border-color:rgba(245,158,11,.5);}
.k-hero.none {background:rgba(128,128,128,.07);}
.k-hero .title {font-size:1.55rem; font-weight:900; letter-spacing:.2px;}
.k-hero {padding:22px 24px; box-shadow:0 5px 22px rgba(0,0,0,.07);}
.k-ticket-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:16px 0 8px;}
.k-ticket-cell {background:rgba(128,128,128,.10);border:1px solid rgba(128,128,128,.20);border-radius:12px;padding:12px 14px;min-width:0;}
.k-ticket-label {font-size:.72rem;font-weight:800;opacity:.72;text-transform:uppercase;letter-spacing:.55px;}
.k-ticket-value {font-size:clamp(1.25rem,2.3vw,1.9rem);font-weight:900;line-height:1.25;margin-top:5px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;}
.k-ticket-note {font-size:.82rem;opacity:.78;margin-top:10px;}
@media(max-width:800px){.k-ticket-grid{grid-template-columns:repeat(2,minmax(0,1fr));}.k-hero{padding:16px;}}
.k-hero .meta {opacity:.78; font-size:.86rem; margin-top:3px;}
.k-hero ul {margin:8px 0 0 0; padding-left:18px; font-size:.92rem;}
.k-hero li {margin:3px 0;}
div[data-testid="stMetric"] {background:rgba(128,128,128,.07); border:1px solid rgba(128,128,128,.18); padding:9px 14px; border-radius:12px;}
div[data-testid="stMetricLabel"] p {font-size:.76rem; opacity:.75;}
div[data-testid="stMetricValue"] {font-size:1.25rem;}
button[data-baseweb="tab"] {font-weight:600;}
table.k-table {width:100%; border-collapse:collapse; font-size:.86rem; margin:4px 0 12px 0;}
table.k-table th {text-align:left; padding:7px 10px; font-size:.74rem; text-transform:uppercase; letter-spacing:.4px; opacity:.7; border-bottom:1px solid rgba(128,128,128,.3);}
table.k-table td {padding:8px 10px; border-bottom:1px solid rgba(128,128,128,.14); vertical-align:middle;}
table.k-table tr.cur td {background:rgba(76,141,255,.07);}
h2, h3 {letter-spacing:.2px;}
</style>
"""


def inject_css():
    st.markdown(APP_CSS, unsafe_allow_html=True)


def _chip(text, kind="none"):
    return f'<span class="k-chip k-{kind}">{text}</span>'


TF_HIGHER = {"1m": "5m", "5m": "15m", "15m": "30m", "30m": "60m"}


def seconds_to_candle_close(tf_, now=None):
    bm = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60}.get(tf_)
    if not bm:
        return None
    now = now or datetime.now(ZoneInfo("Asia/Kolkata"))
    mins = now.hour * 60 + now.minute + now.second / 60.0
    if now.weekday() >= 5 or not (9 * 60 + 15 <= mins <= 15 * 60 + 30):
        return None
    since = ((mins - (9 * 60 + 15)) % bm) * 60.0
    return max(0.0, bm * 60 - since)


def scan_timeframe(name_, tf_s, swing_n_, swing_int_n_):
    """Analyse one additional timeframe (its bias comes from the next higher timeframe)."""
    try:
        raw_s = load(SYMBOLS[name_], tf_s, PERIOD[tf_s])
        if len(raw_s) < 60:
            return {"tf": tf_s, "error": "not enough completed candles"}
        df_s = indicators(raw_s.copy())
        hctx = None
        th = TF_HIGHER.get(tf_s)
        if th:
            try:
                _, _, hctx = timeframe_context(SYMBOLS[name_], th, swing_n_, swing_int_n_)
            except Exception:
                hctx = None
        return {"tf": tf_s, "df": df_s, "a": analyse(df_s, n_ext=swing_n_, n_int=swing_int_n_, htf_ctx=hctx)}
    except Exception as ex_s:
        return {"tf": tf_s, "error": str(ex_s)[:140]}


def bias_label(a_):
    v = int(a_.get("ema_dir", 0)) + int(a_.get("trend", 0))
    return _chip("BULLISH", "buy") if v >= 1 else _chip("BEARISH", "sell") if v <= -1 else _chip("MIXED", "none")


def render_decision_panel(results, primary_tf, age_s, live_states=None):
    """Main decision panel reflects the live state machine, not just the detector watchlist."""
    live, armed = [], []
    live_states = live_states or []
    terminal_priority = ("1M CONFIRMED — SWING ENTRY SIGNAL", "1M CONFIRMED — LIVE PLAN BLOCKED", "5M CONFIRMED — WAITING FOR 1M ENTRY TIMING", "FIRST 1M ENTRY CANDLE WEAK — ONE MORE ALLOWED", "5M CONFIRMED — QUALITY/RISK FILTER BLOCKED",
                         "5M CONFIRMED — QUALITY GATE BLOCKED", "5M CONFIRMED — RISK/OBSTACLE GATE BLOCKED",
                         "5M CONFIRMED — ENTRY WINDOW CLOSED", "TRIGGER TOUCHED — WAITING FOR 5M",
                         "TRIGGER TOUCHED — COMPLETED 5M OHLC; CHECKING CANDLE",
                         "FIRST 5M CONFIRMATION WEAK — ONE MORE CANDLE ALLOWED",
                         "WAITING FOR SECOND 5M CONFIRMATION", "5M CONFIRMED — WAITING FOR 1M ENTRY TIMING",
                         "FIRST 1M ENTRY CANDLE WEAK — ONE MORE ALLOWED", "AMBIGUOUS TICK GAP",
                         "AMBIGUOUS 5M OHLC — TRIGGER/INVALIDATION BOTH TOUCHED",
                         "LATE — PRICE ALREADY BEYOND TRIGGER WHEN ARMED",
                         "LATE — PRICE ALREADY BEYOND TRIGGER; OHLC TOUCH NOT VERIFIED",
                         "LATE — PRICE ALREADY BEYOND TRIGGER; TOUCH UNVERIFIED",
                         "LATE — 5M CANDLE OPENED BEYOND TRIGGER",
                         "INVALIDATED", "INVALIDATED — COMPLETED 5M CANDLE", "5M CONFIRMATION FAILED", "EXPIRED")
    state_rank = {name: i for i, name in enumerate(terminal_priority)}
    states = sorted(live_states, key=lambda x: (state_rank.get(x.get("status"), 999), x.get("event_time", "")), reverse=False)
    # Prefer the newest event for each setup key, then show the most actionable states first.
    newest = {}
    for st_ in states:
        k = st_.get("key") or "|".join(str(st_.get(z, "")) for z in ("timeframe", "setup", "dir", "since"))
        old = newest.get(k)
        if old is None or str(st_.get("event_time", "")) >= str(old.get("event_time", "")):
            newest[k] = st_
    states = sorted(newest.values(), key=lambda x: (state_rank.get(x.get("status"), 999), str(x.get("event_time", ""))), reverse=False)
    confirmed = [x for x in states if x.get("status") == "1M CONFIRMED — SWING ENTRY SIGNAL"]
    touched = [x for x in states if "TRIGGER TOUCHED" in str(x.get("status", "")) or "CONFIRMATION WEAK" in str(x.get("status", "")) or "FIRST 1M ENTRY CANDLE WEAK" in str(x.get("status", "")) or x.get("status") == "WAITING FOR SECOND 5M CONFIRMATION"]
    armed_live = [x for x in states if x.get("status") in ("ARMED", "ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)") and x.get("actionability") not in ("FAR — NOT ACTIONABLE", "LATE — DO NOT CHASE")]
    far_live = [x for x in states if x.get("status") == "WATCHLIST — FAR FROM TRIGGER" or (x.get("status") in ("ARMED", "ARMED — NOT REDETECTED (LIVE WATCH CONTINUES)") and x.get("actionability") in ("FAR — NOT ACTIONABLE", "LATE — DO NOT CHASE"))]
    blocked = [x for x in states if (str(x.get("status", "")).startswith("5M CONFIRMED —") or str(x.get("status", "")).startswith("1M CONFIRMED —")) and x not in confirmed]
    failed = [x for x in states if x.get("status") in ("5M CONFIRMATION FAILED", "1M ENTRY TIMING FAILED", "INVALIDATED", "INVALIDATED — 1M ENTRY TIMING", "INVALIDATED — COMPLETED 5M CANDLE", "EXPIRED", "AMBIGUOUS TICK GAP", "AMBIGUOUS 5M OHLC — TRIGGER/INVALIDATION BOTH TOUCHED", "LATE — 5M CANDLE OPENED BEYOND TRIGGER", "LATE — PRICE ALREADY BEYOND TRIGGER WHEN ARMED", "LATE — PRICE ALREADY BEYOND TRIGGER; OHLC TOUCH NOT VERIFIED", "LATE — PRICE ALREADY BEYOND TRIGGER; TOUCH UNVERIFIED")]
    for r in results:
        a_ = r.get("a")
        if not a_:
            continue
        if a_.get("signal_swing"):
            live.append((r["tf"], "SWING", a_["signal_swing"], a_))
        for w in a_.get("watchlist", []):
            armed.append((r["tf"], w))

    secs = seconds_to_candle_close(primary_tf)
    cd = f"next {primary_tf} candle closes in {int(secs // 60)}m {int(secs % 60):02d}s" if secs is not None else "market closed"
    if confirmed:
        kind, title = "buy", f"LIVE 1M ENTRY CONFIRMED · {len(confirmed)} signal(s)"
        body = "<ul>" + "".join(f"<li><b>{'BUY' if x.get('dir') == 1 else 'SELL'} {x.get('timeframe')} {x.get('setup')}</b> · trigger {float(x.get('trigger', 0)):,.1f} · stop {float((x.get('armed_plan') or {}).get('stop', np.nan)):,.1f} · {x.get('reason','')}</li>" for x in confirmed[:4]) + "</ul>"
    elif touched:
        kind, title = "arm", f"TRIGGER TOUCHED · {len(touched)} setup(s) in 5M confirmation"
        body = "<ul>" + "".join(f"<li><b>{x.get('timeframe')} {x.get('setup')} {'BUY' if x.get('dir') == 1 else 'SELL'}</b> · trigger {float(x.get('trigger', 0)):,.1f} · {x.get('status')} · {x.get('reason','')}</li>" for x in touched[:4]) + "</ul>"
    elif armed_live:
        kind, title = "arm", f"ACTIONABLE SETUPS · {len(armed_live)} waiting for trigger"
        body = "<ul>" + "".join(f"<li><b>{x.get('timeframe')} {x.get('setup')} {'BUY' if x.get('dir') == 1 else 'SELL'}</b> · trigger {float(x.get('trigger', 0)):,.1f} · invalidation {float(x.get('invalidation', 0)):,.1f} · {x.get('reason','')}</li>" for x in armed_live[:4]) + "</ul>"
    elif far_live and not armed_live and not touched:
        kind, title = "none", f"NO ACTIONABLE ENTRY · {len(far_live)} OLD SETUP(S) TOO FAR"
        body = "<ul>" + "".join(f"<li><b>{x.get('timeframe')} {x.get('setup')} {'BUY' if x.get('dir') == 1 else 'SELL'}</b> · old trigger {float(x.get('trigger', 0)):,.1f} · live {float(x.get('last_ltp', 0)):,.1f} · {x.get('trigger_distance_atr', np.nan):.2f} ATR away · do not use old planned entry</li>" for x in far_live[:4]) + "</ul>"
    elif blocked:
        kind, title = "none", f"TRIGGER CONFIRMED · {len(blocked)} setup(s) BLOCKED / WAITING FOR 1M"
        body = "<ul>" + "".join(f"<li>{x.get('timeframe')} {x.get('setup')} · {x.get('status')} · {x.get('reason','')}</li>" for x in blocked[:4]) + "</ul>"
    elif failed:
        kind, title = "none", f"SETUP CLOSED / NOT EXECUTABLE · {len(failed)} event(s)"
        body = "<ul>" + "".join(f"<li>{x.get('timeframe')} {x.get('setup')} · {x.get('status')} · {x.get('reason','')}</li>" for x in failed[:4]) + "</ul>"
    elif live:
        dirs = {s[2]["dir"] for s in live}
        kind = "buy" if dirs == {1} else "sell" if dirs == {-1} else "mixed"
        title = f"TRADE SIGNAL · {len(live)} confirmed by strategy scan"
        body = "<ul>" + "".join(f"<li><b>{'BUY' if s[2]['dir'] == 1 else 'SELL'} {s[1]}</b> · {s[0]} · {s[2]['setup']} · entry ≈ {s[2]['plan']['entry']:,.1f} · stop {s[2]['plan']['stop']:,.1f} · T1 {s[2]['plan']['target1']:,.1f}</li>" for s in live) + "</ul>"
    elif armed:
        kind, title = "arm", f"ARMED · {len(armed)} setup(s) waiting for trigger"
        body = "<ul>" + "".join(f"<li>{t} · {w['strategy']} {w['setup']} → {'BUY' if w['dir'] == 1 else 'SELL'}: trigger <b>{w['trigger']:,.1f}</b>; invalidation {w['inv_level']:,.1f}</li>" for t, w in armed[:4]) + "</ul>"
    else:
        kind, title, body = "none", "NO TRADE · nothing confirmed", "<div class='meta'>No eligible swing setup is currently confirmed. Check live feed health and the event audit for any missed or blocked trigger.</div>"
    chips = _chip(cd, "none")
    if age_s is not None and live:
        chips += _chip(f"signal age {age_s:.0f}s", "buy" if age_s <= 90 else "sell")
    chips += _chip((f"trades today {int(CFG.get('trades_today', 0))}/{int(CFG.get('daily_target', 0))} target" if int(CFG.get('daily_target', 0)) > 0 else f"trades today {int(CFG.get('trades_today', 0))} · no quota"), "none")
    ticket = ""
    if confirmed:
        x = confirmed[0]
        p = x.get("armed_plan") or {}
        vals = [("ENTRY · INDEX", p.get("entry")), ("STRUCTURAL STOP", p.get("stop")),
                ("TARGET 1", p.get("target1")), ("TARGET 2", p.get("target2"))]
        cells = "".join(f'<div class="k-ticket-cell"><div class="k-ticket-label">{lab}</div><div class="k-ticket-value">{float(val):,.2f}</div></div>'
                         for lab, val in vals if val is not None and np.isfinite(float(val)))
        ticket = (f'<div class="k-ticket-grid">{cells}</div>'
                  f'<div class="k-ticket-note">{("BUY CE bias" if x.get("dir") == 1 else "BUY PE bias")} · {x.get("timeframe")} · {x.get("setup")} · '
                  f'Confirmed by completed 5m setup + 1m timing. Levels above are underlying index points, not option premium.</div>')
    elif armed_live or touched:
        x = (touched or armed_live)[0]
        ticket = (f'<div class="k-ticket-note"><b>NOT AN ENTRY YET</b> · {x.get("timeframe")} {x.get("setup")} · '
                  f'{("BUY" if x.get("dir") == 1 else "SELL")} trigger {float(x.get("trigger", 0)):,.2f} · '
                  f'invalidation {float(x.get("invalidation", 0)):,.2f} · {x.get("status", "ARMED")}. Wait for confirmation.</div>')
    st.markdown(f'<div class="k-hero {kind}"><div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">'
                f'<div class="title">{title}</div><div>{chips}</div></div>{ticket}{body}</div>', unsafe_allow_html=True)


def verdict_table(a_):
    """What happened to every setup on the LAST candle, in plain English."""
    order = {"ARMED": 0, "CONFIRMED": 1, "CONFIRMATION": 2, "LATE": 3, "SETUP": 4}
    icon = {"ARMED": "⏳ ARMED", "CONFIRMED": "⛔ CONFIRMED, BLOCKED", "CONFIRMATION": "✖ CONFIRMATION FAILED", "LATE": "⌛ LATE", "SETUP": "✖ INVALIDATED", "DIRECTION_BLOCKED": "↔ WRONG DIRECTION"}
    rows = []
    for r in sorted(a_.get("rejections", []), key=lambda r_: order.get(str(r_["status"]).split(" ")[0], 9)):
        rows.append({"Outcome": icon.get(str(r["status"]).split(" ")[0], r["status"]), "Strategy": r["strategy"], "Setup": r["setup"],
                     "Side": "BUY" if r["dir"] == 1 else "SELL", "Why": r["reasons"]})
    return pd.DataFrame(rows)


def mtf_board(results, primary_tf, cost_points):
    rows = []
    for r in results:
        a_ = r.get("a")
        if not a_:
            rows.append(f"<tr><td><b>{r['tf']}</b></td><td colspan='5'>{r.get('error', 'no data')}</td></tr>")
            continue
        df_r = r["df"]
        cells = []
        for key in ("signal_swing",):
            s_ = a_.get(key)
            if s_:
                warn = ""
                if r["tf"] == "5m" and s_["plan"]["risk"] > 0 and cost_points / s_["plan"]["risk"] > 0.15:
                    warn = f" <span class='k-chip k-warn'>cost {cost_points / s_['plan']['risk']:.0%} of risk</span>"
                cells.append(_chip(f"{'BUY' if s_['dir'] == 1 else 'SELL'} · {s_['setup'].split('_')[0]} · {s_['score']:.1f}", "buy" if s_["dir"] == 1 else "sell") + warn)
            else:
                cells.append("<span style='opacity:.5'>—</span>")
        n_arm = len({(w["setup"], w["dir"], round(w["trigger"], 1)) for w in a_.get("watchlist", [])})
        last_t = df_r.index[-1]
        bm_ = _bar_minutes(df_r)
        age = (datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None) - (last_t + pd.Timedelta(minutes=bm_))).total_seconds()
        last_txt = f"{last_t:%H:%M} · {age / 60:.0f} min ago" if 0 <= age < 3 * 3600 else f"{last_t:%d %b %H:%M}"
        win = "<span style='opacity:.5'>closed</span>" if not a_.get("entry_window_ok", True) else "open"
        rows.append(f"<tr class='{'cur' if r['tf'] == primary_tf else ''}'><td><b>{r['tf']}</b>{' ◂' if r['tf'] == primary_tf else ''}</td><td>{bias_label(a_)}</td><td>{cells[0]}</td>"
                    f"<td>{_chip(f'{n_arm} armed', 'arm') if n_arm else '<span style=opacity:.5>—</span>'}</td><td>{a_.get('regime', '')}</td><td>{last_txt} · entry window {win}</td></tr>")
    return ("<table class='k-table'><tr><th>Timeframe</th><th>Bias</th><th>Swing signal</th><th>Armed</th><th>Regime</th><th>Last candle</th></tr>" + "".join(rows) + "</table>")


def render_browser_alert_controls(events):
    'Small same-origin component: user enables browser notifications/audio by clicking its button.'
    important = []
    alert_terms = ("TRIGGER TOUCHED", "5M CONFIRMED", "1M CONFIRMED — SWING ENTRY SIGNAL", "INVALIDATED", "EXPIRED", "LIVE PLAN BLOCKED")
    for event in (events or [])[-40:]:
        status = str(event.get("status", ""))
        if any(term in status for term in alert_terms):
            ident = "|".join(str(event.get(k, "")) for k in ("event_time_ist", "symbol", "timeframe", "setup", "side", "status", "trigger"))
            important.append({"id": ident, "title": f"Kishor V31 · {event.get('side', '')} {event.get('setup', '')}",
                              "body": f"{event.get('symbol', '')} {event.get('timeframe', '')} · {status} · Trigger {event.get('trigger', '—')} · {event.get('reason', '')}"[:220],
                              "status": status})
    payload = json.dumps(important, ensure_ascii=False).replace("</", "<\\/")
    html = f'''<div style="font:13px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;padding:6px 0;color:var(--text-color,#222)">
      <button id="kishor-enable" style="padding:8px 12px;border-radius:8px;border:1px solid #888;background:transparent;color:inherit;cursor:pointer">Enable browser notifications + sound</button>
      <button id="kishor-test" style="padding:8px 12px;margin-left:6px;border-radius:8px;border:1px solid #888;background:transparent;color:inherit;cursor:pointer">Test alert</button>
      <span id="kishor-status" style="margin-left:8px;opacity:.8">Click Enable once, then use Test alert.</span>
      <script>
      (() => {{
        const events = {payload};
        const btn = document.getElementById('kishor-enable');
        const label = document.getElementById('kishor-status');
        const tone = async () => {{ try {{ const C = window.AudioContext || window.webkitAudioContext; if (!C) return; const c = new C(); await c.resume(); const o=c.createOscillator(), g=c.createGain(); o.connect(g); g.connect(c.destination); o.frequency.value=880; g.gain.value=0.045; o.start(); o.stop(c.currentTime+0.16); setTimeout(()=>c.close(),250); }} catch(e) {{}} }};
        btn.addEventListener('click', async () => {{
          let permission = 'unsupported';
          try {{ if ('Notification' in window) permission = await Notification.requestPermission(); }} catch(e) {{ permission = 'blocked by browser frame policy'; }}
          try {{
            try {{ localStorage.setItem('kishor_v27_alerts_enabled','1'); }} catch(e) {{}}
            try {{ localStorage.setItem('kishor_v27_sound_enabled','1'); }} catch(e) {{}}
            try {{ localStorage.setItem('kishor_v27_seen', JSON.stringify(events.map(e => e.id).slice(-100))); }} catch(e) {{}}
          }} catch(e) {{}}
          await tone();
          label.textContent = permission === 'granted' ? 'Alerts enabled. Keep this tab open and allow browser notifications.' : 'Sound enabled where supported; notifications permission: ' + permission;
        }});
        document.getElementById('kishor-test').addEventListener('click', async () => {{
          await tone();
          if ('Notification' in window && Notification.permission === 'granted') {{ try {{ new Notification('Kishor V30 test alert', {{body:'Browser notification and sound test succeeded.'}}); }} catch(e) {{}} }}
          label.textContent = 'Test alert sent where browser permissions allow.';
        }});
        let alertsEnabled = false, storedSeen = [];
        try {{ alertsEnabled = localStorage.getItem('kishor_v27_alerts_enabled') === '1'; storedSeen = JSON.parse(localStorage.getItem('kishor_v27_seen') || '[]'); }} catch(e) {{}}
        if (alertsEnabled) {{
          const seen = new Set(storedSeen);
          const fresh = events.filter(e => !seen.has(e.id));
          for (const e of fresh) {{
            if ('Notification' in window && Notification.permission === 'granted') {{ try {{ new Notification(e.title, {{body:e.body, tag:e.id}}); }} catch(err) {{}} }}
            seen.add(e.id);
          }}
          let soundEnabled = true; try {{ soundEnabled = localStorage.getItem('kishor_v27_sound_enabled') === '1'; }} catch(e) {{}}
          if (fresh.length && soundEnabled) tone();
          try {{ localStorage.setItem('kishor_v27_seen', JSON.stringify(Array.from(seen).slice(-100))); }} catch(e) {{}}
          if ('Notification' in window && Notification.permission === 'granted') label.textContent = 'Browser alerts are enabled.';
        }}
      }})();
      </script></div>'''
    st.components.v1.html(html, height=76, scrolling=False)


def run_dashboard():
    # refresh timing: fast right after each candle closes (when a new signal can appear), normal otherwise, slow outside market hours
    _in_win, _since = candle_close_window(tf)
    if smart_refresh and _in_win:
        # Keep the UI responsive with live WebSocket ticks, but do NOT clear the
        # history cache on every 5-second rerun: that can exceed FYERS' 50 req/min cap.
        refresh_eff = min(refresh, 5)
    elif smart_refresh and _since >= 9999:
        refresh_eff = max(refresh, 30)
    else:
        refresh_eff = refresh
    if not pause_refresh:
        st_autorefresh(interval=int(refresh_eff * 1000), key="auto")
    inject_css()
    _now_h = datetime.now(ZoneInfo("Asia/Kolkata"))
    _open_h = _now_h.weekday() < 5 and (9 * 60 + 15 <= _now_h.hour * 60 + _now_h.minute <= 15 * 60 + 30)
    st.markdown(f'<div class="k-brand"><div><div class="t">📈 Kishor Live SMC Predictor V31</div><div class="s">{name} · {tf} · SMC swing setups · 5m setup confirmation + 1m entry timing · research &amp; paper trading only, no live orders</div></div>'
                f'<div>{_chip("MARKET OPEN" if _open_h else "MARKET CLOSED", "buy" if _open_h else "none")}{_chip(_now_h.strftime("%d %b %Y  %H:%M:%S IST"), "none")}'
                f'{_chip("smart refresh " + ("ON" if smart_refresh else "off"), "none")}</div></div>', unsafe_allow_html=True)
    st.caption("Research and paper trading only - no profit is guaranteed and no orders are ever placed. Verify every signal and manage your own risk.")
    st.caption("FYERS history requests are cached for 30 seconds and paced below the Standard API limit. Live trigger monitoring uses the WebSocket feed between history refreshes.")
    with st.expander("Quick guide · what each status means", expanded=False):
        st.markdown(
            '<div class="k-guide"><div class="k-guide-title">How to read this dashboard</div>'
            '<div class="k-guide-grid">'
            '<div><b>1 · MARKET BIAS</b><span>Direction the market currently favours.</span></div>'
            '<div><b>2 · ARMED</b><span>A setup is forming; it is NOT an entry yet.</span></div>'
            '<div><b>3 · CONFIRMED TRADE</b><span>Closed-candle trigger plus risk and quality checks passed.</span></div>'
            '<div><b>4 · RISK PLAN</b><span>Entry, fixed stop, targets and nearby obstacle. Check option costs before execution.</span></div>'
            '</div><div class="k-guide-foot">OB, FVG, liquidity, candle patterns and candle psychology contribute to confluence. A higher score means more checklist factors agree. It is not a percentage chance of winning. Swing setups only: 5m/15m/30m create entries; 60m is context only. Structural stops are never tightened to fit the rupee budget.</div></div>',
            unsafe_allow_html=True
        )

    CFG["learned_rules"] = load_learned_rules() if use_learned else []
    CFG["cap_all_timeframes"] = bool(paper_all_tf and len(set(scan_tfs) | {tf}) > 1)
    a = None
    try:
        raw = load(SYMBOLS[name], tf, PERIOD[tf])
        if len(raw) < 60:
            st.warning("Insufficient completed candles returned from FYERS.")
            st.stop()
        df = indicators(raw.copy())
    except Exception as ex:
        st.error(f"Data error: {ex}")
        st.stop()

    # Fetch FYERS Option Chain (before analysis so timestamped OI evidence can feed the ORB score)
    option_chain_data = None
    option_chain_summary = None
    selected_expiry = None
    last_px = float(df.Close.iloc[-1])
    try:
        initial_chain = load_option_chain(SYMBOLS[name], strikecount=12)
        if initial_chain and "expiryData" in initial_chain:
            expiry_rows = initial_chain.get("expiryData", [])
            if expiry_rows:
                expiry_labels = [f"{row.get('date', 'Expiry')} | {row.get('expiry', '')}" for row in expiry_rows]
                chosen_label = st.sidebar.selectbox("Options expiry", expiry_labels, index=0, key="sb_opt_expiry")
                chosen_index = expiry_labels.index(chosen_label)
                selected_expiry = expiry_rows[chosen_index]
                if chosen_index == 0:
                    option_chain_data = initial_chain
                else:
                    option_chain_data = load_option_chain(SYMBOLS[name], strikecount=12, expiry_timestamp=selected_expiry.get("expiry", ""))
        option_chain_summary = analyze_option_chain(option_chain_data, last_px)
    except Exception:
        option_chain_summary = analyze_option_chain(None, last_px)

    oi_info = {"available": False, "note": "Data unavailable - option chain not available.", "orb_support": {1: None, -1: None}}
    expiry_key = str(selected_expiry.get("expiry", "")) if selected_expiry else "nearest"
    if option_chain_summary and option_chain_summary.get("available"):
        record_oi_snapshot(name, expiry_key, option_chain_summary, last_px)
        oi_info = oi_change_summary(name, expiry_key, option_chain_summary, last_px)
    CFG["oi_orb_support"] = oi_info.get("orb_support")
    CFG["trades_today"] = paper_trades_today_all_indices(df.index[-1])

    higher_context = lower_context = None
    try:
        # Each selected timeframe gets its next-higher timeframe as context: 5m→15m, 15m→30m, 30m→60m.
        _higher_tf = TF_HIGHER.get(tf)
        if _higher_tf:
            try:
                _, _, higher_context = timeframe_context(SYMBOLS[name], _higher_tf, swing_n, swing_int_n)
            except Exception as mtf_ex:
                st.warning(f"{_higher_tf} higher-timeframe context unavailable ({mtf_ex}); using same-chart bias proxy.")
        a = analyse(df, n_ext=swing_n, n_int=swing_int_n, htf_ctx=higher_context)
        a.update(scalp_signal="REMOVED — SWING ONLY", scalp_direction=0, scalp_entry=np.nan, scalp_stop=np.nan,
                 scalp_target1=np.nan, scalp_target2=np.nan, signal_scalp=None, scalp_setup="DISABLED", scalp_quality_label="DISABLED")
    except Exception as ex:
        st.error(f"Analysis error: {ex}")
        st.stop()

    if a is None:
        st.stop()

    # Current metrics
    current_price = float(a["px"])
    latest_day = df.index[-1].date()
    prior_session = df.loc[[idx.date() < latest_day for idx in df.index]]
    prev_close = float(prior_session["Close"].iloc[-1]) if not prior_session.empty else float(df["Close"].iloc[-2])
    chg = float(current_price - prev_close)
    score = float(a["prob"])
    bias = "BULLISH" if score >= 60 else "BEARISH" if score <= 40 else "SIDEWAYS / NEUTRAL"
    atr_value = float(a["atr"])

    # Persistent Decision Journaling (original columns preserved) + separate setup-diagnostics journal
    if "kishor_logged_bars" not in st.session_state:
        st.session_state["kishor_logged_bars"] = set()
    bar_key = f"{name}|{tf}|{df.index[-1]}"
    journal_path = Path("kishor_signal_journal_persistent.csv")
    diag_path = Path("kishor_setup_diagnostics.csv")

    if bar_key not in st.session_state["kishor_logged_bars"]:
        st.session_state["kishor_logged_bars"].add(bar_key)
        journal_row = {
            "timestamp": str(df.index[-1]), "symbol": name, "timeframe": tf,
            "close": current_price, "bias": bias, "confluence_score": score,
            "swing_signal": a.get("confirmed_signal", "NO TRADE"),
            "entry_strength": a.get("entry_strength", "NO SETUP"),
            "market_regime": a.get("regime", ""),
            "scalp_signal": a.get("scalp_signal", "SCALP WAIT"),
            "scalp_entry": a.get("scalp_entry", np.nan),
            "scalp_stop": a.get("scalp_stop", np.nan),
            "scalp_target1": a.get("scalp_target1", np.nan),
            "atr": atr_value,
            "pcr": option_chain_summary.get("pcr", np.nan) if option_chain_summary else np.nan,
            "decision_note": "; ".join(a.get("why", []))
        }
        pd.DataFrame([journal_row]).to_csv(journal_path, mode="a", header=not journal_path.exists(), index=False)
        try:
            diag_row = {
                "timestamp": str(df.index[-1]), "symbol": name, "timeframe": tf, "close": current_price,
                "swing_dir": a.get("pa_direction", 0), "swing_setup": a.get("pa_setup", ""), "swing_quality": a.get("pa_quality", np.nan),
                "scalp_dir": a.get("scalp_direction", 0), "scalp_setup": a.get("scalp_setup", ""), "scalp_quality": a.get("scalp_quality", np.nan),
                "armed_setups": len(a.get("watchlist", [])), "htf_dir": a.get("htf_dir", 0), "entry_window_ok": a.get("entry_window_ok", True),
                "regime": a.get("regime", ""), "blockers": " | ".join(a.get("blockers", []))[:300],
            }
            pd.DataFrame([diag_row]).to_csv(diag_path, mode="a", header=not diag_path.exists(), index=False)
        except Exception:
            pass

    # Update paper trading engine
    paper_item = update_paper_trader(df, name, tf, a, paper_slippage, paper_cost)

    # --- scan the other selected setup timeframes (5m/15m/30m; 60m context only) ---
    scan_results = [{"tf": tf, "df": df, "a": a}]
    for tf_s in [t_ for t_ in ["30m", "15m", "5m"] if t_ in scan_tfs and t_ != tf]:
        res_s = scan_timeframe(name, tf_s, swing_n, swing_int_n)
        scan_results.append(res_s)
        if res_s.get("a") is not None and paper_all_tf:
            try:
                update_paper_trader(res_s["df"], name, tf_s, res_s["a"], paper_slippage, paper_cost)
            except Exception:
                pass
    # Diagnostic shadow replay for each selected setup timeframe; separate files only.
    for _diag in scan_results:
        if _diag.get("a") is not None and _diag.get("df") is not None:
            try:
                run_v29_diagnostic_replay(_diag["df"], name, _diag["tf"], swing_n, swing_int_n)
            except Exception:
                pass

    _order = {"30m": 0, "15m": 1, "5m": 2, "1m": 3}
    scan_results.sort(key=lambda r_: _order.get(r_["tf"], 9))
    for _r in scan_results:
        if _r.get("a") is not None:
            try:
                _r["a"]["setup_history"] = remember_setup_lifecycle(_r["a"], _r["df"], name, _r["tf"])
            except Exception as _hist_ex:
                _r["a"]["setup_history"] = []

    # --- live trigger monitor + REST completed-candle reconciliation ---
    _live_states = []
    _live_snap = {"connected": False, "error": "", "tick": {}, "states": [], "events": []}
    try:
        _app_id = st.secrets.get("FYERS_APP_ID", "").strip()
        _access_token = st.secrets.get("FYERS_ACCESS_TOKEN", "").strip()
        if _app_id and _access_token:
            _live_monitor = get_live_tick_monitor(_app_id, _access_token)
            _live_monitor.start()
            _primary_watch = []
            _five_min_atr = np.nan
            for _r in scan_results:
                if _r.get("tf") == "5m" and _r.get("df") is not None and "ATR" in _r["df"] and len(_r["df"]):
                    try:
                        _five_min_atr = float(_r["df"]["ATR"].iloc[-1])
                    except Exception:
                        _five_min_atr = np.nan
            for _r in scan_results:
                if _r.get("a") is not None:
                    for _w in _r["a"].get("watchlist", []):
                        _primary_watch.append({**_w, "timeframe": _r["tf"], "confirm_atr": _five_min_atr})
            # Resolve opposite-side candidates across 5m/15m/30m before arming them.
            # Higher-timeframe context carries more weight; a documented reversal can override it.
            _dirs = {int(w.get("dir", 0)) for w in _primary_watch}
            if len(_dirs) > 1:
                _reversal = [w for w in _primary_watch if w.get("countertrend") and "reversal evidence present" in str(w.get("direction_context", "")).lower()]
                if _reversal:
                    _winner_dir = max(_reversal, key=lambda w: float(w.get("armed_score", -999))).get("dir")
                    _resolution = "EVIDENCED REVERSAL PRIORITY"
                else:
                    _tf_weight = {"30m": 3, "15m": 2, "5m": 1}
                    _net = sum((1 if int(w.get("dir", 0)) > 0 else -1) * _tf_weight.get(str(w.get("timeframe")), 1) * max(0.5, float(w.get("armed_score", 0) or 0)) for w in _primary_watch)
                    _winner_dir = 1 if _net > 0 else -1 if _net < 0 else 0
                    _resolution = f"TIMEFRAME-WEIGHTED CONTEXT ({_net:+.1f})"
                _suppressed = [w for w in _primary_watch if int(w.get("dir", 0)) != int(_winner_dir)]
                _primary_watch = [w for w in _primary_watch if int(w.get("dir", 0)) == int(_winner_dir)] if _winner_dir else []
                if _suppressed:
                    st.info(f"Opposing setup candidates were not armed: {_resolution}. {len(_suppressed)} conflicting candidate(s) moved to the audit trail.")
            _live_monitor.set_watchlist(name, SYMBOLS[name], _primary_watch)
            # Reconcile every completed 5m candle from the same FYERS history cache used by the scan.
            # This catches trigger crossings missed by the socket, without inventing an intrabar fill.
            _five_min_result = next((x for x in scan_results if x.get("tf") == "5m" and x.get("df") is not None), None)
            try:
                if _five_min_result is not None and _five_min_result.get("df") is not None:
                    _five_min_df = _five_min_result["df"]
                else:
                    _five_min_df = load(SYMBOLS[name], "5m", PERIOD["5m"])
                _live_monitor.reconcile_completed_bars(name, SYMBOLS[name], _five_min_df)
            except Exception as _recon_ex:
                st.warning(f"Completed 5-minute candle reconciliation unavailable: {_recon_ex}. Live tick monitoring remains active; do not rely on missed-tick recovery until this clears.")
            try:
                _one_min_df = load(SYMBOLS[name], "1m", PERIOD["1m"])
                _live_monitor.reconcile_completed_1m_bars(name, SYMBOLS[name], _one_min_df)
                st.caption(f"1-minute entry timing: using {len(_one_min_df)} completed FYERS candles; forming candle excluded.")
            except Exception as _one_min_ex:
                st.warning(f"1-minute entry timing data unavailable: {_one_min_ex}. No V26 1m-confirmed entry will be issued until 1m data is available.")
            _live_snap = _live_monitor.snapshot(SYMBOLS[name])
            _live_states = _live_snap.get("states", [])
            render_browser_alert_controls(_live_snap.get("events", []))
            _entry_events = [e for e in (_live_snap.get("events", []) or []) if e.get("status") == "1M CONFIRMED — SWING ENTRY SIGNAL"]
            if _entry_events:
                _ticket = _entry_events[-1]
                st.success(f"LATEST CONFIRMED ENTRY ALERT · {name} {_ticket.get('side', '')} · {_ticket.get('setup', '')} · {str(_ticket.get('event_time_ist', ''))[:19]} IST")
                _tc = st.columns(4)
                _tc[0].metric("Underlying entry", f"{float(_ticket.get('planned_entry')):,.2f}" if _ticket.get("planned_entry") is not None else "—")
                _tc[1].metric("Structural stop", f"{float(_ticket.get('planned_stop')):,.2f}" if _ticket.get("planned_stop") is not None else "—")
                _tc[2].metric("Target 1", f"{float(_ticket.get('planned_target1')):,.2f}" if _ticket.get("planned_target1") is not None else "—")
                _tc[3].metric("Target 2", f"{float(_ticket.get('planned_target2')):,.2f}" if _ticket.get("planned_target2") is not None else "—")
                st.caption("These are underlying index levels, not CE/PE option premium prices. Verify the live option contract, premium, spread and lot size separately.")
            _tick = _live_snap.get("tick", {})
            _tick_age = (time.time() - float(_tick.get("received", 0))) if _tick else None
            _c1, _c2, _c3 = st.columns(3)
            _c1.metric("FYERS live socket", "CONNECTED" if _live_snap.get("connected") else "CONNECTING / OFFLINE")
            _c2.metric("Live index LTP", f"{float(_tick.get('ltp')):,.2f}" if _tick else "Waiting for tick")
            _c3.metric("Tick age", f"{_tick_age:.1f}s" if _tick_age is not None else "—")
            if _live_snap.get("error"):
                st.warning(f"Live socket status: {_live_snap['error']}")
            if _tick_age is not None and _tick_age > 15:
                st.warning("Live tick is stale (>15 seconds). Do not treat a trigger as currently executable.")
            _live_states = _live_snap.get("states", [])
            if _live_states:
                st.markdown("**Live swing trigger monitor — selected setup timeframes**")
                _live_df = pd.DataFrame([{"Timeframe": x.get("timeframe"), "Setup": x.get("setup"), "Side": "BUY" if x.get("dir") == 1 else "SELL",
                    "Trigger": x.get("trigger"), "Invalidation": x.get("invalidation"), "Status": ("WAIT — FAR FROM TRIGGER" if x.get("actionability") == "FAR — NOT ACTIONABLE" and str(x.get("status", "")).startswith("ARMED") else "LATE — DO NOT CHASE" if x.get("actionability") == "LATE — DO NOT CHASE" and str(x.get("status", "")).startswith("ARMED") else x.get("status")),
                    "Actionability": x.get("actionability", "WAITING FOR PRICE"), "Reason": x.get("reason"), "Quality": x.get("armed_score"), "Threshold": x.get("quality_threshold"), "Planned Entry": ((x.get("armed_plan") or {}).get("entry") if x.get("actionability") not in ("FAR — NOT ACTIONABLE", "LATE — DO NOT CHASE") else np.nan), "Stop": (x.get("armed_plan") or {}).get("stop"), "Target 1": (x.get("armed_plan") or {}).get("target1"), "Target 2": (x.get("armed_plan") or {}).get("target2"), "Setup ATR": x.get("armed_atr"), "Pre-entry blockers": "; ".join(x.get("armed_gate_reasons", [])), "Last LTP": x.get("last_ltp"), "Trigger distance (pts)": (float(x.get("trigger"))-float(x.get("last_ltp"))) * (1 if x.get("dir")==1 else -1) if x.get("last_ltp") is not None else np.nan, "Trigger distance (setup ATR)": (((float(x.get("trigger"))-float(x.get("last_ltp"))) * (1 if x.get("dir")==1 else -1)) / float(x.get("actionability_atr", x.get("armed_atr", np.nan)))) if x.get("last_ltp") is not None and np.isfinite(float(x.get("actionability_atr", x.get("armed_atr", np.nan)))) and float(x.get("actionability_atr", x.get("armed_atr", np.nan)))>0 else np.nan, "Proximity (5m entry context)": ("BEYOND TRIGGER" if (((float(x.get("trigger"))-float(x.get("last_ltp"))) * (1 if x.get("dir")==1 else -1)) < -0.15*float(x.get("confirm_atr"))) else "AT TRIGGER" if abs((float(x.get("trigger"))-float(x.get("last_ltp"))) * (1 if x.get("dir")==1 else -1)) <= 0.15*float(x.get("confirm_atr")) else "APPROACHING" if (((float(x.get("trigger"))-float(x.get("last_ltp"))) * (1 if x.get("dir")==1 else -1)) <= 0.50*float(x.get("confirm_atr"))) else "FAR") if x.get("last_ltp") is not None and np.isfinite(float(x.get("confirm_atr", np.nan))) and float(x.get("confirm_atr"))>0 else "ATR UNAVAILABLE", "Setup age (min)": max(0.0,(time.time()-float(x.get("created_epoch",time.time())))/60.0), "Last reconciled 5m candle": x.get("last_reconciled_bar"), "Last 5m confirmation candle": x.get("last_confirmation_bucket"), "Last 1m entry candle": x.get("last_confirmation_1m_bucket"), "Entry timing": x.get("entry_timing_tf", "1m"), "5m confirmation checks": " | ".join(f"{k}: {v}" for k, v in (x.get("confirmation_checklist_5m") or {}).items()) or "Not reached yet", "1m entry checks": " | ".join(f"{k}: {v}" for k, v in (x.get("confirmation_checklist_1m") or {}).items()) or "Waiting for 5m confirmation", "Next required action": x.get("confirmation_next_step", "Wait for trigger")} for x in _live_states[-12:]])
                st.dataframe(_live_df, use_container_width=True, hide_index=True)
                st.caption("FAR / NOT ACTIONABLE means price is more than 1.75 x the setup timeframe ATR from the original trigger. Distance is normalized to the setup's own timeframe (5m, 15m or 30m); 5m ATR remains reserved for entry-confirmation checks. The original trigger is never moved.")
            if _live_snap.get("events"):
                with st.expander("Recent live trigger events", expanded=False):
                    st.dataframe(pd.DataFrame(_live_snap["events"][-12:]), use_container_width=True, hide_index=True)
            st.caption("Live triggers are monitored by FYERS WebSocket, reconciled against completed FYERS 5-minute OHLC, then timed with completed FYERS 1-minute candles. A wick through invalidation is treated as a warning; a completed candle close beyond the structural level is required to invalidate. One additional completed 5-minute candle is allowed after a weak first confirmation. This is a signal alert, not an automatic broker order.")
        else:
            st.info("Add FYERS_APP_ID and FYERS_ACCESS_TOKEN to .streamlit/secrets.toml to enable live tick trigger monitoring. Historical candle analysis still works when credentials are available.")
    except Exception as _live_ex:
        st.warning(f"Live tick monitor unavailable: {_live_ex}. Completed-candle analysis remains separate.")

    # --- live latency: how old is the confirmation, and alert once per new confirmed signal ---
    _bar_min_dash = _bar_minutes(df)
    _now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    signal_age_s = max(0.0, (_now_ist - (df.index[-1] + pd.Timedelta(minutes=_bar_min_dash))).total_seconds())
    st.session_state.setdefault("kishor_alerted", set())
    for _r in scan_results:
        if _r.get("a") is None:
            continue
        for _tag, _key in (("SWING", "signal_swing"),):
            _s = _r["a"].get(_key)
            _ak = f"{name}|{_r['tf']}|{_r['df'].index[-1]}|{_tag}"
            if _s and _ak not in st.session_state["kishor_alerted"]:
                st.session_state["kishor_alerted"].add(_ak)
                st.toast(f"{'🟢 BUY' if _s['dir'] == 1 else '🔴 SELL'} {_tag} confirmed on {name} {_r['tf']}: entry ~{_s['plan']['entry']:,.1f}, stop {_s['plan']['stop']:,.1f}, "
                         f"T1 {_s['plan']['target1']:,.1f}", icon="🔔")

    # Active plan state machine (swing plan)
    if "kishor_active_plan" not in st.session_state:
        st.session_state["kishor_active_plan"] = None

    if st.button("Reset active trade plan / allow fresh setup", key="btn_reset_plan"):
        st.session_state["kishor_active_plan"] = None
        st.rerun()

    plan = st.session_state.get("kishor_active_plan")
    terminal_statuses = {"STOP LEVEL CROSSED", "INVALIDATED BY TREND REVERSAL", "TARGET 2 LEVEL REACHED"}
    if plan and plan.get("status") in terminal_statuses:
        st.session_state["kishor_active_plan"] = None
        plan = None

    confirmed_signal = a["confirmed_signal"]
    if plan is None and confirmed_signal in ("LONG", "SHORT"):
        st.session_state["kishor_active_plan"] = {
            "signal": confirmed_signal,
            "entry": float(a["pa_entry"]),
            "stop": float(a["pa_stop"]),
            "target1": float(a["pa_target1"]),
            "target2": float(a["pa_target2"]),
            "created_at": str(df.index[-1]),
            "score": score,
            "setup_type": a.get("pa_setup", ""),
            "quality": a.get("pa_quality", np.nan),
            "status": "ACTIVE"
        }
        plan = st.session_state["kishor_active_plan"]

    if plan:
        if plan.get("status") == "ACTIVE":
            if (plan["signal"] == "LONG" and current_price <= float(plan["stop"])) or (plan["signal"] == "SHORT" and current_price >= float(plan["stop"])):
                plan["status"] = "STOP LEVEL CROSSED"
            elif (plan["signal"] == "LONG" and current_price >= float(plan["target2"])) or (plan["signal"] == "SHORT" and current_price <= float(plan["target2"])):
                plan["status"] = "TARGET 2 LEVEL REACHED"
            elif (plan["signal"] == "LONG" and current_price >= float(plan["target1"])) or (plan["signal"] == "SHORT" and current_price <= float(plan["target1"])):
                plan["status"] = "TARGET 1 REACHED — PARTIAL BOOKING"

    # --- Section 1: Live Market Overview ---
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Last Price", f"{current_price:,.2f}", f"{chg:+.2f} ({(chg / prev_close * 100) if prev_close else 0:+.2f}%)")
    c2.metric("Market Bias", bias)
    c3.metric("Confluence Score", f"{score:.0f}/100")
    c4.metric("ATR Volatility", f"{atr_value:,.2f}")
    c5.metric("Market Regime", a.get("regime", "—"))
    st.caption(f"Last COMPLETED candle: {df.index[-1]} (forming candle excluded) · Higher-timeframe bias: "
               f"{'BULLISH' if a.get('htf_dir') == 1 else 'BEARISH' if a.get('htf_dir') == -1 else 'MIXED'} ({a.get('htf_source', '')})")

    # --- Decision panel: the one place to look ---
    render_decision_panel(scan_results, tf, signal_age_s, _live_states)
    if not a.get("entry_window_ok", True):
        st.caption(f"⏱ Entry window closed for new trades: {a.get('entry_window_note', '')}")

    # --- Chart ---
    st.plotly_chart(make_chart(df, a, view, show_macd=show_macd, show_all_levels=show_all_levels), use_container_width=True,
                    config={"displaylogo": False, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})

    # --- Multi-timeframe board ---
    st.markdown("#### Multi-timeframe board")
    st.markdown(mtf_board(scan_results, tf, float(paper_cost) + float(paper_slippage)), unsafe_allow_html=True)
    st.caption("Swing setups are scanned on selected timeframes. 15m/30m/5m setups use completed 5m confirmation followed by completed 1m entry timing; each timeframe uses the next higher timeframe for context.")

    # --- Section 2: Strategy Setup Overview ---
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Swing Setup", a.get("confirmed_signal", "NO TRADE"))
    s2.metric("Setup Strength", a.get("entry_strength", "NO SETUP"))
    s3.metric("Execution Focus", "SWING ONLY")
    s4.metric("Liquidity Sweep", "Sell-side Reclaim" if a.get("sweep_direction") == 1 else "Buy-side Rejection" if a.get("sweep_direction") == -1 else "None")

    tgt_n = int(CFG.get("daily_target", 0))
    if tgt_n > 0:
        tt = int(CFG.get("trades_today", 0))
        relax_msg = ""
        if a.get("swing_relaxed") or a.get("scalp_relaxed"):
            relax_msg = (f" · quality bar relaxed to {a.get('swing_threshold', 0):.1f} (swing) / {a.get('scalp_threshold', 0):.1f} (scalp) "
                         f"because the daily target is not met - never below the {CFG['floor_quality']:.1f} floor")
        st.caption(f"🎯 Daily target: {tt} of {tgt_n} trades taken today{relax_msg}. The target is NOT forced - if no setup passes the floor, you get fewer trades by design.")


    # --- Section 3: Main trading signals ---
    st.subheader("Swing Signal (structure-based: OB / FVG retest, liquidity sweep reclaim)")
    _render_signal(a, "pa", "signal_swing", "SWING", age_s=signal_age_s)
    if plan:
        st.write(f"**Active plan status:** `{plan.get('status', 'ACTIVE')}` | **Setup:** `{plan.get('setup_type', '')}` | **Created:** `{plan.get('created_at', '')}` | "
                 f"**Fixed stop:** `{plan['stop']:,.2f}`")


    st.subheader("Armed Setups — waiting for confirmation (NOT trades)")
    armed_rows = []
    _live_lookup = {(x.get("timeframe"), x.get("setup"), int(x.get("dir", 0)), round(float(x.get("trigger", 0)), 1)): x for x in _live_states}
    for r_ in scan_results:
        for w in (r_.get("a") or {}).get("watchlist", []):
            _ls = _live_lookup.get((r_["tf"], w.get("setup"), int(w.get("dir", 0)), round(float(w.get("trigger", 0)), 1)), {})
            _action = _ls.get("actionability", "WAITING FOR LIVE TICK")
            _far = _action in ("FAR — NOT ACTIONABLE", "LATE — DO NOT CHASE")
            armed_rows.append({"TF": r_["tf"], "Strategy": w["strategy"], "Setup": w["setup"], "Side": "BUY" if w["dir"] == 1 else "SELL",
                               "Live status": "WAIT — FAR FROM TRIGGER" if _action == "FAR — NOT ACTIONABLE" else "LATE — DO NOT CHASE" if _action == "LATE — DO NOT CHASE" else _ls.get("status", "ARMED"),
                               "Actionability": _action, "Live LTP": _ls.get("last_ltp", np.nan), "Trigger distance (pts)": _ls.get("trigger_distance_points", np.nan), "Trigger distance (ATR)": _ls.get("trigger_distance_atr", np.nan),
                               "Trend context": w.get("direction_context", "Trend direction acceptable"), "ALL of this must happen on one candle": w.get("rule", ""),
                               "Invalid if a candle closes": f"{'below' if w['dir'] == 1 else 'above'} {w['inv_level']:,.1f}",
                               "Last candle fell short because": w.get("missing", ""), "Pre-entry quality": f"{w.get('armed_score', float('nan')):.1f}/{w.get('quality_threshold', float('nan')):.1f}", "Risk/obstacle plan": "DO NOT USE OLD ENTRY — FAR" if _far else ("PASS" if w.get("armed_plan") else (w.get("armed_plan_reason") or "not available")), "Armed since": w["since"]})
    if armed_rows:
        st.dataframe(pd.DataFrame(armed_rows), use_container_width=True, hide_index=True)
        st.caption("The completed 5-minute candle confirms the setup; a subsequent completed 1-minute candle times entry. Setups more than 1.5 x 5m ATR from their trigger are shown as FAR / NOT ACTIONABLE and their old planned entry must not be used. Structural triggers are never moved to fit live price.")
    else:
        st.caption("Nothing armed right now.")

    # --- what happened on the LAST candle (never silent) ---
    with st.expander("Setup audit · why a setup was blocked, late or invalidated", expanded=False):
        st.subheader("What happened to each setup on the last candle")
        _bar_now = f"{name}|{tf}|{df.index[-1]}"
        _pw = st.session_state.get("prev_watch")
        if _pw is None or _pw.get("bar") != _bar_now:
            _cur_keys = {(r_["strategy"], r_["setup"], r_["dir"]) for r_ in a.get("rejections", [])}
            _live_keys = {(("SWING" if k_ == "signal_swing" else "SCALP"), a[k_]["setup"], a[k_]["dir"]) for k_ in ("signal_swing",) if a.get(k_)}
            st.session_state["ended_setups"] = [it for it in (_pw or {}).get("items", []) if (it["strategy"], it["setup"], it["dir"]) not in _cur_keys | _live_keys]
            st.session_state["prev_watch"] = {"bar": _bar_now, "items": [{"strategy": w["strategy"], "setup": w["setup"], "dir": w["dir"], "trigger": w["trigger"]} for w in a.get("watchlist", [])]}
        vt = verdict_table(a)
        if len(vt):
            st.dataframe(vt, use_container_width=True, hide_index=True)
        for it in st.session_state.get("ended_setups", []):
            st.info(f"{it['strategy']} {it['setup']} ({'BUY' if it['dir'] == 1 else 'SELL'}, original trigger {it['trigger']:,.1f}) is no longer in the latest detector list. This alone is not proof that its live trigger was invalidated; check the Live Trigger Monitor / event history for its retained state, completed-candle invalidation or expiry.")
        if not len(vt) and not st.session_state.get("ended_setups"):
            st.caption("No setup was in play on the last candle.")

    # --- Section 13: Options & Open Interest Intelligence ---
    st.subheader("Options & Open Interest Intelligence (FYERS)")
    if option_chain_summary and option_chain_summary.get("available"):
        oc1, oc2, oc3, oc4 = st.columns(4)
        oc1.metric("Put-Call Ratio (PCR)", f"{option_chain_summary['pcr']:.2f}" if np.isfinite(option_chain_summary['pcr']) else "—", option_chain_summary["pcr_bias"])
        oc2.metric("Max Pain Strike", f"{option_chain_summary['max_pain']:,.0f}" if np.isfinite(option_chain_summary['max_pain']) else "—")
        oc3.metric("Call OI Resistance", f"{option_chain_summary['max_call_oi_strike']:,.0f}" if np.isfinite(option_chain_summary['max_call_oi_strike']) else "—")
        oc4.metric("Put OI Support", f"{option_chain_summary['max_put_oi_strike']:,.0f}" if np.isfinite(option_chain_summary['max_put_oi_strike']) else "—")
        if oi_info.get("available"):
            o1, o2, o3, o4 = st.columns(4)
            o1.metric(f"Call OI change ({oi_info['minutes']:.0f} min)", f"{oi_info['call_change']:+,.0f}")
            o2.metric("Put OI change", f"{oi_info['put_change']:+,.0f}")
            o3.metric("PCR change", f"{oi_info['pcr_change']:+.3f}")
            o4.metric("OI / price read", oi_info["buildup"])
            st.caption(f"Computed on {oi_info['strikes_compared']} strikes present in both snapshots (base {oi_info['base_time']}). "
                       "Index-option OI proxy — not futures OI. Snapshots accumulate only while this dashboard is running.")
        else:
            st.info(f"OI change / buildup classification: {oi_info.get('note', 'Data unavailable')}")
        desired_opt = "CE" if a.get("confirmed_signal") == "LONG" else "PE" if a.get("confirmed_signal") == "SHORT" else None
        if desired_opt and option_chain_data:
            picked = select_option_contract(option_chain_data, desired_opt, current_price)
            if picked:
                c_info = picked["contract"]
                greeks = c_info.get("greeks") or {}
                st.markdown(f"**Indicative {desired_opt} Shortlist:** `{c_info.get('symbol', '')}` | Strike: `{c_info.get('strike_price')}` | LTP: `₹{float(c_info.get('ltp') or 0):,.2f}` | Bid/Ask Spread: `{picked['spread_pct']:.2f}%` | Delta: `{greeks.get('delta', '—')}` | IV: `{greeks.get('iv', '—')}`")
    else:
        st.info("Options Chain data unavailable from FYERS (Data unavailable). Underlying index analysis continues without interruption.")

    # (chart is shown directly under the decision panel)

    # --- Intelligence & Diagnostic Tabs ---
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
        "Zones (OB / FVG)",
        "Liquidity & Levels",
        "Setup Lifecycle",
        "Paper Trades",
        "Backtest Lab",
        "ORB Breakout",
        "Market Context",
        "Why No Trade?",
        "Diagnostic Monitor",
    ])

    with tab1:
        col_ob, col_fvg = st.columns(2)
        with col_ob:
            st.markdown("### Order Block Intelligence")
            obs_list = a.get("obs", [])
            if obs_list:
                ob_df = pd.DataFrame([{
                    "Type": ob["type"], "Level Top": f"{ob['top']:,.2f}", "Level Bot": f"{ob['bot']:,.2f}",
                    "Displacement": f"{ob['displacement_ratio']:.1f}x ATR", "Strength": ob["strength"],
                    "Quality": f"{ob.get('quality_score', 1)}/5", "Origin": ob.get("kind", ""),
                    "Valid OB": "Yes" if ob.get("valid", True) else "Weak - not traded",
                    "Status": "Fresh" if ob["fresh"] else "Mitigated (retested)" if ob["mitigated"] else "Invalidated",
                    "Created": ob["bar_time"]
                } for ob in obs_list[-10:]])
                st.dataframe(ob_df, use_container_width=True, hide_index=True)
            else:
                st.info("No active Order Blocks detected.")

        with col_fvg:
            st.markdown("### Fair Value Gap (FVG) Intelligence")
            fvg_list = a.get("fvg", [])
            if fvg_list:
                fvg_df = pd.DataFrame([{
                    "Type": g["type"], "Top": f"{g['top']:,.2f}", "Bot": f"{g['bot']:,.2f}",
                    "Gap (Pts)": f"{g['gap_points']:.1f}", "ATR Mult": f"{g['gap_atr_ratio']:.2f}x",
                    "Displacement": f"{g.get('disp_ratio', 0):.1f}x ATR",
                    "Status": "Invalidated" if g["invalidated"] else "Fresh" if g["fresh"] else "Partially Filled" if g["partially_filled"] else "Fully Mitigated",
                    "Time": g["bar_time"]
                } for g in fvg_list[-10:]])
                st.dataframe(fvg_df, use_container_width=True, hide_index=True)
            else:
                st.info("No active Fair Value Gaps detected.")
        st.caption("Zones are evaluated as RETESTS with structure and candle confirmation; live tick touches are separately audited; tiny gaps (< 0.25 ATR), weak OBs and zones retested repeatedly are ignored.")

    with tab2:
        st.markdown("### Liquidity Intelligence & Reference Levels")
        l_col1, l_col2 = st.columns(2)
        with l_col1:
            st.markdown("**Session, Daily & Weekly Levels (calculated from loaded candles):**")
            ml = a.get("market_levels", {})
            st.write(f"- **Today High / Low:** {_fmt(ml.get('current_day_high'))} / {_fmt(ml.get('current_day_low'))}")
            st.write(f"- **Previous Day High (PDH) / Low (PDL):** {_fmt(ml.get('previous_day_high'))} / {_fmt(ml.get('previous_day_low'))}")
            pw_note = "" if ml.get("previous_week_complete") else " *(partial / unavailable: loaded history does not cover the full previous week)*"
            st.write(f"- **Previous Week High (PWH) / Low (PWL):** {_fmt(ml.get('previous_week_high'))} / {_fmt(ml.get('previous_week_low'))}{pw_note}")
            st.write(f"- **Current Week High / Low:** {_fmt(ml.get('current_week_high'))} / {_fmt(ml.get('current_week_low'))}")
            st.write(f"- **Recent 7-Day High / Low:** {_fmt(ml.get('recent_7d_high'))} / {_fmt(ml.get('recent_7d_low'))}")

            s_ctx = a.get("session_context", {})
            st.write(f"- **15m Opening Range (ORB):** High `{_fmt(s_ctx.get('orb_high'))}` | Low `{_fmt(s_ctx.get('orb_low'))}`")
            st.write(f"- **CPR (from previous day, calculated):** Pivot `{_fmt(s_ctx.get('cpr_pivot'))}` | BC `{_fmt(s_ctx.get('cpr_bc'))}` | TC `{_fmt(s_ctx.get('cpr_tc'))}` (Width: `{_fmt(s_ctx.get('cpr_width_pct'))}%`)")
            st.markdown("**Volume Profile (ESTIMATE from candle volume):**")
            if s_ctx.get("volume_profile_available"):
                st.write(f"- POC `{_fmt(s_ctx['vp_poc'])}` | VAH `{_fmt(s_ctx['vp_vah'])}` | VAL `{_fmt(s_ctx['vp_val'])}` | Location: `{s_ctx.get('vp_location')}`")
                st.write(f"- HVN: {', '.join(f'{v:,.1f}' for v in s_ctx.get('vp_hvn_levels', [])) or '—'} | LVN: {', '.join(f'{v:,.1f}' for v in s_ctx.get('vp_lvn_levels', [])) or '—'}")
            st.caption(s_ctx.get("session_note", ""))

        with l_col2:
            st.markdown("**Detected Liquidity Pools & Sweeps:**")
            liq_info = a.get("liquidity", {})
            st.write(f"- **Equal Highs (Buy-Side Liquidity Pools):** {len(liq_info.get('eq_highs', []))} pools")
            st.write(f"- **Equal Lows (Sell-Side Liquidity Pools):** {len(liq_info.get('eq_lows', []))} pools")
            st.write(f"- **Recent Bullish Sell-Side Sweeps:** {len(liq_info.get('bullish_sweeps', []))}")
            st.write(f"- **Recent Bearish Buy-Side Sweeps:** {len(liq_info.get('bearish_sweeps', []))}")
            st.write("**Key Resistances:** " + (", ".join(f"{r:,.1f}" for r in a.get("res", [])) or "None nearby"))
            st.write("**Key Supports:** " + (", ".join(f"{s:,.1f}" for s in a.get("sup", [])) or "None nearby"))
        sw_rows = a.get("recent_sweeps", [])
        if sw_rows:
            st.markdown("**Confirmed sweep / failed-breakout events (wick beyond level, CLOSE back inside) — last 12 candles:**")
            st.dataframe(pd.DataFrame([{
                "Time": str(s["bar_time"]), "Direction": "Bullish (sell-side swept)" if s["dir"] == 1 else "Bearish (buy-side swept)",
                "Level": f"{s['level_kind']} {s['level']:,.1f}", "Wick extreme": f"{s['wick_ext']:,.1f}",
                "Type": "Failed breakout" if s["failed_breakout"] else "Sweep & reclaim"} for s in sw_rows[-10:]]),
                use_container_width=True, hide_index=True)
        st.caption("A sweep alone is not a trade: it only arms a setup that still needs a confirmation candle.")

    with tab3:
        st.markdown("### Swing setup lifecycle and entry audit")
        st.caption("A 15m/30m/60m setup remains in the audit trail independently of detector refresh. A completed 5-minute candle confirms the setup, then a completed 1-minute candle times entry. Distant triggers are marked non-actionable; failed or expired setups retain an explicit reason.")
        _life_rows = []
        for _r in scan_results:
            for _h in (_r.get("a") or {}).get("setup_history", [])[-12:]:
                _life_rows.append(_h)
        if _life_rows:
            st.dataframe(pd.DataFrame(_life_rows).tail(40), use_container_width=True, hide_index=True)
        else:
            st.info("No setup lifecycle events recorded yet. The live event audit appears after FYERS ticks are received.")
        if "_live_snap" in locals():
            _ev = _live_snap.get("events", [])
            if _ev:
                st.markdown("**Live 5-minute setup + 1-minute entry timing events**")
                st.dataframe(pd.DataFrame(_ev), use_container_width=True, hide_index=True)

    with tab4:
        st.markdown("### Paper Trading System & Trade History")
        _all_paper_state = _load_paper_state()
        _all_open = [(k, strat, tr) for k, state_row in _all_paper_state.items()
                     for strat, tr in (state_row.get("open") or {}).items()]
        _all_pending = [(k, strat, sig) for k, state_row in _all_paper_state.items()
                        for strat, sig in (state_row.get("pending") or {}).items()]
        if _all_open:
            st.markdown("**Open paper positions — all scanned timeframes**")
            for state_key, strat, tr in _all_open:
                active = tr.get("active_stop", tr["stop"])
                st.markdown(f"**{state_key} · {strat} {tr['side']}** | Entry: `{tr['entry']:,.2f}` | Initial SL (fixed): `{tr.get('initial_stop', tr['stop']):,.2f}` | "
                            f"Active SL: `{active:,.2f}` | T1: `{tr['target1']:,.2f}` | T2: `{tr['target2']:,.2f}` | Entry: `{tr['entry_time']}`")
        else:
            st.info("No open paper positions currently.")
        if _all_pending:
            st.markdown("**Pending paper orders — all scanned timeframes**")
            st.dataframe(pd.DataFrame([{"Stream": k, "Strategy": strat, "Side": "BUY" if int(sig.get("direction", 0)) == 1 else "SELL",
                                        "Signal time": sig.get("signal_time"), "Planned entry": sig.get("planned_entry"),
                                        "Stop": sig.get("stop_price"), "Planned T1": sig.get("planned_target1"),
                                        "Setup": sig.get("setup_type"), "Entry mode": sig.get("entry_mode")}
                                       for k, strat, sig in _all_pending]), use_container_width=True, hide_index=True)
        for state_key, state_row in _all_paper_state.items():
            for strat_name, why in (state_row.get("notes") or {}).items():
                st.warning(f"Signal skipped — {state_key} {why}")
            for strat_name, why in (state_row.get("cancelled") or {}).items():
                st.warning(f"{state_key} {why}")
        _cancel_history = [dict(stream=k, **event) for k, state_row in _all_paper_state.items()
                           for event in (state_row.get("cancel_history") or [])]
        if _cancel_history:
            with st.expander("Recent missed / cancelled entry audit", expanded=False):
                st.dataframe(pd.DataFrame(_cancel_history[-20:]), use_container_width=True, hide_index=True)
        st.caption("Execution simulator only: this version records paper fills and cancellations; it does not send live orders to FYERS.")

        if PAPER_TRADES_PATH.exists():
            p_df, repaired_paper_rows = _read_paper_trades()
            if repaired_paper_rows:
                st.warning(
                    f"Recovered {repaired_paper_rows} malformed paper-trade CSV row(s). "
                    f"A backup of the original file is saved as `{PAPER_TRADES_PATH.name}.bak`."
                )
            if not p_df.empty:
                p_df = p_df.copy()
                p_df["net_points"] = pd.to_numeric(p_df["net_points"], errors="coerce")
                wins = int((p_df.net_points > 0).sum())
                losses = int((p_df.net_points < 0).sum())
                total_net = float(p_df.net_points.sum())
                pm1, pm2, pm3, pm4 = st.columns(4)
                pm1.metric("Total Closed Trades", len(p_df))
                pm2.metric("Wins / Losses", f"{wins} / {losses}")
                pm3.metric("Win Rate", f"{100 * wins / len(p_df):.1f}%" if len(p_df) else "—")
                pm4.metric("Net Points P&L", f"{total_net:+.2f}")
                st.markdown("**Performance by strategy (net of slippage and costs):**")
                st.dataframe(paper_performance_table(p_df), use_container_width=True, hide_index=True)
                if len(p_df) < 30:
                    st.caption("Fewer than 30 closed trades — these statistics are not yet meaningful.")
                st.dataframe(p_df.tail(40), use_container_width=True, hide_index=True)
                st.download_button("Download Paper Trades CSV", data=p_df.to_csv(index=False).encode("utf-8"), file_name="kishor_paper_trades.csv", mime="text/csv", key="btn_dl_paper")

        st.divider()
        confirm_reset = st.checkbox("I understand this clears paper-trading history (a timestamped backup copy is saved first)", key="cb_confirm_reset_paper")
        if st.button("Reset paper trading history and state", type="secondary", key="btn_reset_paper_data", disabled=not confirm_reset):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for pth in (PAPER_STATE_PATH, PAPER_TRADES_PATH):
                if pth.exists():
                    shutil.copy(pth, pth.with_name(f"{pth.name}.backup_{stamp}"))
                    pth.unlink()
            st.rerun()

    with tab5:
        st.markdown("### Historical Chronological Backtesting (no look-ahead) with In-Sample / Out-of-Sample split")
        st.caption(f"Active profile: **{profile_name}** (change it in the sidebar to compare profiles on the same history).")
        st.caption("Each candle is analysed using only candles up to that point; entries fill at the NEXT open ± slippage; stop-first on same-candle ambiguity; "
                   "intraday trades close at session end; daily trade limit and loss lockout apply.")
        bt_strategy = "SWING"
        st.info("Backtest mode: SWING engine only. Scalping has been removed from this version.")
        use_ext = st.checkbox("Use extended FYERS history for more bars (recommended for validation)", key="cb_bt_ext")
        oos_pct = st.slider("Out-of-sample share of the replay (%)", 20, 50, 40, 5, key="sl_bt_oos")
        bt_hold = st.slider("Maximum holding time (candles)", 6, 96, 24, 6, key=f"sl_bt_hold_{bt_strategy}",
                            help="A trade still open after this many candles is closed at market (and always at session end). Your first large test suggested 24 candles may be cutting winners - test 36 and 48 before changing anything.")
        bt_df = df
        if use_ext:
            ext_days = st.slider("History to fetch (calendar days)", 20, 180, 60, 10, key="sl_bt_ext_days")
            try:
                bt_df = indicators(load_history_days(SYMBOLS[name], tf, ext_days).copy())
                st.caption(f"Extended history loaded: {len(bt_df):,} candles ({bt_df.index[0]:%Y-%m-%d} → {bt_df.index[-1]:%Y-%m-%d}).")
            except Exception as ex_bt:
                st.error(f"Extended history unavailable: {ex_bt}")
                bt_df = None
        bt_available = max(0, len(bt_df) - 221) if bt_df is not None else 0
        job = st.session_state.get("v12_bt_job")
        running = job is not None and not job["done"]
        pool_syms = [name]
        if use_ext:
            pool_syms = st.multiselect("Indices to include (trades from all of them are pooled into ONE sample)", list(SYMBOLS),
                                       default=[name], key="ms_bt_symbols", disabled=running) or [name]

        if bt_available >= 100:
            max_replay = min(20000 if use_ext else 600, bt_available)
            bt_bars = st.slider("Candles to replay (per index)", min_value=100, max_value=max_replay,
                                value=max_replay if use_ext else min(300, max_replay), step=100 if use_ext else 20,
                                key="sb_bt_bars_ext" if use_ext else "sb_bt_bars", disabled=running)
            if use_ext:
                sessions_est = bt_bars / 75.0 if tf == "5m" else bt_bars / 375.0 if tf == "1m" else bt_bars / 25.0 if tf == "15m" else bt_bars
                st.caption(f"≈ {len(pool_syms) * bt_bars:,} candles in total (about {sessions_est:.0f} sessions per index). "
                           "Speed is roughly 30–60 candles per second, so a 5-minute, 180-day, 3-index run takes a while - tick **Pause auto-refresh** and let it run; progress is saved.")
            if st.button("Run Chronological Backtest", type="primary", key="btn_run_bt", disabled=running):
                st.session_state["v12_bt_job"] = dict(
                    symbols=list(pool_syms), k=0, S=None, ext=bool(use_ext), ext_days=int(ext_days) if use_ext else 0, tf=tf,
                    bars=int(bt_bars), strategy=bt_strategy, hold=int(bt_hold), oos_pct=oos_pct, profile=profile_name,
                    trades=[], decisions=[], per_symbol=[], signals=[], done=False, error="",
                    setups=list(CFG.get("allowed_setups") or []) + list(CFG.get("lab_setups") or []), entry_mode=str(CFG.get("entry_mode", "TRIGGER_BREAK")).split(" ")[0],
                    fail_exit=int(CFG.get("fail_exit_candles", 0)))
                st.session_state.pop("v12_bt", None)
                st.rerun()
        elif bt_df is not None:
            st.info("Need at least 100 candles beyond the 220-candle warm-up. Tick the extended-history option or choose a timeframe with more history.")

        # Resumable, multi-index job: works in short slices and saves progress after each, so auto-refresh reruns can never kill it.
        if running:
            budget = max(2.0, min(8.0, 0.5 * refresh)) if not st.session_state.get("sb_pause_refresh") else 20.0
            sym = job["symbols"][job["k"]]
            cur_df = None
            try:
                if job["ext"]:
                    cur_df = indicators(load_history_days(SYMBOLS[sym], job["tf"], job["ext_days"]).copy())
                elif job["tf"] == tf:
                    cur_df = df
                else:
                    job["error"], job["done"] = "The timeframe was changed while the backtest was running - please press Run again.", True
            except Exception as ex_job:
                job["error"], job["done"] = f"{sym}: {ex_job}", True
            S = job.get("S")
            if cur_df is not None and not job["done"]:
                if S is None:
                    S = job["S"] = bt_init(cur_df, swing_n=swing_n, max_bars=min(job["bars"], len(cur_df) - 221), max_hold_bars=job["hold"],
                                           slippage_points=paper_slippage, round_trip_cost_points=paper_cost, strategy=job["strategy"],
                                           oos_pct=job["oos_pct"], symbol=sym, profile=job["profile"])
                bt_step(cur_df, S, budget_s=budget)
                if S["done"]:
                    if S["error"]:
                        job["error"], job["done"] = S["error"], True
                    else:
                        t_, s_, d_ = bt_finalize(S)
                        if len(t_):
                            t_["sample"] = np.where(pd.to_datetime(t_["entry_time"]) >= S["cutoff_time"], "OOS", "IS")
                            job["trades"].append(t_)
                        if len(d_):
                            d_["symbol"] = sym
                            job["decisions"].append(d_)
                        sg_ = pd.DataFrame(S.get("signals", []))
                        if len(sg_):
                            sg_["symbol"] = sym
                            sg_["sample"] = np.where(pd.to_datetime(sg_["signal_time"]) >= S["cutoff_time"], "OOS", "IS")
                            job["signals"].append(sg_)
                        job["per_symbol"].append({"Index": sym, "Candles": S["total"], "Trades": s_["trades"], "Net pts": round(s_["net_points"], 1),
                                                  "From": str(S["start_time"])[:10], "To": str(S["end_time"])[:10]})
                        job["k"] += 1
                        job["S"] = None
                        S = None
                        if job["k"] >= len(job["symbols"]):
                            job["done"] = True
            st.session_state["v12_bt_job"] = job
            if job["done"]:
                if job["error"]:
                    st.error(job["error"])
                else:
                    all_tr = pd.concat(job["trades"], ignore_index=True) if job["trades"] else pd.DataFrame()
                    all_dec = pd.concat(job["decisions"], ignore_index=True) if job["decisions"] else pd.DataFrame()
                    bt_stats = trade_stats(all_tr)
                    st.session_state["v12_bt"] = {"trades": all_tr, "stats": bt_stats, "decisions": all_dec, "cutoff": None,
                                                  "strategy": job["strategy"], "oos_pct": job["oos_pct"], "profile": job["profile"],
                                                  "hold": job["hold"], "symbols": job["symbols"], "per_symbol": job["per_symbol"],
                                                  "signals": pd.concat(job["signals"], ignore_index=True) if job["signals"] else pd.DataFrame(),
                                                  "setups": job.get("setups", []), "entry_mode": job.get("entry_mode", "MARKET"), "fail_exit": job.get("fail_exit", 0),
                                                  "first": min(r["From"] for r in job["per_symbol"]), "last": max(r["To"] for r in job["per_symbol"])}
                    st.session_state["v11_bt_stats"], st.session_state["v11_bt_trades"] = bt_stats, all_tr
                st.session_state["v12_bt_job"] = None
                st.rerun()
            else:
                part = (S["steps"] / S["total"]) if S else 0.0
                pct = min(1.0, (job["k"] + part) / len(job["symbols"]))
                done_trades = sum(len(t) for t in job["trades"]) + (len(S["trades"]) if S else 0)
                st.progress(pct, text=f"Backtest running: {pct:.0%} - index {min(job['k'] + 1, len(job['symbols']))} of {len(job['symbols'])} ({sym}), "
                                      f"{done_trades} trades so far. It continues automatically across refreshes.")
                if st.button("Cancel backtest", key="btn_cancel_bt"):
                    st.session_state["v12_bt_job"] = None
                    st.rerun()
                st.rerun()

        res = st.session_state.get("v12_bt")
        if res:
            st.markdown(f"**Result: {res['strategy']}** · profile *{res.get('profile', '')}* · max hold {res.get('hold', '')} candles · "
                        f"{', '.join(res.get('symbols', []))} · {res['first']} → {res['last']} · out-of-sample = last {res['oos_pct']}% of each index's replay")
            st.caption(f"Setups traded: {', '.join(res.get('setups', [])) or 'all'} · entry method for the trades table: {res.get('entry_mode', 'MARKET')} · "
                       f"failed-hold exit: {res.get('fail_exit', 0)} candle(s)")
            if res.get("per_symbol"):
                st.dataframe(pd.DataFrame(res["per_symbol"]), use_container_width=True, hide_index=True)
            mc = method_comparison_table(res.get("signals"))
            if len(mc):
                st.markdown("**Entry-method and exit-rule comparison on IDENTICAL signals** (every confirmed signal was simulated every way, so differences are not luck of different trades):")
                st.dataframe(mc, use_container_width=True, hide_index=True)
                _s = res["signals"]
                _both = _s.dropna(subset=["r_market", "r_opposite"]) if "r_opposite" in _s else _s.iloc[0:0]
                if len(_both):
                    _gap = float(_both["r_market"].mean() - _both["r_opposite"].mean())
                    _se = float((_both["r_market"] - _both["r_opposite"]).std(ddof=1) / np.sqrt(len(_both))) if len(_both) > 1 else float("inf")
                    if _gap - 1.96 * _se > 0:
                        st.success(f"Direction test: the model's direction beats the OPPOSITE direction by {_gap:+.2f}R per signal (95% interval stays above zero) - the signals carry information.")
                    elif _gap + 1.96 * _se < 0:
                        st.error(f"Direction test: the OPPOSITE direction did better by {-_gap:.2f}R per signal - the signals point the wrong way on this data.")
                    else:
                        st.warning(f"Direction test: the model's direction beats the OPPOSITE by only {_gap:+.2f}R per signal and the 95% interval includes zero ({len(_both)} signals) - "
                                   "on this data the signals are NOT distinguishable from coin flips with the same stops and targets.")
                st.caption("Compare Total R / Avg R across methods, and 'MARKET' vs 'MARKET without the failed-hold exit' to see whether that exit rule helps. "
                           "Only trust a difference that is clear in BOTH 'All' and 'Out-of-sample' and rests on 30+ filled signals. Mid-candle fills (stop / limit entries) are not credited with targets on their fill candle.")
            if isinstance(res.get("decisions"), pd.DataFrame) and len(res["decisions"]):
                dd_ = res["decisions"].copy()
                dd_["day"] = pd.to_datetime(dd_["signal_time"], errors="coerce").dt.date
                sess = dd_.groupby("symbol")["day"].nunique() if "symbol" in dd_ else pd.Series({"all": dd_["day"].nunique()})
                tt_ = res["trades"].copy() if len(res["trades"]) else pd.DataFrame({"entry_time": pd.Series(dtype=str), "symbol": pd.Series(dtype=str)})
                tt_["day"] = pd.to_datetime(tt_["entry_time"], errors="coerce").dt.date
                rows_f = []
                for sym_, n_sess in sess.items():
                    g_ = tt_[tt_["symbol"] == sym_] if "symbol" in tt_ else tt_
                    per_day = g_.groupby("day").size() if len(g_) else pd.Series(dtype=int)
                    rows_f.append({"Index": sym_, "Sessions replayed": int(n_sess), "Trades": int(len(g_)), "Trades / session": round(len(g_) / max(n_sess, 1), 2),
                                   "Sessions with 2+ trades": int((per_day >= 2).sum()), "Sessions with 0 trades": int(n_sess - len(per_day)),
                                   "Median stop (ATR)": round(float(g_["risk_atr"].median()), 2) if len(g_) and "risk_atr" in g_ else None,
                                   "Median stop (% price)": round(float(g_["risk_pct"].median()), 2) if len(g_) and "risk_pct" in g_ else None})
                st.markdown("**Trade frequency and stop size per index:**")
                st.dataframe(pd.DataFrame(rows_f), use_container_width=True, hide_index=True)
            if res.get("cutoff") is None and len(res["trades"]):
                is_df, oos_df = res["trades"][res["trades"]["sample"] == "IS"], res["trades"][res["trades"]["sample"] == "OOS"]
            elif len(res["trades"]):
                is_df, oos_df = split_in_out_of_sample(res["trades"], res["cutoff"])
            else:
                is_df, oos_df = pd.DataFrame(), pd.DataFrame()
            tbl = []
            for nm, g in (("All", res["trades"]), ("In-sample", is_df), ("Out-of-sample", oos_df)):
                s_ = trade_stats(g)
                tbl.append({"Sample": nm, "Trades": s_["trades"], "Win rate %": round(s_["win_rate"], 1), "Avg win": round(s_["avg_win"], 2),
                            "Avg loss": round(s_["avg_loss"], 2),
                            "Profit factor": round(s_["profit_factor"], 2),
                            "Expectancy/trade": round(s_["expectancy"], 2), "Net pts": round(s_["net_points"], 2),
                            "Max drawdown": round(s_["max_drawdown"], 2)})
            st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)
            ver = edge_verdict(res["trades"])
            st.markdown(f"**Statistical verdict (all trades):** {ver['verdict']}")
            if ver["n"]:
                st.caption(f"Average {ver['mean_r']:+.2f}R per trade, 95% bootstrap interval [{ver['lo']:+.2f}R, {ver['hi']:+.2f}R] from {ver['n']} trades.")
            if len(res["trades"]):
                eq = pd.to_numeric(res["trades"]["net_points"], errors="coerce").fillna(0.0).cumsum()
                st.line_chart(pd.DataFrame({"Cumulative net points": eq.values}))
                with st.expander("Performance breakdown (setup · regime · side · session · quality score · exit reason)", expanded=True):
                    for ttl, frame in breakdown_tables(res["trades"]).items():
                        st.markdown(f"**By {ttl.lower()}**")
                        st.dataframe(frame, use_container_width=True, hide_index=True)
                    ce = component_effect(res["trades"])
                    if len(ce):
                        st.markdown("**Which score components actually predict outcomes? (average R when the component earned points vs not)**")
                        st.dataframe(ce, use_container_width=True, hide_index=True)
                        st.caption("If a component that adds points does NOT show a better Avg R once you have 60+ trades, it is not helping and should be re-weighted.")
                    st.caption("Small groups are noise. Only act on a pattern when the group has 20+ trades AND it also appears in the out-of-sample part.")
            with st.expander("Learn filters from this backtest (block the buckets that keep losing)", expanded=False):
                st.caption("Finds setups / contexts that lost in the in-sample part AND kept losing out-of-sample (needs 60+ trades). Only those are proposed as block rules. "
                           "With few trades some buckets look bad by chance - treat this as a guard to be confirmed by forward paper trading, not as proof.")
                if st.button("Learn filters from this result", key="btn_learn"):
                    st.session_state["v12_learn"] = learn_filters(res["trades"], bar_min=_bar_minutes(df))
                lrn = st.session_state.get("v12_learn")
                if lrn:
                    st.write(lrn["message"])
                    if len(lrn["candidates"]):
                        st.dataframe(lrn["candidates"].sort_values(["Validated", "Proposed", "IS_n"], ascending=False), use_container_width=True, hide_index=True)
                    if lrn["effect"]:
                        ef = lrn["effect"]
                        st.write(f"Out-of-sample with these rules: {ef['kept_trades']} of {ef['oos_trades']} trades kept · total R {ef['oos_total_r_all']:+.2f} → {ef['oos_total_r_kept']:+.2f} · "
                                 f"avg R {ef['oos_avg_r_all']:+.2f} → {ef['oos_avg_r_kept']:+.2f} (this out-of-sample part was also used to validate the rules, so it flatters them).")
                    if lrn["rules"] and st.button("Save and apply these filters (live + future backtests)", key="btn_save_rules"):
                        save_learned_rules(lrn["rules"], {"symbols": res.get("symbols", []), "trades": int(len(res["trades"]))})
                        st.success("Saved to kishor_learned_filters.json. Enable 'Use learned filters' in the sidebar only if you want historical losing buckets blocked.")
                if st.button("Clear saved learned filters", key="btn_clear_rules"):
                    if LEARNED_FILTERS_PATH.exists():
                        LEARNED_FILTERS_PATH.unlink()
                    st.session_state.pop("v12_learn", None)
                    st.info("Learned filters cleared.")
                if CFG.get("learned_rules"):
                    st.markdown("**Active learned filters:** " + "; ".join(f"{r['feature']} = {r['bucket']}" for r in CFG["learned_rules"]))
            if res["stats"]["trades"] < 30:
                st.warning("Fewer than 30 simulated trades — not statistically meaningful. A profitable-looking result here is NOT evidence of an edge.")
            st.caption("Tune thresholds only on the in-sample part and judge the out-of-sample part. Historical simulation never proves future profitability.")
            if not res["trades"].empty:
                st.dataframe(res["trades"].tail(30), use_container_width=True, hide_index=True)
            dec = res["decisions"]
            if isinstance(dec, pd.DataFrame) and not dec.empty and "blockers" in dec:
                st.markdown("**Why candles did not become trades (top reasons):**")
                reasons = dec[dec["blockers"].astype(str).str.len() > 0]["blockers"].astype(str).str.split(r" \| ").explode().str.slice(0, 90).value_counts().head(10)
                st.dataframe(reasons.rename("Candles").reset_index().rename(columns={"blockers": "Reason", "index": "Reason"}), use_container_width=True, hide_index=True)

    with tab6:
        st.markdown("### 15-Minute Opening-Range Breakout (ORB) — research setup with transparent scoring")
        orb = a.get("orb", {})
        if not orb.get("available"):
            st.info(orb.get("note", "Opening-range breakout is unavailable."))
        else:
            ob1, ob2, ob3, ob4 = st.columns(4)
            ob1.metric("Opening Range High", _fmt(orb["orh"]))
            ob2.metric("Opening Range Low", _fmt(orb["orl"]))
            ob3.metric("ORB evidence score", f"{orb['score']:.0f}/{orb['max_score']:.0f}", f"needs ≥ {orb['threshold']:.1f}")
            ob4.metric("India VIX regime (sidebar)", {"LOW": "< 13", "NORMAL": "13 – 18", "HIGH": "> 18"}.get(orb["vix_regime"], "—"))
            st.write(f"**State:** `{orb['state']}`")
            if orb.get("breakout_time"):
                st.write(f"**Breakout candle:** {orb['breakout_time']} · **Retest:** {orb['retest_status']} · **Closes beyond level since:** {orb['follow_through']}")
            st.caption(orb.get("note", ""))
            if orb["items"]:
                st.dataframe(_items_df(orb["items"]), use_container_width=True, hide_index=True)
            st.caption("Volume (> configured × 20-bar average) and Call-OI-down / Put-OI-up are optional evidence: when unavailable they score 0 and never block a valid trade by themselves. "
                       "The entry still needs breakout close → retest hold → confirmation candle.")

    with tab7:
        st.markdown("### Market Structure, Regime & Candle Psychology")
        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f"**Regime: `{a.get('regime')}`**")
            for line in a.get("regime_evidence", []):
                st.write(f"• {line}")
            struct_d = a.get("structure_details", {})
            hh = _swing_labels(df, struct_d.get("sh_ext", []), True)
            ll = _swing_labels(df, struct_d.get("sl_ext", []), False)
            st.write(f"**External swing highs:** {' → '.join(hh) or '—'} · **External swing lows:** {' → '.join(ll) or '—'}")
            st.write(f"**External trend:** {'Bullish' if a.get('trend') == 1 else 'Bearish' if a.get('trend') == -1 else 'Undefined'}")
        with r2:
            st.markdown("**Latest candle psychology**")
            lc = df.iloc[-1]
            run = 0
            for k in range(len(df) - 1, max(len(df) - 8, 0), -1):
                up = df.Close.iloc[k] > df.Open.iloc[k]
                if k == len(df) - 1:
                    first_up = up
                if up == first_up:
                    run += 1
                else:
                    break
            st.write(f"Body/range **{lc.BodyRatio:.0%}** · close location **{lc.CloseLocation:.0%}** · upper wick **{lc.UpperWick / lc.CandleRange:.0%}** · lower wick **{lc.LowerWick / lc.CandleRange:.0%}**")
            st.write(f"Control: **{a.get('candle_psychology')}** · consecutive {'bullish' if first_up else 'bearish'} candles: **{run}**")
            pats = candle_patterns(df)
            st.write("Patterns: " + (", ".join(f"{p} ({'bull' if d_ == 1 else 'bear' if d_ == -1 else 'neutral'})" for p, d_ in pats) or "none"))
            st.caption("Candle patterns only add to the confirmation/quality score — they never create an entry.")
        for scope_name, key in (("External", "events_ext"), ("Internal", "events_int")):
            evs = a.get("structure_details", {}).get(key, [])[-8:]
            if evs:
                st.markdown(f"**{scope_name} structure events (BOS / CHoCH):**")
                st.dataframe(pd.DataFrame([{"Type": f"{'Bullish' if e['dir'] == 1 else 'Bearish'} {e['kind']}", "Broken level": f"{e['lvl']:,.1f}",
                                            "Break candle": str(df.index[e['b']])} for e in evs]), use_container_width=True, hide_index=True)

    with tab8:
        st.markdown("### Signal Diagnostics — why a trade was accepted or rejected")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Swing quality threshold", f"{a.get('swing_threshold', 0):.1f}/13")
        d2.metric("Entry confirmation", "5m setup + 1m timing")
        d3.metric("Swing candidates", f"{a.get('swing_candidates', 0)}")
        d4.metric("Entry window", "OPEN" if a.get("entry_window_ok", True) else "CLOSED")
        if a.get("rejections"):
            st.dataframe(pd.DataFrame([{
                "Strategy": r["strategy"], "Setup": r["setup"], "Side": "BUY" if r["dir"] == 1 else "SELL", "Status": r["status"],
                "Score": _fmt(r["score"], 1), "Threshold": _fmt(r["threshold"], 1), "Reason": r["reasons"]} for r in a["rejections"]]),
                use_container_width=True, hide_index=True)
        else:
            st.info("No candidate setups at all on the latest candle.")
        st.markdown("#### Setup lifecycle history — armed, triggered, invalidated or expired")
        _hist = a.get("setup_history", [])
        if _hist:
            _hist_df = pd.DataFrame(_hist)
            st.dataframe(_hist_df[[c for c in ("Symbol", "TF", "Strategy", "Setup", "Side", "Since", "Trigger", "Invalidation", "Status", "Reason", "Last seen") if c in _hist_df.columns]].tail(30), use_container_width=True, hide_index=True)
        else:
            st.caption("Lifecycle history will populate as new setups are detected during this session.")
        for label, key in (("SWING", "best_swing_rejected"),):
            rj = a.get(key)
            if rj:
                with st.expander(f"Closest {label} near-miss: {rj['setup']} {'BUY' if rj['dir'] == 1 else 'SELL'} — score {rj['score']:.1f}", expanded=False):
                    st.write("**Rejected because:** " + "; ".join(rj["reasons"]))
                    st.dataframe(_items_df(rj["items"]), use_container_width=True, hide_index=True)
        st.divider()
        st.markdown("#### Replay today's session (no look-ahead) — see exactly why an entry did or did not happen")
        st.caption("Re-analyses every completed candle of the latest session using only the candles available at that time, and lists each armed / "
                   "confirmed setup with the gate that stopped it. The higher-timeframe bias uses the same-chart proxy in this replay.")
        if st.button("Replay today's session", key="btn_replay_today"):
            today_pos = [k for k in range(len(df)) if df.index[k].date() == df.index[-1].date()]
            rp_rows, rp_bar = [], st.progress(0.0)
            for j, k in enumerate(today_pos):
                hist = df.iloc[max(0, k + 1 - 500): k + 1]
                if j % 10 == 0:
                    rp_bar.progress((j + 1) / max(1, len(today_pos)))
                if len(hist) < 120:
                    continue
                try:
                    ar = analyse(hist, swing_n, swing_int_n)
                except Exception:
                    continue
                t_txt = str(df.index[k])[11:16]
                for strat_name, key in (("SWING", "signal_swing"),):
                    s_ = ar.get(key)
                    if s_:
                        rp_rows.append({"Candle": t_txt, "Strategy": strat_name, "Setup": s_["setup"], "Side": "BUY" if s_["dir"] == 1 else "SELL",
                                        "Result": "✅ TRADE", "Score": round(s_["score"], 1), "Why": f"{s_['label']} setup, entry {s_['plan']['entry']:,.1f}, stop {s_['plan']['stop']:,.1f}"})
                for r in ar.get("rejections", []):
                    confirmed = r["status"].startswith("CONFIRMED")
                    rp_rows.append({"Candle": t_txt, "Strategy": r["strategy"], "Setup": r["setup"], "Side": "BUY" if r["dir"] == 1 else "SELL",
                                    "Result": "❌ rejected" if confirmed else "⏳ armed", "Score": round(r["score"], 1) if pd.notna(r["score"]) else None,
                                    "Why": r["reasons"]})
            st.session_state["v12_replay"] = rp_rows
        rp_rows = st.session_state.get("v12_replay")
        if rp_rows is not None:
            rp_df = pd.DataFrame(rp_rows)
            n_tr = int((rp_df["Result"] == "✅ TRADE").sum()) if len(rp_df) else 0
            n_rj = int((rp_df["Result"] == "❌ rejected").sum()) if len(rp_df) else 0
            n_ar = int((rp_df["Result"] == "⏳ armed").sum()) if len(rp_df) else 0
            st.write(f"**Today:** {n_tr} trade signal(s) · {n_rj} confirmed-but-rejected candle(s) · {n_ar} armed-waiting candle(s)")
            if n_rj:
                top = rp_df[rp_df["Result"] == "❌ rejected"]["Why"].astype(str).str.split("; ").explode().str.replace(r"[\d,\.]+", "#", regex=True).str.slice(0, 80).value_counts().head(8)
                st.markdown("**Most common reasons confirmed setups were rejected today:**")
                st.dataframe(top.rename("Candles").reset_index().rename(columns={"Why": "Reason", "index": "Reason"}), use_container_width=True, hide_index=True)
            show_armed = st.checkbox("Also show armed-only rows", value=False, key="cb_replay_armed")
            view_df = rp_df if show_armed else rp_df[rp_df["Result"] != "⏳ armed"]
            if len(view_df):
                st.dataframe(view_df, use_container_width=True, hide_index=True)
            else:
                st.info("No confirmed setups at all today — nothing even reached the confirmation stage (only armed setups, if any).")

        st.caption("Rule score = checklist of confluence (HTF bias, sweep, zone quality, structure, premium/discount, volume, VWAP/EMA, session, candle strength). "
                   "It is NOT a statistical probability and is not calibrated to historical win rates.")

    # --- V30 diagnostic monitor: reads only the separate, fixed-schema shadow log ---
    with tab9:
        st.markdown("### Shadow Diagnostic Monitor")
        st.caption("This panel reports analysis events only. It does not create or execute paper trades.")
        _diag_path = Path("kishor_v29_diagnostic_events_v2.csv")
        if _diag_path.exists():
            try:
                _diag_df = pd.read_csv(_diag_path)
                if not _diag_df.empty:
                    _d1, _d2, _d3, _d4 = st.columns(4)
                    _d1.metric("Events", len(_diag_df))
                    _d2.metric("Armed", int((_diag_df["status"].astype(str) == "ARMED").sum()))
                    _d3.metric("Rejected / blocked", int(_diag_df["status"].astype(str).str.contains("REJECT|BLOCK|INVALID|LATE", case=False, regex=True).sum()))
                    _d4.metric("Analysis errors", int((_diag_df["stage"].astype(str) == "ANALYSIS_ERROR").sum()))
                    _filters = [c for c in ("symbol", "timeframe", "stage", "status", "reason") if c in _diag_df.columns]
                    if "reason" in _diag_df.columns:
                        _reason_counts = _diag_df["reason"].fillna("").astype(str).value_counts().head(12)
                        st.markdown("**Most frequent recorded reasons**")
                        st.dataframe(_reason_counts.rename("Count").reset_index().rename(columns={"index": "Reason"}), use_container_width=True, hide_index=True)
                    st.markdown("**Latest diagnostic events**")
                    st.dataframe(_diag_df.tail(200).iloc[::-1], use_container_width=True, hide_index=True)
                    st.download_button("Download diagnostic events CSV", data=_diag_path.read_bytes(), file_name=_diag_path.name, mime="text/csv")
                else:
                    st.info("The diagnostic file exists but has no events yet. Keep the dashboard running through completed candles.")
            except Exception as _diag_ex:
                st.error(f"Could not read the diagnostic CSV: {type(_diag_ex).__name__}: {_diag_ex}")
        else:
            st.info("No V2 diagnostic events have been recorded yet. The file will be created after the next completed candle is analysed.")
        st.caption("The older kishor_v29_diagnostic_events.csv is intentionally left untouched because its rows have inconsistent column counts.")

    # --- Diagnostic Confirmation Checklist (original panel preserved) ---
    with st.expander("Signal Confluence Diagnostics & Evidence Checklist", expanded=False):
        for line in a.get("why", []):
            st.write(line)


if st.runtime.exists():
    run_dashboard()
