from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd
from tabulate import tabulate
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))

CONFIG: Dict[str, Any] = {
    "INITIAL_CAPITAL": 100_000.0,
    "USE_WHOLE_SHARES": True,           # Set False for fractional-share tracking
    "TOP_N_ENTRY": 10,
    "HOLD_RANK_BUFFER": 25,
    "MAX_SINGLE_WEIGHT": 0.12,
    "MIN_ADTV_INR": 100_000_000.0,      # INR 10 Cr
    "ADTV_WINDOW": 20,
    "ADTV_MIN_PERIODS": 15,
    "SMA_WINDOW": 200,
    "MIN_HISTORY_DAYS": 240,
    "MOM_LOOKBACK_DAYS": 126,
    "VOL_WINDOW_DAYS": 60,
    "BEAR_EQUITY_SCALE": 0.50,
    "TRAILING_STOP_PCT": 0.18,
    "ANOMALY_RETURN_THRESHOLD": 0.25,
    "ONE_WAY_COST_PCT": 0.0010,         # 0.10% per leg (0.20% round-trip)
    "RISK_FREE_RATE": 0.06,             # 6% p.a. LiquidBeES cash yield
    "LOOKBACK_CALENDAR_DAYS": 430,
    "BATCH_SIZE": 25,
    "BATCH_PAUSE_SEC": 1.0,
    "STATE_FILE": "positional_state.json",
    "LEDGER_FILE": "positional_ledger.csv",
    "BENCHMARK": "^NSEI",
    "UNIVERSE": [
        "ABB.NS", "ADANIENSOL.NS", "ADANIENT.NS", "ADANIGREEN.NS", "ADANIPORTS.NS",
        "AMBUJACEM.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "DMART.NS", "AXISBANK.NS",
        "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BAJAJHLDNG.NS", "BANKBARODA.NS",
        "BEL.NS", "BPCL.NS", "BHARTIARTL.NS", "BOSCHLTD.NS", "BRITANNIA.NS",
        "CGPOWER.NS", "CANBK.NS", "CHOLAFIN.NS", "CIPLA.NS", "COALINDIA.NS",
        "COFORGE.NS", "COLPAL.NS", "DLF.NS", "DABUR.NS", "DIVISLAB.NS",
        "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS", "EXIDEIND.NS", "GAIL.NS",
        "GODREJCP.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
        "HAVELLS.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "HAL.NS", "HINDUNILVR.NS",
        "ICICIBANK.NS", "ICICIGI.NS", "IDFCFIRSTB.NS", "ITC.NS", "INDIANB.NS",
        "INDHOTEL.NS", "IOC.NS", "IRCTC.NS", "IRFC.NS", "IGL.NS",
        "INDUSTOWER.NS", "INFY.NS", "INDIGO.NS", "JSWENERGY.NS", "JSWSTEEL.NS",
        "JINDALSTEL.NS", "JIOFIN.NS", "KOTAKBANK.NS", "LTIM.NS", "LT.NS",
        "LICI.NS", "LODHA.NS", "M&M.NS", "MARUTI.NS", "MAXHEALTH.NS",
        "MAZDOCK.NS", "NESTLEIND.NS", "NTPC.NS", "OBEROIRLTY.NS", "ONGC.NS",
        "OIL.NS", "PAYTM.NS", "OFSS.NS", "PERSISTENT.NS", "PETRONET.NS",
        "PIDILITIND.NS", "PIIND.NS", "PNB.NS", "POLICYBZR.NS", "POWERGRID.NS",
        "RECLTD.NS", "RELIANCE.NS", "SBICARD.NS", "SBILIFE.NS", "SRF.NS",
        "MOTHERSON.NS", "SHREECEM.NS", "SHRIRAMFIN.NS", "SIEMENS.NS", "SOLARINDS.NS",
        "SONACOMS.NS", "SBIN.NS", "SUNPHARMA.NS", "SUPREMEIND.NS", "TVSMOTOR.NS",
        "TCS.NS", "TATACONSUM.NS", "TMPV.NS", "TMCV.NS", "TATAELXSI.NS",
        "TATAPOWER.NS", "TATASTEEL.NS", "TECHM.NS", "TITAN.NS", "TORNTPHARM.NS",
        "TRENT.NS", "ULTRACEMCO.NS", "UNIONBANK.NS", "UNITDSPR.NS", "VBL.NS",
        "VEDL.NS", "WIPRO.NS", "YESBANK.NS", "ZYDUSLIFE.NS",
    ],
}

LEDGER_FIELDS = [
    "date",
    "action",
    "ticker",
    "shares",
    "price",
    "notional_inr",
    "cost_inr",
    "entry_date",
    "holding_days",
    "realized_pnl_inr",
    "tax_bucket",
    "est_tax_inr",
    "reason",
]


@dataclass
class Lot:
    shares: float
    avg_cost: float
    peak_close: float
    last_close: float
    entry_date: str


def now_ist() -> datetime:
    return datetime.now(IST)


def log(msg: str) -> None:
    print(f"[{now_ist().strftime('%Y-%m-%d %H:%M:%S IST')}] {msg}", flush=True)


def notify_discord(title: str, body: str) -> None:
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return
    payload = {
        "embeds": [
            {
                "title": title[:256],
                "description": body[:4000],
                "color": 0x3498DB,
            }
        ]
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "PositionalPaperBot/1.1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except Exception as exc:
        log(f"Discord warning: {exc}")


def normalize_ohlcv(df: pd.DataFrame, ticker: str) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = {str(x) for x in df.columns.get_level_values(0)}
        lvl1 = {str(x) for x in df.columns.get_level_values(1)}
        if ticker in lvl0:
            sub = df[ticker].copy()
        elif ticker in lvl1:
            sub = df.xs(ticker, axis=1, level=1).copy()
        elif "Close" in lvl0:
            sub = df.droplevel(1, axis=1).copy()
        else:
            sub = df.droplevel(0, axis=1).copy()
    else:
        sub = df.copy()

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in sub.columns for col in required):
        return None

    out = sub[required].copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    idx = pd.to_datetime(out.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(IST).tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.isna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[out["Close"].notna() & (out["Close"] > 0)]
    return out if len(out) >= 30 else None


def download_market_data() -> Tuple[Optional[pd.DataFrame], Dict[str, pd.DataFrame]]:
    end_dt = (now_ist().date() + timedelta(days=1)).strftime("%Y-%m-%d")
    start_dt = (now_ist().date() - timedelta(days=CONFIG["LOOKBACK_CALENDAR_DAYS"])).strftime("%Y-%m-%d")

    bench_raw = yf.download(
        CONFIG["BENCHMARK"],
        start=start_dt,
        end=end_dt,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    bench = normalize_ohlcv(bench_raw, CONFIG["BENCHMARK"])
    if bench is None or len(bench) < CONFIG["SMA_WINDOW"]:
        return None, {}

    universe = list(dict.fromkeys(CONFIG["UNIVERSE"]))
    data: Dict[str, pd.DataFrame] = {}
    batch_size = CONFIG["BATCH_SIZE"]

    for i in range(0, len(universe), batch_size):
        batch = universe[i : i + batch_size]
        try:
            raw = yf.download(
                tickers=batch,
                start=start_dt,
                end=end_dt,
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=False,
            )
            for sym in batch:
                df = normalize_ohlcv(raw, sym)
                if df is not None:
                    data[sym] = df
        except Exception as exc:
            log(f"Batch download warning ({batch[0]}..{batch[-1]}): {exc}")

        missing = [s for s in batch if s not in data]
        for sym in missing:
            try:
                single = yf.download(
                    tickers=sym,
                    start=start_dt,
                    end=end_dt,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                df = normalize_ohlcv(single, sym)
                if df is not None:
                    data[sym] = df
            except Exception:
                pass
            time.sleep(0.25)

        if i + batch_size < len(universe):
            time.sleep(CONFIG["BATCH_PAUSE_SEC"])

    log(f"Downloaded {len(data)}/{len(universe)} NSE tickers + ^NSEI ({len(bench)} bars).")
    return bench, data


def default_state() -> Dict[str, Any]:
    cap = float(CONFIG["INITIAL_CAPITAL"])
    return {
        "starting_capital": cap,
        "cash": cap,
        "last_processed_date": "",
        "last_rebalance_ym": "",
        "cumulative_costs_inr": 0.0,
        "cumulative_cash_yield_inr": 0.0,
        "cumulative_est_tax_inr": 0.0,
        "pending_stop_exits": [],
        "positions": {},
    }


def load_state(path: str) -> Dict[str, Any]:
    base = default_state()
    if not os.path.exists(path):
        return base
    try:
        with open(path, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            base.update(loaded)
    except Exception as exc:
        log(f"WARNING: Could not read {path} ({exc}); starting fresh.")
    return base


def save_state(path: str, state: Dict[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def ensure_ledger(path: str) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        writer.writeheader()


def append_ledger(path: str, row: Dict[str, Any]) -> None:
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        writer.writerow(row)


def apply_split_guard(sym: str, lot: Lot, new_px: float, thresh: float) -> None:
    if lot.last_close > 0 and new_px > 0:
        ratio = new_px / lot.last_close
        if abs(ratio - 1.0) > thresh:
            lot.shares /= ratio
            lot.avg_cost *= ratio
            lot.peak_close *= ratio
            log(f"SPLIT_GUARD {sym} ratio={ratio:.3f}")


def compute_capped_inv_vol_weights(
    vols: Dict[str, float],
    gross_target: float,
    cap: float,
) -> Dict[str, float]:
    """Allocate proportionally to 1 / ann_vol_60d with strict per-stock cap."""
    inv_vols = {
        sym: 1.0 / max(vol, 1e-6)
        for sym, vol in vols.items()
        if np.isfinite(vol) and vol > 0.0
    }
    if not inv_vols or gross_target <= 0.0:
        return {}

    budget = min(gross_target, len(inv_vols) * cap)
    remaining = list(inv_vols.keys())
    weights: Dict[str, float] = {}

    while remaining and budget > 1e-12:
        total_iv = sum(inv_vols[s] for s in remaining)
        if total_iv <= 0.0:
            break
        provisional = {s: budget * (inv_vols[s] / total_iv) for s in remaining}
        over_cap = [s for s, w in provisional.items() if w > cap + 1e-12]
        if not over_cap:
            weights.update(provisional)
            break
        for s in over_cap:
            weights[s] = cap
            budget -= cap
            remaining.remove(s)

    return weights


def rank_universe(
    data: Dict[str, pd.DataFrame],
    signal_date: pd.Timestamp,
) -> Tuple[List[Tuple[str, float, float, float]], Dict[str, int]]:
    """Return sorted list of (sym, mom_score, ann_vol_60d, signal_close) and rank map."""
    thresh = CONFIG["ANOMALY_RETURN_THRESHOLD"]
    mom_lb = CONFIG["MOM_LOOKBACK_DAYS"]
    vol_win = CONFIG["VOL_WINDOW_DAYS"]
    sma_win = CONFIG["SMA_WINDOW"]
    min_adtv = CONFIG["MIN_ADTV_INR"]

    ranked: List[Tuple[str, float, float, float]] = []

    for sym, df in data.items():
        sliced = df.loc[:signal_date]
        if len(sliced) < CONFIG["MIN_HISTORY_DAYS"]:
            continue
        if (signal_date - sliced.index[-1]).days > 7:
            continue

        close = sliced["Close"]
        vol = sliced["Volume"].fillna(0.0).clip(lower=0.0)
        last_close = float(close.iloc[-1])

        sma_200 = close.rolling(sma_win).mean().iloc[-1]
        if pd.isna(sma_200) or last_close < float(sma_200):
            continue

        adtv = (close * vol).rolling(CONFIG["ADTV_WINDOW"], min_periods=CONFIG["ADTV_MIN_PERIODS"]).mean().iloc[-1]
        if pd.isna(adtv) or float(adtv) < min_adtv:
            continue

        ret = close.pct_change()
        if len(ret) <= mom_lb:
            continue
        if pd.notna(ret.iloc[-1]) and abs(float(ret.iloc[-1])) > thresh:
            continue

        clean_ret = ret.where(ret.abs() <= thresh)
        clean_6m = clean_ret.iloc[-mom_lb:].dropna()
        clean_60d = clean_ret.iloc[-vol_win:].dropna()
        if len(clean_6m) < int(mom_lb * 0.8) or len(clean_60d) < int(vol_win * 0.8):
            continue

        mom_ret = float(np.expm1(np.log1p(clean_6m.clip(lower=-0.99)).sum()))
        ann_vol_6m = float(clean_6m.std(ddof=1) * math.sqrt(252.0))
        ann_vol_60d = float(clean_60d.std(ddof=1) * math.sqrt(252.0))
        if ann_vol_6m <= 1e-6 or ann_vol_60d <= 1e-6 or not np.isfinite(mom_ret):
            continue

        score = mom_ret / ann_vol_6m
        if np.isfinite(score) and score > 0.0:
            ranked.append((sym, score, ann_vol_60d, last_close))

    ranked.sort(key=lambda x: x[1], reverse=True)
    ranks = {sym: idx for idx, (sym, _, _, _) in enumerate(ranked, start=1)}
    return ranked, ranks


def record_sale(
    state: Dict[str, Any],
    date_str: str,
    latest_dt: pd.Timestamp,
    action: str,
    sym: str,
    shares_sold: float,
    exec_px: float,
    lot: Lot,
    cost_rate: float,
    reason: str,
) -> float:
    notional = shares_sold * exec_px
    sell_cost = notional * cost_rate
    net_proceeds = notional - sell_cost
    cost_basis = shares_sold * lot.avg_cost
    realized_pnl = net_proceeds - cost_basis

    holding_days = max(0, (latest_dt - pd.Timestamp(lot.entry_date)).days)
    bucket = "LTCG_12.5PCT" if holding_days >= 365 else "STCG_20PCT"
    tax_rate = 0.125 if holding_days >= 365 else 0.20
    est_tax = max(0.0, realized_pnl) * tax_rate

    state["cumulative_costs_inr"] = round(state["cumulative_costs_inr"] + sell_cost, 2)
    state["cumulative_est_tax_inr"] = round(state["cumulative_est_tax_inr"] + est_tax, 2)

    append_ledger(CONFIG["LEDGER_FILE"], {
        "date": date_str,
        "action": action,
        "ticker": sym,
        "shares": round(shares_sold, 4),
        "price": round(exec_px, 2),
        "notional_inr": round(notional, 2),
        "cost_inr": round(sell_cost, 2),
        "entry_date": lot.entry_date,
        "holding_days": holding_days,
        "realized_pnl_inr": round(realized_pnl, 2),
        "tax_bucket": bucket,
        "est_tax_inr": round(est_tax, 2),
        "reason": reason,
    })
    return net_proceeds


def main() -> None:
    ensure_ledger(CONFIG["LEDGER_FILE"])
    state = load_state(CONFIG["STATE_FILE"])
    bench, data = download_market_data()
    if bench is None or not data:
        log("Market data unavailable; exiting cleanly.")
        return

    latest_dt = bench.index[-1]
    latest_str = latest_dt.strftime("%Y-%m-%d")
    if state["last_processed_date"] == latest_str:
        log(f"Already processed {latest_str}; no-op.")
        return

    positions: Dict[str, Lot] = {
        sym: Lot(**lot) for sym, lot in state.get("positions", {}).items()
    }
    cash = float(state["cash"])
    thresh = CONFIG["ANOMALY_RETURN_THRESHOLD"]
    cost_rate = CONFIG["ONE_WAY_COST_PCT"]
    whole_shares = bool(CONFIG["USE_WHOLE_SHARES"])

    # Phase 0: LiquidBeES overnight cash yield (only after initial Day 1 setup)
    if state["last_processed_date"]:
        daily_rf = (1.0 + CONFIG["RISK_FREE_RATE"]) ** (1.0 / 252.0) - 1.0
        cash_yield = cash * daily_rf
        cash += cash_yield
        state["cumulative_cash_yield_inr"] = round(state["cumulative_cash_yield_inr"] + cash_yield, 2)

    # Phase 1: Execute pending trailing stops at today's Open
    pending_stops = list(state.get("pending_stop_exits", []))
    stopped_today = set()
    for sym in pending_stops:
        lot = positions.pop(sym, None)
        df = data.get(sym)
        if lot is None or df is None or latest_dt not in df.index:
            continue
        open_px = float(df.loc[latest_dt, "Open"])
        if open_px <= 0:
            open_px = float(df.loc[latest_dt, "Close"])
        if open_px <= 0:
            continue
        apply_split_guard(sym, lot, open_px, thresh)
        cash += record_sale(
            state, latest_str, latest_dt, "STOP_EXIT", sym,
            lot.shares, open_px, lot, cost_rate, "TRAILING_STOP_OPEN",
        )
        stopped_today.add(sym)
        log(f"STOP_EXIT {sym} @ {open_px:.2f}")

    # Phase 2: Monthly rebalance on first trading day of new month
    current_ym = latest_dt.strftime("%Y-%m")
    if state["last_rebalance_ym"] != current_ym and len(bench) >= 2:
        prev_dates = bench.index[bench.index < latest_dt]
        if len(prev_dates) > 0:
            signal_date = prev_dates[-1]
            bench_slice = bench.loc[:signal_date]
            bench_sma = bench_slice["Close"].rolling(CONFIG["SMA_WINDOW"]).mean().iloc[-1]
            bear_regime = bool(pd.notna(bench_sma) and float(bench_slice["Close"].iloc[-1]) < float(bench_sma))
            regime_scale = CONFIG["BEAR_EQUITY_SCALE"] if bear_regime else 1.0

            ranked, ranks = rank_universe(data, signal_date)
            rank_vol_map = {sym: vol60 for sym, _, vol60, _ in ranked}

            # Mark existing positions to Open before calculating equity
            for sym, lot in positions.items():
                df = data.get(sym)
                if df is not None and latest_dt in df.index:
                    px = float(df.loc[latest_dt, "Open"])
                    if px > 0:
                        apply_split_guard(sym, lot, px, thresh)
                        lot.last_close = px

            est_open_equity = cash + sum(lot.shares * lot.last_close for lot in positions.values())
            max_affordable_px = est_open_equity * CONFIG["MAX_SINGLE_WEIGHT"] * regime_scale

            retained: List[str] = []
            for sym in list(positions.keys()):
                if sym in stopped_today:
                    continue
                df = data.get(sym)
                if df is None:
                    continue
                s_slice = df.loc[:signal_date]
                if len(s_slice) < CONFIG["SMA_WINDOW"]:
                    continue
                s_sma = s_slice["Close"].rolling(CONFIG["SMA_WINDOW"]).mean().iloc[-1]
                r = ranks.get(sym, 999)
                if pd.notna(s_sma) and float(s_slice["Close"].iloc[-1]) >= float(s_sma) and r <= CONFIG["HOLD_RANK_BUFFER"]:
                    retained.append(sym)

            entries: List[str] = []
            for sym, _, _, sig_close in ranked:
                if len(retained) + len(entries) >= CONFIG["TOP_N_ENTRY"]:
                    break
                if sym in retained or sym in stopped_today:
                    continue
                if whole_shares and sig_close > max_affordable_px:
                    log(f"SKIP_UNALLOCATABLE {sym} price={sig_close:.2f} > cap={max_affordable_px:.2f}")
                    continue
                entries.append(sym)

            selected = list(dict.fromkeys(retained + entries))

            # 2a. Sell dropped holdings at Open
            for sym in list(positions.keys()):
                if sym in selected:
                    continue
                lot = positions.pop(sym)
                df = data.get(sym)
                open_px = float(df.loc[latest_dt, "Open"]) if (df is not None and latest_dt in df.index) else lot.last_close
                if open_px <= 0:
                    open_px = lot.last_close
                cash += record_sale(
                    state, latest_str, latest_dt, "REBAL_SELL", sym,
                    lot.shares, open_px, lot, cost_rate, "DROPPED_RANK_OR_SMA",
                )

            open_equity = cash + sum(lot.shares * lot.last_close for lot in positions.values())

            vol_map: Dict[str, float] = {}
            for sym in selected:
                if sym in rank_vol_map:
                    vol_map[sym] = rank_vol_map[sym]
                else:
                    df = data.get(sym)
                    if df is not None:
                        ret = df.loc[:signal_date, "Close"].pct_change()
                        clean_ret = ret.where(ret.abs() <= thresh).iloc[-CONFIG["VOL_WINDOW_DAYS"] :].dropna()
                        ann_vol = float(clean_ret.std(ddof=1) * math.sqrt(252.0)) if len(clean_ret) >= 20 else 0.25
                        vol_map[sym] = max(ann_vol, 1e-6)

            base_weights = compute_capped_inv_vol_weights(vol_map, 1.0, CONFIG["MAX_SINGLE_WEIGHT"])
            weights = {sym: w * regime_scale for sym, w in base_weights.items()}

            # 2b. Pass 1: Trim overweight holdings first so freed cash funds new buys
            for sym, w in weights.items():
                lot = positions.get(sym)
                if lot is None:
                    continue
                df = data.get(sym)
                if df is None or latest_dt not in df.index:
                    continue
                open_px = float(df.loc[latest_dt, "Open"])
                if open_px <= 0:
                    continue
                target_val = open_equity * w
                cur_val = lot.shares * open_px
                excess_val = cur_val - target_val
                if excess_val <= 1e-6:
                    continue
                sell_shares = math.floor(excess_val / open_px) if whole_shares else (excess_val / open_px)
                sell_shares = min(lot.shares, float(sell_shares))
                if sell_shares <= 1e-6:
                    continue
                cash += record_sale(
                    state, latest_str, latest_dt, "REBAL_TRIM", sym,
                    sell_shares, open_px, lot, cost_rate, "WEIGHT_CAP_TRIM",
                )
                lot.shares -= sell_shares
                if lot.shares <= 1e-6:
                    positions.pop(sym, None)

            # 2c. Pass 2: Buy new entries and top up underweight holdings
            for sym, w in weights.items():
                df = data.get(sym)
                if df is None or latest_dt not in df.index:
                    continue
                open_px = float(df.loc[latest_dt, "Open"])
                if open_px <= 0:
                    continue
                if sym not in positions and signal_date in df.index:
                    prev_close = float(df.loc[signal_date, "Close"])
                    if prev_close > 0:
                        gap = (open_px - prev_close) / prev_close
                        if abs(gap) > thresh:
                            log(f"SKIP_GAP_ENTRY {sym} gap={gap*100:+.1f}%")
                            continue

                target_val = open_equity * w
                lot = positions.get(sym)
                cur_val = (lot.shares * open_px) if lot else 0.0
                desired_buy = max(0.0, target_val - cur_val)
                max_buy = cash / (1.0 + cost_rate)
                buy_val = min(desired_buy, max_buy)

                buy_shares = float(math.floor(buy_val / open_px)) if whole_shares else (buy_val / open_px)
                if buy_shares <= 1e-6:
                    continue

                actual_notional = buy_shares * open_px
                buy_cost = actual_notional * cost_rate
                if cash < actual_notional + buy_cost:
                    continue

                cash -= actual_notional + buy_cost
                state["cumulative_costs_inr"] = round(state["cumulative_costs_inr"] + buy_cost, 2)
                eff_buy_px = open_px * (1.0 + cost_rate)

                if lot is None:
                    positions[sym] = Lot(
                        shares=buy_shares,
                        avg_cost=eff_buy_px,
                        peak_close=open_px,
                        last_close=open_px,
                        entry_date=latest_str,
                    )
                else:
                    new_shares = lot.shares + buy_shares
                    lot.avg_cost = ((lot.shares * lot.avg_cost) + (buy_shares * eff_buy_px)) / new_shares
                    lot.shares = new_shares
                    lot.last_close = open_px

                append_ledger(CONFIG["LEDGER_FILE"], {
                    "date": latest_str,
                    "action": "BUY_REBAL",
                    "ticker": sym,
                    "shares": round(buy_shares, 4),
                    "price": round(open_px, 2),
                    "notional_inr": round(actual_notional, 2),
                    "cost_inr": round(buy_cost, 2),
                    "entry_date": latest_str,
                    "holding_days": 0,
                    "realized_pnl_inr": 0.0,
                    "tax_bucket": "",
                    "est_tax_inr": 0.0,
                    "reason": "BEAR_50PCT" if bear_regime else "RANK_TARGET",
                })

            state["last_rebalance_ym"] = current_ym
            log(f"Rebalanced {current_ym} | Bear={bear_regime} | Holdings={len(positions)}")

    # Phase 3: Close mark-to-market, split guard, and trailing stop queue
    next_pending_stops: List[str] = []
    equity = cash
    table_rows = []

    for sym, lot in positions.items():
        df = data.get(sym)
        if df is None or latest_dt not in df.index:
            equity += lot.shares * lot.last_close
            continue
        close_px = float(df.loc[latest_dt, "Close"])
        apply_split_guard(sym, lot, close_px, thresh)
        lot.last_close = close_px
        lot.peak_close = max(lot.peak_close, close_px)
        val = lot.shares * close_px
        equity += val
        dd_from_peak = (close_px / lot.peak_close - 1.0) * 100.0
        if close_px <= lot.peak_close * (1.0 - CONFIG["TRAILING_STOP_PCT"]):
            next_pending_stops.append(sym)
        table_rows.append([
            sym,
            int(lot.shares) if whole_shares else round(lot.shares, 2),
            round(close_px, 2),
            round(val, 0),
            f"{dd_from_peak:+.1f}%",
        ])

    state["cash"] = round(cash, 2)
    state["last_processed_date"] = latest_str
    state["pending_stop_exits"] = next_pending_stops
    state["positions"] = {
        sym: {
            "shares": lot.shares,
            "avg_cost": lot.avg_cost,
            "peak_close": lot.peak_close,
            "last_close": lot.last_close,
            "entry_date": lot.entry_date,
        }
        for sym, lot in positions.items()
    }
    save_state(CONFIG["STATE_FILE"], state)

    roi = (equity / state["starting_capital"] - 1.0) * 100.0
    summary = (
        f"Date: {latest_str} | Equity: INR {equity:,.2f} ({roi:+.2f}%) | "
        f"Cash: INR {cash:,.2f} | Positions: {len(positions)} | "
        f"Queued Stops: {len(next_pending_stops)}"
    )
    print("\n" + tabulate(table_rows, headers=["Ticker", "Shares", "Close", "Value(INR)", "FromPeak"], tablefmt="psql"))
    log(summary)
    notify_discord(f"Positional Paper Bot — {latest_str}", summary)


if __name__ == "__main__":
    main()
