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
            headers={"Content-Type": "application/json", "User-Agent": "PositionalPaperBot/1.0"},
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
        lvl0 = set(str(x) for x in df.columns.get_level_values(0))
        lvl1 = set(str(x) for x in df.columns.get_level_values(1))
        if ticker in lvl0:
            sub = df[ticker].copy()
        elif ticker in lvl1:
            sub = df.xs(ticker, axis=1, level=1).copy()
        else:
            sub = df.droplevel(1, axis=1).copy()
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


def compute_capped_inv_vol_weights(scores: List[Tuple[str, float]], cap: float) -> Dict[str, float]:
    if not scores:
        return {}
    inv_vols = {sym: max(vol, 1e-6) for sym, vol in scores}
    remaining = list(inv_vols.keys())
    weights: Dict[str, float] = {}
    budget = 1.0

    while remaining and budget > 1e-9:
        total_iv = sum(inv_vols[s] for s in remaining)
        if total_iv <= 0:
            break
        capped_any = False
        next_rem = []
        for s in remaining:
            w = budget * (inv_vols[s] / total_iv)
            if w > cap:
                weights[s] = cap
                budget -= cap
                capped_any = True
            else:
                next_rem.append(s)
        if not capped_any:
            for s in remaining:
                weights[s] = budget * (inv_vols[s] / total_iv)
            break
        remaining = next_rem
    return weights


def rank_universe(
    data: Dict[str, pd.DataFrame],
    signal_date: pd.Timestamp,
) -> Tuple[List[Tuple[str, float, float]], Dict[str, float]]:
    thresh = CONFIG["ANOMALY_RETURN_THRESHOLD"]
    mom_lb = CONFIG["MOM_LOOKBACK_DAYS"]
    vol_win = CONFIG["VOL_WINDOW_DAYS"]
    sma_win = CONFIG["SMA_WINDOW"]
    min_adtv = CONFIG["MIN_ADTV_INR"]

    ranked: List[Tuple[str, float, float]] = []
    ranks: Dict[str, float] = {}

    for sym, df in data.items():
        sliced = df.loc[:signal_date]
        if len(sliced) < CONFIG["MIN_HISTORY_DAYS"]:
            continue
        if (signal_date - sliced.index[-1]).days > 7:
            continue

        close = sliced["Close"]
        vol = sliced["Volume"]
        sma_200 = close.rolling(sma_win).mean().iloc[-1]
        if pd.isna(sma_200) or close.iloc[-1] < sma_200:
            continue

        adtv = (close * vol).rolling(CONFIG["ADTV_WINDOW"], min_periods=CONFIG["ADTV_MIN_PERIODS"]).mean().iloc[-1]
        if pd.isna(adtv) or adtv < min_adtv:
            continue

        ret = close.pct_change()
        clean_ret = ret.where(ret.abs() <= thresh)
        if len(close) <= mom_lb:
            continue

        mom_ret = np.expm1(np.log1p(clean_ret.iloc[-mom_lb:]).sum())
        vol_slice = clean_ret.iloc[-vol_win:].dropna()
        if len(vol_slice) < 20:
            continue

        ann_vol = float(vol_slice.std(ddof=1) * math.sqrt(252.0))
        if ann_vol <= 1e-6 or pd.isna(mom_ret):
            continue

        score = float(mom_ret / ann_vol)
        if score > 0:
            ranked.append((sym, score, ann_vol))

    ranked.sort(key=lambda x: x[1], reverse=True)
    for idx, (sym, _, _) in enumerate(ranked, start=1):
        ranks[sym] = float(idx)
    return ranked, ranks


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

    # Phase 0: LiquidBeES overnight cash yield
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
            continue
        notional = lot.shares * open_px
        cost = notional * cost_rate
        cash += notional - cost
        state["cumulative_costs_inr"] = round(state["cumulative_costs_inr"] + cost, 2)
        pnl = (open_px - lot.avg_cost) * lot.shares - cost
        holding_days = max(1, (latest_dt - pd.Timestamp(lot.entry_date)).days)
        bucket = "LTCG_12.5PCT" if holding_days >= 365 else "STCG_20PCT"
        tax_rate = 0.125 if holding_days >= 365 else 0.20
        est_tax = max(0.0, pnl) * tax_rate
        state["cumulative_est_tax_inr"] = round(state["cumulative_est_tax_inr"] + est_tax, 2)
        stopped_today.add(sym)
        append_ledger(CONFIG["LEDGER_FILE"], {
            "date": latest_str,
            "action": "STOP_EXIT",
            "ticker": sym,
            "shares": round(lot.shares, 4),
            "price": round(open_px, 2),
            "notional_inr": round(notional, 2),
            "cost_inr": round(cost, 2),
            "entry_date": lot.entry_date,
            "holding_days": holding_days,
            "realized_pnl_inr": round(pnl, 2),
            "tax_bucket": bucket,
            "est_tax_inr": round(est_tax, 2),
            "reason": "TRAILING_STOP_OPEN",
        })
        log(f"STOP_EXIT {sym} @ {open_px:.2f} | PnL INR {pnl:+.2f}")

    # Phase 2: Monthly rebalance on first trading day of new month
    current_ym = latest_dt.strftime("%Y-%m")
    if state["last_rebalance_ym"] != current_ym and len(bench) >= 2:
        prev_dates = bench.index[bench.index < latest_dt]
        if len(prev_dates) > 0:
            signal_date = prev_dates[-1]
            bench_slice = bench.loc[:signal_date]
            bench_sma = bench_slice["Close"].rolling(CONFIG["SMA_WINDOW"]).mean().iloc[-1]
            bear_regime = bool(pd.notna(bench_sma) and bench_slice["Close"].iloc[-1] < bench_sma)

            ranked, ranks = rank_universe(data, signal_date)
            rank_map = {sym: (score, vol) for sym, score, vol in ranked}

            retained: List[str] = []
            for sym in list(positions.keys()):
                if sym in stopped_today:
                    continue
                df = data.get(sym)
                if df is None or signal_date not in df.index:
                    continue
                s_slice = df.loc[:signal_date]
                s_sma = s_slice["Close"].rolling(CONFIG["SMA_WINDOW"]).mean().iloc[-1]
                r = ranks.get(sym, 999.0)
                if pd.notna(s_sma) and s_slice["Close"].iloc[-1] >= s_sma and r <= CONFIG["HOLD_RANK_BUFFER"]:
                    retained.append(sym)

            entries = [sym for sym, _, _ in ranked if sym not in retained and sym not in stopped_today][: CONFIG["TOP_N_ENTRY"]]
            selected = list(dict.fromkeys(retained + entries))

            # Sell dropped holdings at Open
            for sym in list(positions.keys()):
                if sym in selected:
                    continue
                lot = positions.pop(sym)
                df = data.get(sym)
                if df is None or latest_dt not in df.index:
                    continue
                open_px = float(df.loc[latest_dt, "Open"])
                if open_px <= 0:
                    continue
                notional = lot.shares * open_px
                cost = notional * cost_rate
                cash += notional - cost
                state["cumulative_costs_inr"] = round(state["cumulative_costs_inr"] + cost, 2)
                pnl = (open_px - lot.avg_cost) * lot.shares - cost
                holding_days = max(1, (latest_dt - pd.Timestamp(lot.entry_date)).days)
                bucket = "LTCG_12.5PCT" if holding_days >= 365 else "STCG_20PCT"
                tax_rate = 0.125 if holding_days >= 365 else 0.20
                est_tax = max(0.0, pnl) * tax_rate
                state["cumulative_est_tax_inr"] = round(state["cumulative_est_tax_inr"] + est_tax, 2)
                append_ledger(CONFIG["LEDGER_FILE"], {
                    "date": latest_str,
                    "action": "REBAL_SELL",
                    "ticker": sym,
                    "shares": round(lot.shares, 4),
                    "price": round(open_px, 2),
                    "notional_inr": round(notional, 2),
                    "cost_inr": round(cost, 2),
                    "entry_date": lot.entry_date,
                    "holding_days": holding_days,
                    "realized_pnl_inr": round(pnl, 2),
                    "tax_bucket": bucket,
                    "est_tax_inr": round(est_tax, 2),
                    "reason": "DROPPED_RANK_OR_SMA",
                })

            # Compute target weights & equity at Open
            open_equity = cash
            for sym, lot in positions.items():
                df = data.get(sym)
                px = float(df.loc[latest_dt, "Open"]) if (df is not None and latest_dt in df.index) else lot.last_close
                open_equity += lot.shares * px

            vol_pairs: List[Tuple[str, float]] = []
            for sym in selected:
                if sym in rank_map:
                    vol_pairs.append((sym, rank_map[sym][1]))
                else:
                    df = data.get(sym)
                    if df is not None:
                        ret = df.loc[:signal_date, "Close"].pct_change()
                        clean_ret = ret.where(ret.abs() <= thresh).iloc[-CONFIG["VOL_WINDOW_DAYS"] :].dropna()
                        ann_vol = float(clean_ret.std(ddof=1) * math.sqrt(252.0)) if len(clean_ret) >= 20 else 0.25
                        vol_pairs.append((sym, max(ann_vol, 1e-6)))

            weights = compute_capped_inv_vol_weights(vol_pairs, CONFIG["MAX_SINGLE_WEIGHT"])
            regime_scale = CONFIG["BEAR_EQUITY_SCALE"] if bear_regime else 1.0

            # Trim overweight, buy new / top-up underweight
            for sym, w in weights.items():
                df = data.get(sym)
                if df is None or latest_dt not in df.index:
                    continue
                open_px = float(df.loc[latest_dt, "Open"])
                prev_close = float(df.loc[signal_date, "Close"]) if signal_date in df.index else open_px
                if open_px <= 0 or prev_close <= 0:
                    continue
                gap = (open_px - prev_close) / prev_close
                if sym not in positions and abs(gap) > thresh:
                    log(f"SKIP_GAP_ENTRY {sym} gap={gap*100:+.1f}%")
                    continue

                target_val = open_equity * w * regime_scale
                lot = positions.get(sym)
                cur_val = (lot.shares * open_px) if lot else 0.0
                diff = target_val - cur_val

                if diff < 0 and lot is not None:
                    sell_shares = min(lot.shares, abs(diff) / open_px)
                    notional = sell_shares * open_px
                    cost = notional * cost_rate
                    cash += notional - cost
                    state["cumulative_costs_inr"] = round(state["cumulative_costs_inr"] + cost, 2)
                    lot.shares -= sell_shares
                    if lot.shares <= 1e-6:
                        positions.pop(sym, None)
                elif diff > 0:
                    cost = diff * cost_rate
                    if cash >= diff + cost:
                        buy_shares = diff / open_px
                        cash -= diff + cost
                        state["cumulative_costs_inr"] = round(state["cumulative_costs_inr"] + cost, 2)
                        if lot is None:
                            positions[sym] = Lot(
                                shares=buy_shares,
                                avg_cost=open_px,
                                peak_close=open_px,
                                last_close=open_px,
                                entry_date=latest_str,
                            )
                        else:
                            new_shares = lot.shares + buy_shares
                            lot.avg_cost = ((lot.shares * lot.avg_cost) + (buy_shares * open_px)) / new_shares
                            lot.shares = new_shares
                        append_ledger(CONFIG["LEDGER_FILE"], {
                            "date": latest_str,
                            "action": "BUY_REBAL",
                            "ticker": sym,
                            "shares": round(buy_shares, 4),
                            "price": round(open_px, 2),
                            "notional_inr": round(diff, 2),
                            "cost_inr": round(cost, 2),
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
        if lot.last_close > 0:
            ratio = close_px / lot.last_close
            if abs(ratio - 1.0) > thresh:
                lot.shares /= ratio
                lot.avg_cost *= ratio
                lot.peak_close *= ratio
                log(f"SPLIT_GUARD {sym} ratio={ratio:.3f}")
        lot.last_close = close_px
        lot.peak_close = max(lot.peak_close, close_px)
        val = lot.shares * close_px
        equity += val
        dd_from_peak = (close_px / lot.peak_close - 1.0) * 100.0
        if close_px <= lot.peak_close * (1.0 - CONFIG["TRAILING_STOP_PCT"]):
            next_pending_stops.append(sym)
        table_rows.append([sym, round(lot.shares, 2), round(close_px, 2), round(val, 0), f"{dd_from_peak:+.1f}%"])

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
