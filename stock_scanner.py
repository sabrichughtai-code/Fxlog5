from concurrent.futures import ThreadPoolExecutor
import re
import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from indicators_lib import add_all_indicators, detect_elliott_wave
from psx_ahl_charges_calculator import AHLFeeConfig, calculate_breakeven_price

PKT = pytz.timezone("Asia/Karachi")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_FUND_CACHE = {}


def _fetch_psx_company_snapshot(symbol):
    sym = symbol.upper().strip()
    try:
        res = requests.get(f"https://dps.psx.com.pk/company/{sym}", headers=HEADERS, timeout=3.5)
        soup = BeautifulSoup(res.text, "lxml")

        curr = 0.0
        q_close = soup.select_one(".quote__close")
        if q_close:
            m = re.search(r"([\d,]+\.\d+)", q_close.get_text())
            if m:
                curr = float(m.group(1).replace(",", ""))

        stats = {}
        for item in soup.select(".stats_item"):
            lbl = item.select_one(".stats_label")
            val = item.select_one(".stats_value")
            if lbl and val:
                stats[lbl.get_text(" ", strip=True).upper()] = val.get_text(" ", strip=True)

        def _num(key, default=0.0):
            for k, v in stats.items():
                if key in k:
                    m = re.search(r"([+-]?[\d,]+\.?\d*)", v)
                    if m:
                        return float(m.group(1).replace(",", ""))
            return default

        ldcp = _num("LDCP", curr)
        opn = _num("OPEN", curr)
        vol = _num("VOLUME", 0.0)
        pe = _num("P/E", 0.0)
        eps = _num("EPS", 0.0)
        ff = "N/A"
        for k, v in stats.items():
            if "FREE FLOAT" in k:
                ff = v
                break

        high, low = max(opn, curr), min(opn, curr)
        for k, v in stats.items():
            if "DAY RANGE" in k:
                nums = re.findall(r"([\d,]+\.\d+)", v)
                if len(nums) >= 2:
                    low, high = float(nums[0].replace(",", "")), float(nums[1].replace(",", ""))

        if pe == 0.0 and eps > 0 and curr > 0:
            pe = round(curr / eps, 2)

        score = (
            50
            + (25 if eps > 0 else (-25 if eps < 0 else 0))
            + (20 if 0 < pe <= 12 else (-15 if pe > 25 or pe < 0 else 0))
        )
        tag = "🟢 Strong Fundamental" if score >= 70 else ("🔴 Weak Fundamental" if score < 45 else "🟡 Average")
        fund_info = {"PE": round(pe, 2), "EPS": round(eps, 2), "Free_Float": ff, "Fund_Score": score, "Fund_Tag": tag}
        _FUND_CACHE[sym] = fund_info

        quote_info = None
        if curr > 0:
            quote_info = {
                "CURRENT": round(curr, 2), "LDCP": round(ldcp, 2), "OPEN": round(opn, 2),
                "HIGH": round(high, 2), "LOW": round(low, 2), "VOLUME": vol,
            }
        return quote_info, fund_info
    except Exception:
        return None, _FUND_CACHE.get(sym, {"PE": 0.0, "EPS": 0.0, "Free_Float": "N/A", "Fund_Score": 55, "Fund_Tag": "🟡 Average"})


def fetch_stock_history_fast(symbol):
    sym = symbol.upper().strip()
    try:
        r = requests.get(f"https://dps.psx.com.pk/timeseries/eod/{sym}", headers=HEADERS, timeout=3.0).json()
        raw = r.get("data", [])
        if len(raw) >= 25:
            rows = []
            for item in raw[:260]:
                ts = pd.to_datetime(item[0], unit="s").tz_localize(None)
                c = float(item[1])
                v = float(item[2])
                o = float(item[3]) if len(item) > 3 and item[3] else c
                h = float(item[4]) if len(item) > 4 and item[4] else max(o, c)
                l = float(item[5]) if len(item) > 5 and item[5] else min(o, c)
                rows.append([ts, o, h, l, c, v])
            return pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"]).sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    except Exception:
        pass

    try:
        hist = yf.Ticker(f"{sym}.KA").history(period="1y")
        if not hist.empty and len(hist) >= 25:
            df_yf = hist.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
            df_yf["Date"] = pd.to_datetime(df_yf["Date"]).dt.tz_localize(None)
            return df_yf.dropna().sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame()


def _sync_latest_bar(df, live_q):
    if live_q is None or live_q.get("CURRENT", 0) <= 0:
        return df
    curr = float(live_q["CURRENT"])
    opn = float(live_q.get("OPEN", curr) or curr)
    high = float(live_q.get("HIGH", max(opn, curr)) or max(opn, curr))
    low = float(live_q.get("LOW", min(opn, curr)) or min(opn, curr))
    vol = float(live_q.get("VOLUME", 0) or 0)

    now_pk = pd.Timestamp.now(tz=PKT)
    session_dt = now_pk.normalize().tz_localize(None)
    if now_pk.weekday() == 5:
        session_dt -= pd.Timedelta(days=1)
    elif now_pk.weekday() == 6:
        session_dt -= pd.Timedelta(days=2)
    elif now_pk.hour < 9:
        session_dt -= pd.Timedelta(days=3 if now_pk.weekday() == 0 else 1)

    last_dt = pd.to_datetime(df["Date"].iloc[-1]).normalize()
    bar_dt = max(last_dt, session_dt)
    new_bar = pd.DataFrame(
        [[bar_dt, opn, max(high, opn, curr), min(low, opn, curr), curr, vol]],
        columns=["Date", "Open", "High", "Low", "Close", "Volume"],
    )
    if last_dt == bar_dt:
        df = df.iloc[:-1].copy()
    return pd.concat([df, new_bar], ignore_index=True)


def analyze_single_stock(symbol, cfg, mw_df=None, fast_scan=False):
    sym = symbol.upper().strip()
    df = fetch_stock_history_fast(sym)
    if df.empty or len(df) < 25:
        return None

    live_q = None
    if mw_df is not None and not mw_df.empty:
        m = mw_df[mw_df["SYMBOL"].str.upper() == sym]
        if not m.empty:
            r = m.iloc[0]
            if float(r.get("CURRENT", 0) or 0) > 0:
                live_q = {
                    "CURRENT": float(r.get("CURRENT", 0)),
                    "LDCP": float(r.get("LDCP", 0)),
                    "OPEN": float(r.get("OPEN", 0)),
                    "HIGH": float(r.get("HIGH", 0)),
                    "LOW": float(r.get("LOW", 0)),
                    "VOLUME": float(r.get("VOLUME", 0)),
                }

    if fast_scan and sym in _FUND_CACHE and live_q is not None:
        fund = _FUND_CACHE[sym]
    else:
        snap_q, fund = _fetch_psx_company_snapshot(sym)
        if snap_q is not None:
            live_q = snap_q

    df = _sync_latest_bar(df, live_q)
    df = add_all_indicators(df)
    last, prev = df.iloc[-1], df.iloc[-2]
    price = round(float(last["Close"]), 2)
    as_of_date = pd.to_datetime(last["Date"]).strftime("%Y-%m-%d")

    ldcp = float(live_q["LDCP"]) if (live_q and live_q.get("LDCP", 0) > 0) else float(prev["Close"])
    live_chg_pct = round(((price - ldcp) / ldcp) * 100, 2) if ldcp > 0 else 0.0

    cap_step = max(1.0, round(ldcp * 0.10, 2))
    upper_lock = round(ldcp + cap_step, 2)
    lower_lock = round(max(0.01, ldcp - cap_step), 2)

    sub_poc = df.tail(90)
    hist, edges = np.histogram(sub_poc["Close"], bins=20, weights=sub_poc["Volume"])
    poc = round(float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2), 2)

    wave = detect_elliott_wave(df)

    tech_score = 45
    reasons = []
    if last["ADX"] >= 18:
        tech_score += 12
        reasons.append(f"ADX {last['ADX']:.1f}")
    if price > last["EMA_21"]:
        tech_score += 15
        reasons.append("Above 21 EMA")
    if 42 <= last["RSI"] <= 70:
        tech_score += 12
        reasons.append(f"RSI {last['RSI']:.1f}")
    if last["MACD"] > last["MACD_Signal"]:
        tech_score += 10
        reasons.append("MACD Bullish")
    if last["CMF"] > 0:
        tech_score += 6
        reasons.append("CMF Positive")
    if live_chg_pct >= 1.5:
        tech_score += 8
        reasons.append(f"Gain +{live_chg_pct}%")

    total_score = int(min(100, max(0, tech_score * 0.60 + fund["Fund_Score"] * 0.40)))
    atr = max(0.05, float(last["ATR"]))

    ahl_cfg = AHLFeeConfig()
    be_intra = calculate_breakeven_price(1000, price, is_intraday=True, config=ahl_cfg)
    be_swing = calculate_breakeven_price(1000, price, is_intraday=False, config=ahl_cfg)

    sl = round(max(lower_lock, price - 1.2 * atr), 2)
    tp1 = round(min(upper_lock, max(be_swing * 1.005, price + 1.6 * atr)), 2)
    tp2 = round(min(upper_lock, max(tp1 * 1.01, price + 2.8 * atr)), 2)

    return {
        "Symbol": sym,
        "Date": as_of_date,
        "Price": price,
        "Chg_%": live_chg_pct,
        "Score": total_score,
        "Fund_Score": fund["Fund_Score"],
        "Fund_Tag": fund["Fund_Tag"],
        "PE": fund["PE"],
        "EPS": fund["EPS"],
        "Free_Float": fund["Free_Float"],
        "Elliott_Stage": wave["stage"],
        "Elliott_Target": wave["target"],
        "Elliott_Invalid": wave["invalidation"],
        "ADX": round(float(last["ADX"]), 1),
        "RSI": round(float(last["RSI"]), 1),
        "POC": poc,
        "Entry_Zone": f"{round(max(lower_lock, price - 0.25 * atr), 2)} - {price}",
        "Stop_Loss": sl,
        "TP1": tp1,
        "TP2": tp2,
        "BE_Intraday": be_intra,
        "BE_Swing": be_swing,
        "Locks": f"{lower_lock} / {upper_lock}",
        "Why": " | ".join(reasons) if reasons else "Consolidation",
        "df": df,
    }


def scan_all_buckets(mw_df, cfg):
    backup_universe = sorted(
        {s for syms in cfg.get("sectors", {}).values() for s in syms}
        | {"KEL", "WTL", "CNERGY", "BOP", "PRL", "PACE", "KOSM", "TELE"}
    )
    if mw_df is not None and not mw_df.empty and len(mw_df) > 15:
        active = mw_df.sort_values("VOLUME", ascending=False)["SYMBOL"].head(26).tolist()
        universe = list(dict.fromkeys(active + backup_universe))[:32]
    else:
        universe = backup_universe[:32]

    results = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        for r in ex.map(lambda s: analyze_single_stock(s, cfg, mw_df=mw_df, fast_scan=True), universe):
            if r:
                results.append({k: v for k, v in r.items() if k != "df"})

    if not results:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(results)
    p_max = cfg.get("filters", {}).get("penny_max_price", 20.0)

    intraday_df = df[df["Price"] > p_max].sort_values(["Score", "Chg_%", "Fund_Score"], ascending=False).head(12)
    swing_df = df.sort_values(["Fund_Score", "Score"], ascending=False).head(12)
    scalp_df = df[df["Price"] <= p_max].sort_values(["Fund_Score", "Chg_%", "Score"], ascending=False).head(12)
    return intraday_df, swing_df, scalp_df
