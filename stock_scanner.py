from concurrent.futures import ThreadPoolExecutor
import re
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from indicators_lib import add_all_indicators, detect_elliott_wave
from psx_ahl_charges_calculator import AHLFeeConfig, calculate_breakeven_price

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_FUND_CACHE = {}

def fetch_stock_history_multisource(symbol):
    sym = symbol.upper().strip()
    # Source 1: PSX Data Portal EOD
    try:
        r = requests.get(f"https://dps.psx.com.pk/timeseries/eod/{sym}", headers=HEADERS, timeout=7).json()
        raw = r.get("data", [])
        if len(raw) >= 25:
            rows = []
            for item in raw:
                ts = pd.to_datetime(item[0], unit="s")
                c = float(item[1])
                v = float(item[2])
                o = float(item[3]) if len(item) > 3 and item[3] else c
                h = float(item[4]) if len(item) > 4 and item[4] else max(o, c)
                l = float(item[5]) if len(item) > 5 and item[5] else min(o, c)
                rows.append([ts, o, h, l, c, v])
            df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
            return df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    except Exception:
        pass

    # Source 2: Yahoo Finance (.KA) Fallback
    try:
        hist = yf.Ticker(f"{sym}.KA").history(period="1y")
        if not hist.empty and len(hist) >= 25:
            df = hist.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
            df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
            return df.dropna().reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame()

def fetch_fundamentals(symbol):
    sym = symbol.upper().strip()
    if sym in _FUND_CACHE:
        return _FUND_CACHE[sym]
    info = {"PE": 0.0, "EPS": 0.0, "Free_Float": "N/A", "Fund_Score": 55, "Fund_Tag": "🟡 Average"}
    try:
        r = requests.get(f"https://dps.psx.com.pk/company/{sym}", headers=HEADERS, timeout=7)
        text = BeautifulSoup(r.text, "lxml").get_text(" ", strip=True)
        pe_m = re.search(r"P/E Ratio\s*[:\-]?\s*([+-]?\d+\.\d+)", text, re.I)
        eps_m = re.search(r"EPS\s*[:\-]?\s*([+-]?\d+\.\d+)", text, re.I)
        ff_m = re.search(r"Free Float\s*[:\-]?\s*([\d,\.]+%?)", text, re.I)
        pe = float(pe_m.group(1)) if pe_m else 0.0
        eps = float(eps_m.group(1)) if eps_m else 0.0
        ff = ff_m.group(1) if ff_m else "N/A"
        score = 50 + (25 if eps > 0 else (-25 if eps < 0 else 0)) + (20 if 0 < pe <= 12 else (-15 if pe > 25 or pe < 0 else 0))
        tag = "🟢 Strong Fundamental" if score >= 70 else ("🔴 Weak Fundamental" if score < 45 else "🟡 Average")
        info = {"PE": pe, "EPS": eps, "Free_Float": ff, "Fund_Score": score, "Fund_Tag": tag}
    except Exception:
        pass
    _FUND_CACHE[sym] = info
    return info

def analyze_single_stock(symbol, cfg):
    df = fetch_stock_history_multisource(symbol)
    if df.empty or len(df) < 25:
        return None
    df = add_all_indicators(df)
    last, prev = df.iloc[-1], df.iloc[-2]
    price = round(float(last["Close"]), 2)
    ldcp = float(prev["Close"])
    cap_step = max(1.0, round(ldcp * 0.10, 2))
    upper_lock = round(ldcp + cap_step, 2)
    lower_lock = round(max(0.01, ldcp - cap_step), 2)

    sub_poc = df.tail(90)
    hist, edges = np.histogram(sub_poc["Close"], bins=20, weights=sub_poc["Volume"])
    poc = round(float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2), 2)

    wave = detect_elliott_wave(df)
    fund = fetch_fundamentals(symbol)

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

    total_score = int(min(100, max(0, tech_score * 0.60 + fund["Fund_Score"] * 0.40)))
    atr = max(0.05, float(last["ATR"]))
    ahl_cfg = AHLFeeConfig()
    be_intra = calculate_breakeven_price(1000, price, is_intraday=True, config=ahl_cfg)
    be_swing = calculate_breakeven_price(1000, price, is_intraday=False, config=ahl_cfg)

    sl = round(max(lower_lock, price - 1.2 * atr), 2)
    tp1 = round(min(upper_lock, max(be_swing * 1.005, price + 1.6 * atr)), 2)
    tp2 = round(min(upper_lock, max(tp1 * 1.01, price + 2.8 * atr)), 2)

    return {
        "Symbol": symbol.upper(),
        "Price": price,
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
    backup_universe = sorted({s for syms in cfg["sectors"].values() for s in syms} | {"KEL", "WTL", "CNERGY", "BOP", "PRL", "PACE", "KOSM", "TELE"})
    if not mw_df.empty and len(mw_df) > 15:
        active = mw_df.sort_values("VOLUME", ascending=False)["SYMBOL"].head(35).tolist()
        universe = list(dict.fromkeys(active + backup_universe))[:45]
    else:
        universe = backup_universe

    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(lambda s: analyze_single_stock(s, cfg), universe):
            if r:
                results.append({k: v for k, v in r.items() if k != "df"})

    if not results:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame(results)
    p_max = cfg["filters"]["penny_max_price"]

    intraday_df = df[df["Price"] > p_max].sort_values(["Score", "Fund_Score"], ascending=False).head(12)
    swing_df = df.sort_values(["Fund_Score", "Score"], ascending=False).head(12)
    scalp_df = df[df["Price"] <= p_max].sort_values(["Fund_Score", "Score"], ascending=False).head(12)
    return intraday_df, swing_df, scalp_df
