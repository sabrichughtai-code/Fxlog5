from concurrent.futures import ThreadPoolExecutor
import re
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from indicators_lib import add_all_indicators, detect_elliott_wave
from psx_ahl_charges_calculator import AHLFeeConfig, calculate_breakeven_price

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_FUND_CACHE = {}


def _fetch_direct_psx_company_quote(sym):
    """براہِ راست dps.psx.com.pk/company/{sym} صفحے سے تازہ ترین قیمت اور فنڈامینٹلز نکالتا ہے"""
    quote = None
    fund = {"PE": 0.0, "EPS": 0.0, "Free_Float": "N/A", "Fund_Score": 55, "Fund_Tag": "🟡 Average"}
    try:
        r = requests.get(f"https://dps.psx.com.pk/company/{sym}", headers=HEADERS, timeout=5)
        text = BeautifulSoup(r.text, "lxml").get_text(" ", strip=True)

        # Latest quote e.g. "8.61 -0.18 (-2.05%)"
        m = re.search(r"\b(\d+\.\d{2})\s+([+-]?\d+\.\d{2})\s+\(([+-]?\d+\.\d{2})%\)", text)
        if m:
            curr = float(m.group(1))
            chg_val = float(m.group(2))
            chg_pct = float(m.group(3))
            ldcp = round(curr - chg_val, 2)
            vol_m = re.search(r"Volume\s+([\d,]+)", text, re.I)
            vol = float(vol_m.group(1).replace(",", "")) if vol_m else 0.0
            day_m = re.search(r"DAY RANGE\s+(\d+\.\d+)\s*[—\-]\s*(\d+\.\d+)", text, re.I)
            low = float(day_m.group(1)) if day_m else min(curr, ldcp)
            high = float(day_m.group(2)) if day_m else max(curr, ldcp)
            open_m = re.search(r"Open\s+(\d+\.\d+)", text, re.I)
            opn = float(open_m.group(1)) if open_m else curr
            if curr > 0:
                quote = {
                    "CURRENT": curr,
                    "LDCP": ldcp,
                    "CHG_PCT": chg_pct,
                    "OPEN": opn,
                    "HIGH": high,
                    "LOW": low,
                    "VOLUME": vol,
                }

        pe_m = re.search(r"P/E Ratio\s*[:\-]?\s*([+-]?\d+\.\d+)", text, re.I)
        eps_m = re.search(r"EPS\s*[:\-]?\s*([+-]?\d+\.\d+)", text, re.I)
        ff_m = re.search(r"Free Float\s*[:\-]?\s*([\d,\.]+%?)", text, re.I)
        pe = float(pe_m.group(1)) if pe_m else 0.0
        eps = float(eps_m.group(1)) if eps_m else 0.0
        ff = ff_m.group(1) if ff_m else "N/A"
        score = (
            50
            + (25 if eps > 0 else (-25 if eps < 0 else 0))
            + (20 if 0 < pe <= 12 else (-15 if pe > 25 or pe < 0 else 0))
        )
        tag = "🟢 Strong Fundamental" if score >= 70 else ("🔴 Weak Fundamental" if score < 45 else "🟡 Average")
        fund = {"PE": pe, "EPS": eps, "Free_Float": ff, "Fund_Score": score, "Fund_Tag": tag}
        _FUND_CACHE[sym] = fund
    except Exception:
        fund = _FUND_CACHE.get(sym, fund)
    return quote, fund


def fetch_stock_history_multisource(symbol):
    sym = symbol.upper().strip()
    psx_df = pd.DataFrame()
    yf_df = pd.DataFrame()

    # Source 1: PSX Data Portal EOD
    try:
        r = requests.get(f"https://dps.psx.com.pk/timeseries/eod/{sym}", headers=HEADERS, timeout=4).json()
        raw = r.get("data", [])
        if len(raw) >= 25:
            rows = []
            for item in raw:
                ts = pd.to_datetime(item[0], unit="s").normalize()
                c = float(item[1])
                v = float(item[2])
                o = float(item[3]) if len(item) > 3 and item[3] else c
                h = float(item[4]) if len(item) > 4 and item[4] else max(o, c)
                l = float(item[5]) if len(item) > 5 and item[5] else min(o, c)
                rows.append([ts, o, h, l, c, v])
            psx_df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
            psx_df = psx_df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    except Exception:
        pass

    # Source 2: Yahoo Finance (.KA)
    try:
        hist = yf.Ticker(f"{sym}.KA").history(period="1y")
        if not hist.empty and len(hist) >= 25:
            yf_df = hist.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
            yf_df["Date"] = pd.to_datetime(yf_df["Date"]).dt.tz_localize(None).dt.normalize()
            yf_df = yf_df.dropna().sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    except Exception:
        pass

    if not psx_df.empty and not yf_df.empty:
        psx_last = psx_df["Date"].iloc[-1]
        yf_last = yf_df["Date"].iloc[-1]
        if yf_last > psx_last:
            newer_rows = yf_df[yf_df["Date"] > psx_last]
            return pd.concat([psx_df, newer_rows], ignore_index=True)
        return psx_df
    return psx_df if not psx_df.empty else yf_df


def _inject_freshest_bar(df, direct_quote, mw_row=None):
    """براہِ راست PSX کمپنی پیج یا Market Watch کی تازہ ترین قیمت کو آخری کینڈل کے طور پر شامل کرتا ہے"""
    src = direct_quote if direct_quote is not None else (mw_row.to_dict() if mw_row is not None else None)
    if not src:
        return df, None

    try:
        curr = float(src.get("CURRENT", 0) or 0)
        if curr <= 0:
            return df, src
        opn = float(src.get("OPEN", curr) or curr)
        high = float(src.get("HIGH", max(opn, curr)) or max(opn, curr))
        low = float(src.get("LOW", min(opn, curr)) or min(opn, curr))
        vol = float(src.get("VOLUME", 0) or 0)

        now_pk = pd.Timestamp.now(tz="Asia/Karachi")
        # مارکیٹ بند ہونے کے بعد آخری کاروباری دن کی تاریخ (اگر صبح 9:30 سے پہلے ہو تو پچھلا دن)
        if now_pk.weekday() == 5:
            session_dt = (now_pk - pd.Timedelta(days=1)).normalize().tz_localize(None)
        elif now_pk.weekday() == 6:
            session_dt = (now_pk - pd.Timedelta(days=2)).normalize().tz_localize(None)
        elif now_pk.hour < 9 or (now_pk.hour == 9 and now_pk.minute < 30):
            prev_day = now_pk - pd.Timedelta(days=3 if now_pk.weekday() == 0 else 1)
            session_dt = prev_day.normalize().tz_localize(None)
        else:
            session_dt = now_pk.normalize().tz_localize(None)

        last_dt = pd.to_datetime(df["Date"].iloc[-1]).normalize()
        target_dt = max(last_dt, session_dt)

        live_bar = pd.DataFrame(
            [[target_dt, opn, max(high, opn, curr), min(low, opn, curr), curr, vol]],
            columns=["Date", "Open", "High", "Low", "Close", "Volume"],
        )

        if last_dt == target_dt:
            df = df.iloc[:-1].copy()
        df = pd.concat([df, live_bar], ignore_index=True)
    except Exception:
        pass
    return df, src


def analyze_single_stock(symbol, cfg, mw_df=None):
    sym = symbol.upper().strip()
    df = fetch_stock_history_multisource(sym)
    if df.empty or len(df) < 25:
        return None

    direct_quote, fund = _fetch_direct_psx_company_quote(sym)
    mw_row = None
    if mw_df is not None and not mw_df.empty:
        m = mw_df[mw_df["SYMBOL"].str.upper() == sym]
        if not m.empty:
            mw_row = m.iloc[0]

    df, active_q = _inject_freshest_bar(df, direct_quote, mw_row)
    df = add_all_indicators(df)
    last, prev = df.iloc[-1], df.iloc[-2]
    price = round(float(last["Close"]), 2)
    ldcp = (
        float(active_q["LDCP"])
        if (active_q is not None and float(active_q.get("LDCP", 0) or 0) > 0)
        else float(prev["Close"])
    )
    live_chg_pct = round(((price - ldcp) / ldcp) * 100, 2) if ldcp > 0 else 0.0
    as_of_date = pd.to_datetime(last["Date"]).strftime("%Y-%m-%d")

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
        reasons.append(f"Live +{live_chg_pct}%")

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
    if not mw_df.empty and len(mw_df) > 15:
        active = mw_df.sort_values("VOLUME", ascending=False)["SYMBOL"].head(30).tolist()
        universe = list(dict.fromkeys(active + backup_universe))[:36]
    else:
        universe = backup_universe[:36]

    results = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for r in ex.map(lambda s: analyze_single_stock(s, cfg, mw_df=mw_df), universe):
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
