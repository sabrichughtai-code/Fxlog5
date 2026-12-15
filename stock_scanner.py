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
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}
_FUND_CACHE = {}


def fetch_company_quote_and_fundamentals(symbol):
    """
    ایک ہی کال میں dps.psx.com.pk/company/{sym} سے:
    1) تازہ ترین سیشن کی قیمت (Close/Current, Open, High, Low, LDCP, Volume, As-Of Date)
    2) بنیادی اعداد و شمار (P/E Ratio, EPS, Free Float)
    دونوں محفوظ طریقے سے نکالتا ہے۔
    """
    sym = symbol.upper().strip()
    quote = None
    q_dt = None
    info = {"PE": 0.0, "EPS": 0.0, "Free_Float": "N/A", "Fund_Score": 55, "Fund_Tag": "🟡 Average"}

    try:
        r = requests.get(f"https://dps.psx.com.pk/company/{sym}", headers=HEADERS, timeout=5)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "lxml")

            # --- Part A: Exact Quote Price & Date ---
            curr = 0.0
            close_el = soup.select_one(".quote__close")
            if close_el:
                m = re.search(r"([\d,]+\.\d+)", close_el.get_text(" ", strip=True))
                if m:
                    curr = float(m.group(1).replace(",", ""))

            date_el = soup.select_one(".quote__date")
            if date_el:
                dm = re.search(r"([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})", date_el.get_text(" ", strip=True))
                if dm:
                    q_dt = pd.to_datetime(dm.group(1)).normalize()

            stats = {}
            for item in soup.select(".stats_item"):
                lbl_el = item.select_one(".stats_label")
                val_el = item.select_one(".stats_value")
                if lbl_el and val_el:
                    stats[lbl_el.get_text(" ", strip=True).upper()] = val_el.get_text(" ", strip=True).replace(",", "")

            def _num(key, default=0.0):
                v = stats.get(key, "")
                m = re.search(r"([\d]+(?:\.\d+)?)", str(v))
                return float(m.group(1)) if m else default

            if curr <= 0:
                curr = _num("CLOSE", 0.0)
            opn = _num("OPEN", curr)
            high = _num("HIGH", max(opn, curr))
            low = _num("LOW", min(opn, curr))
            ldcp = _num("LDCP", 0.0)
            vol = _num("VOLUME", 0.0)

            if "DAY RANGE" in stats:
                rm = re.findall(r"([\d]+(?:\.\d+)?)", stats["DAY RANGE"])
                if len(rm) >= 2:
                    low, high = float(rm[0]), float(rm[1])

            if curr > 0:
                if q_dt is None:
                    q_dt = pd.Timestamp.now(tz=PKT).normalize().tz_localize(None)
                quote = {
                    "Date": q_dt,
                    "Open": round(opn, 2),
                    "High": round(high, 2),
                    "Low": round(low, 2),
                    "Close": round(curr, 2),
                    "LDCP": round(ldcp, 2),
                    "Volume": vol,
                }

            # --- Part B: Fundamentals (P/E, EPS, Free Float) ---
            full_text = soup.get_text(" ", strip=True)
            pe_val = 0.0
            eps_val = 0.0
            ff_val = "N/A"

            for k, v in stats.items():
                if "P/E" in k:
                    pm = re.search(r"([+-]?\d+\.\d+)", v)
                    if pm:
                        pe_val = float(pm.group(1))
                elif "EPS" in k:
                    em = re.search(r"([+-]?\d+\.\d+)", v)
                    if em:
                        eps_val = float(em.group(1))
                elif "FREE FLOAT" in k:
                    ff_val = v.strip()

            if pe_val == 0.0:
                pe_m = re.search(r"P/E Ratio(?:\s*\([^)]+\))?\s*\*?\s*[:\-]?\s*([+-]?\d+\.\d+)", full_text, re.I)
                if pe_m:
                    pe_val = float(pe_m.group(1))
            if eps_val == 0.0:
                eps_m = re.search(r"EPS(?:\s*\([^)]+\))?\s*\*?\s*[:\-]?\s*([+-]?\d+\.\d+)", full_text, re.I)
                if eps_m:
                    eps_val = float(eps_m.group(1))
            if ff_val == "N/A":
                ff_m = re.search(r"Free Float(?:\s*\([^)]+\))?\s*[:\-]?\s*([\d,\.]+%?)", full_text, re.I)
                if ff_m:
                    ff_val = ff_m.group(1)

            if pe_val == 0.0 and eps_val > 0 and curr > 0:
                pe_val = round(curr / eps_val, 2)

            score = (
                50
                + (25 if eps_val > 0 else (-25 if eps_val < 0 else 0))
                + (20 if 0 < pe_val <= 12 else (-15 if pe_val > 25 or pe_val < 0 else 0))
            )
            tag = "🟢 Strong Fundamental" if score >= 70 else ("🔴 Weak Fundamental" if score < 45 else "🟡 Average")
            info = {
                "PE": round(pe_val, 2),
                "EPS": round(eps_val, 2),
                "Free_Float": ff_val,
                "Fund_Score": score,
                "Fund_Tag": tag,
            }
            _FUND_CACHE[sym] = info
    except Exception:
        if sym in _FUND_CACHE:
            info = _FUND_CACHE[sym]

    return quote, info


def _fetch_investpk_bar(sym):
    """invest.pk سے PSX کے تازہ ترین سیشن کی کینڈل نکالتا ہے"""
    try:
        r = requests.get(f"https://invest.pk/symbol/stock/{sym}", headers=HEADERS, timeout=4)
        if r.status_code == 200:
            text = BeautifulSoup(r.text, "lxml").get_text(" ", strip=True)
            close_m = re.search(r"Close\s+Rs\s*([\d,]+\.\d+)", text, re.I)
            open_m = re.search(r"Open\s+Rs\s*([\d,]+\.\d+)", text, re.I)
            vol_m = re.search(r"Volume\s+([\d,]+)", text, re.I)
            rng_m = re.search(r"Day's Range\s+Rs\s*([\d,]+\.\d+)\s*-\s*([\d,]+\.\d+)", text, re.I)
            date_m = re.search(r"Last Trade On\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})", text, re.I)
            if close_m and date_m:
                curr = float(close_m.group(1).replace(",", ""))
                opn = float(open_m.group(1).replace(",", "")) if open_m else curr
                low = float(rng_m.group(1).replace(",", "")) if rng_m else min(opn, curr)
                high = float(rng_m.group(2).replace(",", "")) if rng_m else max(opn, curr)
                vol = float(vol_m.group(1).replace(",", "")) if vol_m else 0.0
                dt = pd.to_datetime(date_m.group(1)).normalize()
                if curr > 0:
                    return {
                        "Date": dt,
                        "Open": round(opn, 2),
                        "High": round(high, 2),
                        "Low": round(low, 2),
                        "Close": round(curr, 2),
                        "Volume": vol,
                    }
    except Exception:
        pass
    return None


def fetch_stock_history_multisource(symbol, latest_quote=None):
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
            base_df = pd.concat([psx_df, newer_rows], ignore_index=True)
        else:
            base_df = psx_df
    else:
        base_df = psx_df if not psx_df.empty else yf_df

    if base_df.empty:
        return base_df

    # Source 3: Merge newest bar from PSX Company Quote or invest.pk
    newest_bar = latest_quote
    if newest_bar is None or newest_bar["Date"] <= pd.to_datetime(base_df["Date"].iloc[-1]).normalize():
        inv_bar = _fetch_investpk_bar(sym)
        if inv_bar and (newest_bar is None or inv_bar["Date"] > newest_bar["Date"]):
            newest_bar = inv_bar

    if newest_bar is not None:
        last_dt = pd.to_datetime(base_df["Date"].iloc[-1]).normalize()
        bar_dt = newest_bar["Date"]
        if bar_dt >= last_dt:
            new_row = pd.DataFrame(
                [[bar_dt, newest_bar["Open"], newest_bar["High"], newest_bar["Low"], newest_bar["Close"], newest_bar["Volume"]]],
                columns=["Date", "Open", "High", "Low", "Close", "Volume"],
            )
            if bar_dt == last_dt:
                base_df = base_df.iloc[:-1].copy()
            base_df = pd.concat([base_df, new_row], ignore_index=True)

    return base_df


def _inject_market_watch_bar(df, mw_row=None):
    """اگر PSX Market Watch سے اس شیئر کی تازہ قیمت دستیاب ہو تو اسے آخری کینڈل پر اپ ڈیٹ کرتا ہے"""
    if mw_row is None:
        return df, None
    src = mw_row.to_dict()
    try:
        curr = float(src.get("CURRENT", 0) or 0)
        if curr <= 0:
            return df, src
        opn = float(src.get("OPEN", curr) or curr)
        high = float(src.get("HIGH", max(opn, curr)) or max(opn, curr))
        low = float(src.get("LOW", min(opn, curr)) or min(opn, curr))
        vol = float(src.get("VOLUME", 0) or 0)

        last_dt = pd.to_datetime(df["Date"].iloc[-1]).normalize()
        target_dt = pd.to_datetime(src["AS_OF_DATE"]).normalize() if src.get("AS_OF_DATE") else last_dt
        if target_dt < last_dt:
            return df, src

        live_bar = pd.DataFrame(
            [[target_dt, opn, max(high, opn, curr), min(low, opn, curr), curr, vol]],
            columns=["Date", "Open", "High", "Low", "Close", "Volume"],
        )
        if target_dt == last_dt:
            df = df.iloc[:-1].copy()
        df = pd.concat([df, live_bar], ignore_index=True)
    except Exception:
        pass
    return df, src


def analyze_single_stock(symbol, cfg, mw_df=None):
    sym = symbol.upper().strip()
    latest_quote, fund = fetch_company_quote_and_fundamentals(sym)

    df = fetch_stock_history_multisource(sym, latest_quote=latest_quote)
    if df.empty or len(df) < 25:
        return None

    mw_row = None
    if mw_df is not None and not mw_df.empty:
        m = mw_df[mw_df["SYMBOL"].str.upper() == sym]
        if not m.empty:
            mw_row = m.iloc[0]

    df, active_q = _inject_market_watch_bar(df, mw_row)
    df = add_all_indicators(df)
    last, prev = df.iloc[-1], df.iloc[-2]
    price = round(float(last["Close"]), 2)
    prev_close = float(prev["Close"])

    q_ldcp = 0.0
    if active_q is not None and float(active_q.get("LDCP", 0) or 0) > 0:
        q_ldcp = float(active_q["LDCP"])
    elif latest_quote is not None and float(latest_quote.get("LDCP", 0) or 0) > 0:
        q_ldcp = float(latest_quote["LDCP"])

    ldcp = q_ldcp if (q_ldcp > 0 and q_ldcp != price) else prev_close
    live_chg_pct = round(((price - ldcp) / ldcp) * 100, 2) if ldcp > 0 else 0.0
    as_of_date = pd.to_datetime(last["Date"]).strftime("%Y-%m-%d")

    if fund["PE"] == 0.0 and fund["EPS"] > 0 and price > 0:
        fund["PE"] = round(price / fund["EPS"], 2)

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
