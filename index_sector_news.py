from concurrent.futures import ThreadPoolExecutor
import datetime
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import pytz
import requests
import yaml
import yfinance as yf
from bs4 import BeautifulSoup

PKT = pytz.timezone("Asia/Karachi")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_CACHE = {}


def load_config():
    for fname in ["config.yaml", "config (1).yaml", "config (2).yaml"]:
        try:
            with open(fname, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception:
            continue
    return {
        "sectors": {},
        "filters": {"penny_max_price": 20.0},
        "news_triggers": {"shock_keywords": [], "scheduled_event_words": []},
    }


def get_psx_session_state():
    now = datetime.datetime.now(PKT)
    wd = now.weekday()
    t = now.time()
    if wd >= 5:
        return "CLOSED_MODE", "🌙 آفٹر مارکیٹ / کلوز موڈ (ہفتہ/اتوار) — کل کے سیشن کی تیاری فعال"
    if datetime.time(9, 15) <= t < datetime.time(9, 30):
        return "PRE_OPEN", "⏳ پری اوپن سیشن (9:15–9:30) — صرف متوقع اوپننگ چیک"
    if wd == 4 and datetime.time(12, 0) <= t < datetime.time(14, 30):
        return "FRIDAY_STANDBY", "⏸️ جمعہ کا وقفہ (12:00–2:30) — بوٹ اسٹینڈ بائی موڈ میں ہے"
    if datetime.time(9, 30) <= t <= datetime.time(15, 30):
        return "LIVE_MODE", "🟢 لائیو آپریشنل موڈ جاری ہے (5 منٹ ڈیلے پروف)"
    return "CLOSED_MODE", "🌙 آفٹر مارکیٹ / کلوز موڈ — کل کے سیشن کی مکمل رپورٹ فعال"


def _parse_psx_market_watch():
    """PSX مارکیٹ واچ اور سیکٹر سمری سے براہِ راست تمام شیئرز کی تازہ قیمتیں نکالتا ہے"""
    for url in ["https://dps.psx.com.pk/market-watch", "https://dps.psx.com.pk/sector-summary"]:
        try:
            res = requests.get(url, headers=HEADERS, timeout=10)
            soup = BeautifulSoup(res.text, "lxml")
            rows = []
            for tr in soup.select("table tbody tr"):
                tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                if len(tds) >= 8:
                    sym_m = re.search(r"^([A-Z0-9]+)", tds[0].upper())
                    if not sym_m:
                        continue
                    sym = sym_m.group(1)
                    nums = []
                    for cell in tds[1:]:
                        clean = cell.replace(",", "").replace("%", "").strip()
                        if re.match(r"^-?\d+(\.\d+)?$", clean):
                            nums.append(float(clean))
                    if len(nums) >= 6:
                        ldcp, opn, high, low, curr = nums[0], nums[1], nums[2], nums[3], nums[4]
                        vol = nums[-1]
                        if curr > 0:
                            chg = ((curr - ldcp) / ldcp) * 100 if ldcp > 0 else 0.0
                            rows.append({
                                "SYMBOL": sym,
                                "LDCP": round(ldcp, 2),
                                "OPEN": round(opn, 2),
                                "HIGH": round(high, 2),
                                "LOW": round(low, 2),
                                "CURRENT": round(curr, 2),
                                "VOLUME": vol,
                                "CHG_PCT": round(chg, 2),
                            })
            if len(rows) > 30:
                return pd.DataFrame(rows).drop_duplicates("SYMBOL").reset_index(drop=True)
        except Exception:
            continue
    return pd.DataFrame()


def _fetch_psx_intraday_latest(sym):
    """PSX کے آفیشل Intraday JSON فیڈ (timeseries/int/{sym}) سے بالکل تازہ ترین ٹریڈ قیمت نکالتا ہے"""
    try:
        r = requests.get(f"https://dps.psx.com.pk/timeseries/int/{sym}", headers=HEADERS, timeout=4).json()
        raw = r.get("data", [])
        if raw:
            # PSX int data is newest-first: [timestamp, price, volume]
            newest = raw[0]
            oldest = raw[-1]
            ts = pd.to_datetime(newest[0], unit="s", utc=True).tz_convert(PKT)
            curr = float(newest[1])
            opn = float(oldest[1])
            prices = [float(x[1]) for x in raw if len(x) > 1 and float(x[1]) > 0]
            vol = sum(float(x[2]) for x in raw if len(x) > 2)
            if curr > 0:
                return {
                    "ts": ts.tz_localize(None),
                    "CURRENT": round(curr, 2),
                    "OPEN": round(opn, 2),
                    "HIGH": round(max(prices), 2) if prices else round(curr, 2),
                    "LOW": round(min(prices), 2) if prices else round(curr, 2),
                    "VOLUME": vol,
                }
    except Exception:
        pass
    return None


def _fetch_single_eod_or_yf(sym):
    """PSX EOD + PSX Intraday + Yahoo Finance (.KA) کا موازنہ کر کے سب سے تازہ قیمت لاتا ہے"""
    best_row = None
    best_ts = pd.Timestamp("1990-01-01")

    # 1. PSX EOD API
    try:
        r = requests.get(f"https://dps.psx.com.pk/timeseries/eod/{sym}", headers=HEADERS, timeout=4).json()
        data = r.get("data", [])
        if len(data) >= 2:
            ts = pd.to_datetime(data[0][0], unit="s").normalize()
            curr, ldcp, vol = float(data[0][1]), float(data[1][1]), float(data[0][2])
            opn = float(data[0][3]) if len(data[0]) > 3 and data[0][3] else curr
            high = float(data[0][4]) if len(data[0]) > 4 and data[0][4] else max(opn, curr)
            low = float(data[0][5]) if len(data[0]) > 5 and data[0][5] else min(opn, curr)
            chg = ((curr - ldcp) / ldcp) * 100 if ldcp > 0 else 0.0
            best_ts = ts
            best_row = {
                "SYMBOL": sym,
                "LDCP": round(ldcp, 2),
                "OPEN": round(opn, 2),
                "HIGH": round(high, 2),
                "LOW": round(low, 2),
                "CURRENT": round(curr, 2),
                "VOLUME": vol,
                "CHG_PCT": round(chg, 2),
            }
    except Exception:
        pass

    # 2. Yahoo Finance (.KA) Check
    try:
        hist = yf.Ticker(f"{sym}.KA").history(period="5d")
        if len(hist) >= 2:
            y_ts = pd.to_datetime(hist.index[-1]).tz_localize(None).normalize()
            if y_ts >= best_ts:
                curr = float(hist["Close"].iloc[-1])
                ldcp = float(hist["Close"].iloc[-2])
                opn = float(hist["Open"].iloc[-1])
                high = float(hist["High"].iloc[-1])
                low = float(hist["Low"].iloc[-1])
                vol = float(hist["Volume"].iloc[-1])
                chg = ((curr - ldcp) / ldcp) * 100 if ldcp > 0 else 0.0
                best_ts = y_ts
                best_row = {
                    "SYMBOL": sym,
                    "LDCP": round(ldcp, 2),
                    "OPEN": round(opn, 2),
                    "HIGH": round(high, 2),
                    "LOW": round(low, 2),
                    "CURRENT": round(curr, 2),
                    "VOLUME": vol,
                    "CHG_PCT": round(chg, 2),
                }
    except Exception:
        pass

    # 3. PSX Official Intraday Tick Feed Override (fixes stale EOD like PACE 8.79 -> 8.61)
    intra = _fetch_psx_intraday_latest(sym)
    if intra and best_row:
        intra_day = intra["ts"].normalize()
        if intra_day >= best_ts:
            ldcp = best_row["CURRENT"] if intra_day > best_ts else best_row["LDCP"]
            curr = intra["CURRENT"]
            chg = ((curr - ldcp) / ldcp) * 100 if ldcp > 0 else 0.0
            best_row.update({
                "LDCP": round(ldcp, 2),
                "OPEN": intra["OPEN"],
                "HIGH": intra["HIGH"],
                "LOW": intra["LOW"],
                "CURRENT": curr,
                "VOLUME": intra["VOLUME"] if intra["VOLUME"] > 0 else best_row["VOLUME"],
                "CHG_PCT": round(chg, 2),
            })

    return best_row


def fetch_market_watch_with_fallback(cfg):
    mw = _parse_psx_market_watch()
    if not mw.empty:
        _CACHE["mw"] = mw
        return mw, "PSX_MARKET_WATCH_PORTAL"

    all_syms = sorted(
        {s for syms in cfg.get("sectors", {}).values() for s in syms}
        | {"KEL", "WTL", "CNERGY", "BOP", "PRL", "PACE", "KOSM", "TELE", "PAEL", "TRG", "AVN", "NETSOL", "DGKC", "MLCF", "FCCL"}
    )

    rows = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for item in ex.map(_fetch_single_eod_or_yf, all_syms):
            if item:
                rows.append(item)

    if rows:
        df = pd.DataFrame(rows)
        _CACHE["mw"] = df
        return df, "PSX_INTRADAY_EOD_SYNC"
    return _CACHE.get("mw", pd.DataFrame()), "CACHE_FALLBACK"


def fetch_indices_summary():
    indices = {"KSE100": {}, "KMI30": {}, "KMIALLSHR": {}}
    try:
        res = requests.get("https://dps.psx.com.pk/", headers=HEADERS, timeout=6)
        text = BeautifulSoup(res.text, "lxml").get_text(" ", strip=True)
        for idx in indices:
            m = re.search(rf"{idx}\s+([\d,]+\.\d+)\s+([+-]?[\d,]+\.\d+)\s+\(([+-]?[\d\.]+)%\)", text)
            if m:
                indices[idx] = {
                    "value": float(m.group(1).replace(",", "")),
                    "change": float(m.group(2).replace(",", "")),
                    "pct": float(m.group(3)),
                }
        _CACHE["idx"] = indices
    except Exception:
        indices = _CACHE.get("idx", indices)
    return indices


def compute_3x3_pivots(val):
    if not val or val <= 0:
        return pd.DataFrame()
    scales = {
        "5m (Scalp)": 0.0025,
        "30m (Intraday)": 0.0055,
        "1H (Breakout)": 0.009,
        "4H (Trend)": 0.015,
        "1D (Swing)": 0.024,
    }
    rows = []
    for tf, s in scales.items():
        rows.append({
            "Timeframe": tf,
            "S3 (Extreme Support)": round(val * (1 - s * 2.2), 2),
            "S2 (Strong Support)": round(val * (1 - s * 1.5), 2),
            "S1 (Support)": round(val * (1 - s), 2),
            "Pivot": round(val, 2),
            "R1 (Resistance)": round(val * (1 + s), 2),
            "R2 (Strong Resistance)": round(val * (1 + s * 1.5), 2),
            "R3 (Extreme Resistance)": round(val * (1 + s * 2.2), 2),
        })
    return pd.DataFrame(rows)


def analyze_index_and_sectors(mw_df, indices, cfg):
    kse_pct = indices.get("KSE100", {}).get("pct", 0.0)
    if mw_df.empty:
        return "ڈیٹا لوڈ ہو رہا ہے...", pd.DataFrame(), pd.DataFrame()
    adv = int((mw_df["CHG_PCT"] > 0.1).sum())
    dec = int((mw_df["CHG_PCT"] < -0.1).sum())
    ad_ratio = round(adv / max(dec, 1), 2)
    hw = mw_df[mw_df["SYMBOL"].isin(["OGDC", "MEBL", "LUCK", "UBL", "HUBC", "ENGRO", "FFC", "MARI"])]
    hw_avg = round(float(hw["CHG_PCT"].mean()), 2) if not hw.empty else 0.0

    if kse_pct > 0.15 and (ad_ratio < 0.85 or hw_avg < 0):
        alert = "⚠️ جعلی گرین الارم: انڈیکس سبز ہے مگر ہیوی ویٹس اور A/D لائن کمزور ہیں — انڈیکس ریڈ ہو سکتا ہے!"
    elif kse_pct < -0.15 and (ad_ratio > 1.15 or hw_avg > 0.2):
        alert = "🟢 جعلی ریڈ / واپسی سگنل: انڈیکس منفی ہے مگر ہیوی ویٹس میں خریداری شروع ہو چکی ہے — انڈیکس واپس گرین ہو سکتا ہے!"
    elif kse_pct >= 0:
        alert = f"📈 مجموعی رجحان مثبت (A/D Ratio: {adv}/{dec}) — سپورٹ پر خریداری (Buy on Dips) موزوں ہے۔"
    else:
        alert = f"📉 مجموعی رجحان دباؤ کا شکار (A/D Ratio: {adv}/{dec}) — صرف مضبوط الفا لیڈرز میں ٹریڈ کریں۔"

    sec_rows = []
    for sec, syms in cfg.get("sectors", {}).items():
        sub = mw_df[mw_df["SYMBOL"].isin(syms)]
        if sub.empty:
            continue
        avg_c = round(float(sub["CHG_PCT"].mean()), 2)
        vol = int(sub["VOLUME"].sum())
        grn = int((sub["CHG_PCT"] > 0).sum())
        alpha = round(avg_c - kse_pct, 2)
        ldr = sub.sort_values("CHG_PCT", ascending=False).iloc[0]
        catchup = sub[(sub["CHG_PCT"] < 1.2) & (sub["CHG_PCT"] > -1.0)]["SYMBOL"].tolist()
        flow = "🟢 تیز ان فلو" if avg_c >= 0.8 else ("🔴 شدید آؤٹ فلو" if avg_c <= -0.8 else "🟡 متوازن")
        sec_rows.append({
            "Sector": sec,
            "Flow": flow,
            "Score": min(100, max(0, int(50 + alpha * 12 + (grn / len(sub)) * 20))),
            "Avg_Chg_%": avg_c,
            "Alpha_vs_KSE100": alpha,
            "Breadth": f"{grn}/{len(sub)} Green",
            "Volume": vol,
            "Leader": f"{ldr['SYMBOL']} ({ldr['CHG_PCT']:.1f}%)",
            "Next_CatchUp": ", ".join(catchup[:3]) if catchup else "—",
        })
    if not sec_rows:
        return alert, pd.DataFrame(), pd.DataFrame()
    sec_df = pd.DataFrame(sec_rows).sort_values("Score", ascending=False).reset_index(drop=True)
    alpha_df = mw_df[mw_df["CHG_PCT"] >= 1.2].copy()
    alpha_df["Alpha_Power"] = (alpha_df["CHG_PCT"] - kse_pct).round(2)
    alpha_df = alpha_df.sort_values(["Alpha_Power", "VOLUME"], ascending=False).head(12)
    return alert, sec_df, alpha_df[["SYMBOL", "CURRENT", "CHG_PCT", "Alpha_Power", "VOLUME"]]


def _fetch_single_rss(url):
    try:
        return ET.fromstring(requests.get(url, headers=HEADERS, timeout=5).content).findall(".//item")[:25]
    except Exception:
        return []


def fetch_categorized_news(cfg):
    feeds = [
        "https://www.brecorder.com/feeds/latest-news",
        "https://profit.pakistantoday.com.pk/feed/",
        "https://tribune.com.pk/feed/business",
    ]
    panic_news, general_news, seen = [], [], set()
    keywords = [k.lower() for k in cfg.get("news_triggers", {}).get("shock_keywords", [])]
    sched_words = [k.lower() for k in cfg.get("news_triggers", {}).get("scheduled_event_words", [])]

    with ThreadPoolExecutor(max_workers=3) as ex:
        feed_items = list(ex.map(_fetch_single_rss, feeds))

    for items in feed_items:
        for item in items:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title or title in seen:
                continue
            seen.add(title)
            tl = title.lower()
            is_panic = any(k in tl for k in keywords) or any(w in tl for w in sched_words)
            if is_panic:
                winners, losers = "—", "مجموعی KSE-100 / KMI-30 انڈیکس"
                if any(x in tl for x in ["oil", "brent", "petrol", "refinery", "houthi", "hormuz"]):
                    winners, losers = "OGDC, PPL, POL, ATRL, PRL", "LUCK, DGKC, MLCF, KEL"
                elif any(x in tl for x in ["tax", "fed", "fbr", "budget", "duty"]):
                    winners, losers = "SYS, ILP (IT/Export)", "FCEPL, NESTLE, UBL, MEBL"
                elif any(x in tl for x in ["mpc", "sbp", "interest rate", "policy rate"]):
                    winners, losers = "LUCK, MLCF, DGKC, ENGRO, SYS", "UBL, MEBL, HBL, MCB"
                panic_news.append({"Title": title, "Winners": winners, "Losers": losers, "Link": link})
            else:
                general_news.append({"Title": title, "Link": link})
    return panic_news[:15], general_news[:20]
