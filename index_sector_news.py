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
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json,*/*;q=0.8",
}
_CACHE = {}


def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def _fetch_single_eod_fast(sym):
    try:
        r = requests.get(f"https://dps.psx.com.pk/timeseries/eod/{sym}", headers=HEADERS, timeout=5).json()
        data = r.get("data", [])
        if len(data) >= 2:
            curr, ldcp, vol = float(data[0][1]), float(data[1][1]), float(data[0][2])
            opn = float(data[0][3]) if len(data[0]) > 3 and data[0][3] else curr
            high = float(data[0][4]) if len(data[0]) > 4 and data[0][4] else max(opn, curr)
            low = float(data[0][5]) if len(data[0]) > 5 and data[0][5] else min(opn, curr)
            chg = ((curr - ldcp) / ldcp) * 100 if ldcp > 0 else 0.0
            return {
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
    return None


def _fetch_yahoo_batch(all_syms):
    rows = []
    try:
        tickers = [f"{s}.KA" for s in all_syms]
        batch = yf.download(tickers, period="5d", interval="1d", group_by="ticker", progress=False, threads=True)
        for sym in all_syms:
            tk = f"{sym}.KA"
            try:
                sub = batch[tk].dropna(subset=["Close"]) if len(tickers) > 1 else batch.dropna(subset=["Close"])
                if len(sub) >= 2:
                    curr = float(sub["Close"].iloc[-1])
                    ldcp = float(sub["Close"].iloc[-2])
                    opn = float(sub["Open"].iloc[-1])
                    high = float(sub["High"].iloc[-1])
                    low = float(sub["Low"].iloc[-1])
                    vol = float(sub["Volume"].iloc[-1])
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
            except Exception:
                continue
    except Exception:
        pass
    return rows


def fetch_market_watch_with_fallback(cfg):
    # 1. Direct PSX Market Watch HTML Table
    try:
        res = requests.get("https://dps.psx.com.pk/market-watch", headers=HEADERS, timeout=6)
        tables = pd.read_html(res.text)
        if tables and len(tables[0]) > 20:
            df = tables[0].copy()
            df.columns = [str(c).strip().upper() for c in df.columns]
            sym_col = [c for c in df.columns if "SYMBOL" in c][0]
            df["SYMBOL"] = df[sym_col].astype(str).str.extract(r"([A-Z0-9]+)")
            for col in ["LDCP", "OPEN", "HIGH", "LOW", "CURRENT", "VOLUME"]:
                m = [c for c in df.columns if col in c]
                if m:
                    df[col] = pd.to_numeric(df[m[0]].astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0.0)
            df = df[df["CURRENT"] > 0].drop_duplicates("SYMBOL").reset_index(drop=True)
            if len(df) > 20:
                df["CHG_PCT"] = np.where(df["LDCP"] > 0, ((df["CURRENT"] - df["LDCP"]) / df["LDCP"]) * 100, 0.0)
                _CACHE["mw"] = df
                return df, "PSX_LIVE_PORTAL"
    except Exception:
        pass

    all_syms = sorted(
        {s for syms in cfg["sectors"].values() for s in syms}
        | {"KEL", "WTL", "CNERGY", "BOP", "PRL", "PACE", "KOSM", "TELE", "PAEL", "TRG", "AVN", "NETSOL", "DGKC", "MLCF", "FCCL"}
    )
    mode_code, _ = get_psx_session_state()

    # 2. Live Mode: Try Yahoo Batch First
    if mode_code == "LIVE_MODE":
        y_rows = _fetch_yahoo_batch(all_syms)
        if len(y_rows) >= 10:
            df = pd.DataFrame(y_rows)
            _CACHE["mw"] = df
            return df, "LIVE_INTRADAY_FEED"

    # 3. Parallel Multi-Threaded PSX EOD API (Works reliably in Closed & After-Market Mode)
    eod_rows = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for item in ex.map(_fetch_single_eod_fast, all_syms):
            if item:
                eod_rows.append(item)

    if len(eod_rows) >= 5:
        df = pd.DataFrame(eod_rows)
        _CACHE["mw"] = df
        return df, "PSX_EOD_PORTAL"

    # 4. Universal Yahoo Batch Fallback (Even in Closed Mode if PSX blocks cloud IP)
    y_rows = _fetch_yahoo_batch(all_syms)
    if y_rows:
        df = pd.DataFrame(y_rows)
        _CACHE["mw"] = df
        return df, "YAHOO_KA_FALLBACK"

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
    scales = {"5m (Scalp)": 0.0025, "30m (Intraday)": 0.0055, "1H (Breakout)": 0.009, "4H (Trend)": 0.015, "1D (Swing)": 0.024}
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
    for sec, syms in cfg["sectors"].items():
        sub = mw_df[mw_df["SYMBOL"].isin(syms)]
        if sub.empty:
            continue
        avg_c = round(float(sub["CHG_PCT"].mean()), 2)
        vol = int(sub["VOLUME"].sum())
        grn = int((sub["CHG_PCT"] > 0).sum())
        alpha = round(avg_c - kse_pct, 2)
        ldr = sub.sort_values("CHG_PCT", ascending=False).iloc[0]
        catchup = sub[(sub["CHG_PCT"] < 1.2) & (sub["CHG_PCT"] > -1.0)]["SYMBOL"].tolist()
        if avg_c >= 0.6:
            flow_tag = "🟢 تیز ان فلو (Buying)"
        elif avg_c > 0:
            flow_tag = "🟡 ہلکی خریداری (Accumulation)"
        elif avg_c <= -0.6:
            flow_tag = "🔴 شدید آؤٹ فلو (Selling)"
        else:
            flow_tag = "⚪ سائیڈ ویز / دباؤ"
        sec_rows.append({
            "Sector": sec,
            "Flow_Status": flow_tag,
            "Score": min(100, max(0, int(50 + alpha * 12 + (grn / len(sub)) * 20))),
            "Avg_Chg_%": avg_c,
            "Alpha_vs_KSE100": alpha,
            "Breadth": f"{grn}/{len(sub)} Green",
            "Volume": vol,
            "Leader": f"{ldr['SYMBOL']} ({ldr['CHG_PCT']:+.2f}%)",
            "Next_CatchUp": ", ".join(catchup[:3]) if catchup else "—",
        })

    if not sec_rows:
        return alert, pd.DataFrame(), pd.DataFrame()

    sec_df = pd.DataFrame(sec_rows).sort_values(["Score", "Avg_Chg_%"], ascending=False).reset_index(drop=True)

    # Smart Money Rotation Summary attached as attrs
    top_sec = sec_df.iloc[0]
    bot_sec = sec_df.iloc[-1]
    sec_df.attrs["smart_money_msg"] = (
        f"💰 سمارٹ منی روٹیشن الرٹ: سرمایہ **{bot_sec['Sector']}** ({bot_sec['Avg_Chg_%']:+.2f}%) سے نکل کر "
        f"**{top_sec['Sector']}** ({top_sec['Avg_Chg_%']:+.2f}% | لیڈر: {top_sec['Leader']}) میں منتقل ہو رہا ہے!"
    )

    # Alpha Leaders: show stocks outperforming KSE-100 even in red/flat market (lowered threshold to 0.5% so it never stays empty)
    alpha_df = mw_df[(mw_df["CHG_PCT"] >= 0.5) & (mw_df["CHG_PCT"] > kse_pct)].copy()
    if alpha_df.empty:
        alpha_df = mw_df.sort_values("CHG_PCT", ascending=False).head(10).copy()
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
    keywords = [k.lower() for k in cfg["news_triggers"]["shock_keywords"]]
    sched_words = [k.lower() for k in cfg["news_triggers"]["scheduled_event_words"]]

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
