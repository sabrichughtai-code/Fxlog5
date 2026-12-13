import numpy as np
import pandas as pd

def add_all_indicators(df):
    if df.empty or len(df) < 25:
        return df
    df = df.copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    for span in [8, 21, 50, 200]:
        df[f"EMA_{span}"] = c.ewm(span=span, adjust=False).mean()

    df["Tenkan"] = (h.rolling(9).max() + l.rolling(9).min()) / 2
    df["Kijun"] = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["Senkou_A"] = ((df["Tenkan"] + df["Kijun"]) / 2).shift(26)
    df["Senkou_B"] = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)

    smma = lambda s, n: s.ewm(alpha=1 / n, adjust=False).mean()
    med = (h + l) / 2
    df["Alligator_Jaw"] = smma(med, 13).shift(8)
    df["Alligator_Teeth"] = smma(med, 8).shift(5)
    df["Alligator_Lips"] = smma(med, 5).shift(3)

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean().bfill()
    up_m, dn_m = h.diff(), -l.diff()
    p_dm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    m_dm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    p_di = 100 * pd.Series(p_dm, index=df.index).rolling(14).mean() / df["ATR"].replace(0, np.nan)
    m_di = 100 * pd.Series(m_dm, index=df.index).rolling(14).mean() / df["ATR"].replace(0, np.nan)
    df["ADX"] = (100 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)).rolling(14).mean().fillna(0)

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    df["RSI"] = (100 - (100 / (1 + gain / loss))).fillna(50)

    df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    df["Stoch_K"] = (100 * (c - low14) / (high14 - low14).replace(0, np.nan)).fillna(50)
    df["Williams_R"] = (-100 * (high14 - c) / (high14 - low14).replace(0, np.nan)).fillna(-50)
    tp = (h + l + c) / 3
    df["CCI"] = ((tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std().replace(0, np.nan))).fillna(0)
    df["Momentum_ROC"] = c.pct_change(10).fillna(0) * 100

    sma20, std20 = c.rolling(20).mean(), c.rolling(20).std()
    df["BB_Upper"], df["BB_Lower"] = sma20 + 2 * std20, sma20 - 2 * std20
    df["KC_Upper"], df["KC_Lower"] = df["EMA_21"] + 1.5 * df["ATR"], df["EMA_21"] - 1.5 * df["ATR"]

    df["OBV"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    clv = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    df["AD_Line"] = (clv.fillna(0) * v).cumsum()
    df["CMF"] = ((clv.fillna(0) * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)).fillna(0)
    df["VWAP"] = (c * v).cumsum() / v.cumsum().replace(0, np.nan)
    return df

def detect_elliott_wave(df):
    if df.empty or len(df) < 50:
        return {"stage": "Base Formation", "target": "—", "invalidation": "—"}
    sub = df.tail(90).reset_index(drop=True)
    p0 = float(sub["Low"].iloc[:20].min())
    p1 = float(sub["High"].iloc[15:40].max())
    p2 = float(sub["Low"].iloc[35:60].min())
    curr = float(sub["Close"].iloc[-1])
    w3_target = round(p2 + (p1 - p0) * 1.618, 2)

    if curr > p1 and p2 > p0:
        return {"stage": "🌊 Wave 3 Impulse (تیز ترین منافع بخش لہر)", "target": f"PKR {w3_target}", "invalidation": f"PKR {round(p2, 2)}"}
    if p2 < curr <= p1 and p2 > p0:
        return {"stage": "🔄 Wave 2 / 4 Pullback (سپورٹ پر واپسی کا موقع)", "target": f"PKR {w3_target}", "invalidation": f"PKR {round(p2, 2)}"}
    return {"stage": "📉 ABC Correction / Base (محتاط نگرانی)", "target": f"PKR {round(p1, 2)}", "invalidation": f"PKR {round(p0, 2)}"}
