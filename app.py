import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from breakeven_tab import render_breakeven_and_averaging_tab
from index_sector_news import (
    analyze_index_and_sectors,
    compute_3x3_pivots,
    fetch_categorized_news,
    fetch_indices_summary,
    fetch_market_watch_with_fallback,
    get_psx_session_state,
    load_config,
)
from stock_scanner import analyze_single_stock, scan_all_buckets

st.set_page_config(page_title="FoxLogica PSX Pro v5", layout="wide", page_icon="📈")
cfg = load_config()
mode_code, mode_msg = get_psx_session_state()

@st.cache_data(ttl=240, show_spinner=False)
def cached_market_snapshot(_cfg):
    mw_df, data_src = fetch_market_watch_with_fallback(_cfg)
    indices = fetch_indices_summary()
    idx_alert, sec_df, alpha_df = analyze_index_and_sectors(mw_df, indices, _cfg)
    return mw_df, data_src, indices, idx_alert, sec_df, alpha_df

@st.cache_data(ttl=360, show_spinner=False)
def cached_news(_cfg):
    return fetch_categorized_news(_cfg)

@st.cache_data(ttl=240, show_spinner=False)
def cached_single_stock(sym, _cfg, _mw_df):
    return analyze_single_stock(sym, _cfg, mw_df=_mw_df, fast_scan=False)

top_c1, top_c2 = st.columns([4, 1])
with top_c1:
    st.title("📈 FoxLogica PSX Pro v5 — ادارہ جاتی کوانٹ اور انٹرا ڈے / سوئنگ ڈیش بورڈ")
with top_c2:
    st.write("")
    if st.button("🔄 لائیو ڈیٹا ریفریش کریں", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.info(f"**PSX سیشن اسٹیٹس:** {mode_msg}")

with st.spinner("ٹربو انجن سے PSX ڈیٹا اور نیوز ریڈار لوڈ ہو رہا ہے..."):
    mw_df, data_src, indices, idx_alert, sec_df, alpha_df = cached_market_snapshot(cfg)
    panic_news, general_news = cached_news(cfg)

if not sec_df.empty and len(sec_df) >= 2:
    top_sec = sec_df.iloc[0]
    bot_sec = sec_df.iloc[-1]
    st.success(
        f"💰 **سمارٹ منی روٹیشن (Smart Money Flow):** سرمایہ کمزور سیکٹر **{bot_sec['Sector']} ({bot_sec['Avg_Chg_%']:+.2f}%)** سے نکل کر مضبوط سیکٹر **{top_sec['Sector']} ({top_sec['Avg_Chg_%']:+.2f}%)** کی طرف منتقل ہو رہا ہے! | **سیکٹر لیڈر:** `{top_sec['Leader']}` | **اگلا کیچ اپ:** `{top_sec['Next_CatchUp']}`"
    )

panic_label = f"🚨 بریکنگ و پینک نیوز ({len(panic_news)})"
if panic_news:
    st.error(f"**{panic_label}:** {panic_news[0]['Title']} | **خطرہ:** {panic_news[0]['Losers']}")

tabs = st.tabs([
    panic_label,
    f"📰 جنرل مارکیٹ نیوز ({len(general_news)})",
    "📊 انڈیکس اور 3×3 لیولز",
    "🔥 سیکٹر روٹیشن و الفا لیڈرز",
    "🎯 انٹرا ڈے، سوئنگ و اسکالپنگ کالز",
    "🔬 اسٹاک 360° ایکس رے و چارٹ",
    "🧮 بریک ایون (Break-Even)",
])

with tabs[0]:
    st.subheader(f"{panic_label} — KSE-100، KMI-30 اور All-Shariah پر فوری اثر انداز خبریں")
    if not panic_news:
        st.success("اس وقت کوئی ہنگامی یا پینک نیوز موجود نہیں ہے۔")
    for i, item in enumerate(panic_news, 1):
        with st.expander(f"#{i} | {item['Title']}", expanded=(i <= 3)):
            st.markdown(f"- **🟢 متوقع فائدہ (Winners):** {item['Winners']}")
            st.markdown(f"- **🔴 متوقع نقصان / احتیاط (Losers):** {item['Losers']}")
            st.markdown(f"- [مکمل خبر پڑھیں]({item['Link']})")

with tabs[1]:
    st.subheader("📰 جنرل بزنس اور کارپوریٹ نیوز (غیر ہنگامی خبریں)")
    for i, item in enumerate(general_news, 1):
        st.markdown(f"**{i}.** [{item['Title']}]({item['Link']})")

with tabs[2]:
    st.subheader("KSE-100، KMI-30 اور KMI All-Share — متوقع رویہ اور 3×3 سپورٹ و ریزسٹنس")
    st.warning(idx_alert)
    c1, c2, c3 = st.columns(3)
    for col, k in zip([c1, c2, c3], ["KSE100", "KMI30", "KMIALLSHR"]):
        d = indices.get(k, {})
        col.metric(k, f"{d.get('value', 0):,.2f}", f"{d.get('change', 0):+.2f} ({d.get('pct', 0):+.2f}%)")
    sel_i = st.selectbox("کل کے 3 سپورٹ (S1-S3) اور 3 ریزسٹنس (R1-R3) کے لیے انڈیکس منتخب کریں:", ["KSE100", "KMI30", "KMIALLSHR"])
    piv = compute_3x3_pivots(indices.get(sel_i, {}).get("value", 0))
    if not piv.empty:
        st.dataframe(piv, use_container_width=True)

with tabs[3]:
    st.subheader(f"🔥 سیکٹر روٹیشن اور الفا لیڈرز (ڈیٹا سورس: {data_src})")
    if not sec_df.empty:
        top_s = sec_df.iloc[0]
        bot_s = sec_df.iloc[-1]
        m1, m2, m3 = st.columns(3)
        m1.metric("🟢 سب سے مضبوط سیکٹر (Inflow)", top_s["Sector"], f"{top_s['Avg_Chg_%']:+.2f}% | لیڈر: {top_s['Leader']}")
        m2.metric("🔴 سب سے کمزور سیکٹر (Outflow)", bot_s["Sector"], f"{bot_s['Avg_Chg_%']:+.2f}%")
        m3.metric("🎯 اگلے ممکنہ کیچ اپ شیئرز", top_s["Next_CatchUp"], f"Alpha: {top_s['Alpha_vs_KSE100']:+.2f}%")
        st.dataframe(sec_df, use_container_width=True)
    else:
        st.warning("سیکٹر ڈیٹا لوڈ نہیں ہو سکا، اوپر '🔄 لائیو ڈیٹا ریفریش کریں' بٹن دبائیں۔")

    st.subheader("🚀 ریڈ مارکیٹ میں بھی اوپر جانے والے الفا لیڈرز")
    if not alpha_df.empty:
        st.dataframe(alpha_df, use_container_width=True)
    else:
        st.info("اس وقت +1.2% سے اوپر کوئی الفا لیڈر نہیں ملا۔")

with tabs[4]:
    st.subheader(f"تگڑی انٹرا ڈے، سوئنگ اور فلٹرڈ اسکالپنگ کالز (ڈیٹا فیڈ: {data_src})")
    if st.button("🚀 تازہ لائیو مارکیٹ اسکین چلائیں"):
        with st.spinner("ٹربو اسکینر تمام شیئرز کا لائیو تجزیہ کر رہا ہے (4-6 سیکنڈ)..."):
            intra_df, swing_df, scalp_df = scan_all_buckets(mw_df, cfg)
            st.session_state["scan_results"] = (intra_df, swing_df, scalp_df)

    if "scan_results" in st.session_state:
        intra_df, swing_df, scalp_df = st.session_state["scan_results"]
        st.markdown("### 1️⃣ انٹرا ڈے کالز (Intraday Calls)")
        st.dataframe(intra_df, use_container_width=True)
        st.markdown("### 2️⃣ سوئنگ کالز (Swing Calls)")
        st.dataframe(swing_df, use_container_width=True)
        st.markdown("### 3️⃣ فلٹرڈ پینی اسکالپنگ (مضبوط فنڈامینٹلز اوپر)")
        st.dataframe(scalp_df, use_container_width=True)
    else:
        st.info("لائیو یا کلوزنگ کالز دیکھنے کے لیے اوپر **'🚀 تازہ لائیو مارکیٹ اسکین چلائیں'** بٹن دبائیں۔")

with tabs[5]:
    st.subheader("🔬 اسٹاک 360° مکمل انالیسز (Technical + Fundamental + Elliott Wave)")
    c_sym, c_btn = st.columns([3, 1])
    with c_sym:
        sym = st.text_input("شیئر کا سمبل لکھیں (مثلاً OGDC, MEBL, LUCK, MLCF, SYS, KEL, PACE):", value="").upper().strip()
    with c_btn:
        st.write("")
        run_xray = st.button("🔍 360° ایکس رے دیکھیں", use_container_width=True)

    overlays = st.multiselect(
        "چارٹ اوورلے انڈیکیٹرز منتخب کریں:",
        ["EMA Ribbon (8,21,50,200)", "Ichimoku Cloud", "Williams Alligator", "Bollinger Bands", "Keltner Channels", "VWAP"],
        default=["EMA Ribbon (8,21,50,200)", "Ichimoku Cloud", "VWAP"],
    )
    sub_ind = st.selectbox("ذیلی پینل انڈیکیٹر منتخب کریں:", ["RSI", "MACD", "Stoch_K", "CCI", "Williams_R", "ADX", "ATR", "OBV", "AD_Line", "CMF", "Momentum_ROC"])

    if sym or run_xray:
        target_sym = sym if sym else "OGDC"
        res = cached_single_stock(target_sym, cfg, mw_df)
        if res:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("#### 📊 ٹیکنیکل سمری")
                st.write(f"**قیمت:** PKR {res['Price']} ({res.get('Chg_%', 0):+.2f}%) | **POC:** {res['POC']}")
                st.write(f"**ADX:** {res['ADX']} | **RSI:** {res['RSI']}")
                st.write(f"**وجہ:** {res['Why']}")
            with c2:
                st.markdown("#### 🏢 فنڈامینٹل ہیلتھ")
                st.write(f"**اسٹیٹس:** {res['Fund_Tag']} ({res['Fund_Score']}/100)")
                st.write(f"**P/E:** {res['PE']} | **EPS:** {res['EPS']}")
                st.write(f"**Free Float:** {res['Free_Float']}")
            with c3:
                st.markdown("#### 🌊 ایلیٹ ویو (Elliott Wave)")
                st.write(f"**مرحلہ:** {res['Elliott_Stage']}")
                st.write(f"**متوقع ہدف:** {res['Elliott_Target']}")
                st.write(f"**انویلیڈیشن:** {res['Elliott_Invalid']}")
            st.success(
                f"**ٹریڈ پلان:** Entry: `{res['Entry_Zone']}` | SL: `{res['Stop_Loss']}` | TP1: `{res['TP1']}` | TP2: `{res['TP2']}` | Intraday BE: `{res['BE_Intraday']}` | Swing BE: `{res['BE_Swing']}`"
            )
            df_c = res["df"].tail(100)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05)
            fig.add_trace(go.Candlestick(x=df_c["Date"], open=df_c["Open"], high=df_c["High"], low=df_c["Low"], close=df_c["Close"], name=target_sym), row=1, col=1)
            if "EMA Ribbon (8,21,50,200)" in overlays:
                for sp, cl in [(8, "cyan"), (21, "orange"), (50, "magenta"), (200, "white")]:
                    fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c[f"EMA_{sp}"], name=f"EMA {sp}", line=dict(width=1.1, color=cl)), row=1, col=1)
            if "Ichimoku Cloud" in overlays:
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["Tenkan"], name="Tenkan", line=dict(width=1, color="blue")), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["Kijun"], name="Kijun", line=dict(width=1, color="red")), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["Senkou_A"], name="Senkou A", line=dict(width=0.7, color="green")), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["Senkou_B"], name="Senkou B", fill="tonexty", line=dict(width=0.7, color="lightgreen")), row=1, col=1)
            if "Williams Alligator" in overlays:
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["Alligator_Jaw"], name="Jaw (13)", line=dict(color="blue")), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["Alligator_Teeth"], name="Teeth (8)", line=dict(color="red")), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["Alligator_Lips"], name="Lips (5)", line=dict(color="green")), row=1, col=1)
            if "Bollinger Bands" in overlays:
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["BB_Upper"], name="BB Upper", line=dict(dash="dot", color="gray")), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["BB_Lower"], name="BB Lower", line=dict(dash="dot", color="gray")), row=1, col=1)
            if "Keltner Channels" in overlays:
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["KC_Upper"], name="KC Upper", line=dict(dash="dash", color="teal")), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["KC_Lower"], name="KC Lower", line=dict(dash="dash", color="teal")), row=1, col=1)
            if "VWAP" in overlays:
                fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c["VWAP"], name="VWAP", line=dict(width=1.5, color="yellow")), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_c["Date"], y=df_c[sub_ind], name=sub_ind, line=dict(color="deepskyblue")), row=2, col=1)
            fig.update_layout(height=650, xaxis_rangeslider_visible=False, template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("اس سمبل کا ڈیٹا دستیاب نہیں ہے، درست PSX سمبل درج کریں۔")
    else:
        st.info("کسی بھی شیئر کا چارٹ اور 360° انالیسز دیکھنے کے لیے اوپر باکس میں سمبل لکھیں (مثلاً **PACE** یا **OGDC**)۔")

with tabs[6]:
    render_breakeven_and_averaging_tab()
