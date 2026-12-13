import streamlit as st
from psx_ahl_charges_calculator import (
    AHLFeeConfig,
    calculate_averaged_position,
    calculate_breakeven_price,
    calculate_round_trip_pnl,
)

def render_breakeven_and_averaging_tab():
    st.subheader("🧮 بریک ایون (Break-Even) اور پوزیشن ایوریجنگ کیلکولیٹر (Arif Habib Limited)")
    sst_choice = st.selectbox("صوبائی سیلز ٹیکس (SST):", ["15% (سندھ / کراچی ہیڈ آفس)", "16% (پنجاب PRA)"], key="ahl_sst")
    cfg = AHLFeeConfig(sst_rate=0.15 if "15%" in sst_choice else 0.16)

    sub_be, sub_avg = st.tabs(["1️⃣ سنگل ٹریڈ بریک ایون و P&L", "2️⃣ ملٹی انٹری ایوریجنگ (Averaging Down)"])

    with sub_be:
        c1, c2, c3 = st.columns(3)
        qty = c1.number_input("شیئرز کی تعداد (Quantity):", min_value=1, value=1000, step=100, key="be_qty")
        buy_p = c2.number_input("قیمتِ خرید (Buy Price PKR):", min_value=0.01, value=18.50, step=0.10, key="be_buy")
        sell_p = c3.number_input("متوقع قیمتِ فروخت (Sell Price PKR):", min_value=0.01, value=19.20, step=0.10, key="be_sell")

        c4, c5 = st.columns(2)
        is_intra = c4.checkbox("انٹرا ڈے ٹریڈ (ایک ہی دن خرید و فروخت — ایک طرفہ کمیشن معاف)", value=True, key="be_intra")
        is_filer = c5.checkbox("ٹیکس فائلر (15% CGT — ان چیک کرنے پر 45% Non-Filer)", value=True, key="be_filer")

        be_price = calculate_breakeven_price(int(qty), float(buy_p), is_intraday=is_intra, config=cfg)
        pnl = calculate_round_trip_pnl(int(qty), float(buy_p), float(sell_p), is_intraday=is_intra, is_filer=is_filer, config=cfg)

        m1, m2, m3 = st.columns(3)
        m1.metric("اصل بریک ایون ریٹ (Exact Break-Even)", f"PKR {be_price:.4f}")
        m2.metric("کل چارجز (Commission + SST + CDC + Reg)", f"PKR {pnl['total_trading_charges']:,.2f}")
        m3.metric("خالص منافع / نقصان (CGT کے بعد)", f"PKR {pnl['net_profit_after_cgt']:,.2f}", f"{pnl['net_roi_percent']:.2f}%")

    with sub_avg:
        num_lots = st.number_input("کتنی بار خریداری کی ہے؟ (تعدادِ لاٹس):", min_value=2, max_value=10, value=2, step=1, key="avg_lots")
        entries = []
        for i in range(int(num_lots)):
            col_q, col_p = st.columns(2)
            q_i = col_q.number_input(f"لاٹ #{i+1} شیئرز کی تعداد:", min_value=1, value=500, step=100, key=f"avg_q_{i}")
            p_i = col_p.number_input(f"لاٹ #{i+1} قیمتِ خرید (PKR):", min_value=0.01, value=max(1.0, 25.0 - i * 2.0), step=0.10, key=f"avg_p_{i}")
            entries.append((int(q_i), float(p_i)))

        tot_sh = sum(q for q, _ in entries)
        intra_sh = st.number_input(f"کل {tot_sh} شیئرز میں سے آج کتنے خریدے گئے ہیں (Intraday Waiver کے لیے):", min_value=0, max_value=tot_sh, value=0, step=100, key="avg_intra")

        avg_res = calculate_averaged_position(entries=entries, intraday_qty=int(intra_sh), config=cfg)
        a1, a2, a3 = st.columns(3)
        a1.metric("نیا اصل بریک ایون ریٹ (Exact Break-Even)", f"PKR {avg_res['exact_breakeven_sell_price']:.4f}")
        a2.metric("اوسط قیمت (چارجز سمیت)", f"PKR {avg_res['net_avg_buy_price_with_fees']:.4f}", f"خام اوسط: {avg_res['raw_avg_price']:.4f}")
        a3.metric("کل سرمایہ کاری و چارجز", f"PKR {avg_res['total_capital_invested']:,.2f}", f"خرید چارجز: PKR {avg_res['total_buy_charges']:,.2f}")
