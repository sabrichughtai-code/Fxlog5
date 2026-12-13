from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class AHLFeeConfig:
    commission_rate: float = 0.0015        # 0.15% of trade value
    min_commission_per_share: float = 0.03 # Rs. 0.03 per share (for stocks < Rs. 20)
    sst_rate: float = 0.15                 # 15% SST on commission (0.16 if Punjab branch applies)
    cdc_rate: float = 0.000036             # 0.0036% of trade value
    min_cdc_fee: float = 5.0               # Minimum Rs. 5.00 CDC fee
    regulatory_rate: float = 0.0000526     # ~0.00526% combined (PSX + NCCPL + SECP)
    cgt_rate_filer: float = 0.15           # 15% CGT for Filers
    cgt_rate_non_filer: float = 0.45       # Non-Filer CGT rate

def calculate_leg_charges(
    quantity: int,
    price: float,
    side: str = "BUY",
    is_intraday_close: bool = False,
    config: AHLFeeConfig = AHLFeeConfig(),
) -> Dict[str, float]:
    if quantity <= 0 or price <= 0:
        raise ValueError("Quantity and price must be greater than zero.")
    side_clean = side.strip().upper()
    if side_clean not in ("BUY", "SELL"):
        raise ValueError("side must be 'BUY' or 'SELL'")

    trade_value = quantity * price

    if is_intraday_close and side_clean == "SELL":
        commission = 0.0
    else:
        commission = max(trade_value * config.commission_rate, quantity * config.min_commission_per_share)

    sst = commission * config.sst_rate
    cdc_fee = max(config.min_cdc_fee, trade_value * config.cdc_rate)
    regulatory_fees = trade_value * config.regulatory_rate
    total_charges = commission + sst + cdc_fee + regulatory_fees

    net_cash_amount = (trade_value + total_charges) if side_clean == "BUY" else (trade_value - total_charges)
    effective_price = net_cash_amount / quantity

    return {
        "side": side_clean,
        "quantity": quantity,
        "price": round(price, 4),
        "trade_value": round(trade_value, 2),
        "commission": round(commission, 2),
        "sst": round(sst, 2),
        "cdc_fee": round(cdc_fee, 2),
        "regulatory_fees": round(regulatory_fees, 2),
        "total_charges": round(total_charges, 2),
        "net_cash_amount": round(net_cash_amount, 2),
        "effective_price": round(effective_price, 4),
    }

def calculate_round_trip_pnl(
    quantity: int,
    buy_price: float,
    sell_price: float,
    is_intraday: bool = True,
    is_filer: bool = True,
    custom_cgt_rate: float = None,
    config: AHLFeeConfig = AHLFeeConfig(),
) -> Dict[str, float]:
    buy_leg = calculate_leg_charges(quantity, buy_price, side="BUY", is_intraday_close=False, config=config)
    sell_leg = calculate_leg_charges(quantity, sell_price, side="SELL", is_intraday_close=is_intraday, config=config)

    total_buy_cost = buy_leg["net_cash_amount"]
    net_sell_proceeds = sell_leg["net_cash_amount"]
    total_trading_charges = buy_leg["total_charges"] + sell_leg["total_charges"]
    profit_before_cgt = net_sell_proceeds - total_buy_cost

    cgt_rate = custom_cgt_rate if custom_cgt_rate is not None else (config.cgt_rate_filer if is_filer else config.cgt_rate_non_filer)
    cgt_amount = (profit_before_cgt * cgt_rate) if profit_before_cgt > 0 else 0.0
    net_profit_after_cgt = profit_before_cgt - cgt_amount
    roi_percent = (net_profit_after_cgt / total_buy_cost) * 100

    return {
        "quantity": quantity,
        "buy_price": round(buy_price, 4),
        "sell_price": round(sell_price, 4),
        "is_intraday": is_intraday,
        "buy_charges": buy_leg["total_charges"],
        "sell_charges": sell_leg["total_charges"],
        "total_trading_charges": round(total_trading_charges, 2),
        "total_buy_cost": round(total_buy_cost, 2),
        "net_sell_proceeds": round(net_sell_proceeds, 2),
        "profit_before_cgt": round(profit_before_cgt, 2),
        "cgt_rate_applied": round(cgt_rate * 100, 2),
        "cgt_amount": round(cgt_amount, 2),
        "net_profit_after_cgt": round(net_profit_after_cgt, 2),
        "net_roi_percent": round(roi_percent, 4),
    }

def calculate_breakeven_price(
    quantity: int,
    buy_price: float,
    is_intraday: bool = True,
    config: AHLFeeConfig = AHLFeeConfig(),
) -> float:
    buy_leg = calculate_leg_charges(quantity, buy_price, side="BUY", is_intraday_close=False, config=config)
    target_net_proceeds = buy_leg["net_cash_amount"]
    low, high = buy_price, buy_price * 1.15
    for _ in range(60):
        mid = (low + high) / 2
        sell_leg = calculate_leg_charges(quantity, mid, side="SELL", is_intraday_close=is_intraday, config=config)
        if sell_leg["net_cash_amount"] < target_net_proceeds:
            low = mid
        else:
            high = mid
    return round(high, 4)

def calculate_averaged_position(
    entries: List[Tuple[int, float]],
    intraday_qty: int = 0,
    config: AHLFeeConfig = AHLFeeConfig(),
) -> Dict[str, float]:
    if not entries:
        raise ValueError("Entries list cannot be empty.")

    total_qty = 0
    raw_trade_value = 0.0
    total_buy_charges = 0.0
    total_buy_cost = 0.0

    for qty, price in entries:
        leg = calculate_leg_charges(qty, price, side="BUY", is_intraday_close=False, config=config)
        total_qty += qty
        raw_trade_value += leg["trade_value"]
        total_buy_charges += leg["total_charges"]
        total_buy_cost += leg["net_cash_amount"]

    if intraday_qty < 0 or intraday_qty > total_qty:
        raise ValueError("intraday_qty must be between 0 and total_qty.")

    raw_avg_price = raw_trade_value / total_qty
    net_avg_buy_price = total_buy_cost / total_qty
    commissionable_sell_qty = total_qty - intraday_qty

    def _net_sell_at_price(sell_p: float) -> float:
        sell_val = total_qty * sell_p
        if commissionable_sell_qty > 0:
            comm_val = commissionable_sell_qty * sell_p
            sell_comm = max(comm_val * config.commission_rate, commissionable_sell_qty * config.min_commission_per_share)
        else:
            sell_comm = 0.0
        sell_sst = sell_comm * config.sst_rate
        sell_cdc = max(config.min_cdc_fee, sell_val * config.cdc_rate)
        sell_reg = sell_val * config.regulatory_rate
        return sell_val - (sell_comm + sell_sst + sell_cdc + sell_reg)

    low = net_avg_buy_price * 0.95
    high = net_avg_buy_price * 1.15
    for _ in range(60):
        mid = (low + high) / 2
        if _net_sell_at_price(mid) < total_buy_cost:
            low = mid
        else:
            high = mid

    breakeven_sell_price = round(high, 4)
    estimated_sell_charges = round((total_qty * breakeven_sell_price) - total_buy_cost, 2)

    return {
        "total_shares": total_qty,
        "intraday_shares": intraday_qty,
        "raw_avg_price": round(raw_avg_price, 4),
        "net_avg_buy_price_with_fees": round(net_avg_buy_price, 4),
        "total_buy_charges": round(total_buy_charges, 2),
        "total_capital_invested": round(total_buy_cost, 2),
        "estimated_sell_charges_at_be": estimated_sell_charges,
        "exact_breakeven_sell_price": breakeven_sell_price,
    }
