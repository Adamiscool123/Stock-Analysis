import argparse
import contextlib
import csv
import io
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf


JOURNAL_PATH = Path("options_journal.csv")
RISK_FREE_RATE = 0.04
CONTRACT_MULTIPLIER = 100


@dataclass
class OptionContract:
    ticker: str
    expiration: str
    option_type: str
    contract_symbol: str
    strike: float
    underlying_price: float
    bid: float | None
    ask: float | None
    mid: float | None
    spread_pct: float | None
    volume: int
    open_interest: int
    implied_volatility: float | None
    dte: int
    moneyness: float | None
    break_even: float | None
    delta: float | None
    gamma: float | None
    theta: float | None
    vega: float | None
    reject_reason: str | None


@dataclass
class TradeIdea:
    ticker: str
    direction: str
    strategy: str
    verdict: str
    long_contract: OptionContract | None = None
    short_contract: OptionContract | None = None
    net_debit: float | None = None
    max_loss: float | None = None
    max_profit: float | None = None
    break_even: float | None = None
    required_move_pct: float | None = None
    theta_per_day: float | None = None
    iv_level: float | None = None
    position_size: int = 0
    account_risk_pct: float | None = None
    reason: str = ""


def safe_call(func, default=None):
    try:
        return func()
    except Exception:
        return default


def quiet_call(func, default=None):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return safe_call(func, default)


def to_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def to_int(value, default=0):
    value = to_float(value)
    if value is None:
        return default
    return int(value)


def clamp(value, low=0.0, high=1.0):
    if value is None:
        return None
    return max(low, min(high, value))


def safe_div(numerator, denominator):
    numerator = to_float(numerator)
    denominator = to_float(denominator)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def format_money(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"${value:,.2f}"


def format_number(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"{value:,.2f}"


def format_percent(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def print_section(title):
    print()
    print(title)
    print("-" * len(title))


def normal_cdf(value):
    return 0.5 * (1 + math.erf(value / math.sqrt(2)))


def normal_pdf(value):
    return math.exp(-0.5 * value * value) / math.sqrt(2 * math.pi)


def black_scholes_greeks(underlying, strike, dte, iv, option_type):
    underlying = to_float(underlying)
    strike = to_float(strike)
    iv = to_float(iv)

    if underlying is None or strike is None or iv is None:
        return None, None, None, None
    if underlying <= 0 or strike <= 0 or dte <= 0 or iv <= 0:
        return None, None, None, None

    t = dte / 365
    sqrt_t = math.sqrt(t)
    d1 = (math.log(underlying / strike) + (RISK_FREE_RATE + 0.5 * iv * iv) * t) / (
        iv * sqrt_t
    )
    d2 = d1 - iv * sqrt_t
    pdf = normal_pdf(d1)

    if option_type == "call":
        delta = normal_cdf(d1)
        theta = (
            -(underlying * pdf * iv) / (2 * sqrt_t)
            - RISK_FREE_RATE * strike * math.exp(-RISK_FREE_RATE * t) * normal_cdf(d2)
        ) / 365
    else:
        delta = normal_cdf(d1) - 1
        theta = (
            -(underlying * pdf * iv) / (2 * sqrt_t)
            + RISK_FREE_RATE * strike * math.exp(-RISK_FREE_RATE * t) * normal_cdf(-d2)
        ) / 365

    gamma = pdf / (underlying * iv * sqrt_t)
    vega = underlying * pdf * sqrt_t / 100
    return delta, gamma, theta, vega


def get_underlying_price(stock):
    fast_info = quiet_call(lambda: stock.fast_info, None)
    for key in ("last_price", "regular_market_price"):
        value = to_float(quiet_call(lambda key=key: getattr(fast_info, key), None))
        if value is not None:
            return value
        value = to_float(quiet_call(lambda key=key: fast_info.get(key), None))
        if value is not None:
            return value

    info = quiet_call(lambda: stock.info, {}) or {}
    for key in ("currentPrice", "regularMarketPrice", "previousClose"):
        value = to_float(info.get(key))
        if value is not None:
            return value

    history = quiet_call(lambda: stock.history(period="5d"), pd.DataFrame())
    if isinstance(history, pd.DataFrame) and not history.empty and "Close" in history:
        return to_float(history["Close"].dropna().iloc[-1])
    return None


def expiration_dte(expiration):
    try:
        exp_date = datetime.strptime(expiration, "%Y-%m-%d").date()
    except ValueError:
        return None
    return (exp_date - date.today()).days


def option_reject_reason(contract):
    reasons = []

    if contract.mid is None or contract.mid <= 0:
        reasons.append("No usable bid/ask")
    if contract.spread_pct is None:
        reasons.append("Spread unavailable")
    elif contract.spread_pct > 0.15:
        reasons.append("Spread too wide")
    if contract.volume < 100 and contract.open_interest < 500:
        reasons.append("Low liquidity")
    if contract.dte < 7:
        reasons.append("Too close to expiration")
    if contract.dte > 90:
        reasons.append("Too slow for short-term trade")

    return "; ".join(reasons) if reasons else None


def build_contract(ticker, expiration, option_type, row, underlying_price):
    strike = to_float(row.get("strike"))
    bid = to_float(row.get("bid"))
    ask = to_float(row.get("ask"))
    last_price = to_float(row.get("lastPrice"))
    iv = to_float(row.get("impliedVolatility"))
    dte = expiration_dte(expiration)

    if strike is None or underlying_price is None or dte is None:
        return None

    mid = None
    if bid is not None and ask is not None and bid >= 0 and ask > 0:
        mid = (bid + ask) / 2
    elif last_price is not None and last_price > 0:
        mid = last_price

    spread_pct = None
    if bid is not None and ask is not None and mid is not None and mid > 0:
        spread_pct = (ask - bid) / mid

    if option_type == "call":
        moneyness = (underlying_price - strike) / underlying_price
        break_even = strike + mid if mid is not None else None
    else:
        moneyness = (strike - underlying_price) / underlying_price
        break_even = strike - mid if mid is not None else None

    delta, gamma, theta, vega = black_scholes_greeks(
        underlying_price,
        strike,
        dte,
        iv,
        option_type,
    )

    contract = OptionContract(
        ticker=ticker,
        expiration=expiration,
        option_type=option_type,
        contract_symbol=str(row.get("contractSymbol", "")),
        strike=strike,
        underlying_price=underlying_price,
        bid=bid,
        ask=ask,
        mid=mid,
        spread_pct=spread_pct,
        volume=to_int(row.get("volume")),
        open_interest=to_int(row.get("openInterest")),
        implied_volatility=iv,
        dte=dte,
        moneyness=moneyness,
        break_even=break_even,
        delta=delta,
        gamma=gamma,
        theta=theta,
        vega=vega,
        reject_reason=None,
    )
    contract.reject_reason = option_reject_reason(contract)
    return contract


# 1. Options chain scanner
def scan_options(ticker, min_dte=7, max_dte=90, include_rejected=False):
    ticker = ticker.upper()
    stock = yf.Ticker(ticker)
    underlying_price = get_underlying_price(stock)
    if underlying_price is None:
        return [], f"No usable underlying price for {ticker}."

    expirations = quiet_call(lambda: stock.options, ()) or ()
    contracts = []

    for expiration in expirations:
        dte = expiration_dte(expiration)
        if dte is None:
            continue
        # Fetch a small buffer so rejected contracts can explain why they failed.
        if dte < min_dte - 7 or dte > max_dte + 30:
            continue

        chain = quiet_call(lambda expiration=expiration: stock.option_chain(expiration), None)
        if chain is None:
            continue

        for option_type, frame in (("call", chain.calls), ("put", chain.puts)):
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                continue
            for _, row in frame.iterrows():
                contract = build_contract(ticker, expiration, option_type, row, underlying_price)
                if contract is None:
                    continue
                if contract.dte < min_dte or contract.dte > max_dte:
                    range_reason = "Outside requested DTE range"
                    if contract.reject_reason:
                        contract.reject_reason = f"{contract.reject_reason}; {range_reason}"
                    else:
                        contract.reject_reason = range_reason
                if include_rejected or contract.reject_reason is None:
                    contracts.append(contract)

    return contracts, None


def realized_volatility(ticker, window=30):
    history = quiet_call(lambda: yf.Ticker(ticker).history(period="1y"), pd.DataFrame())
    if not isinstance(history, pd.DataFrame) or history.empty or "Close" not in history:
        return None

    close = pd.to_numeric(history["Close"], errors="coerce").dropna()
    if len(close) < window + 1:
        return None

    returns = close.pct_change().dropna().tail(window)
    if returns.empty:
        return None
    return to_float(returns.std() * math.sqrt(252))


# 4. IV rank / percentile module
def compute_iv_stats(ticker, contracts, selected_iv=None):
    ivs = sorted(
        contract.implied_volatility
        for contract in contracts
        if contract.implied_volatility is not None
        and 0.05 <= contract.implied_volatility <= 3.00
        and contract.reject_reason is None
    )
    if not ivs:
        return {
            "current_iv": selected_iv,
            "iv_min": None,
            "iv_max": None,
            "iv_rank": None,
            "iv_percentile": None,
            "realized_volatility": realized_volatility(ticker),
            "iv_vs_realized": None,
            "note": "IV unavailable from scanned chains.",
        }

    current_iv = selected_iv if selected_iv is not None else ivs[len(ivs) // 2]
    iv_min = float(pd.Series(ivs).quantile(0.05))
    iv_max = float(pd.Series(ivs).quantile(0.95))
    iv_rank = safe_div(current_iv - iv_min, iv_max - iv_min)
    iv_percentile = len([iv for iv in ivs if iv <= current_iv]) / len(ivs)
    realized = realized_volatility(ticker)
    iv_vs_realized = current_iv - realized if realized is not None else None

    return {
        "current_iv": current_iv,
        "iv_min": iv_min,
        "iv_max": iv_max,
        "iv_rank": clamp(iv_rank),
        "iv_percentile": iv_percentile,
        "realized_volatility": realized,
        "iv_vs_realized": iv_vs_realized,
        "note": "IV rank/percentile is a chain proxy, not true historical IV rank.",
    }


def import_stock_model():
    try:
        from stock_analyzer import build_analysis, build_short_setup
    except Exception:
        return None, None
    return build_analysis, build_short_setup


def directional_context(ticker):
    build_analysis, build_short_setup = import_stock_model()
    if build_analysis is None or build_short_setup is None:
        return {
            "analysis": None,
            "short_setup": None,
            "long_signal": "UNKNOWN",
            "short_signal": "UNKNOWN",
            "bias": "none",
            "reason": "Could not import stock_analyzer.py.",
        }

    analysis = build_analysis(ticker, False)
    short_setup = build_short_setup(analysis)
    long_signal = analysis.get("signal", "UNKNOWN")
    short_signal = short_setup.get("signal", "UNKNOWN")

    if long_signal == "BUY" or "BUY CANDIDATE" in long_signal:
        bias = "bullish"
        reason = long_signal
    elif short_signal == "SHORT SETUP":
        bias = "bearish"
        reason = short_signal
    elif "EXPENSIVE" in long_signal and "NO SHORT" in short_signal:
        bias = "no_trade"
        reason = "Strong/expensive long setup, but short is not confirmed."
    elif "SHORT WATCH" in short_signal:
        bias = "bearish_watch"
        reason = short_signal
    elif "BEARISH" in long_signal or "AVOID" in long_signal:
        bias = "avoid_long"
        reason = long_signal
    else:
        bias = "no_trade"
        reason = "No clear long or short edge."

    return {
        "analysis": analysis,
        "short_setup": short_setup,
        "long_signal": long_signal,
        "short_signal": short_signal,
        "bias": bias,
        "reason": reason,
    }


def contract_score(contract, target_delta, target_dte=45):
    if contract.mid is None or contract.delta is None:
        return -1
    delta_score = 1 - min(abs(abs(contract.delta) - target_delta) / 0.35, 1)
    dte_score = 1 - min(abs(contract.dte - target_dte) / 30, 1)
    spread_score = 1 - min((contract.spread_pct or 0.15) / 0.15, 1)
    liquidity_score = min((contract.volume + contract.open_interest) / 5000, 1)
    return (
        delta_score * 0.40
        + dte_score * 0.25
        + spread_score * 0.20
        + liquidity_score * 0.15
    )


def choose_long_contract(contracts, option_type):
    if option_type == "call":
        candidates = [
            contract
            for contract in contracts
            if contract.option_type == "call"
            and contract.reject_reason is None
            and contract.delta is not None
            and 0.45 <= contract.delta <= 0.70
            and 30 <= contract.dte <= 60
        ]
    else:
        candidates = [
            contract
            for contract in contracts
            if contract.option_type == "put"
            and contract.reject_reason is None
            and contract.delta is not None
            and -0.70 <= contract.delta <= -0.45
            and 30 <= contract.dte <= 60
        ]

    if not candidates:
        return None
    return max(candidates, key=lambda contract: contract_score(contract, 0.55))


def choose_spread_short_leg(contracts, long_contract):
    same_chain = [
        contract
        for contract in contracts
        if contract.option_type == long_contract.option_type
        and contract.expiration == long_contract.expiration
        and contract.reject_reason is None
        and contract.mid is not None
    ]

    if long_contract.option_type == "call":
        candidates = [
            contract
            for contract in same_chain
            if contract.strike > long_contract.strike
            and contract.delta is not None
            and 0.20 <= contract.delta <= 0.40
        ]
        return min(candidates, key=lambda contract: contract.strike) if candidates else None

    candidates = [
        contract
        for contract in same_chain
        if contract.strike < long_contract.strike
        and contract.delta is not None
        and -0.40 <= contract.delta <= -0.20
    ]
    return max(candidates, key=lambda contract: contract.strike) if candidates else None


# 3. Risk/reward calculator
def build_trade_idea(
    ticker,
    direction,
    strategy,
    long_contract,
    account_size,
    risk_fraction,
    short_contract=None,
    reason="",
):
    if long_contract is None or long_contract.mid is None:
        return TradeIdea(ticker, direction, strategy, "REJECT - no usable contract", reason=reason)

    if strategy in {"long_call", "long_put"}:
        net_debit = long_contract.mid
        max_loss = net_debit * CONTRACT_MULTIPLIER
        max_profit = None
        break_even = long_contract.break_even
        theta_per_day = long_contract.theta * CONTRACT_MULTIPLIER if long_contract.theta else None
    else:
        if short_contract is None or short_contract.mid is None:
            return TradeIdea(
                ticker,
                direction,
                strategy,
                "REJECT - no usable spread short leg",
                long_contract=long_contract,
                reason=reason,
            )
        net_debit = long_contract.mid - short_contract.mid
        if net_debit <= 0:
            return TradeIdea(
                ticker,
                direction,
                strategy,
                "REJECT - spread debit unavailable",
                long_contract=long_contract,
                short_contract=short_contract,
                reason=reason,
            )
        width = abs(short_contract.strike - long_contract.strike)
        max_loss = net_debit * CONTRACT_MULTIPLIER
        max_profit = (width - net_debit) * CONTRACT_MULTIPLIER
        theta = (long_contract.theta or 0) - (short_contract.theta or 0)
        theta_per_day = theta * CONTRACT_MULTIPLIER
        if strategy == "bull_call_spread":
            break_even = long_contract.strike + net_debit
        else:
            break_even = long_contract.strike - net_debit

    if direction == "bullish":
        required_move_pct = safe_div(break_even - long_contract.underlying_price, long_contract.underlying_price)
    else:
        required_move_pct = safe_div(break_even - long_contract.underlying_price, long_contract.underlying_price)

    risk_budget = account_size * risk_fraction
    position_size = int(risk_budget // max_loss) if max_loss and max_loss > 0 else 0
    account_risk_pct = safe_div(max_loss * max(position_size, 1), account_size)

    verdict = "ACCEPTABLE SETUP"
    if position_size < 1:
        verdict = "REJECT - one contract exceeds risk budget"
    elif required_move_pct is not None and abs(required_move_pct) > 0.15:
        verdict = "REJECT - needs too large a move"
    elif long_contract.reject_reason:
        verdict = f"REJECT - {long_contract.reject_reason}"

    return TradeIdea(
        ticker=ticker,
        direction=direction,
        strategy=strategy,
        verdict=verdict,
        long_contract=long_contract,
        short_contract=short_contract,
        net_debit=net_debit,
        max_loss=max_loss,
        max_profit=max_profit,
        break_even=break_even,
        required_move_pct=required_move_pct,
        theta_per_day=theta_per_day,
        iv_level=long_contract.implied_volatility,
        position_size=position_size,
        account_risk_pct=account_risk_pct,
        reason=reason,
    )


# 2. Contract picker based on long/short signal
def recommend_trade(ticker, account_size=10_000, risk_fraction=0.01):
    context = directional_context(ticker)
    contracts, error = scan_options(ticker, 7, 90, include_rejected=True)
    if error:
        return context, None, None, error

    valid_contracts = [contract for contract in contracts if contract.reject_reason is None]
    if not valid_contracts:
        return context, None, compute_iv_stats(ticker, contracts), "No liquid contracts passed filters."

    bias = context["bias"]
    reason = context["reason"]

    if bias in {"no_trade", "avoid_long"}:
        return context, None, compute_iv_stats(ticker, valid_contracts), reason

    if bias == "bullish":
        long_contract = choose_long_contract(valid_contracts, "call")
        if long_contract is None:
            return context, None, compute_iv_stats(ticker, valid_contracts), "No preferred call found."
        iv_stats = compute_iv_stats(ticker, valid_contracts, long_contract.implied_volatility)
        high_iv = (iv_stats["iv_percentile"] or 0) > 0.70 or (iv_stats["iv_vs_realized"] or 0) > 0.20
        if high_iv:
            short_leg = choose_spread_short_leg(valid_contracts, long_contract)
            strategy = "bull_call_spread"
        else:
            short_leg = None
            strategy = "long_call"
        idea = build_trade_idea(
            ticker,
            "bullish",
            strategy,
            long_contract,
            account_size,
            risk_fraction,
            short_leg,
            reason,
        )
        return context, idea, iv_stats, None

    if bias in {"bearish", "bearish_watch"}:
        long_contract = choose_long_contract(valid_contracts, "put")
        if long_contract is None:
            return context, None, compute_iv_stats(ticker, valid_contracts), "No preferred put found."
        iv_stats = compute_iv_stats(ticker, valid_contracts, long_contract.implied_volatility)
        high_iv = (iv_stats["iv_percentile"] or 0) > 0.70 or (iv_stats["iv_vs_realized"] or 0) > 0.20
        if high_iv:
            short_leg = choose_spread_short_leg(valid_contracts, long_contract)
            strategy = "bear_put_spread"
        else:
            short_leg = None
            strategy = "long_put"
        idea = build_trade_idea(
            ticker,
            "bearish",
            strategy,
            long_contract,
            account_size,
            risk_fraction,
            short_leg,
            reason,
        )
        return context, idea, iv_stats, None

    return context, None, compute_iv_stats(ticker, valid_contracts), "No clear options bias."


def print_contract(contract):
    status = contract.reject_reason or "PASS"
    print(
        f"{contract.expiration} {contract.option_type.upper()} "
        f"{contract.strike:g} | bid {format_money(contract.bid)} "
        f"ask {format_money(contract.ask)} mid {format_money(contract.mid)} "
        f"spread {format_percent(contract.spread_pct)} vol {contract.volume} "
        f"OI {contract.open_interest} IV {format_percent(contract.implied_volatility)} "
        f"DTE {contract.dte} delta {format_number(contract.delta)} "
        f"BE {format_money(contract.break_even)} | {status}"
    )


def print_iv_stats(iv_stats):
    print_section("IV Analytics")
    print(f"Current IV: {format_percent(iv_stats['current_iv'])}")
    print(f"Chain IV Range Proxy: {format_percent(iv_stats['iv_min'])} to {format_percent(iv_stats['iv_max'])}")
    print(f"IV Rank Proxy: {format_percent(iv_stats['iv_rank'])}")
    print(f"IV Percentile Proxy: {format_percent(iv_stats['iv_percentile'])}")
    print(f"30D Realized Volatility: {format_percent(iv_stats['realized_volatility'])}")
    print(f"IV - Realized Volatility: {format_percent(iv_stats['iv_vs_realized'])}")
    print(iv_stats["note"])


def print_trade_idea(context, idea, iv_stats, error=None):
    print_section("Stock Model Context")
    print(f"Long Signal: {context['long_signal']}")
    print(f"Short Signal: {context['short_signal']}")
    print(f"Options Bias: {context['bias']}")
    print(f"Reason: {context['reason']}")

    if iv_stats:
        print_iv_stats(iv_stats)

    print_section("Trade Idea")
    if error:
        print(f"Verdict: NO TRADE - {error}")
        print(
            "For expensive momentum / mixed setups, no trade is often better than forcing calls or puts."
        )
        return
    if idea is None:
        print("Verdict: NO TRADE")
        return

    long_contract = idea.long_contract
    short_contract = idea.short_contract
    print(f"Trade Idea: {long_contract.ticker} {long_contract.expiration} {idea.strategy}")
    print(f"Long Leg: {long_contract.option_type.upper()} {long_contract.strike:g} at {format_money(long_contract.mid)}")
    if short_contract:
        print(f"Short Leg: {short_contract.option_type.upper()} {short_contract.strike:g} at {format_money(short_contract.mid)}")
    print(f"Premium Paid: {format_money(idea.net_debit)}")
    print(f"Max Loss: {format_money(idea.max_loss)} per spread/contract")
    print(f"Max Profit: {format_money(idea.max_profit)}")
    print(f"Break-even: {format_money(idea.break_even)}")
    print(f"Required Move: {format_percent(idea.required_move_pct)}")
    print(f"Days to Expiration: {long_contract.dte}")
    print(f"Theta per Day: {format_money(idea.theta_per_day)}")
    print(f"IV Level: {format_percent(idea.iv_level)}")
    print(f"Position Size: {idea.position_size} contract(s)")
    print(f"Risk as % of Account: {format_percent(idea.account_risk_pct)}")
    print(f"Verdict: {idea.verdict}")
    print(f"Reason: {idea.reason}")


# 5. Trade journal + grading system
JOURNAL_FIELDS = [
    "id",
    "opened_at",
    "closed_at",
    "ticker",
    "direction",
    "strategy",
    "strike",
    "short_strike",
    "expiration",
    "entry_price",
    "exit_price",
    "contracts",
    "dte",
    "iv_at_entry",
    "delta",
    "theta",
    "reason",
    "model_long_signal",
    "model_short_signal",
    "result",
    "mistake_tag",
    "pnl",
]


def read_journal(path=JOURNAL_PATH):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_journal(rows, path=JOURNAL_PATH):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=JOURNAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def next_trade_id(rows):
    ids = [to_int(row.get("id")) for row in rows]
    return str(max(ids, default=0) + 1)


def trade_pnl(entry_price, exit_price, contracts):
    entry_price = to_float(entry_price)
    exit_price = to_float(exit_price)
    contracts = to_int(contracts, 1)
    if entry_price is None or exit_price is None:
        return None
    return (exit_price - entry_price) * CONTRACT_MULTIPLIER * contracts


def add_journal_trade(args):
    rows = read_journal(args.journal)
    pnl = trade_pnl(args.entry_price, args.exit_price, args.contracts)
    row = {
        "id": next_trade_id(rows),
        "opened_at": datetime.now().isoformat(timespec="seconds"),
        "closed_at": datetime.now().isoformat(timespec="seconds") if args.exit_price else "",
        "ticker": args.ticker.upper(),
        "direction": args.direction,
        "strategy": args.strategy,
        "strike": args.strike,
        "short_strike": args.short_strike or "",
        "expiration": args.expiration,
        "entry_price": args.entry_price,
        "exit_price": args.exit_price or "",
        "contracts": args.contracts,
        "dte": args.dte or "",
        "iv_at_entry": args.iv or "",
        "delta": args.delta or "",
        "theta": args.theta or "",
        "reason": args.reason or "",
        "model_long_signal": args.long_signal or "",
        "model_short_signal": args.short_signal or "",
        "result": args.result or ("WIN" if pnl and pnl > 0 else "LOSS" if pnl and pnl < 0 else ""),
        "mistake_tag": args.mistake_tag or "",
        "pnl": "" if pnl is None else f"{pnl:.2f}",
    }
    rows.append(row)
    write_journal(rows, args.journal)
    print(f"Saved trade #{row['id']} to {args.journal}.")


def exit_journal_trade(args):
    rows = read_journal(args.journal)
    found = False
    for row in rows:
        if row.get("id") == str(args.id):
            found = True
            row["closed_at"] = datetime.now().isoformat(timespec="seconds")
            row["exit_price"] = args.exit_price
            pnl = trade_pnl(row.get("entry_price"), args.exit_price, row.get("contracts"))
            row["pnl"] = "" if pnl is None else f"{pnl:.2f}"
            row["result"] = args.result or ("WIN" if pnl and pnl > 0 else "LOSS" if pnl and pnl < 0 else "")
            if args.mistake_tag:
                row["mistake_tag"] = args.mistake_tag
            break

    if not found:
        print(f"Trade #{args.id} not found.")
        return

    write_journal(rows, args.journal)
    print(f"Updated trade #{args.id}.")


def group_stats(rows, key):
    groups = {}
    for row in rows:
        pnl = to_float(row.get("pnl"))
        if pnl is None:
            continue
        name = row.get(key) or "UNKNOWN"
        groups.setdefault(name, []).append(pnl)
    if not groups:
        return None, None
    averages = {name: sum(values) / len(values) for name, values in groups.items()}
    best = max(averages.items(), key=lambda item: item[1])
    worst = min(averages.items(), key=lambda item: item[1])
    return best, worst


def dte_bucket(value):
    value = to_float(value)
    if value is None:
        return "UNKNOWN"
    if value < 14:
        return "<14 DTE"
    if value <= 30:
        return "14-30 DTE"
    if value <= 60:
        return "31-60 DTE"
    return "61+ DTE"


def journal_stats(args):
    rows = read_journal(args.journal)
    closed = [row for row in rows if to_float(row.get("pnl")) is not None]
    if not closed:
        print(f"No closed trades found in {args.journal}.")
        return

    pnls = [to_float(row["pnl"]) for row in closed]
    wins = [pnl for pnl in pnls if pnl > 0]
    losses = [pnl for pnl in pnls if pnl < 0]
    win_rate = len(wins) / len(pnls)
    avg_win = sum(wins) / len(wins) if wins else 0
    avg_loss = sum(losses) / len(losses) if losses else 0
    profit_factor = safe_div(sum(wins), abs(sum(losses))) if losses else None
    expectancy = sum(pnls) / len(pnls)

    best_setup, worst_setup = group_stats(closed, "strategy")
    best_ticker, worst_ticker = group_stats(closed, "ticker")

    for row in closed:
        row["dte_bucket"] = dte_bucket(row.get("dte"))
    best_dte, worst_dte = group_stats(closed, "dte_bucket")
    best_direction, worst_direction = group_stats(closed, "direction")

    print_section("Trade Journal Stats")
    print(f"Closed Trades: {len(closed)}")
    print(f"Win Rate: {format_percent(win_rate)}")
    print(f"Average Win: {format_money(avg_win)}")
    print(f"Average Loss: {format_money(avg_loss)}")
    print(f"Profit Factor: {format_number(profit_factor)}")
    print(f"Expectancy: {format_money(expectancy)} per trade")
    print(f"Best Setup: {best_setup[0]} ({format_money(best_setup[1])})" if best_setup else "Best Setup: N/A")
    print(f"Worst Setup: {worst_setup[0]} ({format_money(worst_setup[1])})" if worst_setup else "Worst Setup: N/A")
    print(f"Best Ticker: {best_ticker[0]} ({format_money(best_ticker[1])})" if best_ticker else "Best Ticker: N/A")
    print(f"Worst Ticker: {worst_ticker[0]} ({format_money(worst_ticker[1])})" if worst_ticker else "Worst Ticker: N/A")
    print(f"Best DTE Bucket: {best_dte[0]} ({format_money(best_dte[1])})" if best_dte else "Best DTE Bucket: N/A")
    print(f"Worst DTE Bucket: {worst_dte[0]} ({format_money(worst_dte[1])})" if worst_dte else "Worst DTE Bucket: N/A")
    print(f"Best Direction: {best_direction[0]} ({format_money(best_direction[1])})" if best_direction else "Best Direction: N/A")
    print(f"Worst Direction: {worst_direction[0]} ({format_money(worst_direction[1])})" if worst_direction else "Worst Direction: N/A")


def command_scan(args):
    contracts, error = scan_options(args.ticker, args.min_dte, args.max_dte, args.include_rejected)
    if error:
        print(error)
        return

    contracts = sorted(
        contracts,
        key=lambda contract: (
            contract.reject_reason is not None,
            contract.dte,
            contract.option_type,
            contract.strike,
        ),
    )
    print_section(f"{args.ticker.upper()} Options Chain Scan")
    print(f"Contracts shown: {min(len(contracts), args.limit)} of {len(contracts)}")
    for contract in contracts[: args.limit]:
        print_contract(contract)
    print()
    print("Rejected contracts are excluded unless --include-rejected is used.")


def command_recommend(args):
    context, idea, iv_stats, error = recommend_trade(
        args.ticker,
        args.account_size,
        args.risk_pct,
    )
    print_trade_idea(context, idea, iv_stats, error)


def command_iv(args):
    contracts, error = scan_options(args.ticker, args.min_dte, args.max_dte, include_rejected=True)
    if error:
        print(error)
        return
    print_iv_stats(compute_iv_stats(args.ticker, contracts))


def build_parser():
    parser = argparse.ArgumentParser(description="Options scanner, picker, risk tool, and journal.")
    subparsers = parser.add_subparsers(dest="command")

    scan = subparsers.add_parser("scan")
    scan.add_argument("ticker")
    scan.add_argument("--min-dte", type=int, default=7)
    scan.add_argument("--max-dte", type=int, default=90)
    scan.add_argument("--include-rejected", action="store_true")
    scan.add_argument("--limit", type=int, default=40)
    scan.set_defaults(func=command_scan)

    recommend = subparsers.add_parser("recommend")
    recommend.add_argument("ticker")
    recommend.add_argument("--account-size", type=float, default=10_000)
    recommend.add_argument("--risk-pct", type=float, default=0.01)
    recommend.set_defaults(func=command_recommend)

    iv = subparsers.add_parser("iv")
    iv.add_argument("ticker")
    iv.add_argument("--min-dte", type=int, default=7)
    iv.add_argument("--max-dte", type=int, default=90)
    iv.set_defaults(func=command_iv)

    journal_add = subparsers.add_parser("journal-add")
    journal_add.add_argument("--journal", type=Path, default=JOURNAL_PATH)
    journal_add.add_argument("--ticker", required=True)
    journal_add.add_argument("--direction", required=True, choices=["bullish", "bearish"])
    journal_add.add_argument("--strategy", required=True)
    journal_add.add_argument("--strike", required=True)
    journal_add.add_argument("--short-strike")
    journal_add.add_argument("--expiration", required=True)
    journal_add.add_argument("--entry-price", required=True)
    journal_add.add_argument("--exit-price")
    journal_add.add_argument("--contracts", default="1")
    journal_add.add_argument("--dte")
    journal_add.add_argument("--iv")
    journal_add.add_argument("--delta")
    journal_add.add_argument("--theta")
    journal_add.add_argument("--reason")
    journal_add.add_argument("--long-signal")
    journal_add.add_argument("--short-signal")
    journal_add.add_argument("--result")
    journal_add.add_argument("--mistake-tag")
    journal_add.set_defaults(func=add_journal_trade)

    journal_exit = subparsers.add_parser("journal-exit")
    journal_exit.add_argument("id")
    journal_exit.add_argument("--journal", type=Path, default=JOURNAL_PATH)
    journal_exit.add_argument("--exit-price", required=True)
    journal_exit.add_argument("--result")
    journal_exit.add_argument("--mistake-tag")
    journal_exit.set_defaults(func=exit_journal_trade)

    stats = subparsers.add_parser("journal-stats")
    stats.add_argument("--journal", type=Path, default=JOURNAL_PATH)
    stats.set_defaults(func=journal_stats)

    return parser


def normalize_argv(argv):
    commands = {
        "scan",
        "recommend",
        "iv",
        "journal-add",
        "journal-exit",
        "journal-stats",
    }
    if len(argv) >= 2 and not argv[1].startswith("-") and argv[1] not in commands:
        return [argv[0], "recommend", *argv[1:]]
    return argv


def main():
    argv = normalize_argv(sys.argv)
    if len(argv) == 1:
        ticker = input("Enter ticker: ").strip().upper()
        argv = [argv[0], "recommend", ticker]

    parser = build_parser()
    args = parser.parse_args(argv[1:])
    if not hasattr(args, "func"):
        parser.print_help()
        return
    args.func(args)

    print()
    print(
        "Data source: yfinance. Options data may be delayed, incomplete, or wrong. "
        "Use this for screening and journaling, not execution-grade pricing."
    )


if __name__ == "__main__":
    main()
