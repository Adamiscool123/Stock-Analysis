import contextlib
import io
import math
import sys
from dataclasses import dataclass

import pandas as pd
import yfinance as yf


CATEGORY_WEIGHTS = {
    "Valuation": 0.22,
    "Fundamental Trend": 0.25,
    "Forward Expectations": 0.15,
    "Balance Sheet": 0.15,
    "Trend Strength": 0.15,
    "Entry Risk": 0.08,
}


@dataclass
class Metric:
    category: str
    name: str
    score: float | None
    weight: float
    detail: str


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


def is_valid_number(value):
    return to_float(value) is not None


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

    sign = "-" if value < 0 else ""
    value = abs(value)

    if value >= 1_000_000_000_000:
        return f"{sign}${value / 1_000_000_000_000:.2f}T"
    if value >= 1_000_000_000:
        return f"{sign}${value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{sign}${value / 1_000:.2f}K"
    return f"{sign}${value:,.2f}"


def format_number(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"{value:,.2f}"


def format_ratio(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def format_percent(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def print_section(title):
    print()
    print(title)
    print("-" * len(title))


def parse_position(value):
    if value is None:
        return None

    value = value.strip().lower()
    if value in {"yes", "y", "own", "owned", "long", "holding"}:
        return True
    if value in {"no", "n", "none", "not-owned", "not_owned", "cash"}:
        return False
    return None


def get_inputs():
    if len(sys.argv) > 1 and sys.argv[1].strip():
        ticker = sys.argv[1].strip().upper()
        owns_position = parse_position(sys.argv[2]) if len(sys.argv) > 2 else False
        return ticker, bool(owns_position)

    ticker = input("Enter ticker: ").strip().upper()
    try:
        owns_position = parse_position(input("Do you own this stock? yes/no: "))
    except EOFError:
        owns_position = False
    return ticker, bool(owns_position)


def get_info_number(info, *keys):
    for key in keys:
        value = to_float(info.get(key))
        if value is not None:
            return value
    return None


def get_fast_number(fast_info, *keys):
    if fast_info is None:
        return None

    for key in keys:
        value = to_float(quiet_call(lambda key=key: getattr(fast_info, key), None))
        if value is not None:
            return value

        value = to_float(quiet_call(lambda key=key: fast_info.get(key), None))
        if value is not None:
            return value

    return None


def clean_statement_row(frame, row_names):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.Series(dtype="float64")

    for row_name in row_names:
        if row_name in frame.index:
            row = pd.to_numeric(frame.loc[row_name], errors="coerce").dropna()
            return row.sort_index()

    return pd.Series(dtype="float64")


def latest_value(series):
    if series is None or series.empty:
        return None
    return to_float(series.sort_index().iloc[-1])


def oldest_latest(series):
    if series is None or len(series.dropna()) < 2:
        return None, None, None

    clean = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    if len(clean) < 2:
        return None, None, None

    oldest = to_float(clean.iloc[0])
    latest = to_float(clean.iloc[-1])
    periods = len(clean) - 1
    return oldest, latest, periods


def cagr(series):
    oldest, latest, periods = oldest_latest(series)
    if oldest is None or latest is None or periods is None:
        return None
    if oldest <= 0 or latest <= 0:
        return None
    return (latest / oldest) ** (1 / periods) - 1


def score_growth_rate(rate):
    rate = to_float(rate)
    if rate is None:
        return None
    if rate >= 0.15:
        return 0.90
    if rate >= 0.05:
        return 0.75
    if rate >= 0:
        return 0.60
    if rate >= -0.05:
        return 0.35
    return 0.15


def score_forward_growth(rate):
    rate = to_float(rate)
    if rate is None:
        return None
    if rate >= 0.20:
        return 0.90
    if rate >= 0.10:
        return 0.75
    if rate >= 0:
        return 0.60
    if rate >= -0.05:
        return 0.35
    return 0.15


def score_statement_trend(series):
    oldest, latest, periods = oldest_latest(series)
    if oldest is None or latest is None or periods is None:
        return None, None, "Not enough history"

    rate = cagr(series)
    if rate is not None:
        return score_growth_rate(rate), rate, f"{format_percent(rate)} CAGR"

    if latest > 0 and oldest <= 0:
        return 0.75, None, "Recovered from negative to positive"
    if latest <= 0 and oldest > 0:
        return 0.15, None, "Fell from positive to negative"
    if latest <= 0 and oldest <= 0:
        if latest > oldest:
            return 0.35, None, "Still negative, but improving"
        return 0.15, None, "Negative and getting worse"

    return None, None, "Trend unavailable"


def score_margin(margin):
    margin = to_float(margin)
    if margin is None:
        return None
    if margin >= 0.20:
        return 0.90
    if margin >= 0.10:
        return 0.75
    if margin >= 0:
        return 0.55
    return 0.15


def score_pe(pe, eps):
    pe = to_float(pe)
    eps = to_float(eps)
    if eps is not None and eps <= 0:
        return 0.10, "Negative EPS makes P/E risky"
    if pe is None or pe <= 0:
        return None, "P/E unavailable"
    if pe < 15:
        return 0.85, "Cheap P/E"
    if pe < 25:
        return 0.75, "Reasonable P/E"
    if pe < 40:
        return 0.55, "Somewhat expensive P/E"
    if pe < 70:
        return 0.35, "Expensive P/E"
    return 0.15, "Very expensive P/E"


def score_peg(peg, eps, growth_rate):
    peg = to_float(peg)
    eps = to_float(eps)
    growth_rate = to_float(growth_rate)

    if eps is not None and eps <= 0:
        return 0.10, "Negative EPS makes PEG risky"
    if growth_rate is not None and growth_rate <= 0:
        return 0.10, "No positive growth for PEG"
    if peg is None or peg <= 0:
        return None, "PEG unavailable"
    if peg < 0.50:
        return 0.75, "Very low PEG"
    if peg <= 1.20:
        return 0.95, "Strong PEG"
    if peg <= 2.00:
        return 0.65, "Fair PEG"
    if peg <= 3.00:
        return 0.35, "Expensive PEG"
    return 0.15, "Very expensive PEG"


def score_earnings_yield(earnings_yield, eps):
    earnings_yield = to_float(earnings_yield)
    eps = to_float(eps)
    if eps is not None and eps <= 0:
        return 0.10, "Negative earnings yield"
    if earnings_yield is None:
        return None, "Earnings yield unavailable"
    if earnings_yield >= 0.06:
        return 0.85, "Strong earnings yield"
    if earnings_yield >= 0.04:
        return 0.70, "Good earnings yield"
    if earnings_yield >= 0.025:
        return 0.50, "Average earnings yield"
    if earnings_yield >= 0.01:
        return 0.30, "Weak earnings yield"
    return 0.15, "Very weak earnings yield"


def score_target_upside(upside):
    upside = to_float(upside)
    if upside is None:
        return None, "Analyst target unavailable"
    if upside >= 0.25:
        return 0.85, "Large analyst target upside"
    if upside >= 0.10:
        return 0.70, "Positive analyst target upside"
    if upside >= -0.05:
        return 0.50, "Analyst target near current price"
    if upside >= -0.20:
        return 0.30, "Analyst target downside"
    return 0.15, "Large analyst target downside"


def score_debt_to_income(total_debt, net_income):
    total_debt = to_float(total_debt)
    net_income = to_float(net_income)

    if total_debt is None:
        return None, None, "Debt unavailable"
    if total_debt <= 0:
        return 0.95, 0.0, "No meaningful debt"
    if net_income is None:
        return None, None, "Net income unavailable"
    if net_income <= 0:
        return 0.15, None, "Debt while losing money"

    years = total_debt / net_income
    if years < 1:
        return 0.90, years, "Debt can be covered quickly"
    if years < 3:
        return 0.75, years, "Manageable debt"
    if years < 5:
        return 0.55, years, "Moderate debt load"
    if years < 8:
        return 0.35, years, "Heavy debt load"
    return 0.15, years, "Very heavy debt load"


def score_debt_trend(debt_series):
    oldest, latest, _ = oldest_latest(debt_series)
    if oldest is None or latest is None:
        return None, None, "Not enough debt history"
    if latest <= 0:
        return 0.90, None, "Debt is near zero"
    if oldest <= 0 and latest > 0:
        return 0.20, None, "Debt appeared from near zero"

    change = latest / oldest - 1
    if change <= -0.20:
        return 0.85, change, "Debt falling strongly"
    if change <= 0:
        return 0.70, change, "Debt falling"
    if change <= 0.25:
        return 0.50, change, "Debt rising mildly"
    if change <= 0.75:
        return 0.30, change, "Debt rising"
    return 0.15, change, "Debt rising fast"


def score_cash_debt(cash, total_debt, market_cap):
    cash = to_float(cash)
    total_debt = to_float(total_debt)
    market_cap = to_float(market_cap)

    if total_debt is None:
        return None, "Debt unavailable"
    if total_debt <= 0:
        return 0.90, "No meaningful debt"

    cash_to_debt = safe_div(cash, total_debt)
    if cash_to_debt is not None:
        if cash_to_debt >= 1:
            return 0.85, "Cash covers debt"
        if cash_to_debt >= 0.50:
            return 0.65, "Cash covers much of debt"
        if cash_to_debt >= 0.20:
            return 0.45, "Cash covers some debt"
        return 0.25, "Low cash compared with debt"

    debt_to_market_cap = safe_div(total_debt, market_cap)
    if debt_to_market_cap is None:
        return None, "Cash and market cap unavailable"
    if debt_to_market_cap < 0.05:
        return 0.85, "Debt is small vs market cap"
    if debt_to_market_cap < 0.15:
        return 0.65, "Debt is reasonable vs market cap"
    if debt_to_market_cap < 0.35:
        return 0.45, "Debt is noticeable vs market cap"
    return 0.20, "Debt is high vs market cap"


def estimate_number(frame, period, column):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    if period not in frame.index or column not in frame.columns:
        return None
    return to_float(frame.loc[period, column])


def estimate_growth(frame, current_period="0y", next_period="+1y"):
    growth = estimate_number(frame, next_period, "growth")
    if growth is not None:
        return growth

    current_value = estimate_number(frame, current_period, "avg")
    next_value = estimate_number(frame, next_period, "avg")
    if current_value is None or next_value is None or current_value <= 0:
        return None
    return next_value / current_value - 1


def score_eps_revisions(revisions):
    if not isinstance(revisions, pd.DataFrame) or revisions.empty:
        return None, "EPS revisions unavailable"

    row_name = "+1y" if "+1y" in revisions.index else "0y"
    if row_name not in revisions.index:
        return None, "EPS revisions unavailable"

    up = to_float(revisions.loc[row_name].get("upLast30days"))
    down = to_float(revisions.loc[row_name].get("downLast30days"))
    if up is None and down is None:
        return None, "EPS revisions unavailable"

    up = up or 0
    down = down or 0
    total = up + down
    if total == 0:
        return 0.50, "No meaningful EPS revisions"

    up_ratio = up / total
    if up_ratio >= 0.75:
        return 0.85, "EPS revisions mostly upward"
    if up_ratio >= 0.55:
        return 0.65, "EPS revisions slightly upward"
    if up_ratio >= 0.45:
        return 0.50, "EPS revisions balanced"
    if up_ratio >= 0.25:
        return 0.35, "EPS revisions slightly downward"
    return 0.15, "EPS revisions mostly downward"


def compute_rsi(close, period=14):
    if close is None or len(close) <= period:
        return None

    delta = close.diff().dropna()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = to_float(gains.tail(period).mean())
    avg_loss = to_float(losses.tail(period).mean())

    if avg_gain is None or avg_loss is None:
        return None
    if avg_loss == 0:
        return 100.0

    relative_strength = avg_gain / avg_loss
    return 100 - (100 / (1 + relative_strength))


def get_close_series(history):
    if not isinstance(history, pd.DataFrame) or history.empty or "Close" not in history:
        return pd.Series(dtype="float64")
    return pd.to_numeric(history["Close"], errors="coerce").dropna()


def get_return(close):
    if close is None or len(close) < 2:
        return None
    first = to_float(close.iloc[0])
    last = to_float(close.iloc[-1])
    if first is None or last is None or first <= 0:
        return None
    return last / first - 1


def score_sma_trend(price, sma_50, sma_200):
    if price is None or sma_50 is None or sma_200 is None:
        return None, "SMA trend unavailable"
    if price > sma_50 > sma_200:
        return 0.90, "Confirmed uptrend"
    if price > sma_200 and sma_50 > sma_200:
        return 0.75, "Positive trend"
    if price > sma_200:
        return 0.60, "Price above long-term trend"
    if price < sma_50 < sma_200:
        return 0.15, "Confirmed downtrend"
    if price < sma_200:
        return 0.30, "Price below long-term trend"
    return 0.50, "Mixed SMA trend"


def score_entry_risk(price_vs_200_sma, rsi):
    value = to_float(price_vs_200_sma)
    if value is None:
        return None, "Entry risk unavailable"

    if value > 0.60:
        score, detail = 0.20, "Extremely extended above 200 SMA"
    elif value > 0.40:
        score, detail = 0.35, "Very extended above 200 SMA"
    elif value > 0.20:
        score, detail = 0.55, "Somewhat extended above 200 SMA"
    elif value > -0.05:
        score, detail = 0.75, "Reasonable entry zone"
    else:
        score, detail = 0.40, "Weak trend / below key average"

    rsi = to_float(rsi)
    if rsi is not None and rsi > 75:
        score = min(score, 0.35)
        detail = f"{detail}; RSI is overbought"
    elif rsi is not None and rsi > 70:
        score = min(score, 0.50)
        detail = f"{detail}; RSI is hot"

    return score, detail


def score_rsi(rsi):
    rsi = to_float(rsi)
    if rsi is None:
        return None, "RSI unavailable"
    if 45 <= rsi <= 65:
        return 0.75, "Healthy RSI"
    if 35 <= rsi < 45:
        return 0.55, "Weak-neutral RSI"
    if 65 < rsi <= 75:
        return 0.55, "Strong but getting hot"
    if 30 <= rsi < 35:
        return 0.40, "Weak RSI"
    if rsi > 75:
        return 0.35, "Overbought RSI risk"
    return 0.25, "Oversold or falling RSI"


def score_52_week_position(position):
    position = to_float(position)
    if position is None:
        return None, "52-week position unavailable"
    if position >= 0.80:
        return 0.70, "Near 52-week high"
    if position >= 0.55:
        return 0.75, "Strong 52-week position"
    if position >= 0.35:
        return 0.55, "Middle of 52-week range"
    if position >= 0.20:
        return 0.35, "Weak 52-week position"
    return 0.20, "Near 52-week low"


def score_relative_strength(relative_strength):
    relative_strength = to_float(relative_strength)
    if relative_strength is None:
        return None, "Relative strength unavailable"
    if relative_strength >= 0.20:
        return 0.90, "Strongly beating SPY"
    if relative_strength >= 0.05:
        return 0.75, "Beating SPY"
    if relative_strength >= 0:
        return 0.60, "Slightly beating SPY"
    if relative_strength >= -0.10:
        return 0.35, "Lagging SPY"
    return 0.15, "Badly lagging SPY"


def weighted_average(metrics, categories=None):
    total_weight = 0
    weighted_sum = 0

    for metric in metrics:
        if categories is not None and metric.category not in categories:
            continue
        if metric.score is None:
            continue
        total_weight += metric.weight
        weighted_sum += metric.score * metric.weight

    if total_weight == 0:
        return None, 0
    return weighted_sum / total_weight, total_weight


def score_label(score):
    score = to_float(score)
    if score is None:
        return "N/A"
    if score >= 0.75:
        return "strong"
    if score >= 0.55:
        return "decent"
    if score >= 0.40:
        return "mixed"
    return "weak"


def entry_risk_label(entry_quality):
    entry_quality = to_float(entry_quality)
    if entry_quality is None:
        return "N/A"
    if entry_quality >= 0.70:
        return "low"
    if entry_quality >= 0.50:
        return "medium"
    if entry_quality >= 0.35:
        return "high"
    return "very high"


def bullish_invalidation(price, sma_50, sma_200):
    if price is None:
        return None, None
    if sma_50 is not None and sma_200 is not None and price > sma_50 > sma_200:
        return sma_50, "SMA 50"
    if sma_200 is not None and price > sma_200:
        return sma_200, "SMA 200"
    return None, None


def bearish_invalidation(price, sma_50, sma_200):
    if price is None:
        return None, None
    if sma_50 is not None and sma_200 is not None and price < sma_50 < sma_200:
        return sma_50, "SMA 50"
    if sma_50 is not None and price < sma_50:
        return sma_50, "SMA 50"
    if sma_200 is not None and price < sma_200:
        return sma_200, "SMA 200"
    return None, None


def inverse_score(score):
    score = to_float(score)
    if score is None:
        return None
    return clamp(1 - score)


def score_short_trend(price, sma_50, sma_200, relative_strength):
    price = to_float(price)
    sma_50 = to_float(sma_50)
    sma_200 = to_float(sma_200)
    relative_strength = to_float(relative_strength)

    if price is None or sma_50 is None or sma_200 is None:
        return None, "Short trend unavailable", False

    if price > sma_50 > sma_200:
        if relative_strength is not None and relative_strength > 0:
            return 0.05, "Confirmed uptrend and beating SPY; short blocked", True
        return 0.10, "Confirmed uptrend; short blocked", True

    if price < sma_50 < sma_200:
        if relative_strength is not None and relative_strength < 0:
            return 0.90, "Confirmed downtrend and lagging SPY", False
        return 0.80, "Confirmed downtrend", False

    if price < sma_50 and price < sma_200:
        return 0.75, "Price below both SMA 50 and SMA 200", False

    if price < sma_50:
        return 0.60, "Price below SMA 50; possible early breakdown", False

    if price < sma_200:
        return 0.55, "Price below SMA 200 but trend is mixed", False

    return 0.30, "Trend not weak enough for a clean short", False


def score_short_entry(price_vs_200_sma, rsi):
    value = to_float(price_vs_200_sma)
    rsi = to_float(rsi)

    if value is None:
        return None, "Short entry unavailable"

    if value > 0.60:
        score, detail = 0.25, "Extremely extended above 200 SMA; dangerous without breakdown"
    elif value > 0.30:
        score, detail = 0.40, "Very extended above 200 SMA; wait for breakdown"
    elif value > 0:
        score, detail = 0.50, "Above 200 SMA; short needs confirmation"
    elif value > -0.15:
        score, detail = 0.75, "Below 200 SMA but not too extended downward"
    elif value > -0.35:
        score, detail = 0.55, "Already down a lot; short entry is late"
    else:
        score, detail = 0.30, "Very far below 200 SMA; chase-short risk"

    if rsi is not None and rsi > 75 and value > 0:
        score = max(score, 0.50)
        detail += "; RSI is hot, but overbought alone is not enough"

    if rsi is not None and rsi < 30:
        score = min(score, 0.35)
        detail += "; RSI is oversold, short entry may be late"

    return score, detail


def score_short_relative_strength(relative_strength):
    relative_strength = to_float(relative_strength)

    if relative_strength is None:
        return None, "Relative weakness unavailable"

    if relative_strength <= -0.20:
        return 0.90, "Badly lagging SPY"
    if relative_strength <= -0.05:
        return 0.75, "Lagging SPY"
    if relative_strength < 0:
        return 0.60, "Slightly lagging SPY"
    if relative_strength < 0.10:
        return 0.35, "Slightly beating SPY"
    return 0.15, "Strongly beating SPY"


def build_short_setup(analysis):
    category_scores = analysis["category_scores"]

    valuation_score = category_scores.get("Valuation")
    company_quality = analysis["company_quality"]
    forward_score = category_scores.get("Forward Expectations")
    trend_strength = analysis["trend_strength"]

    short_valuation_score = inverse_score(valuation_score)
    short_company_score = inverse_score(company_quality)
    short_forward_score = inverse_score(forward_score)

    short_trend_score, short_trend_detail, short_blocked = score_short_trend(
        analysis["price"],
        analysis["sma_50"],
        analysis["sma_200"],
        analysis["relative_strength"],
    )

    short_entry_score, short_entry_detail = score_short_entry(
        analysis["price_vs_200_sma"],
        analysis["rsi"],
    )

    short_relative_score, short_relative_detail = score_short_relative_strength(
        analysis["relative_strength"]
    )

    components = [
        {
            "name": "Overvaluation",
            "score": short_valuation_score,
            "weight": 0.25,
            "detail": "Weak valuation helps a short setup",
        },
        {
            "name": "Company Weakness",
            "score": short_company_score,
            "weight": 0.15,
            "detail": "Weak company quality helps a short setup",
        },
        {
            "name": "Forward Weakness",
            "score": short_forward_score,
            "weight": 0.10,
            "detail": "Weak forward expectations help a short setup",
        },
        {
            "name": "Trend Breakdown",
            "score": short_trend_score,
            "weight": 0.30,
            "detail": short_trend_detail,
        },
        {
            "name": "Short Entry Timing",
            "score": short_entry_score,
            "weight": 0.10,
            "detail": short_entry_detail,
        },
        {
            "name": "Relative Weakness",
            "score": short_relative_score,
            "weight": 0.10,
            "detail": short_relative_detail,
        },
    ]

    total_weight = sum(component["weight"] for component in components)
    available_weight = sum(
        component["weight"] for component in components if component["score"] is not None
    )

    if available_weight == 0:
        short_score = None
        short_data_coverage = 0
    else:
        short_score = sum(
            component["score"] * component["weight"]
            for component in components
            if component["score"] is not None
        ) / available_weight
        short_data_coverage = available_weight / total_weight

    short_signal_strength = abs((short_score or 0.50) - 0.50) * 2
    short_conviction = short_signal_strength * short_data_coverage

    warnings = []

    if short_data_coverage < 0.60:
        signal = "NO SHORT - LOW DATA QUALITY"
    elif short_blocked:
        signal = "NO SHORT - UPTREND NOT BROKEN"
        warnings.append("Short blocked because trend is still too strong.")
    elif (
        valuation_score is not None
        and valuation_score < 0.30
        and trend_strength is not None
        and trend_strength > 0.70
    ):
        signal = "SHORT WATCH - OVERVALUED BUT MOMENTUM STRONG"
        warnings.append("Valuation is weak, but momentum is too strong for a clean short.")
    elif short_score is not None and short_score >= 0.72 and short_conviction >= 0.30:
        signal = "SHORT SETUP"
    elif short_score is not None and short_score >= 0.58:
        signal = "SHORT WATCH - WAIT FOR CONFIRMATION"
    else:
        signal = "NO SHORT"

    reasons = sorted(
        [component for component in components if component["score"] is not None],
        key=lambda component: component["score"],
        reverse=True,
    )

    return {
        "signal": signal,
        "score": short_score,
        "data_coverage": short_data_coverage,
        "signal_strength": short_signal_strength,
        "model_conviction": short_conviction,
        "components": components,
        "reasons": reasons,
        "warnings": warnings,
        "short_blocked": short_blocked,
    }


def add_metric(metrics, category, name, score, weight, detail):
    expected_category_weight = CATEGORY_WEIGHTS.get(category)
    if expected_category_weight is None:
        raise ValueError(f"Unknown scoring category: {category}")

    metrics.append(
        Metric(
            category=category,
            name=name,
            score=clamp(score),
            weight=weight,
            detail=detail,
        )
    )


def build_analysis(ticker, owns_position=False):
    stock = yf.Ticker(ticker)
    info = quiet_call(lambda: stock.info, {}) or {}
    fast_info = quiet_call(lambda: stock.fast_info, None)

    income_stmt = quiet_call(lambda: stock.income_stmt, pd.DataFrame())
    if not isinstance(income_stmt, pd.DataFrame) or income_stmt.empty:
        income_stmt = quiet_call(lambda: stock.financials, pd.DataFrame())

    balance_sheet = quiet_call(lambda: stock.balance_sheet, pd.DataFrame())
    cash_flow = quiet_call(lambda: stock.cash_flow, pd.DataFrame())
    revenue_estimate = quiet_call(lambda: stock.revenue_estimate, pd.DataFrame())
    earnings_estimate = quiet_call(lambda: stock.earnings_estimate, pd.DataFrame())
    eps_revisions = quiet_call(lambda: stock.eps_revisions, pd.DataFrame())
    analyst_targets = quiet_call(lambda: stock.analyst_price_targets, {}) or {}
    history = quiet_call(lambda: stock.history(period="1y", auto_adjust=False), pd.DataFrame())
    spy_history = quiet_call(
        lambda: yf.Ticker("SPY").history(period="1y", auto_adjust=False),
        pd.DataFrame(),
    )

    close = get_close_series(history)
    spy_close = get_close_series(spy_history)

    price = get_fast_number(fast_info, "last_price", "regular_market_price")
    if price is None:
        price = get_info_number(info, "currentPrice", "regularMarketPrice")
    if price is None:
        price = latest_value(close)

    market_cap = get_info_number(info, "marketCap")
    if market_cap is None:
        market_cap = get_fast_number(fast_info, "market_cap")

    revenue_series = clean_statement_row(income_stmt, ["Total Revenue"])
    net_income_series = clean_statement_row(
        income_stmt,
        [
            "Net Income",
            "Net Income Common Stockholders",
            "Net Income From Continuing And Discontinued Operation",
        ],
    )
    eps_series = clean_statement_row(income_stmt, ["Diluted EPS", "Basic EPS"])
    debt_series = clean_statement_row(balance_sheet, ["Total Debt"])
    cash_series = clean_statement_row(
        balance_sheet,
        [
            "Cash And Cash Equivalents",
            "Cash Cash Equivalents And Short Term Investments",
            "Cash Financial",
        ],
    )
    free_cash_flow_series = clean_statement_row(cash_flow, ["Free Cash Flow"])

    total_revenue = latest_value(revenue_series)
    net_income = latest_value(net_income_series)
    latest_statement_eps = latest_value(eps_series)
    total_debt = get_info_number(info, "totalDebt")
    if total_debt is None:
        total_debt = latest_value(debt_series)
    cash = get_info_number(info, "totalCash")
    if cash is None:
        cash = latest_value(cash_series)
    eps = get_info_number(info, "trailingEps")
    if eps is None:
        eps = latest_statement_eps

    pe = safe_div(price, eps) if eps is not None and eps > 0 else None
    earnings_yield = safe_div(eps, price)

    eps_growth_estimate = estimate_growth(earnings_estimate)
    info_growth = get_info_number(info, "earningsGrowth")
    peg_growth_rate = eps_growth_estimate if eps_growth_estimate is not None else info_growth
    peg = None
    if pe is not None and peg_growth_rate is not None and peg_growth_rate > 0:
        peg = pe / (peg_growth_rate * 100)

    target_mean = to_float(analyst_targets.get("mean"))
    target_upside = None
    if target_mean is not None and price is not None and price > 0:
        target_upside = target_mean / price - 1

    revenue_trend_score, revenue_trend_rate, revenue_trend_detail = score_statement_trend(
        revenue_series
    )
    eps_trend_score, eps_trend_rate, eps_trend_detail = score_statement_trend(eps_series)
    net_income_trend_score, net_income_trend_rate, net_income_trend_detail = (
        score_statement_trend(net_income_series)
    )

    net_margin = safe_div(net_income, total_revenue)
    net_margin_score = score_margin(net_margin)

    free_cash_flow = latest_value(free_cash_flow_series)
    free_cash_flow_margin = safe_div(free_cash_flow, total_revenue)
    free_cash_flow_margin_score = score_margin(free_cash_flow_margin)

    revenue_growth_estimate = estimate_growth(revenue_estimate)
    revenue_next_estimate = estimate_number(revenue_estimate, "+1y", "avg")
    eps_next_estimate = estimate_number(earnings_estimate, "+1y", "avg")

    debt_to_income_score, debt_payoff_years, debt_to_income_detail = score_debt_to_income(
        total_debt, net_income
    )
    debt_trend_score, debt_trend_change, debt_trend_detail = score_debt_trend(debt_series)
    cash_debt_score, cash_debt_detail = score_cash_debt(cash, total_debt, market_cap)

    if net_income is not None and net_income <= 0 and total_debt is not None and total_debt > 0:
        if debt_to_income_score is not None:
            debt_to_income_score = min(debt_to_income_score, 0.20)
        if cash_debt_score is not None:
            cash_debt_score = min(cash_debt_score, 0.20)

    sma_50 = to_float(close.tail(50).mean()) if len(close) >= 50 else None
    sma_200 = to_float(close.tail(200).mean()) if len(close) >= 200 else None
    rsi = compute_rsi(close)
    week_52_high = to_float(close.max()) if len(close) else None
    week_52_low = to_float(close.min()) if len(close) else None
    price_vs_200_sma = None
    if price is not None and sma_200 is not None and sma_200 > 0:
        price_vs_200_sma = price / sma_200 - 1

    position_52_week = None
    if (
        price is not None
        and week_52_high is not None
        and week_52_low is not None
        and week_52_high > week_52_low
    ):
        position_52_week = (price - week_52_low) / (week_52_high - week_52_low)

    relative_strength = None
    stock_return = None
    spy_return = None
    aligned_stock, aligned_spy = close.align(spy_close, join="inner")
    if len(aligned_stock) >= 2 and len(aligned_spy) >= 2:
        stock_return = get_return(aligned_stock)
        spy_return = get_return(aligned_spy)
        if stock_return is not None and spy_return is not None:
            relative_strength = stock_return - spy_return

    metrics = []

    pe_score, pe_detail = score_pe(pe, eps)
    add_metric(metrics, "Valuation", "P/E", pe_score, 0.07, pe_detail)

    peg_score, peg_detail = score_peg(peg, eps, peg_growth_rate)
    add_metric(metrics, "Valuation", "PEG", peg_score, 0.08, peg_detail)

    earnings_yield_score, earnings_yield_detail = score_earnings_yield(earnings_yield, eps)
    add_metric(
        metrics,
        "Valuation",
        "Earnings Yield",
        earnings_yield_score,
        0.04,
        earnings_yield_detail,
    )

    target_score, target_detail = score_target_upside(target_upside)
    add_metric(metrics, "Valuation", "Analyst Target Upside", target_score, 0.03, target_detail)

    add_metric(
        metrics,
        "Fundamental Trend",
        "Revenue Trend",
        revenue_trend_score,
        0.07,
        revenue_trend_detail,
    )
    add_metric(
        metrics,
        "Fundamental Trend",
        "EPS Trend",
        eps_trend_score,
        0.07,
        eps_trend_detail,
    )
    add_metric(
        metrics,
        "Fundamental Trend",
        "Net Margin",
        net_margin_score,
        0.05,
        f"Net margin {format_percent(net_margin)}",
    )
    add_metric(
        metrics,
        "Fundamental Trend",
        "Net Income Trend",
        net_income_trend_score,
        0.03,
        net_income_trend_detail,
    )
    add_metric(
        metrics,
        "Fundamental Trend",
        "Free Cash Flow Margin",
        free_cash_flow_margin_score,
        0.03,
        f"FCF margin {format_percent(free_cash_flow_margin)}",
    )

    add_metric(
        metrics,
        "Forward Expectations",
        "Revenue Estimate Growth",
        score_forward_growth(revenue_growth_estimate),
        0.05,
        f"Expected revenue growth {format_percent(revenue_growth_estimate)}",
    )
    add_metric(
        metrics,
        "Forward Expectations",
        "EPS Estimate Growth",
        score_forward_growth(eps_growth_estimate),
        0.07,
        f"Expected EPS growth {format_percent(eps_growth_estimate)}",
    )
    eps_revision_score, eps_revision_detail = score_eps_revisions(eps_revisions)
    add_metric(
        metrics,
        "Forward Expectations",
        "EPS Revisions",
        eps_revision_score,
        0.03,
        eps_revision_detail,
    )

    add_metric(
        metrics,
        "Balance Sheet",
        "Debt / Net Income",
        debt_to_income_score,
        0.06,
        debt_to_income_detail,
    )
    add_metric(
        metrics,
        "Balance Sheet",
        "Debt Trend",
        debt_trend_score,
        0.05,
        debt_trend_detail,
    )
    add_metric(
        metrics,
        "Balance Sheet",
        "Cash / Debt",
        cash_debt_score,
        0.04,
        cash_debt_detail,
    )

    sma_trend_score, sma_trend_detail = score_sma_trend(price, sma_50, sma_200)
    add_metric(
        metrics,
        "Trend Strength",
        "SMA Trend",
        sma_trend_score,
        0.06,
        sma_trend_detail,
    )

    week_position_score, week_position_detail = score_52_week_position(position_52_week)
    add_metric(
        metrics,
        "Trend Strength",
        "52-Week Position",
        week_position_score,
        0.03,
        week_position_detail,
    )

    relative_strength_score, relative_strength_detail = score_relative_strength(relative_strength)
    add_metric(
        metrics,
        "Trend Strength",
        "Relative Strength vs SPY",
        relative_strength_score,
        0.06,
        relative_strength_detail,
    )

    entry_score, entry_detail = score_entry_risk(price_vs_200_sma, rsi)
    add_metric(
        metrics,
        "Entry Risk",
        "Entry Timing",
        entry_score,
        0.05,
        entry_detail,
    )

    rsi_score, rsi_detail = score_rsi(rsi)
    add_metric(metrics, "Entry Risk", "RSI", rsi_score, 0.03, rsi_detail)

    score, available_weight = weighted_average(metrics)
    total_possible_weight = sum(metric.weight for metric in metrics)
    data_coverage = available_weight / total_possible_weight if total_possible_weight else 0
    signal_strength = abs((score or 0.50) - 0.50) * 2
    model_conviction = signal_strength * data_coverage

    category_scores = {}
    for category in CATEGORY_WEIGHTS:
        category_scores[category] = weighted_average(metrics, {category})[0]

    company_quality, _ = weighted_average(
        metrics,
        {"Fundamental Trend", "Forward Expectations", "Balance Sheet"},
    )
    trade_quality = score
    valuation_score = category_scores.get("Valuation")
    trend_strength = category_scores.get("Trend Strength")
    entry_quality = category_scores.get("Entry Risk")
    invalidation_price, invalidation_basis = bullish_invalidation(price, sma_50, sma_200)
    short_invalidation_price, short_invalidation_basis = bearish_invalidation(price, sma_50, sma_200)

    warnings = []
    block_short = False
    block_buy = False
    valuation_conflict = False
    valuation_buy_block = False

    if (
        price is not None
        and sma_50 is not None
        and sma_200 is not None
        and relative_strength is not None
        and price > sma_50 > sma_200
        and relative_strength > 0
    ):
        block_short = True

    if (
        revenue_trend_rate is not None
        and eps_trend_rate is not None
        and sma_200 is not None
        and price is not None
        and revenue_trend_rate < 0
        and eps_trend_rate < 0
        and price < sma_200
    ):
        block_buy = True
        warnings.append("Buy blocked: fundamentals and trend are both weak.")

    if eps is not None and eps <= 0:
        warnings.append("Negative EPS: valuation scores are heavily punished.")

    if net_income is not None and net_income <= 0 and total_debt is not None and total_debt > 0:
        warnings.append("Debt with losses: balance sheet risk is elevated.")

    if (
        valuation_score is not None
        and trend_strength is not None
        and valuation_score < 0.30
        and trend_strength > 0.70
    ):
        valuation_conflict = True
        warnings.append("Valuation conflict: strong trend but weak valuation.")

    if valuation_score is not None and valuation_score < 0.30 and score is not None and score >= 0.55:
        valuation_buy_block = True
        warnings.append("Valuation block: too expensive for a clean new-buy signal.")

    if data_coverage < 0.60:
        signal = "NO TRADE - LOW DATA QUALITY"
    elif valuation_conflict:
        signal = "WATCH - STRONG MOMENTUM BUT EXPENSIVE"
    elif valuation_buy_block:
        signal = "WATCH - GROWTH STRONG BUT EXPENSIVE"
    elif (
        score is not None
        and score >= 0.75
        and model_conviction >= 0.45
        and (valuation_score is None or valuation_score >= 0.40)
        and (entry_quality is None or entry_quality >= 0.55)
        and not block_buy
    ):
        signal = "BUY"
    elif score is not None and score >= 0.60 and not block_buy:
        signal = "BUY CANDIDATE / WATCH"
    elif score is not None and score <= 0.40:
        signal = "BEARISH / AVOID"
    elif score is not None and score >= 0.55 and not block_buy:
        signal = "BUY-LEANING WATCH"
    elif score is not None and score <= 0.45:
        signal = "WEAK / AVOID"
    else:
        signal = "NO TRADE"

    if owns_position:
        if data_coverage < 0.60:
            position_action = "REVIEW POSITION - LOW DATA QUALITY"
        elif valuation_score is not None and valuation_score < 0.30 and rsi is not None and rsi > 70:
            position_action = "CONSIDER TRIMMING - expensive and short-term hot"
        elif valuation_conflict:
            position_action = "HOLD / TRAIL STOP - strong trend but valuation risk"
        elif trend_strength is not None and trend_strength > 0.70:
            position_action = "HOLD / TRAIL STOP"
        elif score is not None and score <= 0.40:
            position_action = "REVIEW / REDUCE RISK"
        else:
            position_action = "HOLD / REVIEW"
    else:
        if data_coverage < 0.60:
            position_action = "NO TRADE - LOW DATA QUALITY"
        elif valuation_conflict:
            position_action = "WAIT - strong stock but bad entry price"
        elif valuation_buy_block:
            position_action = "WAIT - valuation too expensive for a clean new buy"
        elif signal == "BUY":
            position_action = "BUY CANDIDATE"
        elif signal == "BUY CANDIDATE / WATCH":
            position_action = "WATCH - only buy with a clear risk plan"
        elif signal in {"BEARISH / AVOID", "WEAK / AVOID"}:
            position_action = "AVOID AS LONG / CHECK SHORT SETUP"
        else:
            position_action = "NO TRADE / WAIT"

    missing_metrics = [
        f"{metric.name}: {metric.detail}"
        for metric in metrics
        if metric.score is None
    ]

    strengths = sorted(
        [metric for metric in metrics if metric.score is not None and metric.score >= 0.70],
        key=lambda metric: (metric.score, metric.weight),
        reverse=True,
    )
    weaknesses = sorted(
        [metric for metric in metrics if metric.score is not None and metric.score <= 0.35],
        key=lambda metric: (metric.score, -metric.weight),
    )

    return {
        "ticker": ticker,
        "price": price,
        "market_cap": market_cap,
        "total_revenue": total_revenue,
        "net_income": net_income,
        "eps": eps,
        "total_debt": total_debt,
        "cash": cash,
        "net_margin": net_margin,
        "free_cash_flow": free_cash_flow,
        "free_cash_flow_margin": free_cash_flow_margin,
        "pe": pe,
        "peg": peg,
        "peg_growth_rate": peg_growth_rate,
        "earnings_yield": earnings_yield,
        "target_mean": target_mean,
        "target_upside": target_upside,
        "revenue_trend_detail": revenue_trend_detail,
        "eps_trend_detail": eps_trend_detail,
        "net_income_trend_detail": net_income_trend_detail,
        "debt_trend_change": debt_trend_change,
        "debt_payoff_years": debt_payoff_years,
        "revenue_next_estimate": revenue_next_estimate,
        "revenue_growth_estimate": revenue_growth_estimate,
        "eps_next_estimate": eps_next_estimate,
        "eps_growth_estimate": eps_growth_estimate,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "rsi": rsi,
        "week_52_high": week_52_high,
        "week_52_low": week_52_low,
        "price_vs_200_sma": price_vs_200_sma,
        "stock_return": stock_return,
        "spy_return": spy_return,
        "relative_strength": relative_strength,
        "metrics": metrics,
        "score": score,
        "data_coverage": data_coverage,
        "signal_strength": signal_strength,
        "model_conviction": model_conviction,
        "category_scores": category_scores,
        "company_quality": company_quality,
        "trend_strength": trend_strength,
        "entry_quality": entry_quality,
        "trade_quality": trade_quality,
        "signal": signal,
        "position_action": position_action,
        "owns_position": owns_position,
        "valuation_conflict": valuation_conflict,
        "valuation_buy_block": valuation_buy_block,
        "invalidation_price": invalidation_price,
        "invalidation_basis": invalidation_basis,
        "short_invalidation_price": short_invalidation_price,
        "short_invalidation_basis": short_invalidation_basis,
        "warnings": warnings,
        "missing_metrics": missing_metrics,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "block_buy": block_buy,
        "block_short": block_short,
    }


def print_metric_list(title, metrics):
    print(title)
    if not metrics:
        print("- None")
        return

    for metric in metrics[:6]:
        print(f"- {metric.name}: {metric.detail} (score {metric.score:.2f})")


def print_analysis(analysis):
    ticker = analysis["ticker"]
    short_setup = build_short_setup(analysis)

    print(f"{ticker} Stock Analysis")
    position_context = "Owner / already holding" if analysis["owns_position"] else "Not currently owned"
    print(f"Position Context: {position_context}")

    print_section("Snapshot")
    print(f"Current Price: {format_money(analysis['price'])}")
    print(f"Market Cap: {format_money(analysis['market_cap'])}")
    print(f"Total Revenue: {format_money(analysis['total_revenue'])}")
    print(f"Net Income: {format_money(analysis['net_income'])}")
    print(f"EPS: {format_number(analysis['eps'])}")
    print(f"Total Debt: {format_money(analysis['total_debt'])}")
    print(f"Cash: {format_money(analysis['cash'])}")
    print(f"Free Cash Flow: {format_money(analysis['free_cash_flow'])}")
    print(f"Net Margin: {format_percent(analysis['net_margin'])}")
    print(f"Free Cash Flow Margin: {format_percent(analysis['free_cash_flow_margin'])}")
    print(f"Debt Payoff Years: {format_ratio(analysis['debt_payoff_years'])}")
    print(
        f"Debt / Market Cap: "
        f"{format_percent(safe_div(analysis['total_debt'], analysis['market_cap']))}"
    )

    print_section("Valuation")
    print(f"P/E: {format_ratio(analysis['pe'])}")
    print(f"PEG: {format_ratio(analysis['peg'])}")
    print(f"PEG Growth Input: {format_percent(analysis['peg_growth_rate'])}")
    print(f"Earnings Yield: {format_percent(analysis['earnings_yield'])}")
    print(f"Analyst Mean Target: {format_money(analysis['target_mean'])}")
    print(f"Analyst Target Upside: {format_percent(analysis['target_upside'])}")

    print_section("Historical Fundamentals")
    print(f"Revenue Trend: {analysis['revenue_trend_detail']}")
    print(f"EPS Trend: {analysis['eps_trend_detail']}")
    print(f"Net Income Trend: {analysis['net_income_trend_detail']}")
    print(f"Debt Trend: {format_percent(analysis['debt_trend_change'])}")

    print_section("Forward Expectations")
    print(f"Expected Revenue Next Year: {format_money(analysis['revenue_next_estimate'])}")
    print(f"Expected Revenue Growth: {format_percent(analysis['revenue_growth_estimate'])}")
    print(f"Expected EPS Next Year: {format_number(analysis['eps_next_estimate'])}")
    print(f"Expected EPS Growth: {format_percent(analysis['eps_growth_estimate'])}")

    print_section("Technical Trend")
    print(f"SMA 50: {format_money(analysis['sma_50'])}")
    print(f"SMA 200: {format_money(analysis['sma_200'])}")
    print(f"RSI: {format_number(analysis['rsi'])}")
    print(f"52-Week High: {format_money(analysis['week_52_high'])}")
    print(f"52-Week Low: {format_money(analysis['week_52_low'])}")
    print(f"Price vs 200 SMA: {format_percent(analysis['price_vs_200_sma'])}")
    print(f"Stock 1Y Return: {format_percent(analysis['stock_return'])}")
    print(f"SPY 1Y Return: {format_percent(analysis['spy_return'])}")
    print(f"Relative Strength vs SPY: {format_percent(analysis['relative_strength'])}")

    print_section("Entry / Trade Plan")
    entry_risk = entry_risk_label(analysis["entry_quality"])
    print(f"Entry Risk: {entry_risk}")
    if analysis["invalidation_price"] is not None:
        print(
            f"Bullish Thesis Invalid Below: "
            f"{analysis['invalidation_basis']} at {format_money(analysis['invalidation_price'])}"
        )
    else:
        print("Bullish Thesis Invalid Below: N/A")
    print(f"Short Signal: {short_setup['signal']}")
    print(f"Short Score: {format_ratio(short_setup['score'])} / 1.00")
    print(f"Short Data Coverage: {format_percent(short_setup['data_coverage'])}")
    print(f"Short Model Conviction: {format_percent(short_setup['model_conviction'])}")
    if analysis["short_invalidation_price"] is not None:
        print(
            f"Bearish Thesis Invalid Above: "
            f"{analysis['short_invalidation_basis']} at "
            f"{format_money(analysis['short_invalidation_price'])}"
        )
    else:
        print("Bearish Thesis Invalid Above: N/A")
    print("Short Model Type: technical + valuation setup; not borrow/short-interest based.")
    print("Short Reasons:")
    if not short_setup["reasons"]:
        print("- None")
    else:
        for component in short_setup["reasons"][:4]:
            print(
                f"- {component['name']}: {component['detail']} "
                f"(score {component['score']:.2f})"
            )
    if short_setup["warnings"]:
        print("Short Warnings:")
        for warning in short_setup["warnings"]:
            print(f"- {warning}")

    print_section("Score Breakdown")
    category_scores = analysis["category_scores"]
    print(f"Company Quality: {format_ratio(analysis['company_quality'])} / 1.00")
    print(f"Valuation: {format_ratio(category_scores.get('Valuation'))} / 1.00")
    print(f"Trend Strength: {format_ratio(analysis['trend_strength'])} / 1.00")
    print(f"Entry Quality: {format_ratio(analysis['entry_quality'])} / 1.00")
    print(f"Trade Quality: {format_ratio(analysis['trade_quality'])} / 1.00")
    print(f"Overall Score: {format_ratio(analysis['score'])} / 1.00")
    print(f"Data Coverage: {format_percent(analysis['data_coverage'])}")
    print(f"Signal Strength: {format_percent(analysis['signal_strength'])}")
    print(f"Model Conviction: {format_percent(analysis['model_conviction'])}")
    print(f"Long Signal: {analysis['signal']}")
    print(f"Long Position Action: {analysis['position_action']}")

    print()
    print_metric_list("Good", analysis["strengths"])
    print()
    print_metric_list("Weak / Risky", analysis["weaknesses"])

    print()
    print("Warnings")
    all_warnings = list(analysis["warnings"])
    if analysis["missing_metrics"]:
        all_warnings.append(
            f"Missing data excluded from score: {len(analysis['missing_metrics'])} metric(s)."
        )
    if not all_warnings:
        print("- None")
    else:
        for warning in all_warnings:
            print(f"- {warning}")

    if analysis["missing_metrics"]:
        print()
        print("Missing Data")
        for warning in analysis["missing_metrics"][:8]:
            print(f"- {warning}")

    print()
    print(
        "Data source: yfinance. Some fields may be missing, delayed, or unavailable. "
        "This model is not backtested, and model conviction is not a probability of being right. "
        "Short signals do not include borrow fees, short interest, options flow, or catalysts. "
        "Use this as a screening tool, not a final trading decision."
    )


def main():
    ticker, owns_position = get_inputs()
    if not ticker:
        print("No ticker entered.")
        return

    analysis = build_analysis(ticker, owns_position)

    has_useful_data = any(
        is_valid_number(analysis[key])
        for key in ["price", "market_cap", "total_revenue", "net_income", "eps"]
    )
    if not has_useful_data:
        print(f"No usable data found for {ticker}. Check the ticker symbol.")
        return

    print_analysis(analysis)


if __name__ == "__main__":
    main()
