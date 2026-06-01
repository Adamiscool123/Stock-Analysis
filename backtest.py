import argparse
import contextlib
import io
import math
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import yfinance as yf


DEFAULT_TICKERS = ["NVDA", "AMZN", "MU", "AMD"]
DEFAULT_BENCHMARK = "SPY"
DEFAULT_START = "2016-01-01"
TRADING_DAYS_PER_YEAR = 252
DEFAULT_WARMUP_DAYS = 420


@dataclass
class Signal:
    ticker: str
    signal_date: pd.Timestamp
    side: str
    long_signal: str
    short_signal: str
    long_score: float
    short_score: float
    trend_strength: float
    entry_quality: float
    relative_strength: float | None
    rsi: float | None
    price_vs_200_sma: float | None


def quiet_call(func, default=None):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            return func()
        except Exception:
            return default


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


def warmup_start_date(start, warmup_days):
    start_date = datetime_date(start)
    return (start_date - timedelta(days=warmup_days)).isoformat()


def datetime_date(value):
    return pd.Timestamp(value).date()


def fetch_history(ticker, start, end):
    frame = quiet_call(
        lambda: yf.Ticker(ticker).history(
            start=start,
            end=end,
            auto_adjust=True,
            actions=False,
        ),
        pd.DataFrame(),
    )
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()

    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        return pd.DataFrame()

    frame = frame[needed].copy()
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    frame = frame.sort_index()
    return frame.dropna(subset=["Open", "Close"])


def compute_rsi(close, period=14):
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.rolling(period, min_periods=period).mean()
    avg_loss = losses.rolling(period, min_periods=period).mean()
    relative_strength = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + relative_strength))


def add_indicators(frame, benchmark_frame):
    data = frame.copy()
    close = data["Close"]
    benchmark_close = benchmark_frame["Close"].reindex(data.index).ffill()

    data["sma_50"] = close.rolling(50, min_periods=50).mean()
    data["sma_200"] = close.rolling(200, min_periods=200).mean()
    data["rsi"] = compute_rsi(close)
    data["high_252"] = close.rolling(252, min_periods=200).max()
    data["low_252"] = close.rolling(252, min_periods=200).min()
    data["stock_return_63"] = close.pct_change(63)
    data["benchmark_return_63"] = benchmark_close.pct_change(63)
    data["relative_strength"] = data["stock_return_63"] - data["benchmark_return_63"]
    data["price_vs_200_sma"] = close / data["sma_200"] - 1
    data["position_52_week"] = (close - data["low_252"]) / (data["high_252"] - data["low_252"])
    return data


def score_sma_trend(price, sma_50, sma_200):
    if price is None or sma_50 is None or sma_200 is None:
        return None
    if price > sma_50 > sma_200:
        return 0.90
    if price > sma_200 and sma_50 > sma_200:
        return 0.75
    if price > sma_200:
        return 0.60
    if price < sma_50 < sma_200:
        return 0.15
    if price < sma_200:
        return 0.30
    return 0.50


def score_relative_strength(relative_strength):
    relative_strength = to_float(relative_strength)
    if relative_strength is None:
        return None
    if relative_strength >= 0.20:
        return 0.90
    if relative_strength >= 0.05:
        return 0.75
    if relative_strength >= 0:
        return 0.60
    if relative_strength >= -0.10:
        return 0.35
    return 0.15


def score_52_week_position(position):
    position = to_float(position)
    if position is None:
        return None
    if position >= 0.80:
        return 0.70
    if position >= 0.55:
        return 0.75
    if position >= 0.35:
        return 0.55
    if position >= 0.20:
        return 0.35
    return 0.20


def score_entry_risk(price_vs_200_sma, rsi):
    value = to_float(price_vs_200_sma)
    if value is None:
        return None

    if value > 0.60:
        score = 0.20
    elif value > 0.40:
        score = 0.35
    elif value > 0.20:
        score = 0.55
    elif value > -0.05:
        score = 0.75
    else:
        score = 0.40

    rsi = to_float(rsi)
    if rsi is not None and rsi > 75:
        score = min(score, 0.35)
    elif rsi is not None and rsi > 70:
        score = min(score, 0.50)

    return score


def score_rsi(rsi):
    rsi = to_float(rsi)
    if rsi is None:
        return None
    if 45 <= rsi <= 65:
        return 0.75
    if 35 <= rsi < 45:
        return 0.55
    if 65 < rsi <= 75:
        return 0.55
    if 30 <= rsi < 35:
        return 0.40
    if rsi > 75:
        return 0.35
    return 0.25


def score_short_trend(price, sma_50, sma_200, relative_strength):
    if price is None or sma_50 is None or sma_200 is None:
        return None
    relative_strength = to_float(relative_strength)

    if price > sma_50 > sma_200:
        return 0.05 if relative_strength is not None and relative_strength > 0 else 0.10
    if price < sma_50 < sma_200:
        return 0.90 if relative_strength is not None and relative_strength < 0 else 0.80
    if price < sma_50 and price < sma_200:
        return 0.75
    if price < sma_50:
        return 0.60
    if price < sma_200:
        return 0.55
    return 0.30


def score_short_entry(price_vs_200_sma, rsi):
    value = to_float(price_vs_200_sma)
    rsi = to_float(rsi)
    if value is None:
        return None

    if value > 0.60:
        score = 0.25
    elif value > 0.30:
        score = 0.40
    elif value > 0:
        score = 0.50
    elif value > -0.15:
        score = 0.75
    elif value > -0.35:
        score = 0.55
    else:
        score = 0.30

    if rsi is not None and rsi > 75 and value > 0:
        score = max(score, 0.50)
    if rsi is not None and rsi < 30:
        score = min(score, 0.35)

    return score


def score_short_relative_strength(relative_strength):
    relative_strength = to_float(relative_strength)
    if relative_strength is None:
        return None
    if relative_strength <= -0.20:
        return 0.90
    if relative_strength <= -0.05:
        return 0.75
    if relative_strength < 0:
        return 0.60
    if relative_strength < 0.10:
        return 0.35
    return 0.15


def weighted_score(parts):
    available = [(score, weight) for score, weight in parts if score is not None]
    if not available:
        return None
    return sum(score * weight for score, weight in available) / sum(weight for _, weight in available)


def build_signal(ticker, signal_date, row):
    price = to_float(row.get("Close"))
    sma_50 = to_float(row.get("sma_50"))
    sma_200 = to_float(row.get("sma_200"))
    rsi = to_float(row.get("rsi"))
    relative_strength = to_float(row.get("relative_strength"))
    price_vs_200_sma = to_float(row.get("price_vs_200_sma"))
    position_52_week = to_float(row.get("position_52_week"))

    trend_strength = weighted_score(
        [
            (score_sma_trend(price, sma_50, sma_200), 0.45),
            (score_relative_strength(relative_strength), 0.35),
            (score_52_week_position(position_52_week), 0.20),
        ]
    )
    entry_quality = weighted_score(
        [
            (score_entry_risk(price_vs_200_sma, rsi), 0.65),
            (score_rsi(rsi), 0.35),
        ]
    )
    long_score = weighted_score(
        [
            (trend_strength, 0.70),
            (entry_quality, 0.30),
        ]
    )

    short_score = weighted_score(
        [
            (score_short_trend(price, sma_50, sma_200, relative_strength), 0.55),
            (score_short_relative_strength(relative_strength), 0.25),
            (score_short_entry(price_vs_200_sma, rsi), 0.20),
        ]
    )

    if long_score is not None and long_score >= 0.70:
        long_signal = "LONG"
    elif long_score is not None and long_score >= 0.58:
        long_signal = "LONG WATCH"
    else:
        long_signal = "NO LONG"

    short_blocked = (
        price is not None
        and sma_50 is not None
        and sma_200 is not None
        and relative_strength is not None
        and price > sma_50 > sma_200
        and relative_strength > 0
    )

    if short_blocked:
        short_signal = "NO SHORT - UPTREND"
    elif short_score is not None and short_score >= 0.70:
        short_signal = "SHORT"
    elif short_score is not None and short_score >= 0.58:
        short_signal = "SHORT WATCH"
    else:
        short_signal = "NO SHORT"

    side = "cash"
    if long_signal == "LONG" and short_signal != "SHORT":
        side = "long"
    elif short_signal == "SHORT" and long_signal != "LONG":
        side = "short"

    return Signal(
        ticker=ticker,
        signal_date=signal_date,
        side=side,
        long_signal=long_signal,
        short_signal=short_signal,
        long_score=long_score or 0.50,
        short_score=short_score or 0.50,
        trend_strength=trend_strength or 0.50,
        entry_quality=entry_quality or 0.50,
        relative_strength=relative_strength,
        rsi=rsi,
        price_vs_200_sma=price_vs_200_sma,
    )


def rebalance_dates(index, frequency):
    index = pd.DatetimeIndex(index).sort_values()
    if frequency == "weekly":
        grouped = pd.Series(index=index, data=index).groupby(index.to_period("W-FRI"))
    else:
        grouped = pd.Series(index=index, data=index).groupby(index.to_period("M"))
    return [group.iloc[-1] for _, group in grouped]


def next_trading_day(index, current_date):
    position = index.searchsorted(current_date, side="right")
    if position >= len(index):
        return None
    return index[position]


def trading_day_after_bars(index, entry_date, bars):
    position = index.get_indexer([entry_date])[0]
    exit_position = position + bars
    if exit_position >= len(index):
        return None
    return index[exit_position]


def open_to_open_return(frame, entry_date, exit_date):
    if entry_date not in frame.index or exit_date not in frame.index:
        return None
    entry = to_float(frame.loc[entry_date, "Open"])
    exit_ = to_float(frame.loc[exit_date, "Open"])
    if entry is None or exit_ is None or entry <= 0:
        return None
    return exit_ / entry - 1


def load_data(tickers, benchmark, start, end, warmup_days):
    fetch_start = warmup_start_date(start, warmup_days)
    all_symbols = list(dict.fromkeys([*tickers, benchmark]))
    raw = {}
    for symbol in all_symbols:
        frame = fetch_history(symbol, fetch_start, end)
        if frame.empty:
            raise RuntimeError(f"No usable historical data for {symbol}.")
        raw[symbol] = frame

    benchmark_frame = raw[benchmark]
    enriched = {
        ticker: add_indicators(raw[ticker], benchmark_frame)
        for ticker in tickers
    }
    return raw, enriched, benchmark_frame, fetch_start


def generate_signals(tickers, enriched, benchmark_frame, frequency, test_start, test_end):
    common_index = benchmark_frame.index
    for ticker in tickers:
        common_index = common_index.intersection(enriched[ticker].index)

    dates = rebalance_dates(common_index, frequency)
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)
    dates = [signal_date for signal_date in dates if test_start <= signal_date <= test_end]
    signals = []
    for signal_date in dates:
        for ticker in tickers:
            if signal_date not in enriched[ticker].index:
                continue
            row = enriched[ticker].loc[signal_date]
            if pd.isna(row.get("sma_200")):
                continue
            signals.append(build_signal(ticker, signal_date, row))
    return signals, dates, common_index


def run_portfolio_backtest(
    tickers,
    raw,
    benchmark_frame,
    signals,
    common_index,
    transaction_cost,
    short_borrow_cost,
    max_position_pct,
    allowed_sides=None,
):
    if allowed_sides is None:
        allowed_sides = {"long", "short"}

    signal_map = {(signal.signal_date, signal.ticker): signal for signal in signals}
    dates = sorted(set(signal.signal_date for signal in signals))

    rows = []
    equity = 1.0
    benchmark_equity = 1.0
    basket_equity = 1.0

    for i, signal_date in enumerate(dates[:-1]):
        next_signal_date = dates[i + 1]
        entry_date = next_trading_day(common_index, signal_date)
        exit_date = next_trading_day(common_index, next_signal_date)
        if entry_date is None or exit_date is None:
            continue

        active = []
        all_stock_returns = []
        for ticker in tickers:
            stock_return = open_to_open_return(raw[ticker], entry_date, exit_date)
            if stock_return is not None:
                all_stock_returns.append(stock_return)

            signal = signal_map.get((signal_date, ticker))
            if signal is None or signal.side == "cash" or stock_return is None:
                continue
            if signal.side not in allowed_sides:
                continue

            direction_return = stock_return if signal.side == "long" else -stock_return
            direction_return -= transaction_cost * 2
            if signal.side == "short":
                interval_days = max((exit_date - entry_date).days, 0)
                direction_return -= short_borrow_cost * interval_days / 365
            active.append((signal, direction_return, stock_return))

        position_weight = min(max_position_pct, 1 / len(active)) if active else 0.0
        portfolio_return = sum(item[1] * position_weight for item in active) if active else 0.0
        gross_exposure = position_weight * len(active)
        benchmark_return = open_to_open_return(benchmark_frame, entry_date, exit_date) or 0.0
        basket_return = sum(all_stock_returns) / len(all_stock_returns) if all_stock_returns else 0.0

        equity *= 1 + portfolio_return
        benchmark_equity *= 1 + benchmark_return
        basket_equity *= 1 + basket_return

        rows.append(
            {
                "signal_date": signal_date,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "active_positions": len(active),
                "long_positions": sum(1 for signal, _, _ in active if signal.side == "long"),
                "short_positions": sum(1 for signal, _, _ in active if signal.side == "short"),
                "gross_exposure": gross_exposure,
                "position_weight": position_weight,
                "strategy_return": portfolio_return,
                "benchmark_return": benchmark_return,
                "basket_return": basket_return,
                "strategy_equity": equity,
                "benchmark_equity": benchmark_equity,
                "basket_equity": basket_equity,
            }
        )

    return pd.DataFrame(rows)


def build_trade_log(tickers, raw, signals, common_index, holding_days, transaction_cost, short_borrow_cost):
    rows = []
    for signal in signals:
        if signal.side == "cash":
            continue

        entry_date = next_trading_day(common_index, signal.signal_date)
        if entry_date is None:
            continue
        exit_date = trading_day_after_bars(raw[signal.ticker].index, entry_date, holding_days)
        if exit_date is None:
            continue

        stock_return = open_to_open_return(raw[signal.ticker], entry_date, exit_date)
        if stock_return is None:
            continue

        strategy_return = stock_return if signal.side == "long" else -stock_return
        strategy_return -= transaction_cost * 2
        if signal.side == "short":
            interval_days = max((exit_date - entry_date).days, 0)
            strategy_return -= short_borrow_cost * interval_days / 365
        rows.append(
            {
                "ticker": signal.ticker,
                "signal_date": signal.signal_date.date(),
                "entry_date": entry_date.date(),
                "exit_date": exit_date.date(),
                "side": signal.side,
                "stock_return": stock_return,
                "strategy_return": strategy_return,
                "long_signal": signal.long_signal,
                "short_signal": signal.short_signal,
                "long_score": signal.long_score,
                "short_score": signal.short_score,
                "trend_strength": signal.trend_strength,
                "entry_quality": signal.entry_quality,
                "relative_strength": signal.relative_strength,
                "rsi": signal.rsi,
                "price_vs_200_sma": signal.price_vs_200_sma,
            }
        )
    return pd.DataFrame(rows)


def event_study(signals, raw, benchmark_frame, common_index, horizons, transaction_cost, short_borrow_cost):
    rows = []
    for signal in signals:
        entry_date = next_trading_day(common_index, signal.signal_date)
        if entry_date is None:
            continue

        for horizon in horizons:
            exit_date = trading_day_after_bars(raw[signal.ticker].index, entry_date, horizon)
            if exit_date is None:
                continue

            stock_return = open_to_open_return(raw[signal.ticker], entry_date, exit_date)
            benchmark_return = open_to_open_return(benchmark_frame, entry_date, exit_date)
            if stock_return is None or benchmark_return is None:
                continue

            if signal.side == "long":
                direction_return = stock_return - transaction_cost * 2
            elif signal.side == "short":
                direction_return = -stock_return - transaction_cost * 2
                interval_days = max((exit_date - entry_date).days, 0)
                direction_return -= short_borrow_cost * interval_days / 365
            else:
                direction_return = None

            rows.append(
                {
                    "ticker": signal.ticker,
                    "signal_date": signal.signal_date,
                    "horizon_days": horizon,
                    "side": signal.side,
                    "long_signal": signal.long_signal,
                    "short_signal": signal.short_signal,
                    "stock_return": stock_return,
                    "benchmark_return": benchmark_return,
                    "excess_return": stock_return - benchmark_return,
                    "direction_return": direction_return,
                }
            )

    return pd.DataFrame(rows)


def max_drawdown(equity_curve):
    if equity_curve.empty:
        return None
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1
    return to_float(drawdown.min())


def annualization_factor(interval_rows):
    if interval_rows.empty:
        return None
    start = interval_rows["entry_date"].iloc[0]
    end = interval_rows["exit_date"].iloc[-1]
    days = (end - start).days
    if days <= 0:
        return None
    years = days / 365.25
    return years


def performance_metrics(interval_rows, return_column, equity_column):
    if interval_rows.empty:
        return {}

    returns = interval_rows[return_column].dropna()
    equity = interval_rows[equity_column].dropna()
    years = annualization_factor(interval_rows)
    total_return = equity.iloc[-1] - 1
    cagr = (equity.iloc[-1] ** (1 / years) - 1) if years and years > 0 else None
    periods_per_year = len(returns) / years if years and years > 0 else None
    annual_vol = returns.std() * math.sqrt(periods_per_year) if periods_per_year else None
    sharpe = safe_div(cagr, annual_vol)
    win_rate = (returns > 0).mean() if len(returns) else None

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_vol": annual_vol,
        "sharpe_like": sharpe,
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate,
        "avg_period_return": returns.mean() if len(returns) else None,
    }


def trade_metrics(trade_log):
    if trade_log.empty:
        return {}

    returns = trade_log["strategy_return"].dropna()
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    return {
        "trades": len(returns),
        "long_trades": int((trade_log["side"] == "long").sum()),
        "short_trades": int((trade_log["side"] == "short").sum()),
        "trade_win_rate": (returns > 0).mean() if len(returns) else None,
        "avg_trade": returns.mean() if len(returns) else None,
        "avg_win": wins.mean() if len(wins) else None,
        "avg_loss": losses.mean() if len(losses) else None,
        "profit_factor": safe_div(wins.sum(), abs(losses.sum())) if len(losses) else None,
    }


def print_metrics(title, metrics):
    print(title)
    print(f"Total Return: {format_percent(metrics.get('total_return'))}")
    print(f"CAGR: {format_percent(metrics.get('cagr'))}")
    print(f"Annual Volatility: {format_percent(metrics.get('annual_vol'))}")
    print(f"Sharpe-like CAGR/Vol: {format_number(metrics.get('sharpe_like'))}")
    print(f"Max Drawdown: {format_percent(metrics.get('max_drawdown'))}")
    print(f"Win Rate: {format_percent(metrics.get('win_rate'))}")
    print(f"Average Period Return: {format_percent(metrics.get('avg_period_return'))}")


def print_trade_metrics(metrics):
    print("Trade Stats")
    print(f"Trades: {metrics.get('trades', 0)}")
    print(f"Long Trades: {metrics.get('long_trades', 0)}")
    print(f"Short Trades: {metrics.get('short_trades', 0)}")
    print(f"Trade Win Rate: {format_percent(metrics.get('trade_win_rate'))}")
    print(f"Average Trade: {format_percent(metrics.get('avg_trade'))}")
    print(f"Average Win: {format_percent(metrics.get('avg_win'))}")
    print(f"Average Loss: {format_percent(metrics.get('avg_loss'))}")
    print(f"Profit Factor: {format_number(metrics.get('profit_factor'))}")


def print_exposure(interval_rows):
    if interval_rows.empty:
        return

    print("Exposure")
    print(f"Periods: {len(interval_rows)}")
    print(f"Active Periods: {format_percent((interval_rows['active_positions'] > 0).mean())}")
    print(f"Average Active Positions: {format_number(interval_rows['active_positions'].mean())}")
    print(f"Average Long Positions: {format_number(interval_rows['long_positions'].mean())}")
    print(f"Average Short Positions: {format_number(interval_rows['short_positions'].mean())}")
    if "gross_exposure" in interval_rows:
        print(f"Average Gross Exposure: {format_percent(interval_rows['gross_exposure'].mean())}")
        print(f"Max Gross Exposure: {format_percent(interval_rows['gross_exposure'].max())}")


def print_regime_split(interval_rows):
    if len(interval_rows) < 12:
        return

    midpoint = len(interval_rows) // 2
    first = interval_rows.iloc[:midpoint].copy()
    second = interval_rows.iloc[midpoint:].copy()

    first["strategy_equity"] = (1 + first["strategy_return"]).cumprod()
    first["benchmark_equity"] = (1 + first["benchmark_return"]).cumprod()
    second["strategy_equity"] = (1 + second["strategy_return"]).cumprod()
    second["benchmark_equity"] = (1 + second["benchmark_return"]).cumprod()

    first_strategy = performance_metrics(first, "strategy_return", "strategy_equity")
    first_benchmark = performance_metrics(first, "benchmark_return", "benchmark_equity")
    second_strategy = performance_metrics(second, "strategy_return", "strategy_equity")
    second_benchmark = performance_metrics(second, "benchmark_return", "benchmark_equity")

    print_section("Regime Split")
    print(
        f"First half strategy CAGR: {format_percent(first_strategy.get('cagr'))} | "
        f"benchmark CAGR: {format_percent(first_benchmark.get('cagr'))}"
    )
    print(
        f"Second half strategy CAGR: {format_percent(second_strategy.get('cagr'))} | "
        f"benchmark CAGR: {format_percent(second_benchmark.get('cagr'))}"
    )
    print(
        f"First half max drawdown: {format_percent(first_strategy.get('max_drawdown'))} | "
        f"second half max drawdown: {format_percent(second_strategy.get('max_drawdown'))}"
    )


def print_yearly_results(interval_rows):
    if interval_rows.empty:
        return

    print_section("Yearly Results")
    yearly = interval_rows.copy()
    yearly["year"] = yearly["entry_date"].dt.year

    for year, group in yearly.groupby("year"):
        strategy_return = (1 + group["strategy_return"]).prod() - 1
        benchmark_return = (1 + group["benchmark_return"]).prod() - 1
        basket_return = (1 + group["basket_return"]).prod() - 1
        avg_exposure = group["gross_exposure"].mean() if "gross_exposure" in group else None
        print(
            f"{year}: strategy {format_percent(strategy_return)} | "
            f"SPY {format_percent(benchmark_return)} | "
            f"basket {format_percent(basket_return)} | "
            f"avg exposure {format_percent(avg_exposure)}"
        )


def print_start_date_robustness(interval_rows, minimum_periods=24):
    if interval_rows.empty:
        return

    print_section("Start-Date Robustness")
    years = sorted(interval_rows["entry_date"].dt.year.unique())
    printed = False
    for year in years[:-1]:
        subset = interval_rows[interval_rows["entry_date"].dt.year >= year].copy()
        if len(subset) < minimum_periods:
            continue
        subset["strategy_equity"] = (1 + subset["strategy_return"]).cumprod()
        subset["benchmark_equity"] = (1 + subset["benchmark_return"]).cumprod()
        strategy = performance_metrics(subset, "strategy_return", "strategy_equity")
        benchmark = performance_metrics(subset, "benchmark_return", "benchmark_equity")
        print(
            f"Starting {year}: strategy CAGR {format_percent(strategy.get('cagr'))}, "
            f"SPY CAGR {format_percent(benchmark.get('cagr'))}, "
            f"max DD {format_percent(strategy.get('max_drawdown'))}"
        )
        printed = True

    if not printed:
        print("Not enough periods for start-date robustness.")


def print_ablation_results(full_rows, long_only_rows, short_only_rows):
    print_section("Ablation Tests")
    variants = [
        ("Long + Short", full_rows),
        ("Long Only", long_only_rows),
        ("Short Only", short_only_rows),
    ]
    for name, rows in variants:
        metrics = performance_metrics(rows, "strategy_return", "strategy_equity")
        ending = rows["strategy_equity"].iloc[-1] if not rows.empty else None
        print(
            f"{name}: total {format_percent(metrics.get('total_return'))}, "
            f"CAGR {format_percent(metrics.get('cagr'))}, "
            f"max DD {format_percent(metrics.get('max_drawdown'))}, "
            f"ending multiple {format_number(ending)}x"
        )


def print_event_study(events):
    if events.empty:
        print("No event study rows.")
        return

    print_section("Event Study")
    grouped = (
        events.groupby(["horizon_days", "side"], dropna=False)
        .agg(
            observations=("stock_return", "count"),
            avg_stock_return=("stock_return", "mean"),
            avg_excess_return=("excess_return", "mean"),
            avg_direction_return=("direction_return", "mean"),
            win_rate=("direction_return", lambda series: (series.dropna() > 0).mean()),
        )
        .reset_index()
    )

    for _, row in grouped.iterrows():
        side = row["side"]
        print(
            f"{int(row['horizon_days'])} bars | {side}: "
            f"n={int(row['observations'])}, "
            f"stock={format_percent(row['avg_stock_return'])}, "
            f"excess={format_percent(row['avg_excess_return'])}, "
            f"direction={format_percent(row['avg_direction_return'])}, "
            f"win={format_percent(row['win_rate'])}"
        )


def print_signal_counts(signals):
    frame = pd.DataFrame(
        {
            "ticker": [signal.ticker for signal in signals],
            "side": [signal.side for signal in signals],
            "long_signal": [signal.long_signal for signal in signals],
            "short_signal": [signal.short_signal for signal in signals],
        }
    )
    if frame.empty:
        print("No signals generated.")
        return

    print_section("Signal Counts")
    print(frame.groupby(["ticker", "side"]).size().unstack(fill_value=0).to_string())
    print()
    print("Long signal counts:")
    print(frame["long_signal"].value_counts().to_string())
    print()
    print("Short signal counts:")
    print(frame["short_signal"].value_counts().to_string())


def run_backtest(args):
    tickers = [ticker.upper() for ticker in args.tickers]
    benchmark = args.benchmark.upper()

    end = args.end
    if end is None:
        end = (date.today() + timedelta(days=1)).isoformat()

    raw, enriched, benchmark_frame, fetch_start = load_data(
        tickers,
        benchmark,
        args.start,
        end,
        args.warmup_days,
    )
    signals, _, common_index = generate_signals(
        tickers,
        enriched,
        benchmark_frame,
        args.rebalance,
        args.start,
        end,
    )
    if not signals:
        raise RuntimeError("No signals generated. Try an earlier start date.")

    interval_rows = run_portfolio_backtest(
        tickers,
        raw,
        benchmark_frame,
        signals,
        common_index,
        args.transaction_cost,
        args.short_borrow_cost,
        args.max_position_pct,
        {"long", "short"},
    )
    long_only_rows = run_portfolio_backtest(
        tickers,
        raw,
        benchmark_frame,
        signals,
        common_index,
        args.transaction_cost,
        args.short_borrow_cost,
        args.max_position_pct,
        {"long"},
    )
    short_only_rows = run_portfolio_backtest(
        tickers,
        raw,
        benchmark_frame,
        signals,
        common_index,
        args.transaction_cost,
        args.short_borrow_cost,
        args.max_position_pct,
        {"short"},
    )
    trade_log = build_trade_log(
        tickers,
        raw,
        signals,
        common_index,
        args.holding_days,
        args.transaction_cost,
        args.short_borrow_cost,
    )
    events = event_study(
        signals,
        raw,
        benchmark_frame,
        common_index,
        args.event_horizons,
        args.transaction_cost,
        args.short_borrow_cost,
    )

    print_section("Backtest Setup")
    print(f"Tickers: {', '.join(tickers)}")
    print(f"Benchmark: {benchmark}")
    print(f"Start: {args.start}")
    print(f"End: {end}")
    print(f"Warmup Data Start: {fetch_start}")
    print(f"Rebalance: {args.rebalance}")
    print(f"Trade holding days for trade log: {args.holding_days}")
    print(f"Transaction cost per side: {format_percent(args.transaction_cost)}")
    print(f"Short borrow cost annualized: {format_percent(args.short_borrow_cost)}")
    print(f"Max position size: {format_percent(args.max_position_pct)}")
    print("Data used for signals: historical price/volume only.")
    print("No fundamentals, analyst estimates, current market cap, or current yfinance info are used.")
    print("Signals are created after the signal-date close and entered at the next trading-day open.")

    print_signal_counts(signals)

    print_section("Portfolio Results")
    strategy_metrics = performance_metrics(interval_rows, "strategy_return", "strategy_equity")
    benchmark_metrics = performance_metrics(interval_rows, "benchmark_return", "benchmark_equity")
    basket_metrics = performance_metrics(interval_rows, "basket_return", "basket_equity")
    print_metrics("Strategy Long/Short Portfolio", strategy_metrics)
    print()
    print_metrics(f"{benchmark} Buy-and-Hold Benchmark", benchmark_metrics)
    print()
    print_metrics("Equal-Weight Basket Buy-and-Hold", basket_metrics)

    print_section("Dollar Results")
    print(f"Starting Capital: {format_money(args.initial_capital)}")
    if not interval_rows.empty:
        strategy_end = args.initial_capital * interval_rows["strategy_equity"].iloc[-1]
        benchmark_end = args.initial_capital * interval_rows["benchmark_equity"].iloc[-1]
        basket_end = args.initial_capital * interval_rows["basket_equity"].iloc[-1]
        print(f"Strategy Ending Value: {format_money(strategy_end)}")
        print(f"{benchmark} Ending Value: {format_money(benchmark_end)}")
        print(f"Equal-Weight Basket Ending Value: {format_money(basket_end)}")
        print(f"Strategy Profit/Loss: {format_money(strategy_end - args.initial_capital)}")
        print(f"{benchmark} Profit/Loss: {format_money(benchmark_end - args.initial_capital)}")
        print(f"Basket Profit/Loss: {format_money(basket_end - args.initial_capital)}")
    else:
        print("No completed intervals to calculate ending value.")

    print()
    print_exposure(interval_rows)
    print_regime_split(interval_rows)
    print_yearly_results(interval_rows)
    print_start_date_robustness(interval_rows)
    print_ablation_results(interval_rows, long_only_rows, short_only_rows)

    print_section("Trade Log Results")
    print_trade_metrics(trade_metrics(trade_log))
    if not trade_log.empty:
        by_ticker = (
            trade_log.groupby(["ticker", "side"])["strategy_return"]
            .agg(["count", "mean"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        print()
        print("By ticker / side:")
        for _, row in by_ticker.iterrows():
            print(
                f"{row['ticker']} {row['side']}: "
                f"n={int(row['count'])}, avg={format_percent(row['mean'])}"
            )

    print_event_study(events)

    if args.save_csv:
        interval_path = "backtest_portfolio_intervals.csv"
        long_only_path = "backtest_long_only_intervals.csv"
        short_only_path = "backtest_short_only_intervals.csv"
        trade_path = "backtest_trades.csv"
        event_path = "backtest_events.csv"
        interval_rows.to_csv(interval_path, index=False)
        long_only_rows.to_csv(long_only_path, index=False)
        short_only_rows.to_csv(short_only_path, index=False)
        trade_log.to_csv(trade_path, index=False)
        events.to_csv(event_path, index=False)
        print_section("Saved Files")
        print(interval_path)
        print(long_only_path)
        print(short_only_path)
        print(trade_path)
        print(event_path)

    print_section("Bias Controls")
    print("- No parameter optimization is performed.")
    print("- Thresholds are fixed before seeing the result.")
    print("- Signals use only data available by the signal-date close.")
    print("- Trades enter on the next trading-day open.")
    print("- Indicator warmup data is fetched before the reported start date.")
    print("- Portfolio exposure is capped by max position size.")
    print("- Short trades include an annualized borrow-cost assumption.")
    print("- Current fundamentals and analyst estimates are intentionally excluded.")
    print("- Survivorship bias still exists because the ticker list is hand-picked and alive today.")
    print("- Ticker-selection bias still exists; test larger/unrelated universes before trusting it.")
    print("- This is a technical-core backtest, not a full backtest of every stock_analyzer.py field.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Bias-controlled technical backtest for the stock analyzer strategy core."
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end")
    parser.add_argument("--rebalance", choices=["monthly", "weekly"], default="monthly")
    parser.add_argument("--holding-days", type=int, default=63)
    parser.add_argument("--event-horizons", nargs="+", type=int, default=[21, 63, 126])
    parser.add_argument("--transaction-cost", type=float, default=0.001)
    parser.add_argument("--short-borrow-cost", type=float, default=0.02)
    parser.add_argument("--max-position-pct", type=float, default=0.25)
    parser.add_argument("--initial-capital", type=float, default=1_000)
    parser.add_argument("--warmup-days", type=int, default=DEFAULT_WARMUP_DAYS)
    parser.add_argument("--save-csv", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    run_backtest(args)


if __name__ == "__main__":
    main()
