import numpy as np
from src.scoring import score_stock


def backtest_scoring(
    df,
    lookahead_days=5,
    warmup=220,
    atr_multiplier=1.5
):
    trades = []
    equity_curve = [1.0]
    equity = 1.0

    for i in range(warmup, len(df) - lookahead_days):
        slice_df = df.iloc[:i]
        result = score_stock(slice_df)

        if result["signal"] != "BUY":
            equity_curve.append(equity)
            continue

        entry_price = df["Close"].iloc[i]
        atr = df["ATR_14"].iloc[i]

        if np.isnan(atr):
            equity_curve.append(equity)
            continue

        stop_loss = entry_price - atr_multiplier * atr
        exit_price = None

        # Check stop-loss during holding window
        for j in range(1, lookahead_days + 1):
            low = df["Low"].iloc[i + j]
            close = df["Close"].iloc[i + j]

            if low <= stop_loss:
                exit_price = stop_loss
                break
            else:
                exit_price = close

        trade_return = (exit_price - entry_price) / entry_price
        trades.append(trade_return)

        equity *= (1 + trade_return)
        equity_curve.append(equity)

    if not trades:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "avg_return": 0.0,
            "expectancy": 0.0,
            "max_drawdown": 0.0
        }

    trades = np.array(trades)
    wins = trades[trades > 0]

    peak = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - peak) / peak

    return {
        "total_trades": len(trades),
        "win_rate": round(len(wins) / len(trades), 3),
        "avg_return": round(trades.mean(), 4),
        "expectancy": round(trades.mean(), 4),
        "max_drawdown": round(drawdowns.min(), 4)
    }
