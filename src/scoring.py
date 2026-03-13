import numpy as np

def score_stock(df, future_prices=None):
    """
    Scores a stock using technical indicators + ML forecast.
    Returns a score (0–100) and a trading signal.
    """

    # -------------------------
    # Validation
    # -------------------------
    required_cols = [
        "Close",
        "EMA_10", "EMA_20",
        "RSI_14",
        "MACD", "MACD_Signal",
        "SMA_50", "SMA_200",
        "BB_Middle",
        "ATR_14",
        "Volume"
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required indicator columns: {missing}")

    latest = df.iloc[-1]
    score = 0

    # -------------------------
    # 1. Trend strength (EMA)
    # -------------------------
    if latest["EMA_10"] > latest["EMA_20"]:
        score += 12

    # -------------------------
    # 2. Momentum (RSI)
    # -------------------------
    rsi = latest["RSI_14"]
    if 45 <= rsi <= 65:
        score += 14
    elif 35 <= rsi < 45:
        score += 8

    # -------------------------
    # 3. MACD momentum
    # -------------------------
    if latest["MACD"] > latest["MACD_Signal"]:
        score += 14

    # -------------------------
    # 4. Structure vs averages
    # -------------------------
    if latest["Close"] > latest["SMA_50"]:
        score += 12

    if latest["Close"] > latest["SMA_200"]:
        score += 6

    # -------------------------
    # 5. Bollinger positioning
    # -------------------------
    if latest["Close"] < latest["BB_Middle"]:
        score += 8

    # -------------------------
    # 6. Volume confirmation
    # -------------------------
    vol_ma = df["Volume"].rolling(20).mean().iloc[-1]
    if not np.isnan(vol_ma) and latest["Volume"] > vol_ma:
        score += 10

    # -------------------------
    # 7. Volatility risk (ATR)
    # -------------------------
    atr_ratio = latest["ATR_14"] / latest["Close"]
    if atr_ratio < 0.025:
        score += 8
    elif atr_ratio < 0.04:
        score += 4

    # -------------------------
    # 8. ML forecast contribution
    # -------------------------
    if future_prices is not None and len(future_prices) > 0:
        expected_return = (future_prices[-1] - latest["Close"]) / latest["Close"]

        if expected_return > 0.03:
            score += 16
        elif expected_return > 0.015:
            score += 10
        elif expected_return > 0:
            score += 6

    # -------------------------
    # Final decision
    # -------------------------
    if score >= 75:
        signal = "BUY"
    elif score >= 55:
        signal = "HOLD"
    else:
        signal = "SELL"

    return {
        "score": round(score, 2),
        "signal": signal
    }
