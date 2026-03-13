from src.data_loader import load_stock_csv
from src.indicators import compute_indicators
from src.lstm_model import train_lstm, predict_future
from src.scoring import score_stock


def run_pipeline(
    csv_path: str,
    feature: str = "Close",
    look_back: int = 60,
    epochs: int = 50,
    future_days: int = 5
):
    """
    Runs the full NEPSE stock analysis pipeline.
    """

    # 1. Load data
    df = load_stock_csv(csv_path)

    # 2. Compute indicators
    df_ind = compute_indicators(df)

    # 3. Train LSTM
    model, scaler = train_lstm(
        df_ind,
        feature=feature,
        look_back=look_back,
        epochs=epochs
    )

    # 4. Predict future prices
    future_prices = predict_future(
        model,
        scaler,
        df_ind,
        future_days=future_days
    )

    # 5. Score stock
    result = score_stock(df_ind, future_prices=future_prices)

    return {
        "symbol": df_ind["Symbol"].iloc[-1],
        "last_close": df_ind["Close"].iloc[-1],
        "future_prices": future_prices,
        "score": result["score"],
        "signal": result["signal"]
    }


if __name__ == "__main__":
    output = run_pipeline(
        csv_path="data/samples/NABIL.csv",
        epochs=50,
        future_days=5
    )

    print("\n=== NEPSE STOCK ANALYSIS RESULT ===")
    print(f"Symbol       : {output['symbol']}")
    print(f"Last Close  : {output['last_close']:.2f}")
    print(f"Score       : {output['score']}")
    print(f"Signal      : {output['signal']}")
    print(f"Forecast    : {output['future_prices']}")
