# atr_sweep.py

from src.data_loader import load_stock_csv
from src.indicators import compute_indicators
from src.backtesting import backtest_scoring

# 1️⃣ Load and compute indicators
df = load_stock_csv("data/samples/NABIL.csv")
df_ind = compute_indicators(df)

# 2️⃣ Define ATR multipliers to test
atr_values = [0.8, 1.0, 1.2, 1.5, 2.0, 2.5]

# 3️⃣ Store results
results = []

for atr in atr_values:
    print(f"Running backtest for ATR={atr}...")
    stats = backtest_scoring(
        df_ind,
        lookahead_days=5,
        warmup=220,
        atr_multiplier=atr
    )
    results.append({
        "ATR": atr,
        "Trades": stats["total_trades"],
        "WinRate": round(stats["win_rate"], 3),
        "AvgReturn": round(float(stats["avg_return"]), 4),
        "Expectancy": round(float(stats["expectancy"]), 4),
        "MaxDD": round(float(stats["max_drawdown"]), 3),
    })

# 4️⃣ Print results in a clean table
print(f"{'ATR':<6} {'Trades':<8} {'WinRate':<8} {'AvgReturn':<10} {'Expectancy':<10} {'MaxDD':<8}")
for r in results:
    print(f"{r['ATR']:<6} {r['Trades']:<8} {r['WinRate']:<8} {r['AvgReturn']:<10} {r['Expectancy']:<10} {r['MaxDD']:<8}")
