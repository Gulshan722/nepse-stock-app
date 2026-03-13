import pandas as pd
import os

def load_stock_csv(file_path: str) -> pd.DataFrame:
    """
    Load NEPSE stock CSV file and prepare it for analysis.
    
    Expected CSV columns: 
    Symbol, Date, Open, High, Low, Close, Percent Change, Volume, Turn Over
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    # Load CSV
    df = pd.read_csv(file_path)
    
    # Ensure proper column names
    expected_columns = ["Symbol", "Date", "Open", "High", "Low", "Close", "Percent Change", "Volume", "Turn Over"]
    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    # Convert Date column to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort by date ascending
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Clean numeric columns
    numeric_cols = ["Open", "High", "Low", "Close", "Volume", "Turn Over"]
    for col in numeric_cols:
        # Remove commas and convert to float
        df[col] = df[col].astype(str).str.replace(",", "")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Optional: compute daily percent change if missing
    if "Percent Change" not in df.columns or df["Percent Change"].isnull().all():
        df["Percent Change"] = df["Close"].pct_change() * 100

    return df
