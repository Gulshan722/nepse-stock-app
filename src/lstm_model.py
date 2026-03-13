import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler


# ---------- Device selection ----------
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# ---------- LSTM Model ----------
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ---------- Data preparation ----------
def create_sequences(data, look_back=60):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(data[i + look_back])
    return np.array(X), np.array(y)


# ---------- Training ----------
def train_lstm(
    df,
    feature="Close",
    look_back=60,
    epochs=10,
    batch_size=32,
    lr=0.001
):
    prices = df[feature].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    prices_scaled = scaler.fit_transform(prices)

    X, y = create_sequences(prices_scaled, look_back)

    X = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    y = torch.tensor(y, dtype=torch.float32).to(DEVICE)

    model = LSTMModel().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {loss.item():.6f} | "
            f"Device: {DEVICE}"
        )

    return model, scaler


# ---------- Future prediction ----------
def predict_future(model, scaler, df, future_days=5, look_back=60):
    model.eval()

    device = next(model.parameters()).device

    data = df["Close"].values.reshape(-1, 1)
    scaled_data = scaler.transform(data)

    last_seq = scaled_data[-look_back:]
    last_seq = torch.tensor(last_seq, dtype=torch.float32).unsqueeze(0).to(device)
    # shape: (1, look_back, 1)

    predictions = []

    with torch.no_grad():
        for _ in range(future_days):
            next_val = model(last_seq)          # shape: (1, 1)
            predictions.append(next_val.item())

            # FIX: force correct 3D shape
            next_val = next_val.unsqueeze(2)    # (1, 1, 1)

            last_seq = torch.cat(
                (last_seq[:, 1:, :], next_val),
                dim=1
            )

    predictions = scaler.inverse_transform(
        [[p] for p in predictions]
    ).flatten()

    return predictions
