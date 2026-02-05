pip install numpy pandas torch scikit-learn statsmodels
# ==============================
# DSSM TIME SERIES PROJECT - END TO END
# ==============================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ==============================
# 1. DATA GENERATION
# ==============================

np.random.seed(42)

time_steps = 5000
variables = 5

t = np.arange(time_steps)

data = []

for i in range(variables):
    seasonal = np.sin(0.02 * t + i)
    trend = 0.001 * t
    noise = np.random.normal(scale=0.2, size=time_steps)
    series = seasonal + trend + noise
    data.append(series)

data = np.stack(data, axis=1)

df = pd.DataFrame(data, columns=[f'var{i}' for i in range(variables)])

# ==============================
# 2. PREPARE DATA
# ==============================

seq_len = 20

def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

X, y = create_sequences(data, seq_len)

train_size = int(len(X) * 0.8)

X_train = torch.tensor(X[:train_size], dtype=torch.float32)
y_train = torch.tensor(y[:train_size], dtype=torch.float32)

X_test = torch.tensor(X[train_size:], dtype=torch.float32)
y_test = torch.tensor(y[train_size:], dtype=torch.float32)

# ==============================
# 3. DSSM MODEL
# ==============================

class DSSM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(DSSM, self).__init__()

        self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)

        self.g = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        self.h = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        latent = self.g(out[:, -1, :])
        observation = self.h(latent)
        return observation

model = DSSM(input_size=variables, hidden_size=32)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ==============================
# 4. TRAINING LOOP
# ==============================

epochs = 10

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# ==============================
# 5. DSSM PREDICTIONS
# ==============================

model.eval()
with torch.no_grad():
    preds = model(X_test).numpy()

true_vals = y_test.numpy()

# ==============================
# 6. BASELINE SARIMAX
# ==============================

baseline_preds = []

for i in range(variables):
    model_sarima = SARIMAX(df.iloc[:train_size+seq_len, i], order=(1,1,1))
    result = model_sarima.fit(disp=False)
    forecast = result.forecast(steps=len(true_vals))
    baseline_preds.append(forecast.values)

baseline_preds = np.array(baseline_preds).T

# ==============================
# 7. METRICS
# ==============================

def smape(y_true, y_pred):
    return np.mean(
        np.abs(y_true - y_pred) /
        ((np.abs(y_true) + np.abs(y_pred)) / 2)
    ) * 100

print("\n===== DSSM METRICS =====")
print("RMSE:", np.sqrt(mean_squared_error(true_vals, preds)))
print("MAE:", mean_absolute_error(true_vals, preds))
print("sMAPE:", smape(true_vals, preds))

print("\n===== BASELINE METRICS =====")
print("RMSE:", np.sqrt(mean_squared_error(true_vals, baseline_preds)))
print("MAE:", mean_absolute_error(true_vals, baseline_preds))
print("sMAPE:", smape(true_vals, baseline_preds))

# ==============================
# 8. SAVE MODEL
# ==============================

torch.save(model.state_dict(), "dssm_model.pt")

config = {
    "input_size": variables,
    "hidden_size": 32,
    "sequence_length": seq_len
}

print("\nModel and config ready for submission.")
