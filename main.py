import tushare as ts
import pandas as pd
import pandas_ta as ta
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt


ts.set_token("e11f57e26c2a0270d2de4a61bd1605982cdc86191e68e95540ec3be4")
pro = ts.pro_api()


df = pro.daily(ts_code='600589.SH', start_date='20220101', end_date='20250731')
df = df.sort_values('trade_date').reset_index(drop=True)


df['ma5'] = df['close'].rolling(window=5).mean()
df['ma10'] = df['close'].rolling(window=10).mean()
df.ta.macd(close='close', append=True)
df.ta.rsi(length=14, append=True)
df.ta.kdj(append=True)

print(df.columns)



df['label'] = df['close'].shift(-1)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)


def create_sequences(data, label_col, seq_len=20):
    X, y = [], []
    for i in range(len(data) - seq_len):
        seq = data.iloc[i:i+seq_len].drop(label_col, axis=1).values
        label = data.iloc[i+seq_len][label_col]
        X.append(seq)
        y.append(label)
    return np.array(X), np.array(y)


feature_cols = ['open', 'high', 'low', 'close', 'vol', 'ma5', 'ma10',
                'MACD_12_26_9', 'MACDh_12_26_9', 'MACDs_12_26_9',
                'RSI_14', 'K_9_3', 'D_9_3', 'J_9_3', 'label']

data = df[feature_cols]
from sklearn.preprocessing import MinMaxScaler


scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(data.drop('label', axis=1))
y_scaled = scaler_y.fit_transform(data['label'].values.reshape(-1, 1))


data_scaled = pd.DataFrame(X_scaled, columns=feature_cols[:-1])
data_scaled['label'] = y_scaled

X, y = create_sequences(data_scaled, label_col='label', seq_len=20)
y = y.reshape(-1, 1)


X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)
dataset = TensorDataset(X_tensor, y_tensor)


train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1) 
    def forward(self, x):
        out, _ = self.lstm(x)       
        out = out[:, -1, :]         
        out = self.fc(out)          
        return out



model = LSTMModel(input_dim=X.shape[2])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(100):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            pred = model(xb)
            val_loss += criterion(pred, yb).item()

    print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")


model.eval()
with torch.no_grad():
    preds = model(X_tensor).numpy()
    true = y_tensor.numpy()


preds_inv = scaler_y.inverse_transform(preds)
true_inv = scaler_y.inverse_transform(true)

plt.figure(figsize=(12, 5))
plt.plot(true[-200:], label='True Price')
plt.plot(preds[-200:], label='Predicted Price')
plt.legend()
plt.title("Transformer Model: True vs Predicted Closing Price")
plt.show()
