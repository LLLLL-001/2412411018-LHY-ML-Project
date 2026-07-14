import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import math
import torch
import numpy as np
import random
import os

# 解决画图中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def seed_everything(seed=42):
    # 固定 Python 自带的随机种子
    random.seed(seed)
    # 固定 Hash 随机种子
    os.environ['PYTHONHASHSEED'] = str(seed)
    # 固定 NumPy 的随机种子
    np.random.seed(seed)
    # 固定 PyTorch 的随机种子 (CPU)
    torch.manual_seed(seed)
    # 固定 PyTorch 的随机种子 (GPU)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # 强制 cuDNN 使用确定性算法
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 在代码最开头调用，42 是深度学习界最常用的致敬宇宙的种子数字
seed_everything(42)

print("--- 🚀 第二阶段：四大模型单步预测训练与评估 ---")

# ==========================================
# 1. 数据加载、划分 (7:2:1) 与标准化
# ==========================================
df = pd.read_csv('final_engineered_data.csv')

# 我们以预测 10米高度的平均风速 为目标
target_col = 'SpeedAvg_10m'
feature_cols = [col for col in df.columns if col not in ['Date & Time Stamp', target_col]]

X = df[feature_cols].values
y = df[[target_col]].values

# 严格按时间顺序划分 7:2:1
total_len = len(df)
train_size = int(total_len * 0.7)
val_size = int(total_len * 0.2)

X_train, y_train = X[:train_size], y[:train_size]
X_val, y_val = X[train_size:train_size + val_size], y[train_size:train_size + val_size]
X_test, y_test = X[train_size + val_size:], y[train_size + val_size:]

# 数据标准化 (Standardization) - 仅在训练集上 fit，防止数据泄露
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
y_train_scaled = scaler_y.fit_transform(y_train)

X_val_scaled = scaler_X.transform(X_val)
y_val_scaled = scaler_y.transform(y_val)

X_test_scaled = scaler_X.transform(X_test)
y_test_scaled = scaler_y.transform(y_test)

print(f"数据划分完成! 训练集: {len(X_train)}条, 验证集: {len(X_val)}条, 测试集: {len(X_test)}条")


# ==========================================
# 2. 构建 PyTorch 数据集 (滑动窗口 seq_len=1)
# ==========================================
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, seq_len=1):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        return self.X[idx:idx + self.seq_len], self.y[idx + self.seq_len]


seq_length = 1
batch_size = 64

train_loader = DataLoader(TimeSeriesDataset(X_train_scaled, y_train_scaled, seq_length), batch_size=batch_size,
                          shuffle=False)
val_loader = DataLoader(TimeSeriesDataset(X_val_scaled, y_val_scaled, seq_length), batch_size=batch_size, shuffle=False)
test_loader = DataLoader(TimeSeriesDataset(X_test_scaled, y_test_scaled, seq_length), batch_size=batch_size,
                         shuffle=False)

# ==========================================
# 3. 定义三大 PyTorch 模型
# ==========================================
input_dim = X_train.shape[1]


# 模型 1: Linear Regression (Baseline)
class LinearModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x[:, -1, :])


# 模型 2: LSTM
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# 模型 3: Transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].to(x.device)


class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.input_linear = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_linear(x)
        x = self.pos_encoder(x)
        out = self.transformer_encoder(x)
        return self.fc(out[:, -1, :])


# ==========================================
# 4. PyTorch 模型训练与评估函数
# ==========================================
def train_and_evaluate(model, model_name, epochs=15):
    print(f"\n🚀 开始训练 {model_name}...")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), f"{model_name.replace(' ', '_')}.pth")
    print(f"💾 模型已保存为 {model_name.replace(' ', '_')}.pth")

    model.eval()
    preds, actuals = [], []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            preds.append(model(batch_X).numpy())
            actuals.append(batch_y.numpy())

    preds = scaler_y.inverse_transform(np.concatenate(preds)).flatten()
    actuals = scaler_y.inverse_transform(np.concatenate(actuals)).flatten()

    mse = mean_squared_error(actuals, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actuals, preds)
    r2 = r2_score(actuals, preds)

    print(f"📊 {model_name} 测试集评估结果:")
    print(f"   MSE:  {mse:.4f} | RMSE: {rmse:.4f}")
    print(f"   MAE:  {mae:.4f} | R2:   {r2:.4f}")

    return actuals, preds


# ==========================================
# 5. 执行训练并获取预测结果
# ==========================================
# 训练三大 PyTorch 模型
model_linear = LinearModel(input_dim)
model_lstm = LSTMModel(input_dim)
model_transformer = TransformerModel(input_dim)

# 获取滑动窗口产生的真实值 (截断了前 seq_len 个) 和前三个模型的预测值
actuals_windowed, preds_linear = train_and_evaluate(model_linear, "Linear Regression")
_, preds_lstm = train_and_evaluate(model_lstm, "LSTM Model")
_, preds_transformer = train_and_evaluate(model_transformer, "Transformer Model")

# 🚀 新增：模型 4 Random Forest 训练与评估
print("\n🚀 开始训练 Random Forest Model...")

# 【修复核心】手动为随机森林构造“时间偏移”，彻底杜绝数据穿越
# 训练集：用 t 时刻的特征 ([:-1])，去拟合 t+1 时刻的标签 ([1:])
X_train_rf = X_train_scaled[:-1]
y_train_rf = y_train_scaled[1:].ravel()

rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_rf, y_train_rf)

# 测试集：同样使用 t 时刻的特征，预测 t+1 时刻的风速
X_test_rf = X_test_scaled[:-1]
preds_rf_scaled = rf_model.predict(X_test_rf)
preds_rf = scaler_y.inverse_transform(preds_rf_scaled.reshape(-1, 1)).flatten()

# 这里的 actuals_windowed 刚好也是测试集 t+1 时刻的真实标签，完美对齐
mse_rf = mean_squared_error(actuals_windowed, preds_rf)
rmse_rf = np.sqrt(mse_rf)
mae_rf = mean_absolute_error(actuals_windowed, preds_rf)
r2_rf = r2_score(actuals_windowed, preds_rf)

print(f"📊 Random Forest 测试集评估结果:")
print(f"   MSE:  {mse_rf:.4f} | RMSE: {rmse_rf:.4f}")
print(f"   MAE:  {mae_rf:.4f} | R2:   {r2_rf:.4f}")

# ==========================================
# 6. 生成极客风格可视化报告
# ==========================================
print("\n正在生成高清可视化对比图...")
plot_len = 200

# 🌟 图 1：四大模型预测对比折线图
plt.figure(figsize=(15, 6), dpi=150)
plt.plot(actuals_windowed[:plot_len], label='真实风速 (True)', color='black', linewidth=2)
plt.plot(preds_linear[:plot_len], label='Linear Regression', color='blue', linestyle='--')
plt.plot(preds_lstm[:plot_len], label='LSTM Model', color='red', linestyle='-.')
plt.plot(preds_transformer[:plot_len], label='Transformer', color='green', linestyle=':')
plt.plot(preds_rf[:plot_len], label='Random Forest', color='darkorange', linestyle='-')

plt.title('四种模型单步风速预测对比 (测试集前200步)', fontsize=16, pad=15)
plt.xlabel('时间序列样本点', fontsize=12)
plt.ylabel('风速 (m/s)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('single_step_comparison_4models.png', dpi=300)

# 🌟 图 2：随机森林特征重要性图 (高分利器)
importances = rf_model.feature_importances_
indices = np.argsort(importances)[-10:]  # 取 Top 10
top_features = [feature_cols[i] for i in indices]
top_importances = importances[indices]

plt.figure(figsize=(12, 7), dpi=150)
bars = plt.barh(range(len(indices)), top_importances, color='#4A90E2', edgecolor='#2C3E50', linewidth=1.2, height=0.6)
plt.yticks(range(len(indices)), top_features, fontsize=12)
plt.xticks(fontsize=11)

# 添加数值标签
for bar in bars:
    plt.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
             f'{bar.get_width():.4f}', va='center', ha='left', fontsize=11, color='#333333')

plt.title('随机森林 - Top 10 核心特征重要性归因分析', fontsize=18, pad=20)
plt.xlabel('特征对预测结果的相对贡献权重', fontsize=14, labelpad=15)
plt.grid(axis='x', linestyle='--', alpha=0.6)
ax2 = plt.gca()
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_color('#2C3E50')
ax2.spines['bottom'].set_color('#2C3E50')

plt.tight_layout()
plt.savefig('rf_feature_importance_HD.png', dpi=600, bbox_inches='tight')

print("\n✅ 第二阶段大功告成！所有模型参数及高清图表均已保存！")
plt.show()