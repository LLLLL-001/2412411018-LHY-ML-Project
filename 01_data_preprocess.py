import pandas as pd
import numpy as np

print("--- 🚀 第一阶段：开始数据预处理与特征工程 ---")


# ==========================================
# 1. 定义函数：读取并拼接单个高度的 Train/Val/Test
# ==========================================
def load_and_concat(height_prefix):
    folder = 'wind_data'
    # 读取三个切片
    df_train = pd.read_parquet(f'{folder}/{height_prefix}_train.parquet')
    df_val = pd.read_parquet(f'{folder}/{height_prefix}_val.parquet')
    df_test = pd.read_parquet(f'{folder}/{height_prefix}_test.parquet')

    # 纵向合并 (按时间顺序拼接)
    df = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # 为列名添加高度后缀 (例如 SpeedAvg 变成 SpeedAvg_10m)，防止合并时列名冲突
    time_col = 'Date & Time Stamp'
    df = df.rename(columns={col: f'{col}_{height_prefix}' for col in df.columns if col != time_col})
    return df


# 读取三个高度的数据
print("正在加载并合并 10m, 50m, 100m 数据...")
df_10m = load_and_concat('10m')
df_50m = load_and_concat('50m')
df_100m = load_and_concat('100m')

# ==========================================
# 2. 核心操作：根据时间戳横向拼接为大宽表
# ==========================================
time_col = 'Date & Time Stamp'
# 将 10m 和 50m 合并
df_merged = pd.merge(df_10m, df_50m, on=time_col, how='inner')
# 再将结果与 100m 合并
df_merged = pd.merge(df_merged, df_100m, on=time_col, how='inner')

# 将时间列转换为标准的 datetime 格式，并按时间排序确保时序严格正确
df_merged[time_col] = pd.to_datetime(df_merged[time_col])
df_merged = df_merged.sort_values(by=time_col).reset_index(drop=True)

# ==========================================
# 3. 数据清洗：处理缺失值 (作业硬性要求)
# ==========================================
print("正在使用线性插值法处理缺失值...")
# 策略：时间序列最适合用线性插值 (Linear Interpolation)
df_merged = df_merged.interpolate(method='linear')
# 兜底策略：如果头尾有缺失，用前向/后向填充
df_merged = df_merged.bfill().ffill()

# ==========================================
# 4. 高级特征工程 (得分关键点)
# ==========================================
print("正在进行特征工程 (时间特征提取 & 风向周期性编码)...")
# A. 提取时间特征：捕捉气象的昼夜和季节周期
df_merged['Hour'] = df_merged[time_col].dt.hour
df_merged['Month'] = df_merged[time_col].dt.month

# B. 风向转换：将 0-360 度的断层特征转换为连续的 Sin/Cos 向量
for height in ['10m', '50m', '100m']:
    dir_col = f'DirectionAvg_{height}'
    if dir_col in df_merged.columns:
        df_merged[f'WindDir_Sin_{height}'] = np.sin(df_merged[dir_col] * np.pi / 180)
        df_merged[f'WindDir_Cos_{height}'] = np.cos(df_merged[dir_col] * np.pi / 180)
        # 删掉原始的角度列
        df_merged.drop(columns=[dir_col], inplace=True)

# ==========================================
# 5. 保存最终清洗好的数据
# ==========================================
output_file = 'final_engineered_data.csv'
df_merged.to_csv(output_file, index=False)

print(f"\n✅ 第一阶段大功告成！完美的数据集已保存为：{output_file}")
print(f"最终大宽表的维度为: {df_merged.shape}")