import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 解决画图中文显示问题（替换为微软雅黑，支持粗体）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

print("--- 🎨 第四阶段：探索性数据分析 (EDA) 图表生成 ---")

# 加载数据
df = pd.read_csv('final_engineered_data.csv')
target_col = 'SpeedAvg_10m'

# ==========================================
# 任务一：绘制【多高度数据集分布对比图】 (升级版)
# ==========================================
print("正在生成 多高度风速数据分布对比图...")
plt.figure(figsize=(12, 6), dpi=150)

# 使用 seaborn 的核密度估计图(KDE)，分别画出三个高度的风速分布，设置半透明填充
sns.kdeplot(data=df['SpeedAvg_10m'], fill=True, color='#4A90E2', label='10米风速 (SpeedAvg_10m)', alpha=0.5)
sns.kdeplot(data=df['SpeedAvg_50m'], fill=True, color='#50E3C2', label='50米风速 (SpeedAvg_50m)', alpha=0.5)
sns.kdeplot(data=df['SpeedAvg_100m'], fill=True, color='#F5A623', label='100米风速 (SpeedAvg_100m)', alpha=0.5)

plt.title('不同高度平均风速分布对比图 (10m vs 50m vs 100m)', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('风速 (m/s)', fontsize=12)
plt.ylabel('数据密度分布', fontsize=12)
plt.legend(fontsize=11)
plt.grid(axis='y', linestyle='--', alpha=0.6)

# 优化边框
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('dataset_distribution_3heights.png', dpi=300)
print("✅ 高清多高度数据分布图已保存为 'dataset_distribution_3heights.png'")


# ==========================================
# 任务二：绘制【特征相关性热力图】 (高阶过滤版)
# ==========================================
print("正在计算特征相关性并生成热力图...")
# 剔除时间戳列后计算皮尔逊相关系数矩阵
corr_matrix = df.drop(columns=['Date & Time Stamp']).corr()

# 计算所有特征与目标变量(10m风速)的绝对相关系数，并从大到小排序
target_corr = corr_matrix[target_col].abs().sort_values(ascending=False)

# 提取排名前 12 的核心特征（包含目标变量自身），防止全特征画图导致拥挤成马赛克
top_12_features = target_corr.head(12).index
top_corr_matrix = df[top_12_features].corr()

plt.figure(figsize=(12, 10), dpi=150)
# 绘制热力图，使用 coolwarm 色系，标出具体的保留两位小数的值
sns.heatmap(top_corr_matrix, annot=True, cmap='coolwarm', fmt=".2f",
            linewidths=1, linecolor='white', cbar_kws={"shrink": .8})

plt.title('Top 12 核心气象特征相关性热力图', fontsize=18, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(fontsize=11)

plt.tight_layout()
plt.savefig('feature_correlation_heatmap.png', dpi=300)
print("✅ 特征相关性热力图已保存为 'feature_correlation_heatmap.png'")

plt.show()