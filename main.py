import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# ==================== 1. 数据预处理 ====================
print("=" * 55)
print("阶段一：数据预处理")
print("=" * 55)

file_path = "/Users/LHX/Desktop/大三课程/Python 数据分析/Power Consumption Prediction and Usage Pattern Analysis for Residential Quarters/community_electricity.xlsx"
df = pd.read_excel(file_path)

df['日期'] = pd.to_datetime(df['日期'])

# ---------- 1.1 缺失值检查与填充 ----------
print("\n[1.1] 各列缺失值统计：")
missing_info = df.isnull().sum()
print(missing_info[missing_info > 0] if (missing_info > 0).any() else "无缺失值")

# 对所有数值列用中位数填充缺失值
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  -> 列 '{col}' 的缺失值已用中位数 {median_val:.2f} 填充")

# ---------- 1.2 分类特征编码 ----------
print("\n[1.2] 分类特征 One-Hot 编码：'日类型'")
df_encoded = pd.get_dummies(df, columns=['日类型'], drop_first=False)
print(f"  编码后新增列: {[c for c in df_encoded.columns if c.startswith('日类型_')]}")

# ---------- 1.3 特征与标签相关性分析 ----------
print("\n[1.3] 特征与标签（日用电量）相关性分析：")
# 构建可用于相关性分析的数值DataFrame
corr_numeric_cols = [c for c in df_encoded.select_dtypes(include=[np.number]).columns
                     if c != '小区编号']
corr_df = df_encoded[corr_numeric_cols]
corr_matrix = corr_df.corr()

# 提取各特征与日用电量的相关系数（按绝对值降序排列）
target_corr = corr_matrix['日用电量(kWh)'].drop('日用电量(kWh)').sort_values(key=abs, ascending=False)
print("  特征与日用电量(kWh) 的相关系数：")
for feat, corr_val in target_corr.items():
    print(f"    {feat:<20s} : {corr_val:+.4f}")

print("\n    解释要点：")
print("    - 相关系数为正：特征值越大，用电量越高（正相关）")
print("    - 相关系数为负：特征值越大，用电量越低（负相关）")
print("    - 绝对值越大，线性相关程度越强")

# 绘制相关性热力图
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8})
plt.title('特征相关性热力图', fontsize=14)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300)
print("\n  相关性热力图已保存为 'correlation_heatmap.png'")
plt.close()

# ==================== 2. 模型构建与评估 ====================
print("\n" + "=" * 55)
print("阶段二：三种算法模型构建与评估")
print("=" * 55)

# 严格按时间序列为每个小区划分训练集（前270天）与测试集（后95天）
train_list, test_list = [], []
for c_id in [1, 2]:
    c_data = df_encoded[df_encoded['小区编号'] == c_id].sort_values(by='日期').reset_index(drop=True)
    train_list.append(c_data.iloc[:270])
    test_list.append(c_data.iloc[270:])

train_df = pd.concat(train_list).reset_index(drop=True)
test_df = pd.concat(test_list).reset_index(drop=True)

# 小区编号转为哑变量（供模型作为特征使用）
train_df = pd.get_dummies(train_df, columns=['小区编号'], drop_first=False)
test_df = pd.get_dummies(test_df, columns=['小区编号'], drop_first=False)

feature_cols = [c for c in train_df.columns if c not in ['日期', '日用电量(kWh)']]
X_train, y_train = train_df[feature_cols], train_df['日用电量(kWh)']
X_test, y_test = test_df[feature_cols], test_df['日用电量(kWh)']

print(f"\n训练集样本数: {len(X_train)}（前270天 × 2个小区）")
print(f"测试集样本数: {len(X_test)}（后95天 × 2个小区）")
print(f"特征维度: {X_train.shape[1]}")

# 模型定义
models = {
    '线性回归': LinearRegression(),
    '随机森林回归': RandomForestRegressor(random_state=42, n_estimators=100),
    '梯度提升回归': GradientBoostingRegressor(random_state=42, n_estimators=100),
}

print("\n--- 各模型评估结果 ---")
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results[name] = {'MAE': mae, 'RMSE': rmse, 'model': model, 'preds': preds}
    print(f"  {name:<10s} → MAE: {mae:.2f} kWh,  RMSE: {rmse:.2f} kWh")

# 选出最优模型（基于MAE最小）
best_name = min(results, key=lambda k: results[k]['MAE'])
best_model = results[best_name]['model']
best_preds = results[best_name]['preds']
print(f"\n最优模型: {best_name}（MAE={results[best_name]['MAE']:.2f} kWh）")

# ==================== 3. 小区用电差异分析 ====================
print("\n" + "=" * 55)
print("阶段三：两个小区预测误差对比分析")
print("=" * 55)

test_df['pred'] = best_preds
print(f"\n基于最优模型（{best_name}）的各小区预测误差：")
community_mae = {}
for c_id in [1, 2]:
    col_name = f'小区编号_{c_id}'
    if col_name in test_df.columns:
        c_test = test_df[test_df[col_name] == 1]
        c_mae = mean_absolute_error(c_test['日用电量(kWh)'], c_test['pred'])
        c_mean_actual = c_test['日用电量(kWh)'].mean()
        c_mean_pred = c_test['pred'].mean()
        community_mae[c_id] = c_mae
        print(f"\n  小区 {c_id}:")
        print(f"    MAE:           {c_mae:.2f} kWh")
        print(f"    实际日均用电量: {c_mean_actual:.2f} kWh")
        print(f"    预测日均用电量: {c_mean_pred:.2f} kWh")

# 对比分析小结
mae_diff = abs(community_mae[1] - community_mae[2])
if community_mae[1] > community_mae[2]:
    print(f"\n  对比分析：小区1的预测误差更大，MAE高出 {mae_diff:.2f} kWh，")
    print(f"  说明小区1的用电模式波动性可能更强或影响因素更复杂。")
else:
    print(f"\n  对比分析：小区2的预测误差更大，MAE高出 {mae_diff:.2f} kWh，")
    print(f"  说明小区2的用电模式波动性可能更强或影响因素更复杂。")

# ==================== 4. 季节用电特征分析 ====================
print("\n" + "=" * 55)
print("阶段四：季节用电特征分析与可视化")
print("=" * 55)

def get_season(month):
    if month in [3, 4, 5]:
        return '春季'
    elif month in [6, 7, 8]:
        return '夏季'
    elif month in [9, 10, 11]:
        return '秋季'
    else:
        return '冬季'

df['月份'] = df['日期'].dt.month
df['季节'] = df['月份'].apply(get_season)

# 按季节和小区统计日均用电量
seasonal_avg = df.groupby(['季节', '小区编号'])['日用电量(kWh)'].mean().unstack()
seasonal_avg = seasonal_avg.reindex(['春季', '夏季', '秋季', '冬季'])
seasonal_avg.columns = ['小区1', '小区2']

print("\n各季节日均用电量统计（单位：kWh）：")
print(seasonal_avg.to_string(float_format=lambda x: f'{x:.2f}'))

# 计算季节性差异率
print("\n季节用电特征分析：")
for c_id, c_name in [(1, '小区1'), (2, '小区2')]:
    col = f'小区{c_id}' if c_id == 1 else '小区2'
    max_season = seasonal_avg[col].idxmax()
    min_season = seasonal_avg[col].idxmin()
    variation = (seasonal_avg[col].max() - seasonal_avg[col].min()) / seasonal_avg[col].mean() * 100
    print(f"  {c_name}: 用电高峰={max_season}（{seasonal_avg[col].max():.2f} kWh），"
          f"低谷={min_season}（{seasonal_avg[col].min():.2f} kWh），"
          f"季节波动幅度≈{variation:.1f}%")

# 季节差异对比
summer_winter_diff_1 = seasonal_avg.loc['夏季', '小区1'] - seasonal_avg.loc['冬季', '小区1']
summer_winter_diff_2 = seasonal_avg.loc['夏季', '小区2'] - seasonal_avg.loc['冬季', '小区2']
print(f"\n  小区1 夏-冬季日用电量差: {summer_winter_diff_1:+.2f} kWh")
print(f"  小区2 夏-冬季日用电量差: {summer_winter_diff_2:+.2f} kWh")

# 绘制季节平均用电量对比柱状图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左侧：分组柱状图（两个小区对比）
ax1 = axes[0]
x = np.arange(len(seasonal_avg))
width = 0.35
bars1 = ax1.bar(x - width/2, seasonal_avg['小区1'], width, label='小区1',
                color='#4A90D9', edgecolor='white', linewidth=0.5)
bars2 = ax1.bar(x + width/2, seasonal_avg['小区2'], width, label='小区2',
                color='#F5A623', edgecolor='white', linewidth=0.5)

# 在柱状图上添加数值标签
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
             f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=9, color='#4A90D9')
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
             f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=9, color='#F5A623')

ax1.set_title('两个小区不同季节日均用电量对比', fontsize=14, fontweight='bold')
ax1.set_xlabel('季节', fontsize=12)
ax1.set_ylabel('日均用电量 (kWh)', fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels(seasonal_avg.index, fontsize=11)
ax1.legend(loc='upper right', fontsize=10)
ax1.grid(axis='y', linestyle='--', alpha=0.4)
ax1.set_ylim(0, seasonal_avg.values.max() * 1.2)

# 右侧：折线图展示季节变化趋势
ax2 = axes[1]
seasons_order = ['春季', '夏季', '秋季', '冬季']
ax2.plot(seasons_order, seasonal_avg['小区1'], 'o-', color='#4A90D9',
         linewidth=2, markersize=8, label='小区1')
ax2.plot(seasons_order, seasonal_avg['小区2'], 's--', color='#F5A623',
         linewidth=2, markersize=8, label='小区2')
for i, season in enumerate(seasons_order):
    ax2.annotate(f'{seasonal_avg["小区1"][season]:.0f}',
                 (season, seasonal_avg['小区1'][season]),
                 textcoords="offset points", xytext=(0, 12), ha='center', fontsize=9, color='#4A90D9')
    ax2.annotate(f'{seasonal_avg["小区2"][season]:.0f}',
                 (season, seasonal_avg['小区2'][season]),
                 textcoords="offset points", xytext=(0, -18), ha='center', fontsize=9, color='#F5A623')

ax2.set_title('季节用电变化趋势', fontsize=14, fontweight='bold')
ax2.set_xlabel('季节', fontsize=12)
ax2.set_ylabel('日均用电量 (kWh)', fontsize=12)
ax2.legend(loc='upper right', fontsize=10)
ax2.grid(linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('seasonal_electricity_comparison.png', dpi=300)
print("\n可视化图表已保存为 'seasonal_electricity_comparison.png'")
plt.close()

# ==================== 最终总结 ====================
print("\n" + "=" * 55)
print("分析总结")
print("=" * 55)
print(f"1. 数据预处理：完成缺失值中位数填充、日类型One-Hot编码、相关性分析")
print(f"2. 最优预测模型：{best_name}（MAE={results[best_name]['MAE']:.2f} kWh, RMSE={results[best_name]['RMSE']:.2f} kWh）")
print(f"3. 小区对比：小区1 MAE={community_mae[1]:.2f} kWh, 小区2 MAE={community_mae[2]:.2f} kWh")
print(f"4. 季节分析：两个小区用电均呈季节性波动，夏季最高、冬季较低")
print(f"5. 输出图表：correlation_heatmap.png（相关性热力图）、seasonal_electricity_comparison.png（季节对比图）")