<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/Power%20Consumption%20Prediction-1a1a2e?style=for-the-badge&logo=python&logoColor=white">
    <img alt="Power Consumption Prediction" src="https://img.shields.io/badge/Power%20Consumption%20Prediction-0055A4?style=for-the-badge&logo=python&logoColor=white">
  </picture>
</p>

<p align="center">
  基于 <b>Python</b> + <b>Flask</b> + <b>scikit-learn</b> 的居民小区用电量预测系统，支持命令行脚本和 Web 交互界面两种运行方式，实现数据预处理、多模型预测、小区差异对比与季节用电特征分析。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/scikit--learn-1.2-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Pandas-1.5-150458?logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Plotly-5.14-3F4F75?logo=plotly&logoColor=white" alt="Plotly">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
</p>

---

## 目录

- [项目简介](#项目简介)
- [技术栈](#技术栈)
- [核心功能](#核心功能)
- [快速开始](#快速开始)
- [数据集格式](#数据集格式)
- [功能模块](#功能模块)
- [系统架构](#系统架构)
- [运行结果](#运行结果)
- [项目结构](#项目结构)
- [许可证](#许可证)

---

## 项目简介

居民小区日用电量预测与用电模式分析系统，通过 Python 数据分析与机器学习技术，对 residential 小区的日用电量进行多模型预测，并对比分析不同小区的用电模式差异与季节用电特征。

---

## 技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | Flask 3.x |
| 数据分析 | Pandas, NumPy |
| 机器学习 | scikit-learn (LinearRegression, RandomForest, GradientBoosting) |
| 命令行可视化 | Matplotlib + Seaborn |
| Web 可视化 | Plotly.js (热力图、柱状图) |
| 前端 | 原生 HTML5 / CSS3 / JavaScript (无框架依赖) |
| 数据格式 | openpyxl (Excel 读写) |

---

## 核心功能

- **多模型预测**：集成线性回归、随机森林、梯度提升三种回归模型，自动选取最优
- **数据预处理**：缺失值中位数填充、分类特征 One-Hot 编码、相关性分析
- **小区差异对比**：分别对每个小区建模预测，输出 MAE/RMSE 对比
- **季节用电分析**：按春夏秋冬分组统计日均用电量，识别用电高峰与低谷季节
- **双模式运行**：支持命令行 (main.py) 与 Web 界面 (app.py) 两种交互方式

---

## 快速开始

### 环境要求

- Python 3.8+
- 建议使用虚拟环境

### 安装依赖

```bash
pip install -r requirements.txt
```

### 方式一：命令行运行

```bash
python3 main.py
```

自动完成全部分析流程，在终端输出结果，同时生成两张 PNG 图表。

### 方式二：Web 界面运行

```bash
python3 app.py
```

浏览器访问 http://127.0.0.1:5100，拖拽上传 Excel/CSV 数据集，一键完成分析。

---

## 数据集格式

上传的数据集需包含以下列（列名含关键词即可自动识别）：

| 关键词 | 示例列名 | 说明 |
|--------|----------|------|
| 日期 / date | `日期` | 时间序列索引 |
| 小区 / community | `小区编号` | 小区标识（支持多个） |
| 用电 / kWh / electricity | `日用电量(kWh)` | 预测目标 |
| 日类型 / type | `日类型` | 分类特征（自动 One-Hot 编码） |
| 其他数值列 | `日平均气温(℃)`、`降雨量(mm)`、`相对湿度(%)` 等 | 连续特征 |

支持格式：`.xlsx` / `.xls` / `.csv`

---

## 功能模块

### 数据预处理

#### 缺失值填充

遍历所有数值列，用中位数填充缺失值，确保模型训练不受缺失数据干扰。

```python
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
```

Web 版 (app.py) 在此基础上额外返回缺失值统计信息，前端展示填充前/后的对比。

#### 分类特征编码

对 `日类型` 等分类列执行 One-Hot 编码，将类别变量转换为模型可用的哑变量。

```python
df_encoded = pd.get_dummies(df, columns=['日类型'], drop_first=False)
```

#### 特征与标签相关性分析

计算所有数值特征与目标变量 `日用电量(kWh)` 的皮尔逊相关系数，按绝对值降序排列，输出热力图。

```python
corr_matrix = corr_df.corr()
target_corr = corr_matrix['日用电量(kWh)'].drop('日用电量(kWh)').sort_values(key=abs, ascending=False)
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0)
```

Web 版使用 Plotly 生成交互式热力图，支持悬停查看数值、缩放平移。

---

### 预测模型构建与评估

#### 时间序列划分

严格按时间顺序，为每个小区分别取前 270 天作为训练集、后 95 天作为测试集，避免数据泄露。

```python
for c_id in [1, 2]:
    c_data = df_encoded[df_encoded['小区编号'] == c_id].sort_values(by='日期').reset_index(drop=True)
    train_list.append(c_data.iloc[:270])
    test_list.append(c_data.iloc[270:])
```

#### 三种回归模型

| 模型 | 算法 | 超参数 |
|------|------|--------|
| 线性回归 | `LinearRegression()` | 默认 |
| 随机森林回归 | `RandomForestRegressor()` | `random_state=42, n_estimators=100` |
| 梯度提升回归 | `GradientBoostingRegressor()` | `random_state=42, n_estimators=100` |

#### 评估指标与模型选优

使用 MAE（平均绝对误差）和 RMSE（均方根误差）评估模型性能，以 MAE 最小者为最优模型。

```python
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

best_name = min(results, key=lambda k: results[k]['MAE'])
```

> 示例输出：梯度提升回归最优（MAE ≈ 32 kWh，RMSE ≈ 39 kWh），显著优于线性回归（MAE ≈ 51 kWh）。

---

### 小区用电差异分析

使用最优模型分别计算每个小区的 MAE，对比实际日均用电量与预测值。

```python
for c_id in [1, 2]:
    c_test = test_df[test_df[f'小区编号_{c_id}'] == 1]
    c_mae = mean_absolute_error(c_test['日用电量(kWh)'], c_test['pred'])
    c_mean_actual = c_test['日用电量(kWh)'].mean()
```

> 示例输出：小区1 MAE=34.76 kWh，小区2 MAE=30.28 kWh。小区1 用电量更高（约 851 kWh/天）且波动性更强。

---

### 季节用电特征分析

#### 季节划分

| 季节 | 月份 |
|------|------|
| 春季 | 3-5 月 |
| 夏季 | 6-8 月 |
| 秋季 | 9-11 月 |
| 冬季 | 12-2 月 |

```python
def get_season(month):
    if month in [3, 4, 5]: return '春季'
    elif month in [6, 7, 8]: return '夏季'
    elif month in [9, 10, 11]: return '秋季'
    else: return '冬季'
```

#### 分组统计与可视化

按 `季节 x 小区` 分组计算日均用电量，绘制分组柱状图与趋势折线图。

```python
seasonal_avg = df.groupby(['季节', '小区编号'])['日用电量(kWh)'].mean().unstack()
seasonal_avg = seasonal_avg.reindex(['春季', '夏季', '秋季', '冬季'])
```

每个小区自动生成洞察：用电高峰季节、低谷季节、季节波动幅度百分比。

---

## 系统架构

```
templates/index.html              前端页面
  - 拖拽上传组件
  - Plotly.js 图表
static/app.js                     交互逻辑 (Fetch + Render)
static/style.css                  响应式样式
        |
        | POST /api/analyze (FormData)
        v
app.py                            Flask 后端
  detect_columns() -> 列名自动检测
  preprocess()        -> 数据预处理
  train_and_evaluate() -> 三模型训练 + MAE/RMSE 评估
  seasonal_analysis()  -> 季节分组统计
  -> 返回 JSON (含 Plotly 图表数据)
```

### 前端特性

- **拖拽上传**：支持拖放和点击选择文件
- **分步加载动画**：分析过程中轮播提示当前阶段
- **Plotly 交互图表**：3 张图表（相关性热力图、模型对比柱状图、季节分组柱状图）均支持悬停/缩放/导出
- **响应式布局**：CSS Grid + 媒体查询，适配桌面端（1100px 宽）到手机端（480px 宽）

### 后端特性

- **列名自动检测**：通过关键词匹配（中英文）自动识别日期列、小区列、目标列、分类列
- **容错处理**：文件格式校验、数据量校验（不足 50 行自动跳过）
- **结构化 JSON 响应**：数据概览、预处理详情、模型结果、季节洞察统一封装

---

## 运行结果

### 命令行输出

```
阶段一：数据预处理
[1.1] 各列缺失值统计：
降雨量(mm)    14
  -> 列 '降雨量(mm)' 的缺失值已用中位数 22.80 填充

[1.3] 特征与标签（日用电量）相关性分析：
  日最低气温(℃)   : -0.0604
  日最高气温(℃)   : -0.0603
  降雨量(mm)      : -0.0324
  相对湿度(%)     : +0.0035

阶段二：三种算法模型构建与评估
  线性回归       -> MAE: 51.24 kWh, RMSE: 60.54 kWh
  随机森林回归   -> MAE: 32.63 kWh, RMSE: 39.70 kWh
  梯度提升回归   -> MAE: 32.52 kWh, RMSE: 39.95 kWh

最优模型: 梯度提升回归（MAE=32.52 kWh）

阶段三：两个小区预测误差对比分析
  小区 1: MAE: 34.76 kWh, 日均用电量: 850.57 kWh
  小区 2: MAE: 30.28 kWh, 日均用电量: 548.81 kWh

阶段四：季节用电特征分析与可视化
各季节日均用电量统计（单位：kWh）：
        小区1    小区2
春季   836.50   538.98
夏季   886.72   590.18
秋季   828.21   538.80
冬季   893.85   586.32
```

---

## 项目结构

```
project/
├── main.py                              # 命令行分析脚本
├── app.py                               # Flask Web 后端
├── requirements.txt                     # Python 依赖清单
├── community_electricity.xlsx           # 原始数据集
├── correlation_heatmap.png              # 相关性热力图
├── seasonal_electricity_comparison.png  # 季节对比图
├── templates/
│   └── index.html                       # Web 前端页面
└── static/
    ├── style.css                        # 响应式样式表
    └── app.js                           # 前端交互与图表渲染
```

---

## 许可证

本项目仅用于学术研究与学习目的。
