"""
居民小区日用电量预测与用电模式分析 —— Web 应用
Flask 后端：支持上传数据集、数据预处理、模型训练评估、小区对比、季节分析
"""

import os
import json
import tempfile
import numpy as np
import pandas as pd
import plotly
import plotly.graph_objs as go
from flask import Flask, render_template, request, jsonify
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB 上限

# ---------- 列名自动检测 ----------
def detect_columns(df: pd.DataFrame):
    """自动检测日期列、小区列、目标列、分类列"""
    cols = df.columns.tolist()

    date_keywords = ['日期', 'date', '时间', 'time', 'timestamp', 'ds']
    community_keywords = ['小区', 'community', '区域', 'area', 'quarter']
    target_keywords = ['用电', 'kwh', 'electricity', 'power', 'consumption', '用量']
    categorical_keywords = ['日类型', '类型', 'type', 'category', '分类']

    def _find(keywords):
        for c in cols:
            cl = c.lower().replace(' ', '').replace('_', '')
            for kw in keywords:
                if kw.lower() in cl:
                    return c
        return None

    return {
        'date_col': _find(date_keywords),
        'community_col': _find(community_keywords),
        'target_col': _find(target_keywords),
        'categorical_cols': [c for c in cols if any(kw in c.lower() for kw in categorical_keywords)],
    }


# ---------- 预处理 ----------
def preprocess(df: pd.DataFrame, col_map: dict):
    """缺失值填充、分类编码、特征与标签分离，返回预处理信息"""
    info = {}

    # 缺失值统计
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    info['missing_before'] = {str(k): int(v) for k, v in missing.items()}

    # 中位数填充所有数值列
    num_cols = df.select_dtypes(include=[np.number]).columns
    filled = {}
    for c in num_cols:
        if df[c].isnull().any():
            median_v = df[c].median()
            df[c] = df[c].fillna(median_v)
            filled[str(c)] = round(float(median_v), 2)
    info['filled'] = filled

    # 日期列转换
    date_col = col_map['date_col']
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

    # 分类特征 One-Hot 编码
    cat_cols = col_map['categorical_cols']
    encoded_cols = []
    if cat_cols:
        for c in cat_cols:
            if c in df.columns and df[c].dtype == 'object':
                df = pd.get_dummies(df, columns=[c], drop_first=False)
                encoded_cols.append(c)
    info['encoded_categorical'] = encoded_cols
    # 新增的哑变量列
    new_dummy_cols = [c for c in df.columns if any(c.startswith(ec + '_') for ec in encoded_cols)]
    info['dummy_columns'] = new_dummy_cols

    # 相关性分析 —— 只取数值列
    target = col_map['target_col']
    num_df = df.select_dtypes(include=[np.number])
    if target in num_df.columns:
        corr = num_df.corr()[target].drop(target, errors='ignore').sort_values(key=abs, ascending=False)
        info['correlation'] = [
            {'feature': str(k), 'correlation': round(float(v), 4)}
            for k, v in corr.items()
        ]
        # 热力图数据
        corr_matrix = num_df.corr()
        info['heatmap'] = {
            'z': corr_matrix.round(4).values.tolist(),
            'x': corr_matrix.columns.tolist(),
            'y': corr_matrix.index.tolist(),
        }

    return df, info


# ---------- 模型训练与评估 ----------
def train_and_evaluate(df: pd.DataFrame, col_map: dict):
    """时间序列划分、三模型训练、评估、选优，返回结果 JSON"""
    date_col = col_map['date_col']
    community_col = col_map['community_col']
    target_col = col_map['target_col']

    # 按小区分别划分训练集（前270天）与测试集（后95天）
    communities = sorted(df[community_col].unique())
    train_list, test_list = [], []

    for cid in communities:
        c_data = df[df[community_col] == cid].sort_values(by=date_col).reset_index(drop=True)
        if len(c_data) < 50:
            continue  # 数据量太少，跳过
        train_size = min(270, max(int(len(c_data) * 0.75), 30))
        test_size = min(95, max(int(len(c_data) * 0.25), 10))
        train_list.append(c_data.iloc[:train_size])
        test_list.append(c_data.iloc[train_size:train_size + test_size])

    if not train_list:
        raise ValueError("没有足够数据进行训练/测试划分")

    train_df = pd.concat(train_list).reset_index(drop=True)
    test_df = pd.concat(test_list).reset_index(drop=True)

    # 小区编号 One-Hot
    train_df = pd.get_dummies(train_df, columns=[community_col], drop_first=False)
    test_df = pd.get_dummies(test_df, columns=[community_col], drop_first=False)

    exclude = [date_col, target_col]
    feature_cols = [c for c in train_df.columns if c not in exclude]

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    # 三模型
    models = {
        '线性回归': LinearRegression(),
        '随机森林回归': RandomForestRegressor(random_state=42, n_estimators=100),
        '梯度提升回归': GradientBoostingRegressor(random_state=42, n_estimators=100),
    }

    model_results = []
    best_name, best_mae, best_model, best_preds = None, float('inf'), None, None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        model_results.append({
            'name': name,
            'mae': round(float(mae), 2),
            'rmse': round(float(rmse), 2),
        })
        if mae < best_mae:
            best_mae, best_name, best_model, best_preds = mae, name, model, preds

    # 各小区预测误差
    test_df['_pred'] = best_preds
    community_analysis = []
    for cid in communities:
        col_name = f'{community_col}_{cid}'
        if col_name in test_df.columns:
            c_test = test_df[test_df[col_name] == 1]
            if len(c_test) > 0:
                c_mae = mean_absolute_error(c_test[target_col], c_test['_pred'])
                community_analysis.append({
                    'community': str(cid),
                    'mae': round(float(c_mae), 2),
                    'avg_actual': round(float(c_test[target_col].mean()), 2),
                    'avg_pred': round(float(c_test['_pred'].mean()), 2),
                    'samples': int(len(c_test)),
                })

    # 模型对比柱状图数据
    bar_data = {
        'models': [r['name'] for r in model_results],
        'mae': [r['mae'] for r in model_results],
        'rmse': [r['rmse'] for r in model_results],
    }

    return {
        'model_results': model_results,
        'best_model': best_name,
        'best_mae': round(best_mae, 2),
        'community_analysis': community_analysis,
        'communities': [str(c) for c in communities],
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'feature_count': len(feature_cols),
        'bar_data': bar_data,
    }


# ---------- 季节分析 ----------
def seasonal_analysis(df: pd.DataFrame, col_map: dict):
    """按季节划分，统计各小区日均用电量，生成柱状图数据"""
    date_col = col_map['date_col']
    community_col = col_map['community_col']
    target_col = col_map['target_col']

    def get_season(m):
        if m in [3, 4, 5]: return '春季'
        elif m in [6, 7, 8]: return '夏季'
        elif m in [9, 10, 11]: return '秋季'
        else: return '冬季'

    df['_month'] = df[date_col].dt.month
    df['_season'] = df['_month'].apply(get_season)

    seasonal_avg = df.groupby(['_season', community_col])[target_col].mean().unstack()
    season_order = ['春季', '夏季', '秋季', '冬季']
    seasonal_avg = seasonal_avg.reindex([s for s in season_order if s in seasonal_avg.index])

    communities = [str(c) for c in seasonal_avg.columns]
    data_for_chart = {
        'seasons': list(seasonal_avg.index),
        'communities': communities,
        'series': {str(c): [round(float(v), 2) if not pd.isna(v) else 0
                            for v in seasonal_avg[c].values]
                   for c in seasonal_avg.columns},
    }

    # 文字洞察
    insights = []
    for c in seasonal_avg.columns:
        vals = seasonal_avg[c]
        max_s = vals.idxmax()
        min_s = vals.idxmin()
        mean_v = vals.mean()
        variation = (vals.max() - vals.min()) / mean_v * 100 if mean_v > 0 else 0
        insights.append({
            'community': str(c),
            'peak_season': str(max_s), 'peak_value': round(float(vals.max()), 2),
            'low_season': str(min_s), 'low_value': round(float(vals.min()), 2),
            'variation_pct': round(float(variation), 1),
        })

    return {
        'chart_data': data_for_chart,
        'insights': insights,
    }


# ==================== Routes ====================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """接收上传文件，运行完整分析流水线"""
    if 'file' not in request.files:
        return jsonify({'error': '未找到上传文件'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ('.xlsx', '.xls', '.csv'):
        return jsonify({'error': f'不支持的文件格式: {ext}，请上传 .xlsx / .xls / .csv'}), 400

    try:
        # 读取文件
        if ext == '.csv':
            df = pd.read_csv(file, encoding='utf-8')
        else:
            df = pd.read_excel(file)

        if df.empty:
            return jsonify({'error': '文件内容为空'}), 400

        # 列名检测
        col_map = detect_columns(df)
        required = ['date_col', 'community_col', 'target_col']
        missing = [k for k in required if col_map.get(k) is None]
        if missing:
            hints = {
                'date_col': '日期/date',
                'community_col': '小区/community',
                'target_col': '用电量/kWh',
            }
            msg = '未能自动检测以下列，请确保列名包含关键词：\n' + \
                  '\n'.join(f'  · {hints[k]} 相关列' for k in missing)
            return jsonify({
                'error': msg,
                'found_columns': df.columns.tolist(),
            }), 400

        # 预处理
        df, preproc_info = preprocess(df.copy(), col_map)

        # 数据概览
        overview = {
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': df.columns.tolist(),
            'date_col': col_map['date_col'],
            'community_col': col_map['community_col'],
            'target_col': col_map['target_col'],
            'communities': [str(c) for c in sorted(df[col_map['community_col']].unique())],
            'date_range': [
                str(df[col_map['date_col']].min().date()),
                str(df[col_map['date_col']].max().date()),
            ],
        }

        # 模型训练
        model_info = train_and_evaluate(df, col_map)

        # 季节分析
        season_info = seasonal_analysis(df, col_map)

        # 清理临时列
        df.drop(columns=['_month', '_season'], errors='ignore', inplace=True)

        return jsonify({
            'overview': overview,
            'preprocessing': preproc_info,
            'models': model_info,
            'seasonal': season_info,
        })

    except pd.errors.EmptyDataError:
        return jsonify({'error': '文件内容为空或格式不正确'}), 400
    except Exception as e:
        return jsonify({'error': f'分析过程出错: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5100)
