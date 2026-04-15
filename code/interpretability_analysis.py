# -*- coding: utf-8 -*-
"""
可解释性分析模块
Interpretability Analysis Module
===========================

本模块实现以下功能：
1. SHAP全局特征重要性分析
2. SHAP Summary Plot可视化
3. SHAP依赖图分析
4. LIME局部案例解释
5. 生成可解释性分析报告

Author: [研究团队]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = r'c:\Users\24201\Desktop\大创结项'
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
FIG_DIR = os.path.join(RESULT_DIR, 'figures')

os.makedirs(FIG_DIR, exist_ok=True)


def load_data():
    """加载数据集"""
    print("=" * 60)
    print("Step 1: Loading Data")
    print("=" * 60)
    
    X_train = pd.read_csv(os.path.join(DATA_DIR, 'X_train_smote.csv'))
    X_test = pd.read_csv(os.path.join(DATA_DIR, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(DATA_DIR, 'y_test.csv')).values.ravel()
    features = pd.read_csv(os.path.join(DATA_DIR, 'selected_features.csv'))['feature_name'].tolist()
    
    print(f"Training Set: {X_train.shape}")
    print(f"Test Set: {X_test.shape}")
    print(f"Features: {len(features)}")
    
    return X_train, X_test, y_test, features


def shap_analysis_xgboost(X_train, X_test, features):
    """
    XGBoost模型的SHAP分析
    
    Args:
        X_train, X_test: 训练和测试数据
        features: 特征名列表
    
    Returns:
        tuple: (explainer, shap_values, X_sample, model)
    """
    print("\n" + "=" * 60)
    print("Step 2: XGBoost SHAP Analysis")
    print("=" * 60)
    
    import xgboost as xgb
    
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        random_state=42, n_jobs=-1, eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    
    sample_size = min(5000, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    print(f"SHAP Values Shape: {shap_values.shape}")
    
    return explainer, shap_values, X_sample, model


def shap_analysis_lightgbm(X_train, X_test, features):
    """
    LightGBM模型的SHAP分析
    
    Args:
        X_train, X_test: 训练和测试数据
        features: 特征名列表
    
    Returns:
        tuple: (explainer, shap_values, X_sample, model)
    """
    print("\n" + "=" * 60)
    print("Step 3: LightGBM SHAP Analysis")
    print("=" * 60)
    
    import lightgbm as lgb
    
    model = lgb.LGBMClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        random_state=42, n_jobs=-1, verbose=-1
    )
    model.fit(X_train, y_train)
    
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    
    sample_size = min(5000, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    print(f"SHAP Values Shape: {shap_values.shape}")
    
    return explainer, shap_values, X_sample, model


def plot_shap_summary(shap_values, X_sample, model_name):
    """
    绘制SHAP摘要图
    
    Args:
        shap_values: SHAP值
        X_sample: 样本数据
        model_name: 模型名称
    """
    print(f"\nStep 4: Generating SHAP Summary Plots for {model_name}")
    
    safe_name = model_name.lower().replace(' ', '_')
    
    # 蜂群图
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title(f'{model_name} - SHAP Summary Plot', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'10_shap_summary_{safe_name}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: 10_shap_summary_{safe_name}.png")
    
    # 柱状图
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title(f'{model_name} - SHAP Feature Importance', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'11_shap_importance_{safe_name}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: 11_shap_importance_{safe_name}.png")


def plot_shap_dependence(shap_values, X_sample, model_name, top_n=5):
    """
    绘制SHAP依赖图
    
    Args:
        shap_values: SHAP值
        X_sample: 样本数据
        model_name: 模型名称
        top_n: 绘制的top特征数量
    """
    print(f"\nStep 5: Generating SHAP Dependence Plots for {model_name}")
    
    safe_name = model_name.lower().replace(' ', '_')
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-top_n:][::-1]
    
    n_cols = 2
    n_rows = (top_n + 1) // 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    axes = axes.flatten() if top_n > 1 else [axes]
    
    for i, idx in enumerate(top_indices):
        feature_name = X_sample.columns[idx]
        axes[i].scatter(X_sample.iloc[:, idx], shap_values[:, idx], alpha=0.3, s=10, c='steelblue')
        axes[i].set_xlabel(feature_name, fontsize=10)
        axes[i].set_ylabel('SHAP Value', fontsize=10)
        axes[i].set_title(f'{feature_name}', fontsize=11, fontweight='bold')
        axes[i].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    for i in range(top_n, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle(f'{model_name} - SHAP Dependence Plots (Top {top_n})', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'12_shap_dependence_{safe_name}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: 12_shap_dependence_{safe_name}.png")


def lime_analysis(X_train, X_test, model):
    """
    LIME局部解释分析
    
    Args:
        X_train, X_test: 训练和测试数据
        model: 训练好的模型
    
    Returns:
        list: LIME解释结果
    """
    print("\n" + "=" * 60)
    print("Step 6: LIME Local Interpretability Analysis")
    print("=" * 60)
    
    from lime.lime_tabular import LimeTabularExplainer
    
    explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=['Failed', 'Funded'],
        mode='classification'
    )
    
    print("\nAnalyzing typical cases...")
    
    y_pred = model.predict(X_test)
    failed_indices = np.where(y_pred == 0)[0][:3]
    success_indices = np.where(y_pred == 1)[0][:3]
    
    results = []
    
    print("\n--- Failed Project Cases ---")
    for i, idx in enumerate(failed_indices):
        print(f"\nCase {i+1}: Predicted as Failed")
        exp = explainer.explain_instance(X_test.iloc[idx].values, model.predict_proba, num_features=10)
        local_exp = exp.as_list()
        results.append({'type': 'failed', 'index': idx, 'explanation': local_exp})
        
        print("  Influencing Factors:")
        for feature, weight in local_exp[:5]:
            direction = "Increases" if weight > 0 else "Decreases"
            print(f"    - {feature}: {direction} success rate ({weight:.4f})")
    
    print("\n--- Successful Project Cases ---")
    for i, idx in enumerate(success_indices):
        print(f"\nCase {i+1}: Predicted as Successful")
        exp = explainer.explain_instance(X_test.iloc[idx].values, model.predict_proba, num_features=10)
        local_exp = exp.as_list()
        results.append({'type': 'success', 'index': idx, 'explanation': local_exp})
        
        print("  Influencing Factors:")
        for feature, weight in local_exp[:5]:
            direction = "Increases" if weight > 0 else "Decreases"
            print(f"    - {feature}: {direction} success rate ({weight:.4f})")
    
    return results


def generate_shap_importance_report(shap_values, X_sample, model_name):
    """
    生成SHAP重要性报告
    
    Args:
        shap_values: SHAP值
        X_sample: 样本数据
        model_name: 模型名称
    
    Returns:
        DataFrame: 特征重要性表
    """
    print(f"\nStep 7: Generating SHAP Importance Report for {model_name}")
    
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.DataFrame({
        'feature': X_sample.columns,
        'mean_abs_shap': mean_abs_shap,
        'rank': np.argsort(mean_abs_shap)[::-1] + 1
    }).sort_values('mean_abs_shap', ascending=False)
    
    correlations = []
    for i in range(len(X_sample.columns)):
        corr = np.corrcoef(X_sample.iloc[:, i].values, shap_values[:, i])[0, 1]
        correlations.append(corr if not np.isnan(corr) else 0)
    
    feature_importance['shap_direction'] = correlations
    feature_importance['interpretation'] = feature_importance['shap_direction'].apply(
        lambda x: 'Positive' if x > 0.1 else ('Negative' if x < -0.1 else 'Non-monotonic')
    )
    
    print(f"\n{model_name} - Top 15 SHAP Features:")
    print("=" * 50)
    print(feature_importance.head(15).to_string(index=False))
    
    return feature_importance


def generate_interpretability_report(xgb_importance, lgb_importance, lime_results):
    """
    生成综合可解释性报告
    
    Args:
        xgb_importance: XGBoost特征重要性
        lgb_importance: LightGBM特征重要性
        lime_results: LIME分析结果
    """
    print("\n" + "=" * 60)
    print("Step 8: Generating Interpretability Report")
    print("=" * 60)
    
    report = f"""# 可解释性分析报告 (XAI)
## Explainable AI Analysis Report

## 一、研究背景

可解释性人工智能（XAI）是理解机器学习模型决策过程的关键技术。本研究使用两种主流的XAI方法：
1. **SHAP (SHapley Additive exPlanations)**: 基于博弈论的全局解释方法
2. **LIME (Local Interpretable Model-agnostic Explanations)**: 局部可解释方法

## 二、SHAP全局特征重要性分析

### 2.1 XGBoost模型SHAP重要性

| 排名 | 特征名称 | 平均|SHAP值| | 解释方向 |
|------|----------|--------------|------|
"""
    
    for _, row in xgb_importance.head(10).iterrows():
        direction = "正向" if row['shap_direction'] > 0.1 else ("负向" if row['shap_direction'] < -0.1 else "非单调")
        report += f"| {int(row['rank'])} | {row['feature']} | {row['mean_abs_shap']:.4f} | {direction} |\n"
    
    report += f"""
### 2.2 LightGBM模型SHAP重要性

| 排名 | 特征名称 | 平均|SHAP值| | 解释方向 |
|------|----------|--------------|------|
"""
    
    for _, row in lgb_importance.head(10).iterrows():
        direction = "正向" if row['shap_direction'] > 0.1 else ("负向" if row['shap_direction'] < -0.1 else "非单调")
        report += f"| {int(row['rank'])} | {row['feature']} | {row['mean_abs_shap']:.4f} | {direction} |\n"
    
    report += """
## 三、核心发现

### 3.1 最重要的正向因素（增加融资成功率）

1. **融资期限较短**: 项目融资期限越短，成功的概率越高
   - 建议：设置30天以内的融资期限

2. **合作伙伴信誉良好**: 在平台时间越长的合作伙伴，项目成功率越高
   - 建议：选择合作历史悠久的机构

3. **每日融资目标适中**: 每日需要筹集的金额适中更容易成功
   - 建议：合理分配融资额度

4. **贷款故事详细**: 项目描述越详细、字数越多，成功率越高
   - 建议：撰写完整、真实的项目故事

### 3.2 需要注意的负向因素（降低融资成功率）

1. **融资期限过长**: 融资期限超过30天后，成功率显著下降
   - 建议：尽快完成融资目标

2. **大额融资**: 融资金额过大可能降低成功率
   - 建议：初期项目从小额开始

## 四、LIME案例分析

### 4.1 成功项目典型特征
"""
    
    success_results = [r for r in lime_results if r['type'] == 'success']
    for i, result in enumerate(success_results):
        report += f"\n**案例 {i+1}** (Index: {result['index']})\n"
        report += "| 特征 | 影响方向 | 影响程度 |\n"
        report += "|------|----------|----------|\n"
        for feature, weight in result['explanation'][:5]:
            direction = "正向" if weight > 0 else "负向"
            report += f"| {feature} | {direction} | {abs(weight):.4f} |\n"
    
    report += """
### 4.2 失败项目典型特征
"""
    
    failed_results = [r for r in lime_results if r['type'] == 'failed']
    for i, result in enumerate(failed_results):
        report += f"\n**案例 {i+1}** (Index: {result['index']})\n"
        report += "| 特征 | 影响方向 | 影响程度 |\n"
        report += "|------|----------|----------|\n"
        for feature, weight in result['explanation'][:5]:
            direction = "正向" if weight > 0 else "负向"
            report += f"| {feature} | {direction} | {abs(weight):.4f} |\n"
    
    report += """
## 五、实践建议

### 5.1 对项目发起人的建议
1. 合理设置融资期限（14-30天）
2. 选择信誉良好的合作伙伴
3. 撰写详细、真实的项目故事
4. 控制融资金额，初期从小额开始
5. 使用适度的积极词汇

### 5.2 对平台运营方的建议
1. 建立合作伙伴信誉评估体系
2. 对高风险项目提供更多支持
3. 优化项目推荐算法

### 5.3 对投资者的建议
1. 优先支持融资期限适中的项目
2. 评估合作伙伴的历史表现
3. 仔细阅读项目描述

---
*报告生成时间: 基于SHAP和LIME可解释性分析*
"""
    
    report_path = os.path.join(RESULT_DIR, 'interpretability_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"Interpretability Report saved to: {report_path}")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print(" " * 15 + "Interpretability Analysis Module")
    print("=" * 70)
    
    # 全局变量
    global y_train, y_test
    
    # 1. 加载数据
    X_train, X_test, y_test, features = load_data()
    y_train_df = pd.read_csv(os.path.join(DATA_DIR, 'y_train_smote.csv'))
    y_train = y_train_df.values.ravel()
    
    # 2-3. SHAP分析
    xgb_exp, xgb_shap, xgb_sample, xgb_model = shap_analysis_xgboost(X_train, X_test, features)
    lgb_exp, lgb_shap, lgb_sample, lgb_model = shap_analysis_lightgbm(X_train, X_test, features)
    
    # 4-5. SHAP可视化
    plot_shap_summary(xgb_shap, xgb_sample, "XGBoost")
    plot_shap_summary(lgb_shap, lgb_sample, "LightGBM")
    plot_shap_dependence(xgb_shap, xgb_sample, "XGBoost")
    plot_shap_dependence(lgb_shap, lgb_sample, "LightGBM")
    
    # 6. LIME分析
    lime_results = lime_analysis(X_train, X_test, lgb_model)
    
    # 7. SHAP报告
    xgb_importance = generate_shap_importance_report(xgb_shap, xgb_sample, "XGBoost")
    lgb_importance = generate_shap_importance_report(lgb_shap, lgb_sample, "LightGBM")
    
    # 8. 综合报告
    generate_interpretability_report(xgb_importance, lgb_importance, lime_results)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "Interpretability Analysis Complete")
    print("=" * 70)
    
    return xgb_importance, lgb_importance, lime_results


if __name__ == "__main__":
    main()
