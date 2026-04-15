# -*- coding: utf-8 -*-
"""
模型训练与评估模块
Model Training and Evaluation Module
================================

本模块实现以下功能：
1. 逻辑回归基线模型训练
2. 随机森林模型训练
3. XGBoost模型训练
4. LightGBM模型训练
5. 模型性能评估与对比
6. 特征重要性分析
7. 模型保存

Author: [研究团队]
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, confusion_matrix, roc_curve, 
                            precision_recall_curve, average_precision_score)
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = r'c:\Users\24201\Desktop\大创结项'
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
MODEL_DIR = os.path.join(BASE_DIR, 'results', 'models')

os.makedirs(MODEL_DIR, exist_ok=True)


def load_datasets():
    """
    加载训练和测试数据集
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    print("=" * 60)
    print("Step 1: Loading Datasets")
    print("=" * 60)
    
    X_train = pd.read_csv(os.path.join(DATA_DIR, 'X_train_smote.csv'))
    X_test = pd.read_csv(os.path.join(DATA_DIR, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(DATA_DIR, 'y_train_smote.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(DATA_DIR, 'y_test.csv')).values.ravel()
    features = pd.read_csv(os.path.join(DATA_DIR, 'selected_features.csv'))['feature_name'].tolist()
    
    print(f"Training Set: {X_train.shape}")
    print(f"Test Set: {X_test.shape}")
    print(f"Number of Features: {len(features)}")
    
    return X_train, X_test, y_train, y_test, features


def evaluate_model(y_true, y_pred, y_pred_proba, model_name):
    """
    评估模型性能
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_pred_proba: 预测概率
        model_name: 模型名称
    
    Returns:
        dict: 评估指标字典
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_proba)
    ap = average_precision_score(y_true, y_pred_proba)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n{'='*50}")
    print(f"{model_name} Performance Metrics:")
    print(f"{'='*50}")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:           {recall:.4f}")
    print(f"F1 Score:         {f1:.4f}")
    print(f"AUC-ROC:          {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'ap': ap,
        'confusion_matrix': cm
    }


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """
    训练逻辑回归模型
    
    Args:
        X_train, X_test, y_train, y_test: 数据集
    
    Returns:
        tuple: (训练好的模型, 评估指标)
    """
    print("\n" + "=" * 60)
    print("Step 2: Training Logistic Regression")
    print("=" * 60)
    
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = evaluate_model(y_test, y_pred, y_pred_proba, "Logistic Regression")
    
    return model, metrics


def train_random_forest(X_train, X_test, y_train, y_test):
    """
    训练随机森林模型
    
    Args:
        X_train, X_test, y_train, y_test: 数据集
    
    Returns:
        tuple: (训练好的模型, 评估指标, 特征重要性)
    """
    print("\n" + "=" * 60)
    print("Step 3: Training Random Forest")
    print("=" * 60)
    
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = evaluate_model(y_test, y_pred, y_pred_proba, "Random Forest")
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nRandom Forest Top 10 Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return model, metrics, feature_importance


def train_xgboost(X_train, X_test, y_train, y_test):
    """
    训练XGBoost模型
    
    Args:
        X_train, X_test, y_train, y_test: 数据集
    
    Returns:
        tuple: (训练好的模型, 评估指标, 特征重要性)
    """
    print("\n" + "=" * 60)
    print("Step 4: Training XGBoost")
    print("=" * 60)
    
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = evaluate_model(y_test, y_pred, y_pred_proba, "XGBoost")
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nXGBoost Top 10 Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return model, metrics, feature_importance


def train_lightgbm(X_train, X_test, y_train, y_test):
    """
    训练LightGBM模型
    
    Args:
        X_train, X_test, y_train, y_test: 数据集
    
    Returns:
        tuple: (训练好的模型, 评估指标, 特征重要性)
    """
    print("\n" + "=" * 60)
    print("Step 5: Training LightGBM")
    print("=" * 60)
    
    model = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        num_leaves=50,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = evaluate_model(y_test, y_pred, y_pred_proba, "LightGBM")
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nLightGBM Top 10 Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return model, metrics, feature_importance


def compare_models(all_results):
    """
    模型性能对比
    
    Args:
        all_results: 所有模型结果列表
    
    Returns:
        DataFrame: 对比结果表格
    """
    print("\n" + "=" * 60)
    print("Step 6: Model Comparison")
    print("=" * 60)
    
    comparison_df = pd.DataFrame([{
        'Model': r['metrics']['model_name'],
        'Accuracy': r['metrics']['accuracy'],
        'Precision': r['metrics']['precision'],
        'Recall': r['metrics']['recall'],
        'F1': r['metrics']['f1'],
        'AUC-ROC': r['metrics']['auc'],
        'Avg Precision': r['metrics']['ap']
    } for r in all_results])
    
    comparison_df = comparison_df.sort_values('AUC-ROC', ascending=False)
    
    print("\nModel Performance Comparison:")
    print(comparison_df.to_string(index=False))
    
    comparison_df.to_csv(os.path.join(RESULT_DIR, 'model_comparison.csv'), index=False)
    
    return comparison_df


def plot_results(all_results, X_test, y_test):
    """
    绘制结果图表
    
    Args:
        all_results: 所有模型结果
        X_test, y_test: 测试数据
    """
    print("\n" + "=" * 60)
    print("Step 7: Generating Visualizations")
    print("=" * 60)
    
    fig_dir = os.path.join(RESULT_DIR, 'figures')
    
    # 模型对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    model_names = [r['metrics']['model_name'] for r in all_results]
    auc_scores = [r['metrics']['auc'] for r in all_results]
    f1_scores = [r['metrics']['f1'] for r in all_results]
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(model_names)))
    
    ax1 = axes[0]
    bars = ax1.barh(model_names, auc_scores, color=colors, edgecolor='black')
    ax1.set_xlabel('AUC-ROC Score')
    ax1.set_title('AUC-ROC Comparison', fontsize=12, fontweight='bold')
    ax1.set_xlim(0.9, 1.0)
    for bar, val in zip(bars, auc_scores):
        ax1.text(val + 0.002, bar.get_y() + bar.get_height()/2, f'{val:.4f}', va='center')
    ax1.invert_yaxis()
    
    ax2 = axes[1]
    bars = ax2.barh(model_names, f1_scores, color=colors, edgecolor='black')
    ax2.set_xlabel('F1 Score')
    ax2.set_title('F1 Score Comparison', fontsize=12, fontweight='bold')
    ax2.set_xlim(0.9, 1.0)
    for bar, val in zip(bars, f1_scores):
        ax2.text(val + 0.002, bar.get_y() + bar.get_height()/2, f'{val:.4f}', va='center')
    ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, '05_model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 05_model_comparison.png")
    
    # 混淆矩阵
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, r in enumerate(all_results):
        cm = r['metrics']['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        name = r['metrics']['model_name']
        axes[i].set_title(f"{name}\n(TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]})", fontsize=10)
        axes[i].set_ylabel('True Label')
        axes[i].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, '08_confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 08_confusion_matrices.png")
    
    # 特征重要性图
    importance_fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # XGBoost
    xgb_importance = [r for r in all_results if r['metrics']['model_name'] == 'XGBoost'][0]['importance']
    top_xgb = xgb_importance.head(10)
    axes[0].barh(top_xgb['feature'], top_xgb['importance'], color='steelblue', edgecolor='black')
    axes[0].set_xlabel('Feature Importance')
    axes[0].set_title('XGBoost Feature Importance (Top 10)', fontsize=12, fontweight='bold')
    axes[0].invert_yaxis()
    
    # LightGBM
    lgb_importance = [r for r in all_results if r['metrics']['model_name'] == 'LightGBM'][0]['importance']
    top_lgb = lgb_importance.head(10)
    axes[1].barh(top_lgb['feature'], top_lgb['importance'], color='coral', edgecolor='black')
    axes[1].set_xlabel('Feature Importance')
    axes[1].set_title('LightGBM Feature Importance (Top 10)', fontsize=12, fontweight='bold')
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, '09_feature_importance_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 09_feature_importance_comparison.png")


def save_models(all_results):
    """
    保存训练好的模型
    
    Args:
        all_results: 所有模型结果
    """
    print("\n" + "=" * 60)
    print("Step 8: Saving Models")
    print("=" * 60)
    
    for r in all_results:
        model = r['model']
        name = r['metrics']['model_name'].lower().replace(' ', '_')
        path = os.path.join(MODEL_DIR, f'{name}_model.pkl')
        joblib.dump(model, path)
        print(f"Saved: {name}_model.pkl")
    
    # 保存最佳模型
    best = max(all_results, key=lambda x: x['metrics']['auc'])
    joblib.dump(best['model'], os.path.join(MODEL_DIR, 'best_model.pkl'))
    print(f"\nBest Model: {best['metrics']['model_name']} (AUC={best['metrics']['auc']:.4f})")
    print(f"Saved: best_model.pkl")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print(" " * 15 + "Model Training and Evaluation Module")
    print("=" * 70)
    
    # 1. 加载数据
    X_train, X_test, y_train, y_test, features = load_datasets()
    
    all_results = []
    
    # 2-5. 训练各模型
    lr_model, lr_metrics = train_logistic_regression(X_train, X_test, y_train, y_test)
    all_results.append({'model': lr_model, 'metrics': lr_metrics, 'importance': None})
    
    rf_model, rf_metrics, rf_importance = train_random_forest(X_train, X_test, y_train, y_test)
    all_results.append({'model': rf_model, 'metrics': rf_metrics, 'importance': rf_importance})
    
    xgb_model, xgb_metrics, xgb_importance = train_xgboost(X_train, X_test, y_train, y_test)
    all_results.append({'model': xgb_model, 'metrics': xgb_metrics, 'importance': xgb_importance})
    
    lgb_model, lgb_metrics, lgb_importance = train_lightgbm(X_train, X_test, y_train, y_test)
    all_results.append({'model': lgb_model, 'metrics': lgb_metrics, 'importance': lgb_importance})
    
    # 6. 模型对比
    comparison_df = compare_models(all_results)
    
    # 7. 可视化
    plot_results(all_results, X_test, y_test)
    
    # 8. 保存模型
    save_models(all_results)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "Training Complete")
    print("=" * 70)
    
    return all_results, comparison_df


if __name__ == "__main__":
    all_results, comparison_df = main()
