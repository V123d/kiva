# -*- coding: utf-8 -*-
"""
数据预处理与探索性数据分析模块
Data Preprocessing and Exploratory Data Analysis Module
========================================================

本模块实现以下功能：
1. 数据加载与编码处理
2. 缺失值分析
3. 目标变量分布分析
4. 关键特征统计分析
5. 融资成功率与各特征的关联分析
6. 生成可视化图表
7. 导出EDA报告

Author: [研究团队]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# 设置绘图参数
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 路径配置
BASE_DIR = r'c:\Users\24201\Desktop\大创结项'
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(os.path.join(RESULT_DIR, 'figures'), exist_ok=True)


def load_data():
    """
    加载原始数据集
    
    Returns:
        DataFrame: 原始数据集
    """
    print("=" * 60)
    print("Step 1: Data Loading")
    print("=" * 60)
    
    data_path = os.path.join(BASE_DIR, 'Kiva_Agriculture(1).csv')
    df = pd.read_csv(data_path, encoding='latin-1', low_memory=False)
    
    print(f"Dataset Shape: {df.shape}")
    print(f"Total Samples: {len(df):,}")
    print(f"Total Features: {len(df.columns)}")
    
    return df


def analyze_missing_values(df):
    """
    缺失值分析
    
    Args:
        df: 数据集DataFrame
    
    Returns:
        DataFrame: 缺失值统计表
    """
    print("\n" + "=" * 60)
    print("Step 2: Missing Value Analysis")
    print("=" * 60)
    
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        'Feature': missing.index,
        'Missing Count': missing.values,
        'Missing Percentage (%)': missing_pct.values
    }).sort_values('Missing Percentage (%)', ascending=False)
    
    missing_with_data = missing_df[missing_df['Missing Count'] > 0]
    print(f"Features with Missing Values: {len(missing_with_data)}")
    
    return missing_df


def analyze_target_distribution(df):
    """
    目标变量分布分析
    
    Args:
        df: 数据集DataFrame
    
    Returns:
        tuple: (分布统计, 不平衡比例)
    """
    print("\n" + "=" * 60)
    print("Step 3: Target Variable Analysis")
    print("=" * 60)
    
    target_col = 'fund_status'
    target_dist = df[target_col].value_counts()
    target_pct = df[target_col].value_counts(normalize=True) * 100
    
    print(f"\nTarget Variable '{target_col}' Distribution:")
    print("-" * 40)
    for status, count in target_dist.items():
        pct = target_pct[status]
        print(f"{status}: {count:,} ({pct:.2f}%)")
    
    funded = target_dist.get('Funded', 0)
    expired = target_dist.get('Expired', 0)
    imbalance_ratio = funded / expired if expired > 0 else float('inf')
    print(f"\nImbalance Ratio (Funded/Expired): {imbalance_ratio:.2f}:1")
    
    return target_dist, imbalance_ratio


def analyze_demographic_features(df):
    """
    人口统计特征分析
    
    Args:
        df: 数据集DataFrame
    """
    print("\n" + "=" * 60)
    print("Step 4: Demographic Feature Analysis")
    print("=" * 60)
    
    # 地区分布
    print("\n4.1 Continent Distribution:")
    print("-" * 40)
    continent_dist = df['continent'].value_counts()
    for cont, count in continent_dist.items():
        print(f"{cont}: {count:,} ({count/len(df)*100:.2f}%)")
    
    # 性别分布
    print("\n4.2 Gender Distribution:")
    print("-" * 40)
    gender_dist = df['gender'].value_counts()
    for gen, count in gender_dist.items():
        print(f"{gen}: {count:,} ({count/len(df)*100:.2f}%)")
    
    # 贷款金额统计
    print("\n4.3 Loan Amount Statistics:")
    print("-" * 40)
    loan_stats = df['loan_total'].describe()
    print(f"Min: ${loan_stats['min']:,.2f}")
    print(f"Max: ${loan_stats['max']:,.2f}")
    print(f"Mean: ${loan_stats['mean']:,.2f}")
    print(f"Median: ${loan_stats['50%']:,.2f}")
    
    # 还款周期
    print("\n4.4 Repayment Interval Distribution:")
    print("-" * 40)
    repay_col = 'repayment_interval' if 'repayment_interval' in df.columns else 'repayment_schedule'
    if repay_col in df.columns:
        repay_dist = df[repay_col].value_counts()
        for repay, count in repay_dist.items():
            print(f"{repay}: {count:,} ({count/len(df)*100:.2f}%)")


def analyze_funding_rate_by_features(df):
    """
    各特征融资成功率分析
    
    Args:
        df: 数据集DataFrame
    
    Returns:
        tuple: (分析结果字典, 更新后的DataFrame)
    """
    print("\n" + "=" * 60)
    print("Step 5: Funding Success Rate Analysis")
    print("=" * 60)
    
    df['fund_success'] = (df['fund_status'] == 'Funded').astype(int)
    results = {}
    
    # 按地区
    print("\n5.1 Success Rate by Continent:")
    print("-" * 50)
    continent_rate = df.groupby('continent')['fund_success'].mean().sort_values(ascending=False)
    results['continent'] = continent_rate
    for cont, rate in continent_rate.items():
        count = len(df[df['continent'] == cont])
        print(f"{cont}: {rate*100:.2f}% (n={count:,})")
    
    # 按性别
    print("\n5.2 Success Rate by Gender:")
    print("-" * 50)
    gender_rate = df.groupby('gender')['fund_success'].mean().sort_values(ascending=False)
    results['gender'] = gender_rate
    for gen, rate in gender_rate.items():
        count = len(df[df['gender'] == gen])
        print(f"{gen}: {rate*100:.2f}% (n={count:,})")
    
    # 按贷款金额分组
    print("\n5.3 Success Rate by Loan Amount:")
    print("-" * 50)
    df['loan_amount_group'] = pd.cut(df['loan_total'], 
                                       bins=[0, 200, 500, 1000, 2000, 50000, 100000],
                                       labels=['0-200', '200-500', '500-1000', '1000-2000', '2000-50000', '50000+'])
    loan_group_rate = df.groupby('loan_amount_group')['fund_success'].mean()
    results['loan_amount'] = loan_group_rate
    for group, rate in loan_group_rate.items():
        count = df[df['loan_amount_group'] == group].shape[0]
        print(f"${group}: {rate*100:.2f}% (n={count:,})")
    
    # 按合作伙伴风险评级
    print("\n5.4 Success Rate by Partner Risk Rating:")
    print("-" * 50)
    if 'partner_risk_rating' in df.columns:
        risk_rate = df.groupby('partner_risk_rating')['fund_success'].mean().sort_values(ascending=False)
        results['risk_rating'] = risk_rate
        for risk, rate in risk_rate.items():
            count = len(df[df['partner_risk_rating'] == risk])
            print(f"Rating {risk}: {rate*100:.2f}% (n={count:,})")
    
    return results, df


def create_visualizations(df, feature_results):
    """
    生成可视化图表
    
    Args:
        df: 数据集DataFrame
        feature_results: 特征分析结果
    """
    print("\n" + "=" * 60)
    print("Step 6: Generating Visualizations")
    print("=" * 60)
    
    fig_dir = os.path.join(RESULT_DIR, 'figures')
    
    # 图1: 数据分布概览
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    ax1 = axes[0, 0]
    target_counts = df['fund_status'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    ax1.pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', 
            colors=colors, explode=(0.05, 0), startangle=90)
    ax1.set_title('Target Variable Distribution\n(fund_status)', fontsize=12, fontweight='bold')
    
    ax2 = axes[0, 1]
    continent_data = df['continent'].value_counts()
    bars = ax2.bar(continent_data.index, continent_data.values, color='steelblue', edgecolor='black')
    ax2.set_title('Distribution by Continent', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    ax3 = axes[1, 0]
    gender_data = df['gender'].value_counts()
    colors = ['#e91e63', '#2196f3']
    ax3.bar(gender_data.index, gender_data.values, color=colors, edgecolor='black')
    ax3.set_title('Distribution by Gender', fontsize=12, fontweight='bold')
    
    ax4 = axes[1, 1]
    ax4.hist(df['loan_total'].dropna(), bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax4.set_title('Distribution of Loan Amount', fontsize=12, fontweight='bold')
    ax4.axvline(df['loan_total'].median(), color='red', linestyle='--', 
                label=f'Median: ${df["loan_total"].median():,.0f}')
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, '01_distribution_overview.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 01_distribution_overview.png")
    
    # 图2: 融资成功率分析
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    ax1 = axes[0, 0]
    continent_rate = df.groupby('continent')['fund_success'].mean().sort_values(ascending=True)
    colors = plt.cm.RdYlGn(continent_rate.values)
    ax1.barh(continent_rate.index, continent_rate.values * 100, color=colors, edgecolor='black')
    ax1.set_title('Funding Success Rate by Continent', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Success Rate (%)')
    ax1.set_xlim(0, 105)
    
    ax2 = axes[0, 1]
    gender_rate = df.groupby('gender')['fund_success'].mean().sort_values(ascending=True)
    colors = ['#e91e63', '#2196f3']
    ax2.bar(gender_rate.index, gender_rate.values * 100, color=colors, edgecolor='black')
    ax2.set_title('Funding Success Rate by Gender', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 105)
    
    ax3 = axes[1, 0]
    loan_group_rate = df.groupby('loan_amount_group')['fund_success'].mean()
    colors = plt.cm.RdYlGn(loan_group_rate.values)
    ax3.bar(loan_group_rate.index.astype(str), loan_group_rate.values * 100, color=colors, edgecolor='black')
    ax3.set_title('Funding Success Rate by Loan Amount', fontsize=12, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    
    ax4 = axes[1, 1]
    repay_col = 'repayment_interval' if 'repayment_interval' in df.columns else 'repayment_schedule'
    repay_rate = df.groupby(repay_col)['fund_success'].mean().sort_values(ascending=True)
    colors = plt.cm.RdYlGn(repay_rate.values)
    ax4.barh(repay_rate.index.astype(str), repay_rate.values * 100, color=colors, edgecolor='black')
    ax4.set_title('Funding Success Rate by Repayment Interval', fontsize=12, fontweight='bold')
    ax4.set_xlim(0, 105)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, '02_funding_rate_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 02_funding_rate_analysis.png")
    
    # 图3: 关键数值特征
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    ax1 = axes[0, 0]
    ax1.hist(df['raising_duration_in_days'].dropna(), bins=40, color='steelblue', edgecolor='black', alpha=0.7)
    ax1.set_title('Raising Duration Distribution (days)', fontsize=12, fontweight='bold')
    ax1.axvline(df['raising_duration_in_days'].median(), color='red', linestyle='--', 
                label=f'Median: {df["raising_duration_in_days"].median():.0f} days')
    ax1.legend()
    
    ax2 = axes[0, 1]
    if 'time_on_kiva' in df.columns:
        ax2.hist(df['time_on_kiva'].dropna(), bins=30, color='coral', edgecolor='black', alpha=0.7)
        ax2.set_title('Partner Time on Kiva Distribution', fontsize=12, fontweight='bold')
    
    ax3 = axes[1, 0]
    if 'partner_risk_rating' in df.columns:
        risk_data = df['partner_risk_rating'].value_counts().sort_index()
        ax3.bar(risk_data.index.astype(str), risk_data.values, color='lightgreen', edgecolor='black')
        ax3.set_title('Partner Risk Rating Distribution', fontsize=12, fontweight='bold')
    
    ax4 = axes[1, 1]
    if 'partnerdefaultrate' in df.columns:
        default_rates = pd.to_numeric(df['partnerdefaultrate'].astype(str).str.replace('%', ''), errors='coerce').dropna()
        ax4.hist(default_rates, bins=30, color='salmon', edgecolor='black', alpha=0.7)
        ax4.set_title('Partner Default Rate Distribution', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, '03_key_numeric_features.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 03_key_numeric_features.png")
    
    # 图4: 心理词汇与情感
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    ax1.hist(df['optimism_count'].dropna(), bins=20, color='gold', edgecolor='black', alpha=0.7)
    ax1.set_title('Optimism Word Count Distribution', fontsize=12, fontweight='bold')
    
    ax2 = axes[0, 1]
    ax2.hist(df['hope_count'].dropna(), bins=20, color='lightblue', edgecolor='black', alpha=0.7)
    ax2.set_title('Hope Word Count Distribution', fontsize=12, fontweight='bold')
    
    ax3 = axes[1, 0]
    psych_bins = pd.cut(df['totoal_psychological_count'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    psych_rate = df.groupby(psych_bins)['fund_success'].mean()
    colors = plt.cm.RdYlGn(psych_rate.values)
    ax3.bar(psych_rate.index.astype(str), psych_rate.values * 100, color=colors, edgecolor='black')
    ax3.set_title('Funding Rate by Psychological Word Count', fontsize=12, fontweight='bold')
    
    ax4 = axes[1, 1]
    if 'sentiment' in df.columns:
        sentiment_dist = df['sentiment'].value_counts()
        colors_map = {'positive': 'green', 'neutral': 'gray', 'negative': 'red'}
        bar_colors = [colors_map.get(s.lower(), 'steelblue') for s in sentiment_dist.index]
        ax4.bar(sentiment_dist.index, sentiment_dist.values, color=bar_colors, edgecolor='black')
        ax4.set_title('Sentiment Distribution', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, '04_psychological_sentiment.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 04_psychological_sentiment.png")
    
    print(f"\nAll visualizations saved to: {fig_dir}")


def export_processed_data(df):
    """
    导出处理后的数据集
    
    Args:
        df: 处理后的DataFrame
    
    Returns:
        DataFrame: 选择特征后的DataFrame
    """
    print("\n" + "=" * 60)
    print("Step 7: Exporting Processed Data")
    print("=" * 60)
    
    key_features = [
        'fund_status', 'percentage_funded',
        'loan_total', 'loan_length', 'raising_duration_in_days',
        'gender', 'borrowercount', 'group_withinfamily', 'group_beyondfamily',
        'individual', 'family',
        'partnername', 'partner_risk_rating', 'time_on_kiva',
        'partnerdelinquencyrate', 'partnerdefaultrate',
        'continent',
        'repayment_interval' if 'repayment_interval' in df.columns else 'repayment_schedule',
        'loan_story_word_count', 'special_because_word_count',
        'optimism_count', 'hope_count', 'resilience_count', 
        'confidence_count', 'totoal_psychological_count',
        'tag_eco', 'tag_womanbusiness', 'tag_repeatborrower', 'tag_health',
        'sentiment', 'year'
    ]
    
    available_features = [f for f in key_features if f in df.columns]
    df_selected = df[available_features].copy()
    df_selected['fund_success'] = (df_selected['fund_status'] == 'Funded').astype(int)
    
    output_path = os.path.join(DATA_DIR, 'kiva_agriculture_processed.csv')
    df_selected.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Processed data saved to: {output_path}")
    
    return df_selected


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print(" " * 15 + "Data Preprocessing and EDA Module")
    print("=" * 70)
    
    # 1. 数据加载
    df = load_data()
    
    # 2. 缺失值分析
    missing_df = analyze_missing_values(df)
    
    # 3. 目标变量分析
    target_info = analyze_target_distribution(df)
    
    # 4. 人口统计特征分析
    analyze_demographic_features(df)
    
    # 5. 融资成功率分析
    feature_results, df = analyze_funding_rate_by_features(df)
    
    # 6. 可视化
    create_visualizations(df, feature_results)
    
    # 7. 导出数据
    df_processed = export_processed_data(df)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "Preprocessing Complete")
    print("=" * 70)
    
    return df, df_processed


if __name__ == "__main__":
    df, df_processed = main()
