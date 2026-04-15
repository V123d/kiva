# -*- coding: utf-8 -*-
"""
特征工程模块
Feature Engineering Module
=========================

本模块实现以下功能：
1. 类别特征编码
2. 数值特征处理与标准化
3. 衍生特征构造
4. 特征选择
5. 数据集划分与重采样
6. 导出训练数据

Author: [研究团队]
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = r'c:\Users\24201\Desktop\大创结项'
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results')


def load_processed_data():
    """
    加载预处理后的数据
    
    Returns:
        DataFrame: 处理后的数据集
    """
    print("=" * 60)
    print("Step 1: Loading Processed Data")
    print("=" * 60)
    
    data_path = os.path.join(DATA_DIR, 'kiva_agriculture_processed.csv')
    df = pd.read_csv(data_path)
    
    print(f"Dataset Shape: {df.shape}")
    print(f"Features: {df.columns.tolist()}")
    
    return df


def encode_categorical_features(df):
    """
    类别特征编码
    
    Args:
        df: 数据集DataFrame
    
    Returns:
        tuple: (编码后的DataFrame, 编码器字典)
    """
    print("\n" + "=" * 60)
    print("Step 2: Categorical Feature Encoding")
    print("=" * 60)
    
    df_encoded = df.copy()
    label_encoders = {}
    
    categorical_cols = ['gender', 'continent', 'repayment_interval', 'sentiment']
    categorical_cols = [col for col in categorical_cols if col in df_encoded.columns]
    
    for col in categorical_cols:
        print(f"\nEncoding '{col}':")
        le = LabelEncoder()
        df_encoded[col] = df_encoded[col].fillna('Unknown')
        df_encoded[f'{col}_encoded'] = le.fit_transform(df_encoded[col])
        label_encoders[col] = le
        
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print(f"  Encoding Mapping: {mapping}")
    
    return df_encoded, label_encoders


def process_numerical_features(df):
    """
    数值特征处理
    
    Args:
        df: 数据集DataFrame
    
    Returns:
        tuple: (处理后的DataFrame, 数值特征列表)
    """
    print("\n" + "=" * 60)
    print("Step 3: Numerical Feature Processing")
    print("=" * 60)
    
    df_processed = df.copy()
    
    numerical_cols = [
        'loan_total', 'loan_length', 'raising_duration_in_days',
        'borrowercount', 'group_withinfamily', 'group_beyondfamily',
        'individual', 'family',
        'time_on_kiva', 'partnerdelinquencyrate', 'partnerdefaultrate',
        'loan_story_word_count', 'special_because_word_count',
        'optimism_count', 'hope_count', 'resilience_count',
        'confidence_count', 'totoal_psychological_count'
    ]
    
    numerical_cols = [col for col in numerical_cols if col in df_processed.columns]
    print(f"Numerical Features Count: {len(numerical_cols)}")
    
    for col in numerical_cols:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
        if df_processed[col].isnull().sum() > 0:
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)
            print(f"  '{col}' filled with median: {median_val}")
    
    return df_processed, numerical_cols


def create_derived_features(df):
    """
    创建衍生特征
    
    Args:
        df: 数据集DataFrame
    
    Returns:
        DataFrame: 添加衍生特征后的DataFrame
    """
    print("\n" + "=" * 60)
    print("Step 4: Creating Derived Features")
    print("=" * 60)
    
    df_derived = df.copy()
    
    # 贷款金额对数变换
    if 'loan_total' in df_derived.columns:
        df_derived['log_loan_total'] = np.log1p(df_derived['loan_total'])
        print("Created: log_loan_total")
    
    # 融资期限对数变换
    if 'raising_duration_in_days' in df_derived.columns:
        df_derived['log_raising_duration'] = np.log1p(df_derived['raising_duration_in_days'])
        print("Created: log_raising_duration")
    
    # 每日融资目标
    if 'loan_total' in df_derived.columns and 'raising_duration_in_days' in df_derived.columns:
        df_derived['daily_funding_target'] = df_derived['loan_total'] / (df_derived['raising_duration_in_days'] + 1)
        print("Created: daily_funding_target")
    
    # 借款人总数
    if 'group_withinfamily' in df_derived.columns and 'group_beyondfamily' in df_derived.columns:
        df_derived['total_borrowers'] = df_derived['group_withinfamily'] + df_derived['group_beyondfamily']
        print("Created: total_borrowers")
    
    # 家庭借款比例
    if 'family' in df_derived.columns and 'borrowercount' in df_derived.columns:
        df_derived['family_borrower_ratio'] = df_derived['family'] / (df_derived['borrowercount'] + 1)
        print("Created: family_borrower_ratio")
    
    # 心理词汇强度
    if 'totoal_psychological_count' in df_derived.columns and 'loan_story_word_count' in df_derived.columns:
        df_derived['psychological_intensity'] = df_derived['totoal_psychological_count'] / (df_derived['loan_story_word_count'] + 1)
        print("Created: psychological_intensity")
    
    # 乐观/希望比率
    if 'optimism_count' in df_derived.columns and 'hope_count' in df_derived.columns:
        df_derived['optimism_hope_ratio'] = df_derived['optimism_count'] / (df_derived['hope_count'] + 1)
        print("Created: optimism_hope_ratio")
    
    # 风险评级数值化
    if 'partner_risk_rating' in df_derived.columns:
        df_derived['partner_risk_rating'] = pd.to_numeric(df_derived['partner_risk_rating'], errors='coerce').fillna(0)
        print("Converted: partner_risk_rating")
    
    return df_derived


def select_features(df, numerical_cols):
    """
    特征选择
    
    Args:
        df: 数据集DataFrame
        numerical_cols: 数值特征列表
    
    Returns:
        list: 选定特征列表
    """
    print("\n" + "=" * 60)
    print("Step 5: Feature Selection")
    print("=" * 60)
    
    selected_features = []
    
    # 数值特征
    for col in numerical_cols:
        if col in df.columns:
            selected_features.append(col)
    
    # 衍生特征
    derived_features = ['log_loan_total', 'log_raising_duration', 'daily_funding_target',
                       'total_borrowers', 'family_borrower_ratio', 'psychological_intensity',
                       'optimism_hope_ratio']
    for feat in derived_features:
        if feat in df.columns:
            selected_features.append(feat)
    
    # 编码后的类别特征
    encoded_features = ['gender_encoded', 'continent_encoded', 'repayment_interval_encoded', 
                       'sentiment_encoded']
    for feat in encoded_features:
        if feat in df.columns:
            selected_features.append(feat)
    
    # 标签特征
    tag_features = ['tag_eco', 'tag_womanbusiness', 'tag_repeatborrower', 'tag_health']
    for feat in tag_features:
        if feat in df.columns:
            df[feat] = df[feat].fillna(0).astype(int)
            selected_features.append(feat)
    
    print(f"Selected Features Count: {len(selected_features)}")
    print(f"Selected Features: {selected_features}")
    
    return selected_features


def prepare_datasets(df, selected_features):
    """
    准备训练和测试数据集
    
    Args:
        df: 数据集DataFrame
        selected_features: 选定特征列表
    
    Returns:
        dict: 包含各数据集的字典
    """
    print("\n" + "=" * 60)
    print("Step 6: Preparing Train/Test Datasets")
    print("=" * 60)
    
    X = df[selected_features].copy()
    y = df['fund_success'].copy()
    
    print(f"Feature Matrix Shape: {X.shape}")
    print(f"Target Distribution:\n{y.value_counts()}")
    
    # 处理异常值
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    
    # 数据集划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining Set: {len(X_train):,}")
    print(f"Test Set: {len(X_test):,}")
    
    # SMOTE重采样
    print("\nApplying SMOTE for class imbalance...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"Resampled Training Set: {len(X_train_resampled):,}")
    
    return {
        'X': X, 'y': y,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'X_train_smote': X_train_resampled,
        'y_train_smote': y_train_resampled,
        'selected_features': selected_features
    }


def save_datasets(data):
    """
    保存数据集
    
    Args:
        data: 数据集字典
    """
    print("\n" + "=" * 60)
    print("Step 7: Saving Datasets")
    print("=" * 60)
    
    # 完整数据集
    full_data = data['X'].copy()
    full_data['fund_success'] = data['y']
    full_data.to_csv(os.path.join(DATA_DIR, 'features_full.csv'), index=False)
    print("Saved: features_full.csv")
    
    # 训练测试集
    data['X_train'].to_csv(os.path.join(DATA_DIR, 'X_train.csv'), index=False)
    data['X_test'].to_csv(os.path.join(DATA_DIR, 'X_test.csv'), index=False)
    data['y_train'].to_csv(os.path.join(DATA_DIR, 'y_train.csv'), index=False)
    data['y_test'].to_csv(os.path.join(DATA_DIR, 'y_test.csv'), index=False)
    print("Saved: X_train.csv, X_test.csv, y_train.csv, y_test.csv")
    
    # SMOTE重采样数据集
    data['X_train_smote'].to_csv(os.path.join(DATA_DIR, 'X_train_smote.csv'), index=False)
    data['y_train_smote'].to_csv(os.path.join(DATA_DIR, 'y_train_smote.csv'), index=False)
    print("Saved: X_train_smote.csv, y_train_smote.csv")
    
    # 特征列表
    features_df = pd.DataFrame({'feature_name': data['selected_features']})
    features_df.to_csv(os.path.join(DATA_DIR, 'selected_features.csv'), index=False)
    print("Saved: selected_features.csv")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print(" " * 20 + "Feature Engineering Module")
    print("=" * 70)
    
    # 1. 加载数据
    df = load_processed_data()
    
    # 2. 类别编码
    df, encoders = encode_categorical_features(df)
    
    # 3. 数值特征处理
    df, numerical_cols = process_numerical_features(df)
    
    # 4. 衍生特征
    df = create_derived_features(df)
    
    # 5. 特征选择
    selected_features = select_features(df, numerical_cols)
    
    # 6. 数据集划分
    data = prepare_datasets(df, selected_features)
    
    # 7. 保存数据
    save_datasets(data)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "Feature Engineering Complete")
    print("=" * 70)
    
    return data


if __name__ == "__main__":
    data = main()
