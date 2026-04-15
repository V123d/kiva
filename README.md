# 基于机器学习的乡村众筹项目成功的影响因素研究

## Project Overview

本研究基于KIVA众筹平台的农业众筹项目数据，利用机器学习方法构建融资成功率预测模型，并通过可解释性分析（SHAP/LIME）探究影响项目成功的关键因素。

## Dataset

- **Source**: KIVA Crowdfunding Platform
- **Samples**: 56,210 agricultural projects
- **Features**: 125 raw features, 32 after preprocessing
- **Time Range**: 2019-2020
- **Target Variable**: fund_status (Funded/Expired)

## Project Structure

```
大创结项/
├── code/                           # 代码模块
│   ├── data_preprocessing.py       # 数据预处理与EDA
│   ├── feature_engineering.py      # 特征工程
│   ├── model_training.py          # 模型训练与评估
│   ├── interpretability_analysis.py # 可解释性分析
│   └── generate_report.py         # 报告生成
├── data/                           # 数据文件
│   ├── kiva_agriculture_processed.csv  # 预处理后数据
│   ├── features_full.csv          # 完整特征数据
│   ├── X_train_smote.csv          # SMOTE后训练集
│   └── selected_features.csv       # 选定特征列表
├── results/
│   ├── figures/                   # 可视化图表
│   ├── models/                    # 训练好的模型
│   ├── eda_report.md             # EDA报告
│   ├── model_report.md            # 模型评估报告
│   ├── interpretability_report.md  # 可解释性分析报告
│   └── final_research_report.md   # 最终研究报告
├── reports/
│   └── 研究报告.docx              # Word版研究报告
├── requirements.txt               # 依赖包
└── README.md                      # 项目说明
```

## Models Performance

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|-----|---------|
| **LightGBM** | **0.9966** | **0.9992** | **0.9973** | **0.9983** | **0.9997** |
| XGBoost | 0.9961 | 0.9994 | 0.9966 | 0.9980 | 0.9995 |
| Random Forest | 0.9852 | 0.9990 | 0.9858 | 0.9924 | 0.9968 |
| Logistic Regression | 0.9273 | 0.9959 | 0.9291 | 0.9613 | 0.9603 |

## Key Findings

1. **融资期限** - 最关键的预测因素，建议控制在14-30天
2. **合作伙伴信誉** - 在平台时间越长，成功率越高
3. **项目描述质量** - 详细描述与成功率正相关
4. **贷款金额** - 小额贷款更容易成功

## Usage

```bash
# 安装依赖
pip install -r requirements.txt

# 1. 数据预处理
python code/data_preprocessing.py

# 2. 特征工程
python code/feature_engineering.py

# 3. 模型训练
python code/model_training.py

# 4. 可解释性分析
python code/interpretability_analysis.py

# 5. 生成报告
python code/generate_report.py
```

## Dependencies

- pandas>=2.0.0
- numpy>=1.24.0
- scikit-learn>=1.3.0
- xgboost>=2.0.0
- lightgbm>=4.0.0
- shap>=0.44.0
- lime>=0.2.0
- matplotlib>=3.7.0
- seaborn>=0.12.0
- imbalanced-learn>=0.11.0
- python-docx>=0.8.0

## Author

[研究团队]

## License

MIT License
