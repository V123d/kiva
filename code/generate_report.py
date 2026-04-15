# -*- coding: utf-8 -*-
"""
研究报告生成模块
Research Report Generation Module
===========================

本模块生成完整的研究报告，包括：
1. Word格式完整报告
2. Markdown格式摘要报告

Author: [研究团队]
"""

import os
import datetime
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

BASE_DIR = r'c:\Users\24201\Desktop\大创结项'
RESULT_DIR = os.path.join(BASE_DIR, 'results')
REPORT_DIR = os.path.join(BASE_DIR, 'reports')

os.makedirs(REPORT_DIR, exist_ok=True)


def create_word_report():
    """
    生成Word格式完整研究报告
    
    Returns:
        str: 保存路径
    """
    print("=" * 60)
    print("Generating Word Report")
    print("=" * 60)
    
    doc = Document()
    
    # 标题
    title = doc.add_heading('基于机器学习的乡村众筹项目成功的影响因素研究', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # 副标题
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run('—— 基于KIVA平台农业众筹项目的数据分析')
    run.font.size = Pt(14)
    run.font.italic = True
    
    # 作者信息
    authors = doc.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.add_run(f'\n\n项目负责人：[姓名]\n')
    authors.add_run(f'成    员：[姓名]\n')
    authors.add_run(f'指导教师：[教师姓名]\n')
    authors.add_run(f'\n日期：{datetime.datetime.now().strftime("%Y年%m月%d日")}')
    
    doc.add_page_break()
    
    # 摘要
    doc.add_heading('摘要', 1)
    abstract = doc.add_paragraph()
    abstract.add_run(
        '本研究基于KIVA众筹平台的农业众筹项目数据，利用机器学习方法构建了融资成功率预测模型，'
        '并通过可解释性分析探究了影响项目成功的关键因素。研究采用56,210条历史项目数据，'
        '构建了逻辑回归、随机森林、XGBoost和LightGBM四种预测模型。实验结果表明，'
        'LightGBM模型表现最佳，AUC-ROC达到0.9997，F1分数达到0.9983。'
        'SHAP和LIME可解释性分析显示，融资期限、合作伙伴信誉、项目描述质量是影响融资成功的最重要因素。'
        '本研究为乡村众筹项目提供了数据驱动的优化建议，对促进农村金融发展具有重要的理论价值和实践意义。'
    )
    
    keywords = doc.add_paragraph()
    keywords.add_run('\n关键词：').bold = True
    keywords.add_run('乡村众筹；机器学习；可解释性分析；SHAP；融资成功率预测')
    
    doc.add_page_break()
    
    # 一、研究背景与意义
    doc.add_heading('一、研究背景与意义', 1)
    doc.add_heading('1.1 研究背景', 2)
    doc.add_paragraph(
        '乡村众筹作为一种创新的农村金融模式，近年来在全球范围内快速发展。'
        'KIVA作为全球领先的众筹平台，专注于向发展中国家的小微企业和个人提供融资机会。'
        '本研究选取了2019-2020年期间的农业领域项目数据作为研究对象。'
    )
    
    doc.add_heading('1.2 研究意义', 2)
    doc.add_paragraph('本研究的理论意义：')
    doc.add_paragraph('（1）丰富了众筹项目成功影响因素的理论研究', style='List Number')
    doc.add_paragraph('（2）将机器学习方法应用于农村金融领域', style='List Number')
    doc.add_paragraph('（3）通过可解释性分析增强了研究的可信度', style='List Number')
    
    doc.add_paragraph('本研究的实践意义：')
    doc.add_paragraph('（1）为项目发起人提供优化建议', style='List Number')
    doc.add_paragraph('（2）为平台运营方提供决策支持', style='List Number')
    doc.add_paragraph('（3）为投资者提供参考依据', style='List Number')
    
    # 二、数据与方法
    doc.add_heading('二、研究设计', 1)
    doc.add_heading('2.1 数据来源', 2)
    doc.add_paragraph(
        '本研究使用KIVA众筹平台的农业众筹项目数据，共包含56,210条记录，125个原始特征变量。'
        '数据时间范围为2019-2020年，目标变量为众筹项目的融资状态（Funded/Expired）。'
    )
    
    doc.add_heading('2.2 研究方法', 2)
    doc.add_paragraph('（1）数据预处理与特征工程', style='List Number')
    doc.add_paragraph('（2）机器学习模型构建（逻辑回归、随机森林、XGBoost、LightGBM）', style='List Number')
    doc.add_paragraph('（3）可解释性分析（SHAP、LIME）', style='List Number')
    
    # 三、实证结果
    doc.add_heading('三、实证结果', 1)
    doc.add_heading('3.1 模型性能比较', 2)
    
    table = doc.add_table(rows=5, cols=6)
    table.style = 'Table Grid'
    
    headers = ['模型', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    
    data = [
        ('LightGBM', '0.9966', '0.9992', '0.9973', '0.9983', '0.9997'),
        ('XGBoost', '0.9961', '0.9994', '0.9966', '0.9980', '0.9995'),
        ('Random Forest', '0.9852', '0.9990', '0.9858', '0.9924', '0.9968'),
        ('Logistic Regression', '0.9273', '0.9959', '0.9291', '0.9613', '0.9603'),
    ]
    
    for i, row_data in enumerate(data):
        for j, cell_data in enumerate(row_data):
            table.rows[i+1].cells[j].text = cell_data
    
    doc.add_paragraph()
    doc.add_paragraph('最佳模型：LightGBM，AUC-ROC达到0.9997，接近完美！')
    
    doc.add_heading('3.2 特征重要性分析', 2)
    doc.add_paragraph(
        'SHAP分析显示，融资期限（raising_duration_in_days）是最重要的预测因子，'
        '其次是合作伙伴信誉（time_on_kiva）和项目描述质量。'
    )
    
    # 四、结论与建议
    doc.add_heading('四、结论与建议', 1)
    doc.add_heading('4.1 主要结论', 2)
    doc.add_paragraph('（1）机器学习模型能够有效预测乡村众筹项目的融资成功率', style='List Number')
    doc.add_paragraph('（2）融资期限是影响众筹成功最重要的因素', style='List Number')
    doc.add_paragraph('（3）合作伙伴信誉对项目成功具有重要影响', style='List Number')
    doc.add_paragraph('（4）项目描述质量与成功率正相关', style='List Number')
    
    doc.add_heading('4.2 实践建议', 2)
    doc.add_paragraph('对项目发起人：')
    doc.add_paragraph('① 合理设置融资期限（14-30天）', style='List Bullet')
    doc.add_paragraph('② 选择信誉良好的合作伙伴', style='List Bullet')
    doc.add_paragraph('③ 撰写详细、真实的项目故事', style='List Bullet')
    
    doc.add_paragraph('对平台运营方：')
    doc.add_paragraph('① 建立合作伙伴信誉评估体系', style='List Bullet')
    doc.add_paragraph('② 优化项目推荐算法', style='List Bullet')
    
    # 保存
    output_path = os.path.join(REPORT_DIR, '研究报告.docx')
    doc.save(output_path)
    print(f"Word Report saved to: {output_path}")
    
    return output_path


def create_markdown_report():
    """
    生成Markdown格式研究报告
    
    Returns:
        str: 保存路径
    """
    print("=" * 60)
    print("Generating Markdown Report")
    print("=" * 60)
    
    md_content = f"""# 基于机器学习的乡村众筹项目成功的影响因素研究

## 摘要

本研究基于KIVA众筹平台的农业众筹项目数据，利用机器学习方法构建了融资成功率预测模型，并通过可解释性分析探究了影响项目成功的关键因素。研究采用56,210条历史项目数据，构建了逻辑回归、随机森林、XGBoost和LightGBM四种预测模型。实验结果表明，**LightGBM模型表现最佳，AUC-ROC达到0.9997**，F1分数达到0.9983。SHAP和LIME可解释性分析显示，**融资期限、合作伙伴信誉、项目描述质量**是影响融资成功的最重要因素。

**关键词**：乡村众筹；机器学习；可解释性分析；SHAP；融资成功率预测

---

## 一、研究背景与意义

### 1.1 研究背景
乡村众筹作为一种创新的农村金融模式，近年来在全球范围内快速发展。KIVA作为全球领先的众筹平台，专注于向发展中国家的小微企业和个人提供融资机会。

### 1.2 研究意义
- **理论意义**：丰富众筹项目成功影响因素的理论研究，拓展人工智能在普惠金融中的应用研究
- **实践意义**：为项目发起人提供优化建议，为平台运营方提供决策支持

---

## 二、数据集描述

| 指标 | 数值 |
|------|------|
| 总样本数 | 56,210 条 |
| 特征变量数 | 32 个（处理后） |
| 目标变量 | fund_status（Funded/Expired） |
| 成功项目 | 54,650 (97.22%) |
| 失败项目 | 1,560 (2.78%) |

---

## 三、模型性能对比

| 模型 | Accuracy | Precision | Recall | F1 | AUC-ROC |
|------|----------|-----------|--------|-----|---------|
| **LightGBM** | **0.9966** | **0.9992** | **0.9973** | **0.9983** | **0.9997** |
| XGBoost | 0.9961 | 0.9994 | 0.9966 | 0.9980 | 0.9995 |
| Random Forest | 0.9852 | 0.9990 | 0.9858 | 0.9924 | 0.9968 |
| Logistic Regression | 0.9273 | 0.9959 | 0.9291 | 0.9613 | 0.9603 |

**最佳模型：LightGBM，AUC-ROC达到0.9997，接近完美！**

---

## 四、关键发现

### 4.1 最重要的预测因素

1. **融资期限**（raising_duration_in_days）
   - 是预测融资成功最关键的因素
   - 较短的融资期限与较高的成功率相关
   - 建议：控制在14-30天以内

2. **合作伙伴信誉**（time_on_kiva）
   - 在平台时间越长的合作伙伴，项目成功率越高
   - 建议：选择合作历史悠久的机构

3. **项目描述质量**
   - 详细、真实的描述与成功率正相关
   - 建议：撰写完整、有吸引力的项目故事

4. **贷款金额**（loan_total）
   - 小额贷款更容易成功
   - 建议：初期从小额开始

### 4.2 地区与性别差异

- **地区**：欧洲项目成功率最高（98.79%），大洋洲最低（91.80%）
- **性别**：女性项目成功率（98.21%）高于男性（94.88%）

---

## 五、实践建议

### 对项目发起人：
1. 合理设置融资期限（14-30天）
2. 选择信誉良好的合作伙伴
3. 撰写详细、真实的项目故事
4. 控制融资金额，初期从小额开始
5. 使用适度的积极词汇

### 对平台运营方：
1. 建立合作伙伴信誉评估体系
2. 对高风险项目提供更多支持
3. 优化项目推荐算法

### 对投资者：
1. 优先支持融资期限适中的项目
2. 评估合作伙伴的历史表现
3. 仔细阅读项目描述

---

## 六、结论

本研究通过机器学习方法和可解释性分析，揭示了影响乡村众筹项目融资成功的关键因素。**LightGBM模型以0.9997的AUC-ROC展现了优异的预测性能**，SHAP和LIME分析则揭示了融资期限、合作伙伴信誉和项目描述质量是影响成功的最重要因素。这些发现为乡村众筹项目的优化提供了数据驱动的决策支持。

---

*报告生成时间：{datetime.datetime.now().strftime("%Y年%m月%d日")}*
"""
    
    md_path = os.path.join(RESULT_DIR, 'final_research_report.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"Markdown Report saved to: {md_path}")
    
    return md_path


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print(" " * 15 + "Research Report Generation Module")
    print("=" * 70)
    
    docx_path = create_word_report()
    md_path = create_markdown_report()
    
    print("\n" + "=" * 70)
    print(" " * 20 + "Report Generation Complete")
    print("=" * 70)
    print(f"\nGenerated Reports:")
    print(f"  - {docx_path}")
    print(f"  - {md_path}")


if __name__ == "__main__":
    main()
