# ModelForge

多 Agent 协作 ML 模型训练流水线，基于 Claude Code 开发、Mimo API 驱动。

## 核心架构

5 个 Agent 角色分工明确，形成从数据到部署的完整 AutoML 闭环：

| Agent | 职责 | 输入 | 输出 |
|-------|------|------|------|
| Explorer | 数据集探索分析 | 原始数据 | 数据类型/模式/特征工程建议 |
| Engineer | 特征工程代码生成 | 探索报告 | sklearn Pipeline 代码 |
| Selector | 特征选择降维 | 探索+特征 | 最优特征子集 |
| Trainer | 模型训练调优 | 特征+选择 | 训练好的模型+超参 |
| Inspector | 模型评估解释 | 训练结果 | 性能报告+SHAP+公平性检测 |

## 快速开始

```bash
pip install -r requirements.txt
copy .env.example .env
python -m src.main run ./demo/sample_dataset.py -o modelforge_report.json
```

## 技术栈

- Python 3.10+ / Click / Rich / httpx / Mimo API

## 单次运行消耗

约 300-500 万 Token
