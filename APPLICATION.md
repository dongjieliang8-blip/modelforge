# ModelForge - Xiaomi 百万亿 Token 计划申请材料

## 04 字段文本

我构建了一个名为 **ModelForge** 的多 Agent 协作 ML 模型训练流水线系统，基于 Claude Code 开发、Mimo API 驱动。该项目解决的核心痛点是：端到端 AutoML 流程从数据探索到模型部署涉及特征工程、特征选择、模型训练、超参调优、模型解释等多个环节，人工操作效率低且难以全面覆盖最佳实践。ModelForge 通过 5 个角色分工明确的 AI Agent 实现数据探索→特征工程→特征选择→模型训练→模型检查的完整自动化闭环。

核心逻辑流采用长链推理架构：第一层 Explorer Agent 对目标数据集进行深度探索，检测数据类型、缺失值分布、特征相关性和模式，输出结构化 JSON 分析报告及特征工程建议；第二层 Engineer Agent 消费探索报告进行二次推理，按优先级生成编码、缩放、交互特征、时间特征等特征工程代码，输出完整的 sklearn Pipeline；第三层 Selector Agent 执行特征选择，通过重要性排序、相关性分析和降维方法筛选最优特征子集，降低维度消除冗余；第四层 Trainer Agent 设计多模型训练流水线，包含交叉验证、贝叶斯超参调优和集成方法（Stacking/Blending/Voting），输出训练好的模型及性能评估；第五层 Inspector Agent 作为最终质量门禁，分析模型性能、生成 SHAP/LIME 可解释性报告、检测公平性偏差，并输出模型部署建议。五个 Agent 间通信全部采用结构化 JSON，形成可追溯、可审计的 ML 流水线链路。

项目使用 Python 构建，CLI 基于 Click + Rich 实现终端可视化。单次完整流水线运行消耗约 300-500 万 Token。该工具将 AutoML 从依赖经验的手工调参升级为数据驱动的端到端自动化，显著提升了模型开发效率和质量。

项目地址：https://github.com/dongjieliang8-blip/modelforge
