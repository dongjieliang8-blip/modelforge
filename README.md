# ModelForge — 多Agent协作大模型微调流水线

基于 Claude Code 的多智能体大模型微调流水线，实现模型选型→数据预处理→微调训练→效果评估的全自动化闭环。

## 架构

```
Selector → Preprocessor → Tuner → Evaluator
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
python -m src.main run ./demo/sample_domain
```

## Agent 说明

- **Selector**: 分析任务需求，推荐最优基座模型
- **Preprocessor**: 清洗增强训练数据，格式标准化
- **Tuner**: 自动配置LoRA/QLoRA超参数并执行微调
- **Evaluator**: 多维度评估模型效果

## 技术栈

- Python
- Claude Code / DeepSeek API / MiMo-v2.5
- Hugging Face Transformers

## License

MIT
