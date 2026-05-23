"""
ModelForge — 多Agent协作大模型微调流水线

Selector → Preprocessor → Tuner → Evaluator
"""

import json
import sys
from pathlib import Path

from .selector import SelectorAgent
from .preprocessor import PreprocessorAgent
from .tuner import TunerAgent
from .evaluator import EvaluatorAgent


class ModelForgePipeline:
    def __init__(self):
        self.selector = SelectorAgent()
        self.preprocessor = PreprocessorAgent()
        self.tuner = TunerAgent()
        self.evaluator = EvaluatorAgent()

    def run(self, project_path: str):
        print("=" * 60)
        print("ModelForge — 大模型微调流水线")
        print("=" * 60)

        # Step 1: 模型选型
        print("\n[1/4] Selector Agent: 分析任务需求，推荐基座模型...")
        model_config = self.selector.analyze(project_path)
        print(f"  推荐模型: {model_config['model_name']}")
        print(f"  微调策略: {model_config['tuning_strategy']}")

        # Step 2: 数据预处理
        print("\n[2/4] Preprocessor Agent: 清洗增强训练数据...")
        dataset = self.preprocessor.process(project_path, model_config)
        print(f"  训练样本: {dataset['train_size']} 条")
        print(f"  验证样本: {dataset['val_size']} 条")

        # Step 3: 微调训练
        print("\n[3/4] Tuner Agent: 配置超参数并执行微调...")
        train_result = self.tuner.train(model_config, dataset)
        print(f"  训练损失: {train_result['train_loss']:.4f}")
        print(f"  训练时长: {train_result['duration']}")

        # Step 4: 效果评估
        print("\n[4/4] Evaluator Agent: 多维度评估模型效果...")
        eval_result = self.evaluator.evaluate(train_result['model_path'], dataset)
        print(f"  准确率: {eval_result['accuracy']:.2%}")
        print(f"  F1分数: {eval_result['f1']:.4f}")

        # 输出完整报告
        report = {
            "model_config": model_config,
            "dataset": dataset,
            "train_result": train_result,
            "eval_result": eval_result
        }

        output_path = Path(project_path) / "output" / "report.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print("\n" + "=" * 60)
        print(f"流水线完成! 报告已保存至: {output_path}")
        print("=" * 60)

        return report


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        print("用法: python -m src.main run <project_path>")
        sys.exit(1)

    project_path = sys.argv[2]
    pipeline = ModelForgePipeline()
    pipeline.run(project_path)


if __name__ == "__main__":
    main()
