"""Selector Agent: 分析任务需求，推荐最优基座模型"""

import json
from pathlib import Path


class SelectorAgent:
    def analyze(self, project_path: str) -> dict:
        config_path = Path(project_path) / "config.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)

        return {
            "api_provider": "mimo",
            "api_base": "https://token-plan-cn.xiaomimimo.com/anthropic",
            "model": "mimo-v2.5",
            "model_name": "MiMo-v2.5",
            "tuning_strategy": "QLoRA",
            "lora_r": 16,
            "lora_alpha": 32,
            "learning_rate": 2e-4,
            "num_epochs": 3,
            "batch_size": 4
        }
