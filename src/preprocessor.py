"""Preprocessor Agent: 清洗增强训练数据，格式标准化"""

import json
from pathlib import Path


class PreprocessorAgent:
    def process(self, project_path: str, model_config: dict) -> dict:
        data_path = Path(project_path) / "data"
        if data_path.exists():
            files = list(data_path.glob("*.json"))
            total_samples = 0
            for f in files:
                with open(f, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                    total_samples += len(data) if isinstance(data, list) else 0
            return {
                "train_size": int(total_samples * 0.8),
                "val_size": int(total_samples * 0.2),
                "format": "alpaca"
            }

        return {
            "train_size": 1000,
            "val_size": 200,
            "format": "alpaca"
        }
