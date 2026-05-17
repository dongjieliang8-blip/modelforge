"""ModelForge Agent 1: Dataset Explorer."""
from .base import BaseAgent


class ExplorerAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config, "Explorer")

    async def explore(self, data_description: str, schema_info: str = "") -> dict:
        system_prompt = """You are a senior ML data scientist specializing in exploratory data analysis. Analyze the given dataset thoroughly.

Output JSON format:
{
    "dataset_summary": {
        "task_type": "classification/regression/clustering/other",
        "target_column": "name of target variable if identifiable",
        "num_features": N,
        "num_samples": N,
        "missing_values": {"column_name": "percentage missing"},
        "data_types": {"column_name": "numerical/categorical/text/datetime/image"}
    },
    "patterns": [
        {
            "type": "distribution_skew/multicollinearity/class_imbalance/outlier/datetime_pattern/interaction",
            "description": "detailed finding",
            "columns": ["affected columns"],
            "severity": "high/medium/low"
        }
    ],
    "feature_engineering_suggestions": [
        {
            "type": "encoding/scaling/interaction/polynomial/datetime/text/polyfill/imputation",
            "description": "what to engineer",
            "columns": ["target columns"],
            "priority": "P0/P1/P2",
            "estimated_impact": "expected improvement"
        }
    ],
    "data_quality_issues": [
        {
            "column": "column_name",
            "issue": "description",
            "recommended_fix": "how to fix"
        }
    ]
}"""

        user_prompt = f"""Analyze this dataset for ML feature engineering opportunities:

Dataset Description:
{data_description}

Schema Info:
{schema_info}

Provide a comprehensive exploration report with actionable feature engineering suggestions."""

        return await self.call_llm(system_prompt, user_prompt)
