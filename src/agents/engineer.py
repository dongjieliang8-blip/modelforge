"""ModelForge Agent 2: Feature Engineer."""
from .base import BaseAgent


class EngineerAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config, "Engineer")

    async def generate_features(self, exploration_report: dict, requirements: str = "") -> dict:
        system_prompt = """You are a feature engineering expert. Generate production-ready feature engineering code based on dataset exploration.

Output JSON format:
{
    "feature_pipeline": [
        {
            "step": N,
            "name": "step_name",
            "type": "encoding/scaling/interaction/polynomial/datetime/text/imputation/outlier_treatment",
            "description": "what this step does",
            "columns": ["target columns"],
            "code": "Python code using sklearn/pandas/numpy",
            "dependencies": ["previous step names"]
        }
    ],
    "feature_catalog": [
        {
            "name": "feature_name",
            "source_columns": ["original columns"],
            "transformation": "description of transformation",
            "data_type": "numerical/categorical",
            "importance_estimate": "high/medium/low"
        }
    ],
    "pipeline_config": {
        "sklearn_pipeline_code": "full sklearn Pipeline code",
        "preprocessing_steps": ["step descriptions"],
        "output_feature_count": N
    },
    "validation": {
        "train_test_split_strategy": "stratified/kfold/holdout",
        "cross_validation_folds": N,
        "feature_leakage_checks": ["checks to run"]
    }
}"""

        user_prompt = f"""Generate feature engineering pipeline based on:

Exploration Report: {exploration_report}

Additional Requirements: {requirements}

Generate production-ready feature engineering code with sklearn pipeline."""

        return await self.call_llm(system_prompt, user_prompt)
