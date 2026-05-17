"""ModelForge Agent 4: Model Trainer."""
from .base import BaseAgent


class TrainerAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config, "Trainer")

    async def train_models(self, exploration_report: dict, feature_pipeline: dict, selection_result: dict, requirements: str = "") -> dict:
        system_prompt = """You are an ML model training expert. Design comprehensive training pipelines with multiple model types, cross-validation, and hyperparameter tuning.

Output JSON format:
{
    "training_pipeline": {
        "models": [
            {
                "name": "model_name",
                "type": "linear_tree/ensemble/neural/other",
                "library": "sklearn/xgboost/lightgbm/catboost",
                "hyperparameters": {"param": "value"},
                "tuning_space": {"param": ["values"]},
                "cv_strategy": "stratified_kfold/standard_kfold/time_series_split",
                "scoring_metrics": ["accuracy/roc_auc/f1/rmse/mae"]
            }
        ],
        "ensemble_strategy": {
            "method": "stacking/blending/voting/weighted_average",
            "base_models": ["model names"],
            "meta_learner": "model type",
            "description": "ensemble approach"
        },
        "training_config": {
            "code": "complete sklearn/xgboost training pipeline code",
            "data_split": {"train": 0.7, "val": 0.15, "test": 0.15},
            "random_state": 42,
            "early_stopping": true,
            "n_jobs": -1
        }
    },
    "hyperparameter_tuning": {
        "method": "bayesian/random/grid",
        "n_trials": N,
        "code": "Optuna/GridSearchCV code",
        "estimated_time": "X minutes"
    },
    "cross_validation_results": {
        "folds": N,
        "scoring": "metric_name",
        "estimated_performance": {
            "mean_score": 0.0,
            "std_score": 0.0,
            "best_model": "model_name"
        }
    }
}"""

        user_prompt = f"""Design model training pipeline based on:

Exploration Report: {exploration_report}

Feature Pipeline: {feature_pipeline}

Selection Result: {selection_result}

Additional Requirements: {requirements}

Create a comprehensive training pipeline with ensemble methods."""

        return await self.call_llm(system_prompt, user_prompt)
