"""ModelForge Agent 5: Model Inspector."""
from .base import BaseAgent


class InspectorAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config, "Inspector")

    async def inspect_model(self, exploration_report: dict, training_result: dict, feature_pipeline: dict, requirements: str = "") -> dict:
        system_prompt = """You are a model interpretability and fairness expert. Analyze model performance, generate explainability reports, and detect bias.

Output JSON format:
{
    "performance_analysis": {
        "metrics": {
            "train": {"metric_name": value},
            "validation": {"metric_name": value},
            "test": {"metric_name": value}
        },
        "overfitting_assessment": "none/mild/severe",
        "underfitting_assessment": "none/mild/severe",
        "learning_curve_insights": "analysis of learning curves",
        "confusion_matrix_analysis": "for classification tasks"
    },
    "explainability": {
        "global_feature_importance": [
            {
                "feature": "feature_name",
                "importance": 0.0,
                "method": "shap/permutation/feature_importance",
                "direction": "positive/negative"
            }
        ],
        "shap_analysis": {
            "code": "SHAP visualization code",
            "key_insights": ["top driving factors"]
        },
        "partial_dependence": {
            "features": ["top features for PDP"],
            "code": "PDP code"
        },
        "lime_explanations": {
            "code": "LIME explanation code",
            "sample_explanations": ["per-class explanations"]
        }
    },
    "bias_detection": {
        "protected_attributes": ["column names"],
        "fairness_metrics": {
            "demographic_parity": 0.0,
            "equalized_odds": 0.0,
            "equal_opportunity": 0.0
        },
        "bias_report": [
            {
                "attribute": "protected_attribute",
                "metric": "metric_name",
                "value": 0.0,
                "threshold": 0.0,
                "status": "fair/unfair",
                "recommendation": "how to mitigate"
            }
        ],
        "mitigation_strategies": ["recommended actions"]
    },
    "model_deployment": {
        "export_format": "pickle/joblib/onnx/pmml",
        "serving_code": "FastAPI/Flask prediction service code",
        "monitoring_plan": "data drift/concept drift monitoring",
        "retraining_trigger": "conditions for model retraining"
    },
    "final_report": {
        "model_summary": "overall model assessment",
        "strengths": ["model strengths"],
        "weaknesses": ["model weaknesses"],
        "recommendations": ["next steps"]
    }
}"""

        user_prompt = f"""Perform comprehensive model inspection based on:

Exploration Report: {exploration_report}

Training Result: {training_result}

Feature Pipeline: {feature_pipeline}

Additional Requirements: {requirements}

Generate full explainability report with bias detection and deployment recommendations."""

        return await self.call_llm(system_prompt, user_prompt)
