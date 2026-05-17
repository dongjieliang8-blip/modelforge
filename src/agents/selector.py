"""ModelForge Agent 3: Feature Selector."""
from .base import BaseAgent


class SelectorAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config, "Selector")

    async def select_features(self, exploration_report: dict, feature_pipeline: dict, requirements: str = "") -> dict:
        system_prompt = """You are a feature selection specialist. Perform optimal feature selection to improve model performance and reduce dimensionality.

Output JSON format:
{
    "selection_methods": [
        {
            "method": "filter/wrapper/embedded/hybrid",
            "name": "mutual_info/variance_threshold/rfe/permutation_importance/lasso/pca/etc",
            "description": "what this method does",
            "code": "Python implementation code",
            "selected_features": ["feature names"],
            "ranking": {"feature_name": rank}
        }
    ],
    "recommended_feature_set": {
        "features": [
            {
                "name": "feature_name",
                "importance_score": 0.0-1.0,
                "selection_reason": "why selected",
                "redundancy_risk": "high/medium/low"
            }
        ],
        "total_features": N,
        "reduction_ratio": "X% reduction from original"
    },
    "dimensionality_reduction": {
        "method": "pca/umap/tsne/none",
        "n_components": N,
        "explained_variance": "X%",
        "code": "implementation code"
    },
    "correlation_analysis": {
        "highly_correlated_pairs": [{"col1": "a", "col2": "b", "correlation": 0.95}],
        "recommendations": ["drop col_a because col_b is more informative"]
    }
}"""

        user_prompt = f"""Perform feature selection based on:

Exploration Report: {exploration_report}

Feature Pipeline: {feature_pipeline}

Additional Requirements: {requirements}

Identify the most informative features and reduce dimensionality."""

        return await self.call_llm(system_prompt, user_prompt)
