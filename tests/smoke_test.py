"""Lightweight non-Streamlit smoke test for the core pipeline."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.business_insights import generate_insights  # noqa: E402
from src.config import DEFAULT_DATASET, MIN_ROWS  # noqa: E402
from src.data_preprocessing import clean_dataset, dataset_signature, detect_target, suggest_exclusions  # noqa: E402
from src.database import fetch_predictions, save_prediction  # noqa: E402
from src.explainability import global_feature_importance, local_explanation  # noqa: E402
from src.model_training import save_bundle, train_models  # noqa: E402
from src.prediction import predict_row, risk_category  # noqa: E402


def main() -> None:
    frame = pd.read_csv(DEFAULT_DATASET)
    target = detect_target(frame)
    assert target == "default", target
    cleaned, report = clean_dataset(frame, target, suggest_exclusions(frame), MIN_ROWS)
    assert len(cleaned) == 1000
    assert report["class_distribution"] == {"0": 700, "1": 300}

    bundle = train_models(
        frame=cleaned,
        report=report,
        selected_models=["Logistic Regression", "Random Forest"],
        signature=dataset_signature(cleaned),
    )
    assert bundle["train_rows"] + bundle["test_rows"] == len(cleaned)
    assert bundle["best_metrics"]["roc_auc"] > 0.5

    row = cleaned.head(1)[bundle["feature_columns"]]
    result = predict_row(bundle, row)
    assert 0 <= result["probability"] <= 1
    assert result["risk_category"] == risk_category(result["probability"])
    assert not global_feature_importance(bundle).empty
    explanation = local_explanation(bundle, row)
    assert not explanation.empty
    assert explanation["abs_delta"].gt(1e-6).any()

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "history.db"
        save_prediction(
            {
                **result,
                "borrower_id": "TEST-001",
                "model_name": bundle["model_name"],
                "inputs": row.iloc[0].to_dict(),
            },
            db,
        )
        history = fetch_predictions(path=db)
        assert len(history) == 1

    insights = generate_insights(cleaned, target, bundle, True)
    assert len(insights) >= 4
    with tempfile.TemporaryDirectory() as tmp:
        paths = save_bundle(bundle, str(Path(tmp) / "bundle.pkl"))
        assert paths[0].exists()

    print("Smoke test passed.")
    print(f"Best model: {bundle['model_name']} (ROC-AUC={bundle['best_metrics']['roc_auc']:.3f})")
    print(f"Insights generated: {len(insights)}")


if __name__ == "__main__":
    main()
