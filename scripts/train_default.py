"""Train and persist the default model bundle used on first app launch."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import DEFAULT_SOURCE_LABEL  # noqa: E402
from src.config import DEFAULT_DATASET, MIN_ROWS, RANDOM_SEED  # noqa: E402
from src.data_preprocessing import clean_dataset, dataset_signature, detect_target, suggest_exclusions  # noqa: E402
from src.model_training import available_models, save_bundle, train_models  # noqa: E402


def main() -> None:
    frame = __import__("pandas").read_csv(DEFAULT_DATASET)
    target = detect_target(frame) or "default"
    cleaned, report = clean_dataset(frame, target, suggest_exclusions(frame), min_rows=MIN_ROWS)
    bundle = train_models(
        frame=cleaned,
        report=report,
        selected_models=available_models(),
        test_size=0.20,
        random_state=RANDOM_SEED,
        primary_metric="ROC-AUC",
        balance_classes=True,
        cap_outliers=False,
        scale_numeric=False,
        signature=dataset_signature(cleaned),
        dataset_source=DEFAULT_SOURCE_LABEL,
    )
    model_path, metadata_path = save_bundle(bundle)
    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {metadata_path}")
    for row in bundle["results"]:
        auc = "n/a" if row["ROC-AUC"] is None else f"{row['ROC-AUC']:.3f}"
        print(
            f"{row['Model']:<22} accuracy={row['Accuracy']:.3f} "
            f"recall={row['Recall']:.3f} f1={row['F1-score']:.3f} roc_auc={auc}"
        )
    print(f"Selected by ROC-AUC: {bundle['model_name']}")


if __name__ == "__main__":
    main()
