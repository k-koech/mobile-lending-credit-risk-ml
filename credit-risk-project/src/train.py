"""Train and evaluate the credit-risk benchmark experiments."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import run_kaggle_descriptive_analysis
from src.datasets import (
    DatasetSpec,
    benchmark_spec,
    load_kaggle_dataset,
    load_uci_default_dataset,
    normalize_benchmark_frame,
    normalize_kaggle_frame,
    optimize_frame_types,
    kaggle_spec,
    validate_frame,
)
from src.evaluate import (
    evaluate_model,
    save_confusion_matrix_plot,
    save_confusion_matrices,
    save_model_comparison,
    save_roc_curve_plot,
)
from src.explain import (
    logistic_coefficients,
    permutation_feature_importance,
    save_feature_importance,
    tree_feature_importance,
)
from src.features import engineer_features
from src.preprocessing import SEED, build_preprocessor, identify_feature_columns, split_data


LOGGER = logging.getLogger("credit_risk_project.train")


@dataclass(frozen=True)
class ExperimentPaths:
    """Filesystem locations used by one experiment run."""

    project_root: Path
    models_dir: Path
    figures_dir: Path
    tables_dir: Path
    metrics_dir: Path


@dataclass(frozen=True)
class TrainingConfig:
    """Controls the compute profile for a training run."""

    large_data_mode: bool = False
    smoke_test: bool = False
    smoke_sample_size: int | None = None
    tuning_sample_size: int | None = None
    final_fit_sample_size: int | None = None
    cv_folds: int = 5
    smote_sampling_strategy: float = 1.0
    evaluation_batch_size: int | None = None
    artifact_prefix: str = ""


def build_paths(project_root: Path) -> ExperimentPaths:
    """Create the folders used by the run."""

    models_dir = project_root / "models"
    figures_dir = project_root / "results" / "figures"
    tables_dir = project_root / "results" / "tables"
    metrics_dir = project_root / "results" / "metrics"
    for directory in [models_dir, figures_dir, tables_dir, metrics_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    return ExperimentPaths(
        project_root=project_root,
        models_dir=models_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        metrics_dir=metrics_dir,
    )


def get_spec(dataset_name: str, project_root: Path, *, kaggle_path: Path | None = None) -> DatasetSpec:
    """Return the dataset specification for the requested experiment."""

    if dataset_name == "kaggle":
        return kaggle_spec(project_root, kaggle_path)
    if dataset_name == "benchmark":
        return benchmark_spec(project_root)
    raise ValueError("dataset must be either 'kaggle' or 'benchmark'")


def load_and_prepare_frame(spec: DatasetSpec) -> pd.DataFrame:
    """Load the requested dataset and normalize it for modeling."""

    if spec.name == "kaggle":
        frame = normalize_kaggle_frame(load_kaggle_dataset(spec.path))
        validate_frame(frame, spec)
        return optimize_frame_types(engineer_features(frame))

    frame = normalize_benchmark_frame(load_uci_default_dataset(spec.path))
    validate_frame(frame, spec)
    return optimize_frame_types(frame)


def sample_smoke_frame(frame: pd.DataFrame, target_column: str, sample_size: int | None) -> pd.DataFrame:
    """Take a small stratified slice for a fast end-to-end smoke test."""

    if sample_size is None or len(frame) <= sample_size:
        return frame

    if sample_size < 2:
        raise ValueError("--smoke-sample-size must be at least 2")

    sampled, _ = train_test_split(
        frame,
        train_size=sample_size,
        random_state=SEED,
        stratify=frame[target_column],
    )
    return sampled.reset_index(drop=True)


def build_models(
    seed: int = SEED,
    *,
    large_data_mode: bool = False,
    positive_class_weight: float | None = None,
) -> dict[str, object]:
    """Construct the four required classifiers."""

    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("xgboost is required. Install dependencies from requirements.txt") from exc

    if large_data_mode:
        positive_class_weight = positive_class_weight if positive_class_weight and positive_class_weight > 0 else 1.0

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000 if not large_data_mode else 1500,
            solver="saga" if large_data_mode else "lbfgs",
            class_weight="balanced" if large_data_mode else None,
            random_state=seed,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300 if not large_data_mode else 100,
            random_state=seed,
            n_jobs=-1 if not large_data_mode else 1,
            max_samples=0.7 if large_data_mode else None,
            class_weight="balanced_subsample" if large_data_mode else None,
            min_samples_leaf=1 if not large_data_mode else 3,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300 if not large_data_mode else 120,
            learning_rate=0.05,
            max_depth=5 if not large_data_mode else 4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1 if not large_data_mode else 1,
            scale_pos_weight=positive_class_weight if large_data_mode else 1.0,
        ),
        "Artificial Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32) if not large_data_mode else (32,),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=64 if not large_data_mode else 2048,
            learning_rate_init=0.001,
            max_iter=200 if not large_data_mode else 60,
            early_stopping=True,
            n_iter_no_change=10 if not large_data_mode else 5,
            tol=1e-4 if not large_data_mode else 1e-3,
            random_state=seed,
        ),
    }


def build_parameter_grids(*, large_data_mode: bool = False) -> dict[str, dict[str, list[object]]]:
    """Define modest hyperparameter grids for the required models."""

    if large_data_mode:
        return {
            "Logistic Regression": {
                "model__C": [0.1, 1.0],
            },
            "Random Forest": {
                "model__n_estimators": [80, 100],
                "model__max_depth": [10, 14],
                "model__min_samples_leaf": [3, 5],
            },
            "XGBoost": {
                "model__n_estimators": [80, 120],
                "model__max_depth": [3, 4],
                "model__learning_rate": [0.05],
                "model__subsample": [0.8],
                "model__colsample_bytree": [0.8],
            },
            "Artificial Neural Network": {
                "model__hidden_layer_sizes": [(32,), (64,)],
                "model__alpha": [0.0001],
                "model__learning_rate_init": [0.001],
            },
        }

    return {
        "Logistic Regression": {
            "model__C": [0.1, 1.0, 10.0],
        },
        "Random Forest": {
            "model__n_estimators": [200, 300],
            "model__max_depth": [None, 12, 20],
            "model__min_samples_leaf": [1, 3],
        },
        "XGBoost": {
            "model__n_estimators": [200, 300],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
            "model__subsample": [0.8],
            "model__colsample_bytree": [0.8],
        },
        "Artificial Neural Network": {
            "model__hidden_layer_sizes": [(64,), (64, 32)],
            "model__alpha": [0.0001, 0.001],
            "model__learning_rate_init": [0.001, 0.0005],
        },
    }


def build_pipeline(
    preprocessor,
    model,
    *,
    use_smote: bool = True,
    smote_sampling_strategy: float = 1.0,
):
    """Create a leakage-safe imbalanced-learning pipeline."""

    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("imbalanced-learn is required. Install dependencies from requirements.txt") from exc

    steps = [("preprocess", preprocessor)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=SEED, sampling_strategy=smote_sampling_strategy)))
    steps.append(("model", model))
    return Pipeline(steps=steps)


def sample_training_data(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    sample_size: int | None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Take a stratified sample for hyperparameter tuning when data is very large."""

    if sample_size is None or len(x_train) <= sample_size:
        return x_train, y_train

    x_sample, _, y_sample, _ = train_test_split(
        x_train,
        y_train,
        train_size=sample_size,
        random_state=SEED,
        stratify=y_train,
    )
    return x_sample.reset_index(drop=True), y_sample.reset_index(drop=True)


def tune_model(
    model_name: str,
    pipeline,
    x_train,
    y_train,
    *,
    cv_folds: int,
    large_data_mode: bool,
) -> GridSearchCV:
    """Tune a single model on the training split only."""

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=build_parameter_grids(large_data_mode=large_data_mode)[model_name],
        scoring="roc_auc",
        refit=True,
        cv=cv,
        n_jobs=1 if large_data_mode else -1,
        pre_dispatch=1 if large_data_mode else "2*n_jobs",
        return_train_score=False,
    )
    search.fit(x_train, y_train)
    return search


def _feature_names_from_pipeline(best_pipeline) -> list[str]:
    """Extract transformed feature names after preprocessing."""

    return list(best_pipeline.named_steps["preprocess"].get_feature_names_out())


def run_experiment(dataset_name: str, config: TrainingConfig, *, kaggle_path: Path | None = None) -> None:
    """Run the full tuning and evaluation flow for one dataset."""

    project_root = PROJECT_ROOT
    paths = build_paths(project_root)
    spec = get_spec(dataset_name, project_root, kaggle_path=kaggle_path)

    LOGGER.info("Loading %s dataset from %s", spec.name, spec.path)
    frame = load_and_prepare_frame(spec)
    LOGGER.info("Loaded %s rows and %s columns.", len(frame), len(frame.columns))

    if config.smoke_test:
        frame = sample_smoke_frame(frame, spec.target_column, config.smoke_sample_size)
        LOGGER.info("Smoke test enabled. Using a stratified sample of %s rows.", len(frame))

    x_train, x_test, y_train, y_test = split_data(
        frame,
        target_column=spec.target_column,
        id_column=spec.id_column,
        test_size=0.2,
        random_state=SEED,
    )
    x_tune, y_tune = sample_training_data(x_train, y_train, config.tuning_sample_size)
    x_fit, y_fit = sample_training_data(x_train, y_train, config.final_fit_sample_size)
    if config.final_fit_sample_size is None:
        LOGGER.info("Final refit will use the full training split of %s rows.", len(x_train))
    LOGGER.info(
        "Split sizes: train=%s, test=%s, tuning=%s, final_fit=%s.",
        len(x_train),
        len(x_test),
        len(x_tune),
        len(x_fit),
    )

    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())
    positive_class_weight = (negative_count / positive_count) if positive_count > 0 else 1.0

    numeric_columns, categorical_columns = identify_feature_columns(
        frame,
        target_column=spec.target_column,
        id_column=spec.id_column,
        categorical_columns=spec.categorical_columns,
    )
    preprocessor = build_preprocessor(numeric_columns, categorical_columns)

    effective_large_data_mode = config.large_data_mode or config.smoke_test
    models = build_models(
        large_data_mode=effective_large_data_mode,
        positive_class_weight=positive_class_weight,
    )
    comparison_rows: list[dict[str, object]] = []
    confusion_matrices: dict[str, list[list[int]]] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    importance_frames = []

    use_smote = not config.large_data_mode

    for model_name, model in models.items():
        LOGGER.info("Tuning %s on %s data", model_name, spec.name)
        pipeline = build_pipeline(
            preprocessor,
            model,
            use_smote=use_smote,
            smote_sampling_strategy=config.smote_sampling_strategy,
        )
        search = tune_model(
            model_name,
            pipeline,
            x_tune,
            y_tune,
            cv_folds=config.cv_folds,
            large_data_mode=effective_large_data_mode,
        )

        best_pipeline = search.best_estimator_
        best_pipeline.fit(x_fit, y_fit)
        metrics, confusion, probabilities = evaluate_model(
            best_pipeline,
            x_test,
            y_test,
            batch_size=config.evaluation_batch_size,
        )
        fpr, tpr, _ = roc_curve(y_test, probabilities)

        confusion_matrices[model_name] = confusion
        roc_curves[model_name] = (fpr, tpr)

        comparison_rows.append(
            {
                "Dataset": spec.name,
                "Model": model_name,
                **metrics,
                "Best CV ROC-AUC": float(search.best_score_),
                "Best Params": json.dumps(search.best_params_, sort_keys=True),
                "Tuning Rows": int(len(x_tune)),
            }
        )

        model_file = paths.models_dir / f"{config.artifact_prefix}{spec.name}_{model_name.lower().replace(' ', '_')}.joblib"
        joblib.dump(best_pipeline, model_file)

        feature_names = _feature_names_from_pipeline(best_pipeline)
        if model_name == "Logistic Regression":
            importance_frames.append(
                logistic_coefficients(best_pipeline.named_steps["model"], feature_names).assign(
                    model=model_name, dataset=spec.name
                )
            )
        elif model_name in {"Random Forest", "XGBoost"}:
            importance_frames.append(
                tree_feature_importance(best_pipeline.named_steps["model"], feature_names).assign(
                    model=model_name, dataset=spec.name
                )
            )
        else:
            importance_frames.append(
                permutation_feature_importance(
                    best_pipeline,
                    x_test,
                    y_test,
                    list(x_test.columns),
                ).assign(model=model_name, dataset=spec.name)
            )

    del frame
    gc.collect()

    comparison_path = paths.tables_dir / f"{config.artifact_prefix}{spec.name}_model_comparison_results.csv"
    confusion_path = paths.metrics_dir / f"{config.artifact_prefix}{spec.name}_confusion_matrices.json"
    roc_path = paths.figures_dir / f"{config.artifact_prefix}{spec.name}_roc_curves.png"
    cm_plot_path = paths.figures_dir / f"{config.artifact_prefix}{spec.name}_confusion_matrices.png"
    importance_path = paths.tables_dir / f"{config.artifact_prefix}{spec.name}_feature_importance.csv"

    save_model_comparison(comparison_rows, comparison_path)
    save_confusion_matrices(confusion_matrices, confusion_path)
    save_roc_curve_plot(roc_curves, roc_path)
    save_confusion_matrix_plot(confusion_matrices, cm_plot_path)
    save_feature_importance(pd.concat(importance_frames, ignore_index=True), importance_path)

    LOGGER.info("Saved comparison table to %s", comparison_path)
    LOGGER.info("Saved confusion matrices to %s", confusion_path)
    LOGGER.info("Saved figures to %s", paths.figures_dir)
    LOGGER.info("Saved trained models to %s", paths.models_dir)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train credit-risk models for the kaggle or benchmark dataset.")
    parser.add_argument(
        "--dataset",
        choices=["kaggle", "benchmark"],
        default="kaggle",
        help="Which dataset experiment to run.",
    )
    parser.add_argument(
        "--run-descriptive-analysis",
        action="store_true",
        help="Generate the kaggle descriptive outputs before training.",
    )
    parser.add_argument(
        "--large-data-mode",
        action="store_true",
        help="Use a more memory-conscious configuration for very large datasets.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run the full pipeline on a small stratified sample and save outputs with a smoke_ prefix.",
    )
    parser.add_argument(
        "--smoke-sample-size",
        type=int,
        default=None,
        help="Number of rows to keep for the smoke test.",
    )
    parser.add_argument(
        "--tuning-sample-size",
        type=int,
        default=None,
        help="Optional stratified sample size for hyperparameter tuning.",
    )
    parser.add_argument(
        "--final-fit-sample-size",
        type=int,
        default=None,
        help="Optional stratified sample size for the final model refit.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=None,
        help="Number of cross-validation folds to use during tuning.",
    )
    parser.add_argument(
        "--smote-sampling-strategy",
        type=float,
        default=None,
        help="SMOTE sampling strategy, for example 1.0 for full balance or 0.5 for a milder oversample.",
    )
    parser.add_argument(
        "--evaluation-batch-size",
        type=int,
        default=None,
        help="Optional batch size for holdout evaluation on large test sets.",
    )
    parser.add_argument(
        "--kaggle-path",
        type=Path,
        default=None,
        help="Optional custom path to a kaggle CSV to use instead of the default dataset file.",
    )
    return parser.parse_args()


def build_training_config(args: argparse.Namespace) -> TrainingConfig:
    """Combine explicit CLI values with safe defaults for each compute profile."""

    smoke_sample_size = args.smoke_sample_size if args.smoke_sample_size is not None else (2000 if args.smoke_test else None)
    tuning_sample_size = args.tuning_sample_size if args.tuning_sample_size is not None else (20000 if args.large_data_mode else None)
    final_fit_sample_size = args.final_fit_sample_size if args.final_fit_sample_size is not None else None
    cv_folds = args.cv_folds if args.cv_folds is not None else (2 if args.smoke_test else 3 if args.large_data_mode else 5)
    smote_sampling_strategy = (
        args.smote_sampling_strategy
        if args.smote_sampling_strategy is not None
        else (0.5 if args.large_data_mode or args.smoke_test else 1.0)
    )
    evaluation_batch_size = (
        args.evaluation_batch_size
        if args.evaluation_batch_size is not None
        else (100000 if args.large_data_mode else 5000 if args.smoke_test else None)
    )

    if smoke_sample_size is not None and smoke_sample_size <= 0:
        raise ValueError("--smoke-sample-size must be greater than zero")
    if tuning_sample_size is not None and tuning_sample_size <= 0:
        raise ValueError("--tuning-sample-size must be greater than zero")
    if final_fit_sample_size is not None and final_fit_sample_size <= 0:
        raise ValueError("--final-fit-sample-size must be greater than zero")
    if cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2")
    if not 0 < smote_sampling_strategy <= 1.0:
        raise ValueError("--smote-sampling-strategy must be in the interval (0, 1]")
    if evaluation_batch_size is not None and evaluation_batch_size <= 0:
        raise ValueError("--evaluation-batch-size must be greater than zero")

    return TrainingConfig(
        large_data_mode=args.large_data_mode,
        smoke_test=args.smoke_test,
        smoke_sample_size=smoke_sample_size,
        tuning_sample_size=tuning_sample_size,
        final_fit_sample_size=final_fit_sample_size,
        cv_folds=cv_folds,
        smote_sampling_strategy=smote_sampling_strategy,
        evaluation_batch_size=evaluation_batch_size,
        artifact_prefix="smoke_" if args.smoke_test else "",
    )


def main() -> None:
    """Run the selected experiment."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config = build_training_config(args)

    if args.run_descriptive_analysis:
        run_kaggle_descriptive_analysis(PROJECT_ROOT)

    run_experiment(args.dataset, config, kaggle_path=args.kaggle_path)


if __name__ == "__main__":
    main()
