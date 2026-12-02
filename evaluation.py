"""Untouched sale-price evaluation and one explicit cleaned/scaled clustering path."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CLUSTER_FEATURES = ("Annual Income (k$)", "Spending Score (1-100)")


def regression_metrics(
    observed: pd.Series, predicted: np.ndarray
) -> dict[str, float | int]:
    """Report original-label-unit errors and dimensionless R², never accuracy."""
    return {
        "mae": float(mean_absolute_error(observed, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "r2": float(r2_score(observed, predicted)),
        "test_rows": len(observed),
    }


def house_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate SalePrice by name; never impute/clip labels or categorical codes."""
    if "SalePrice" not in frame:
        raise ValueError("Missing required SalePrice column")
    target = pd.to_numeric(frame["SalePrice"], errors="coerce")
    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError(
            "SalePrice must contain observed finite numeric labels; never imputed"
        )
    features = frame.drop(columns=["SalePrice", "Id"], errors="ignore").copy()
    if features.shape[1] == 0:
        raise ValueError("Need at least one house feature other than Id/SalePrice")
    numeric = features.select_dtypes(include=np.number)
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Numeric house features must be finite or missing")
    return features, target


def categorical_strings(features: pd.DataFrame) -> pd.DataFrame:
    """Use the same categorical representation during fitting and prediction."""
    result = features.astype("string").astype(object)
    return result.where(result.notna(), np.nan)


def house_pipeline() -> Pipeline:
    """Build train-fitted numeric/categorical transforms and linear regression."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            (
                "strings",
                FunctionTransformer(
                    categorical_strings, feature_names_out="one-to-one"
                ),
            ),
            (
                "impute",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__missing__",
                    keep_empty_features=True,
                ),
            ),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", LinearRegression())])


def evaluate_houses(frame: pd.DataFrame) -> dict[str, object]:
    """Use training-only CV and a fixed 20% holdout with untouched SalePrice."""
    features, target = house_features_target(frame)
    if len(features) < 10:
        raise ValueError("Need at least 10 observed house rows")
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    model = house_pipeline()
    cv = KFold(n_splits=min(5, len(X_train) // 2), shuffle=True, random_state=42)
    scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="r2", error_score="raise"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "training_cv_r2": scores.tolist(),
        "metrics": regression_metrics(y_test, predictions),
    }


def cluster_customers(frame: pd.DataFrame, n_clusters: int = 5) -> dict[str, object]:
    """Fit elbow/final KMeans on identical income-IQR-retained standardized rows."""
    missing = sorted(set(CLUSTER_FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing customer columns: {', '.join(missing)}")
    try:
        features = frame[list(CLUSTER_FEATURES)].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError("Customer features must be numeric") from error
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Customer features must be finite and observed")
    if len(features) < 2:
        raise ValueError("Need at least two customer rows")
    income = features[CLUSTER_FEATURES[0]]
    q1, q3 = income.quantile([0.25, 0.75])
    spread = q3 - q1
    retained = income.between(q1 - 1.5 * spread, q3 + 1.5 * spread)
    cleaned = frame.loc[retained].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features.loc[retained])
    max_clusters = min(10, len(cleaned), len(np.unique(scaled, axis=0)))
    if not isinstance(n_clusters, int) or not 1 <= n_clusters <= max_clusters:
        raise ValueError(
            f"clusters must be between 1 and {max_clusters} retained distinct rows"
        )
    models = {}
    inertia = {}
    for count in range(1, max_clusters + 1):
        model = KMeans(n_clusters=count, n_init=10, random_state=42)
        model.fit(scaled)
        models[count] = model
        inertia[count] = float(model.inertia_)
    model = models[n_clusters]
    return {
        "cleaned": cleaned,
        "scaled": scaled,
        "scaler": scaler,
        "model": model,
        "labels": pd.Series(model.labels_, index=cleaned.index, name="Cluster"),
        "inertia": inertia,
        "excluded_rows": int((~retained).sum()),
        "centers_original_units": scaler.inverse_transform(model.cluster_centers_),
    }


def main() -> None:
    """Evaluate permitted local house/customer CSVs; no download or pickle loading."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    house = commands.add_parser("houses", help="Observed SalePrice regression")
    house.add_argument("--data", required=True, type=Path)
    clusters = commands.add_parser(
        "clusters", help="Descriptive cleaned/scaled customer clustering"
    )
    clusters.add_argument("--data", required=True, type=Path)
    clusters.add_argument(
        "--clusters",
        type=int,
        default=5,
        help="Illustrative count, not validated optimum",
    )
    args = parser.parse_args()
    try:
        frame = pd.read_csv(args.data)
        if args.task == "houses":
            result = evaluate_houses(frame)
            summary = {
                "task": "observed_saleprice_regression",
                "training_cv_r2": result["training_cv_r2"],
                "holdout": result["metrics"],
            }
        else:
            result = cluster_customers(frame, args.clusters)
            summary = {
                "task": "descriptive_customer_clustering",
                "retained_rows": len(result["cleaned"]),
                "excluded_rows": result["excluded_rows"],
                "inertia": result["inertia"],
                "clusters": args.clusters,
            }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
