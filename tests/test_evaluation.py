"""The house labels and clustering population must match the declared tasks."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal


def notebook(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))


def houses(rows=50):
    return pd.DataFrame(
        {
            "Id": np.arange(rows),
            "Area": 50.0 + np.arange(rows),
            "Neighborhood": ["North", "South"] * (rows // 2),
            "SalePrice": 100000.0 + np.arange(rows) * 5000,
        }
    )


def customers():
    return pd.DataFrame(
        {
            "CustomerID": range(13),
            "Gender": ["F"] * 13,
            "Age": [30] * 13,
            "Annual Income (k$)": [
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                10000,
            ],
            "Spending Score (1-100)": [
                20,
                22,
                24,
                26,
                28,
                30,
                32,
                34,
                36,
                38,
                40,
                42,
                90,
            ],
        },
        index=range(100, 113),
    )


def test_audited_notebook_preserves_saleprice_and_category_codes():
    frame = houses()
    frame["Neighborhood"] = [0] * 49 + [3]
    frame.loc[49, "SalePrice"] = 10000000
    before = frame.copy(deep=True)
    namespace = {"train": frame, "np": np, "numeric_cols": frame.columns}
    source = "".join(notebook("Prodigy_ML_01.ipynb")["cells"][16]["source"])

    exec(source.split("# You can visualize", 1)[0], namespace)

    assert_frame_equal(frame, before)


def test_house_pipeline_preserves_high_holdout_prices_and_unknown_categories():
    from evaluation import evaluate_houses

    frame = houses()
    frame.loc[19, "SalePrice"] = 10000000.0
    before = frame.copy(deep=True)

    result = evaluate_houses(frame)

    assert 19 in result["y_test"].index
    assert result["y_test"].loc[19] == 10000000.0
    assert_series_equal(
        result["y_test"], frame.loc[result["y_test"].index, "SalePrice"]
    )
    assert "SalePrice" not in result["model"].feature_names_in_
    assert "Id" not in result["model"].feature_names_in_
    prediction = result["model"].predict(
        pd.DataFrame({"Area": [np.nan], "Neighborhood": ["New"]})
    )
    assert np.isfinite(prediction).all()
    assert set(result["metrics"]) == {"mae", "rmse", "r2", "test_rows"}
    assert_frame_equal(frame, before)


def test_audited_clustering_notebook_fits_retained_scaled_matrix():
    from sklearn.preprocessing import StandardScaler

    frame = customers().drop(columns=["CustomerID"])
    retained = frame.iloc[:-1]
    scaled = StandardScaler().fit_transform(
        retained[["Annual Income (k$)", "Spending Score (1-100)"]]
    )
    namespace = {"df": frame, "df_no_outliers": retained, "X_scaled": scaled}

    exec("".join(notebook("Prodigy_ML_02.ipynb")["cells"][16]["source"]), namespace)

    np.testing.assert_array_equal(namespace["final"], scaled)


def test_house_imputer_is_fitted_on_training_not_holdout():
    from evaluation import evaluate_houses

    frame = houses()
    frame.loc[19, "Area"] = 10000000.0

    result = evaluate_houses(frame)

    numeric = result["model"].named_steps["preprocess"].named_transformers_["numeric"]
    assert (
        numeric.named_steps["impute"].statistics_[0]
        == frame.loc[result["X_train"].index, "Area"].median()
    )


def test_house_fitted_pipeline_accepts_raw_boolean_categories_at_prediction():
    from evaluation import evaluate_houses

    frame = houses()
    frame["Area"] = 50.0
    frame = frame.drop(columns="Neighborhood")
    frame["HasGarage"] = np.arange(len(frame)) % 2 == 0
    frame["SalePrice"] = 100.0 + 50.0 * frame["HasGarage"]
    result = evaluate_houses(frame)

    predicted = result["model"].predict(
        frame.loc[result["y_test"].index].drop(columns=["Id", "SalePrice"])
    )

    np.testing.assert_allclose(predicted, result["predictions"])


def test_house_categorical_vocabulary_excludes_holdout_only_values():
    from evaluation import evaluate_houses

    frame = houses()
    frame.loc[19, "Neighborhood"] = "HeldOutOnly"

    result = evaluate_houses(frame)

    encoder = (
        result["model"]
        .named_steps["preprocess"]
        .named_transformers_["categorical"]
        .named_steps["encode"]
    )
    assert "HeldOutOnly" not in encoder.categories_[0]


@pytest.mark.parametrize("value", [np.nan, "bad", np.inf])
def test_house_unknown_labels_are_not_imputed(value):
    from evaluation import evaluate_houses

    frame = houses().astype({"SalePrice": object})
    frame.loc[0, "SalePrice"] = value

    with pytest.raises(ValueError, match="SalePrice"):
        evaluate_houses(frame)


def test_clustering_elbow_and_final_fit_share_cleaned_standardized_rows():
    from evaluation import cluster_customers

    frame = customers()
    before = frame.copy(deep=True)

    result = cluster_customers(frame, n_clusters=3)

    assert list(result["cleaned"].index) == list(range(100, 112))
    assert list(result["labels"].index) == list(result["cleaned"].index)
    np.testing.assert_allclose(result["scaled"].mean(axis=0), [0, 0], atol=1e-12)
    assert result["model"].n_features_in_ == 2
    assert result["model"].inertia_ == pytest.approx(result["inertia"][3])
    np.testing.assert_array_equal(
        result["model"].predict(result["scaled"]), result["labels"]
    )
    np.testing.assert_allclose(
        result["scaler"].inverse_transform(result["model"].cluster_centers_),
        result["centers_original_units"],
    )
    assert_frame_equal(frame, before)


def test_clustering_notebook_passes_cleaned_scaled_path_to_fit():
    from evaluation import cluster_customers

    namespace = {"df": customers(), "cluster_customers": cluster_customers}

    exec("".join(notebook("Prodigy_ML_02.ipynb")["cells"][14]["source"]), namespace)

    assert len(namespace["clustering"]["labels"]) == 12
    assert 112 not in namespace["clustering"]["labels"].index


def test_house_notebook_calls_canonical_pipeline():
    from evaluation import evaluate_houses

    namespace = {"train": houses(), "evaluate_houses": evaluate_houses}

    exec("".join(notebook("Prodigy_ML_01.ipynb")["cells"][19]["source"]), namespace)

    assert namespace["evaluation"]["metrics"]["test_rows"] == 10


def test_notebook_outputs_do_not_retain_invalidated_scores():
    for name in ["Prodigy_ML_01.ipynb", "Prodigy_ML_02.ipynb"]:
        assert all(
            not cell.get("outputs") and cell.get("execution_count") is None
            for cell in notebook(name)["cells"]
            if cell["cell_type"] == "code"
        )


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("missing_column", "Annual Income"),
        ("missing_value", "finite"),
        ("too_few", "two customer"),
        ("bad_cluster_count", "clusters"),
    ],
)
def test_clustering_rejects_invalid_inputs(mutation, message):
    from evaluation import cluster_customers

    frame = customers()
    count = 3
    if mutation == "missing_column":
        frame = frame.drop(columns="Annual Income (k$)")
    elif mutation == "missing_value":
        frame.loc[100, "Spending Score (1-100)"] = np.nan
    elif mutation == "too_few":
        frame = frame.iloc[:1]
    else:
        count = 0

    with pytest.raises(ValueError, match=message):
        cluster_customers(frame, n_clusters=count)


@pytest.mark.parametrize(
    "filename,environment,expected,include_id",
    [
        ("Prodigy_ML_01.ipynb", "HOUSE_CSV", 10, True),
        ("Prodigy_ML_01.ipynb", "HOUSE_CSV", 10, False),
        ("Prodigy_ML_02.ipynb", "CUSTOMERS_CSV", 12, False),
    ],
    ids=["houses-with-id", "houses-without-id", "customers"],
)
def test_all_reviewed_notebook_cells_run_on_synthetic_csv(
    filename, environment, expected, include_id, tmp_path, monkeypatch
):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go

    frame = houses() if environment == "HOUSE_CSV" else customers()
    if environment == "HOUSE_CSV" and not include_id:
        frame = frame.drop(columns="Id")
    csv = tmp_path / "synthetic_input.csv"
    frame.to_csv(csv, index=False)
    monkeypatch.setenv(environment, str(csv))
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(go.Figure, "show", lambda self: None)
    namespace = {"__name__": "notebook_synthetic_test"}

    for number, cell in enumerate(notebook(filename)["cells"], 1):
        if cell["cell_type"] == "code":
            exec(
                compile("".join(cell["source"]), f"{filename}-cell-{number}", "exec"),
                namespace,
            )
            plt.close("all")

    if environment == "HOUSE_CSV":
        assert namespace["evaluation"]["metrics"]["test_rows"] == expected
        assert_frame_equal(namespace["train"], frame)
        for target in ("y_train", "y_test"):
            assert_series_equal(
                namespace[target], frame.loc[namespace[target].index, "SalePrice"]
            )
        for features in ("X", "X_train", "X_test"):
            assert list(namespace[features].columns) == ["Area", "Neighborhood"]
        assert list(namespace["model"].feature_names_in_) == ["Area", "Neighborhood"]
    else:
        assert len(namespace["y_pred"]) == expected
        assert list(namespace["y_pred"].index) == list(namespace["plot_frame"].index)


@pytest.mark.parametrize("task,expected", [("houses", 10), ("clusters", 12)])
def test_cli_uses_the_canonical_pipeline_for_explicit_synthetic_csv(
    task, expected, tmp_path
):
    csv = tmp_path / "synthetic_input.csv"
    (houses() if task == "houses" else customers()).to_csv(csv, index=False)

    completed = subprocess.run(
        [sys.executable, "evaluation.py", task, "--data", str(csv)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    if task == "houses":
        assert report["holdout"]["test_rows"] == expected
        assert report["task"] == "observed_saleprice_regression"
    else:
        assert report["retained_rows"] == expected
        assert report["excluded_rows"] == 1


def test_cli_help_needs_no_dataset_and_missing_input_has_no_traceback(tmp_path):
    help_result = subprocess.run(
        [sys.executable, "evaluation.py", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    missing_result = subprocess.run(
        [
            sys.executable,
            "evaluation.py",
            "houses",
            "--data",
            str(tmp_path / "absent.csv"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert help_result.returncode == 0
    assert "houses" in help_result.stdout
    assert missing_result.returncode == 2
    assert "Traceback" not in missing_result.stderr
