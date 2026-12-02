# Prodigy InfoTech — educational ML exercises

Two notebook exercises use the canonical functions in `evaluation.py`: observed house-sale-price regression and exploratory customer clustering. Neither is a deployed predictor or a validated business segmentation product.

## Inputs and provenance

Original notebook paths were `/content/train.csv`, `/content/test.csv` and `/content/Mall_Customers.csv`. None of these inputs, a verified source/version, acquisition permission or dataset license is committed. Obtain permitted CSVs yourself and record source/version, permission and SHA-256 for any reported run. Familiar column names do not establish a source or redistribution license. No automatic data download occurs.

### House-price schema

- Headered CSV; observed `SalePrice` numeric labels, no blanks, text or infinities. Labels are never clipped, randomly filled or used to fit preprocessing.
- At least one feature after excluding `SalePrice` and optional `Id`; numeric columns may have blanks but not infinity. Text columns are categories, not ordinal measurements. CSV numeric columns must parse as numeric; repair mixed numeric/text source columns explicitly rather than interpreting them as measurements.
- At least 10 rows. Fixed seeded 80/20 holdout, median feature imputation/scaling and missing-category/unknown-category-safe one-hot encoding fitted on training only. All-empty numeric training features use zero fallback. No IQR clipping of labels, category codes or features.
- A linear regression is evaluated with MAE/RMSE in **input SalePrice units** and R² as a fraction. Currency cannot be established without input documentation. Five-fold (or fewer for small fixtures) training-only CV reports R², not accuracy. The unused competition `test.csv` is no longer required; no submission-generation workflow is claimed.

### Customer schema and metric

Required finite numeric `Annual Income (k$)` and `Spending Score (1-100)` columns. Other fields (including customer identifiers) do not enter KMeans. Missing or nonnumeric required values fail explicitly.

One declared descriptive population is used throughout: remove rows outside the **income** 1.5-IQR bounds, then fit `StandardScaler` to these retained two-feature rows. Elbow fits and final seeded KMeans (`n_init=10`) consume exactly that scaled matrix. Labels keep the retained row indices; excluded customers get no invented cluster. Centroids plotted in original units are inverse-transformed. Five clusters is an illustrative setting, not a proved optimum; compare assignments/inertia over seeds and justify usefulness against actual business needs before using segments. IQR filtering may exclude legitimate high incomes, so report exclusions and assess sensitivity before interpretation. This is not held-out predictive evaluation.

## Run (Python 3.11)

From this repository root in an isolated virtual environment:

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt
python evaluation.py --help
python evaluation.py houses --data path/to/train.csv
python evaluation.py clusters --data path/to/Mall_Customers.csv --clusters 5
python -m pytest -q
python -m ruff check evaluation.py tests
```

For notebooks install `requirements-notebook.txt`, launch Jupyter from this root, then open `Prodigy_ML_01.ipynb` or `Prodigy_ML_02.ipynb`. Set `HOUSE_CSV` (default `data/train.csv`) / `CUSTOMERS_CSV` (default `data/Mall_Customers.csv`). Both notebook fitting paths call `evaluation.py`, not a separate cleaned-but-unused array.

## Results status

**Original-data notebooks have not been rerun.** Saved outputs invalidated by corrected preprocessing were cleared; no replacement real-data metrics or useful customer segments are asserted. Regression tests use explicitly synthetic fixtures (including extreme untouched holdout prices and excluded customer indices); CI executes the notebook modeling paths with synthetic inputs. No private data or model pickle is required.

No repository license file was supplied; code and dataset permissions require separate verification before reuse.
