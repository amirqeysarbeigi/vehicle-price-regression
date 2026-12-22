"""Out-of-group evaluation of cash-sale Pride listings."""

import argparse
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from regressors import CustomLinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

NUMERIC = ["Model_Year", "Mileage", "Third_party_insurance"]
CATEGORIES = [
    "City",
    "Color",
    "Body_Condition",
    "Engine_Condition",
    "Chassis_Condition",
    "Gearbox",
]
FEATURES = NUMERIC + CATEGORIES


def number(value):
    text = "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() else c for c in str(value)
    )
    text = re.sub(r"[,٬]", "", text).strip()
    match = re.fullmatch(r"(\d+)(?:\s*ماه)?", text)
    return int(match.group(1)) if match else np.nan


def year(value):
    y = number(value)
    if y > 1800:
        y -= 621
    return y - 1365 if 1365 <= y <= 1450 else np.nan


def prepare(raw):
    # Maintain the historical complete-case population before duplicate handling.
    raw = raw.dropna()
    df = raw.loc[
        (raw.Selling_Method == "نقدی") & raw.Brand.str.contains("پراید", regex=False),
        FEATURES + ["Price"],
    ].copy()
    size = len(df)
    df["Model_Year"] = df.Model_Year.map(year)
    for col in NUMERIC[1:]:
        df[col] = df[col].map(number)
    for col in CATEGORIES:
        df[col] = df[col].str.strip().str.replace("ي", "ی").str.replace("ك", "ک")
    df["Price"] = pd.to_numeric(df.Price, errors="raise")
    if not np.isfinite(df.Price).all() or (df.Price <= 0).any():
        raise ValueError("Invalid listing price")
    df = df.drop_duplicates().reset_index(drop=True)
    # Exact equality of canonical predictors defines groups, even for different prices.
    groups = df.groupby(FEATURES, dropna=False, sort=False).ngroup().to_numpy()
    return df[FEATURES], df.Price.to_numpy(dtype=float), groups, size


def transform():
    return ColumnTransformer(
        [
            (
                "continuous",
                make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    MinMaxScaler(),
                ),
                NUMERIC,
            ),
            (
                "discrete",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORIES,
            ),
        ]
    )


def split(groups):
    return next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
            groups, groups=groups
        )
    )


def evaluate(x, y, groups, train, test, full):
    if set(groups[train]) & set(groups[test]):
        raise ValueError("Overlapping groups")
    prep = transform()
    a = prep.fit_transform(x.iloc[train])
    b = prep.transform(x.iloc[test])
    estimators = {
        "ols": CustomLinearRegression(),
        "ridge": CustomLinearRegression("ridge", 1.0),
    }
    if full:
        estimators.update(
            mean=DummyRegressor(),
            lasso=CustomLinearRegression("lasso", 10000),
            reference_ols=LinearRegression(),
            reference_ridge=Ridge(alpha=1.0),
            reference_lasso=Lasso(alpha=10000, max_iter=20000, tol=1e-9),
        )
    scores = {}
    for name, model in estimators.items():
        model.fit(a, y[train])
        pred = model.predict(b)
        scores[name] = {
            "mse": mean_squared_error(y[test], pred),
            "mae": mean_absolute_error(y[test], pred),
            "mean_residual": float(np.mean(y[test] - pred)),
        }
    return scores


def study(raw):
    x, y, g, n = prepare(raw)
    tr, te = split(g)
    cv = []
    for i, j in GroupKFold(n_splits=5).split(x.iloc[tr], groups=g[tr]):
        fold = evaluate(x, y, g, tr[i], tr[j], False)
        cv.append(100 * (1 - fold["ridge"]["mse"] / fold["ols"]["mse"]))
    scores = evaluate(x, y, g, tr, te, True)
    return {
        "complete_pride": n,
        "retained": len(x),
        "groups": len(set(g)),
        "train": len(tr),
        "test": len(te),
        "train_cv_reduction_pct": cv,
        "test_scores": scores,
        "test_reduction_pct": 100 * (1 - scores["ridge"]["mse"] / scores["ols"]["mse"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    print(json.dumps(study(pd.read_csv(p.parse_args().csv)), indent=2, allow_nan=False))
