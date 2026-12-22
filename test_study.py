import numpy as np
import pandas as pd
import pytest
from regressors import CustomLinearRegression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from study import CATEGORIES, number, prepare, split, transform, year


@pytest.mark.parametrize(
    "penalty,ref",
    [(None, LinearRegression()), ("ridge", Ridge()), ("lasso", Lasso(tol=1e-12))],
)
def test_agreement(penalty, ref):
    x = np.arange(40, dtype=float).reshape(-1, 2)
    y = x[:, 0] * 4 + 3
    result = CustomLinearRegression(penalty).fit(x, y)
    np.testing.assert_allclose(result.predict(x), ref.fit(x, y).predict(x), atol=1e-6)


def test_parsing():
    assert number("۲۰٬۰۰۰") == 20000 and year("۱۳۹۸") == 33
    assert number("۰") == 0 and np.isnan(number("?")) and np.isnan(year("قبل"))


def test_duplicates_and_unseen_category():
    # Minimal fixtures exercise the schema. No example is part of the benchmark.
    record = dict.fromkeys(CATEGORIES, "x")
    record.update(
        Selling_Method="نقدی",
        Brand="پراید",
        Mileage="۱",
        Model_Year="۱۳۹۸",
        Third_party_insurance="۲ ماه",
        Price=10,
    )
    x, y, g, n = prepare(
        pd.DataFrame([record, record, dict(record, Price=11), dict(record, City="new")])
    )
    assert (n, len(y)) == (4, 3) and g[0] == g[1]
    a, b = split(g)
    assert not set(g[a]) & set(g[b])
    t = transform().fit(x.iloc[:2])
    assert t.transform(x.iloc[2:]).shape == (1, 9)
    assert all("City_new" not in c for c in t.get_feature_names_out())


def test_invalid_reg():
    with pytest.raises(ValueError):
        CustomLinearRegression("invalid")
