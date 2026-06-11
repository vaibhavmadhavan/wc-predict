"""GBM-based match outcome classifier and ensemble with Dixon-Coles."""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

from .features import FEATURE_COLS
from .dixon_coles import DixonColesModel

MODELS_DIR = Path(__file__).parent.parent / "data" / "processed"

# Outcome label mapping
RESULT_MAP = {0: "away_win", 1: "draw", 2: "home_win"}
# XGBoost base params
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "random_state": 42,
    "n_jobs": -1,
}


def prepare_dataset(
    features: pd.DataFrame,
    test_from_year: int = 2018,
    wc_only_test: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split into train/test.

    Test set = World Cup matches from test_from_year onward (prospective holdout).
    """
    is_wc = features["tournament"] == "FIFA World Cup"
    is_test_period = features["date"].dt.year >= test_from_year
    if wc_only_test:
        test_mask = is_wc & is_test_period
    else:
        test_mask = is_test_period

    train = features[~test_mask]
    test = features[test_mask]

    X_train = train[FEATURE_COLS]
    y_train = train["result"]
    X_test = test[FEATURE_COLS]
    y_test = test["result"]
    return X_train, y_train, X_test, y_test


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune: bool = False,
) -> XGBClassifier:
    """Train an XGBoost multiclass classifier (0=away, 1=draw, 2=home)."""
    if tune:
        param_grid = {
            "max_depth": [3, 4, 5],
            "learning_rate": [0.03, 0.05, 0.1],
            "n_estimators": [200, 400],
        }
        base = XGBClassifier(**{k: v for k, v in XGB_PARAMS.items() if k not in param_grid})
        cv = GridSearchCV(base, param_grid, scoring="neg_log_loss", cv=3, verbose=1, n_jobs=-1)
        cv.fit(X_train, y_train)
        model = cv.best_estimator_
    else:
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(X_train, y_train)

    return model


def walk_forward_cv(
    features: pd.DataFrame,
    wc_years: list[int] | None = None,
) -> list[dict]:
    """Evaluate model with walk-forward cross-validation over World Cups."""
    if wc_years is None:
        wc_years = [2006, 2010, 2014, 2018]

    results = []
    for test_year in wc_years:
        train_mask = features["date"].dt.year < test_year
        test_mask = (features["tournament"] == "FIFA World Cup") & (features["date"].dt.year == test_year)

        if test_mask.sum() == 0:
            continue

        X_tr = features.loc[train_mask, FEATURE_COLS]
        y_tr = features.loc[train_mask, "result"]
        X_te = features.loc[test_mask, FEATURE_COLS]
        y_te = features.loc[test_mask, "result"]

        model = train_xgboost(X_tr, y_tr)
        proba = model.predict_proba(X_te)
        ll = log_loss(y_te, proba)
        acc = (model.predict(X_te) == y_te).mean()
        results.append({"year": test_year, "log_loss": ll, "accuracy": acc, "n_matches": len(y_te)})
        print(f"WC {test_year}: log_loss={ll:.4f}, accuracy={acc:.3f}, n={len(y_te)}")

    return results


class EnsembleModel:
    """Soft-voting ensemble of XGBoost and Dixon-Coles."""

    def __init__(
        self,
        xgb_model: XGBClassifier,
        dc_model: DixonColesModel,
        xgb_weight: float = 0.6,
        dc_weight: float = 0.4,
    ) -> None:
        self.xgb = xgb_model
        self.dc = dc_model
        self.xgb_weight = xgb_weight
        self.dc_weight = dc_weight

    def predict_proba(
        self,
        X: pd.DataFrame,
        home_teams: list[str],
        away_teams: list[str],
        neutral_flags: list[bool],
    ) -> np.ndarray:
        """Return (n, 3) array of [p_away, p_draw, p_home] probabilities."""
        xgb_proba = self.xgb.predict_proba(X)  # shape (n, 3)

        dc_proba = np.zeros((len(home_teams), 3))
        for i, (h, a, n) in enumerate(zip(home_teams, away_teams, neutral_flags)):
            ph, pd_, pa = self.dc.predict_outcome_probs(h, a, neutral=n)
            dc_proba[i] = [pa, pd_, ph]  # order: away=0, draw=1, home=2

        combined = self.xgb_weight * xgb_proba + self.dc_weight * dc_proba
        combined /= combined.sum(axis=1, keepdims=True)
        return combined

    def predict_match(
        self, home: str, away: str, X_row: pd.DataFrame, neutral: bool = False
    ) -> tuple[float, float, float]:
        """Return (p_home, p_draw, p_away) for a single match."""
        proba = self.predict_proba(X_row, [home], [away], [neutral])
        return float(proba[0, 2]), float(proba[0, 1]), float(proba[0, 0])


def save_model(obj, name: str) -> Path:
    path = MODELS_DIR / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_model(name: str):
    path = MODELS_DIR / f"{name}.joblib"
    return joblib.load(path)
