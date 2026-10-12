import pandas as pd
from sdmetrics.single_table import LogisticDetection
from sdmetrics.single_table.detection.sklearn import (
    ScikitLearnClassifierDetectionMetric,
)
from xgboost import XGBClassifier


class XGBoostDetection(ScikitLearnClassifierDetectionMetric):
    name = "XGBoost Detection"

    @staticmethod
    def _get_classifier():
        return XGBClassifier(
            eval_metric="logloss", enable_categorical=True, random_state=0
        )


def c2st_xgboost(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
):
    score_xgboost = XGBoostDetection.compute(
        real_data=real_data, synthetic_data=synthetic_data
    )
    return {
        "xgboost (C2ST)": score_xgboost,
        "xgboost (AUC)": 1 - score_xgboost / 2,
    }


def c2st_linear(real_data: pd.DataFrame, synthetic_data: pd.DataFrame):
    score_logistic_regression = LogisticDetection.compute(
        real_data=real_data, synthetic_data=synthetic_data
    )
    return {
        "logistic_regression (C2ST)": score_logistic_regression,
        "logistic_regression (AUC)": 1 - score_logistic_regression / 2,
    }
