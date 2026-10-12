import logging

import pandas as pd

from .preprocessor import Preprocessor


class InflatedValueHandler(Preprocessor):
    def __init__(self):
        super().__init__()
        self.min_ = dict()
        self.max_ = dict()

    def fit(self, x: pd.DataFrame) -> None:
        for col_name in x.columns:
            col = x[col_name]
            self.max_[col_name] = None
            self.min_[col_name] = None
            if not col.dtype == "category":
                normalized_rounded = ((col - col.mean()) / col.std()).round(4)
                discretized_counts = normalized_rounded.value_counts()
                max_acceptable_count = discretized_counts.mean() * 10

                nr_max = normalized_rounded.max()
                nr_min = normalized_rounded.min()
                if discretized_counts[nr_max] > max_acceptable_count:
                    self.max_[col_name] = col.max()
                if discretized_counts[nr_min] > max_acceptable_count:
                    self.min_[col_name] = col.min()

        logging.info(f"Found inflated : {self.list_inflated()}")

    def _in_min(self, col_name: str) -> bool:
        return self.min_[col_name] is not None

    def _in_max(self, col_name: str) -> bool:
        return self.max_[col_name] is not None

    def _is_inflated(self, col_name: str) -> bool:
        return col_name in self.list_inflated()

    def list_inflated(self):
        inflated = set(
            col_name for col_name, val in self.min_.items() if val is not None
        )
        inflated.union(
            col_name for col_name, val in self.max_.items() if val is not None
        )
        return inflated

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        df = x.copy()
        for col_name in x.columns:
            if not x[col_name].dtype == "category" and self._is_inflated(col_name):
                infl_col = f"{col_name}_is_inflated"
                df[infl_col] = "it_is_not"
                if self._in_max(col_name):
                    df.loc[df[col_name] == self.max_[col_name], infl_col] = "max"
                if self._in_min(col_name):
                    df.loc[df[col_name] == self.min_[col_name], infl_col] = "min"
                df.loc[df[col_name].isna(), infl_col] = pd.NA
                df.loc[df[infl_col].isin(["min", "max"]), col_name] = pd.NA
                df[infl_col] = df[infl_col].astype("category")

        return df

    def reverse_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        df = x.copy()
        for col_name in x.columns:
            if self._is_inflated(col_name):
                infl_col = f"{col_name}_is_inflated"
                if self._in_min(col_name):
                    df[col_name] = df[col_name].where(
                        ~(df[infl_col] == "min"), self.min_[col_name]
                    )
                if self._in_max(col_name):
                    df[col_name] = df[col_name].where(
                        ~(df[infl_col] == "max"), self.max_[col_name]
                    )
                df.drop(f"{col_name}_is_inflated", axis=1, inplace=True)
        return df

    def configs_to_dict(self) -> dict:
        return {}
