import logging

import pandas as pd
from pandas.api.types import is_integer, is_string_dtype

from .preprocessor import Preprocessor


class TypeConversion(Preprocessor):
    def __init__(self, cat_max_states: int, int_max_states: int | None = None):
        super().__init__()
        self.cat_max_states = cat_max_states
        self.int_max_states = int_max_states
        self.inferred_types_ = dict()
        self.original_types_ = dict()
        self.pd_converted_dtype_ = dict()

    def fit(self, x: pd.DataFrame):
        self.original_types_ = x.dtypes.to_dict()
        x = x.convert_dtypes()
        for col_name in x.columns:
            col: pd.Series = x[col_name].copy()
            col = col.dropna()
            if col.nunique() <= self.cat_max_states:
                self.inferred_types_[col_name] = "categorical"
            elif is_string_dtype(col):
                self.inferred_types_[col_name] = "categorical"
                logging.warning(
                    f"Column {col_name} seem to be categorical but has {col.nunique()} values."
                )
            elif is_integer(col):
                self.inferred_types_[col_name] = "integer"
            else:
                self.inferred_types_[col_name] = "float"
        self.pd_converted_dtype_ = x.dtypes.to_dict()

    def transform(self, x):
        df = x.astype(self.pd_converted_dtype_)
        for col, col_type in self.inferred_types_.items():
            if col_type == "categorical":
                df[col] = df[col].astype("category")

        return df

    def reverse_transform(self, x):
        df = x.copy()
        return df.astype(self.original_types_)

    def configs_to_dict(self) -> dict:
        return {
            "cat_max_states": self.cat_max_states,
            "int_max_states": self.int_max_states,
        }
