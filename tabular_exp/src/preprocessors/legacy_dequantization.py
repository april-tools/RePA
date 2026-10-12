import logging
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

from src.preprocessors.preprocessor import Preprocessor


def prop_unique_higher(series: pd.Series, threshold: float) -> bool:
    """Check if the proportion of unique values is higher than a given threshold.

    Args:
        series: Serie to check
        threshold: Number between 0 and 1 representing the proportion of unique values.

    Returns:
        True if the proportion of unique value is higher than the set threshold
    """
    return (series.dropna().nunique() / series.dropna().size) > threshold


def precise_round(series, precision):
    return series.apply(
        lambda x: float(
            Decimal(str(x)).quantize(
                Decimal("0." + "0" * precision), rounding=ROUND_HALF_UP
            )
        )
    )


def number_of_zeros(s: pd.Series) -> int:
    x = np.array(s[~s.isna()])
    max_digits = np.ceil(np.log10(x.max()))
    remainders = np.mod(np.array(x).reshape(-1, 1), (10 ** np.arange(1, max_digits)))
    digits = np.where(np.all(remainders == 0.0, 0))[0]
    if digits.size == 0:
        return 0
    return int(digits.max()) + 1


def decimals_used(x: pd.Series):
    str_vals = x[~x.isna()].astype(str).str.split(".")
    decimal_parts = str_vals.str[1].fillna("")
    if (decimal_parts == "0").all():
        return -number_of_zeros(x)
    decimal_lengths = decimal_parts.str.len()
    return int(decimal_lengths.max())


class LegacyDequantization(Preprocessor):
    def __init__(self, dequantize_all_floats: bool = False):
        self.dequantize_all_floats = dequantize_all_floats

        self.precision_ = dict()
        self.original_types_ = dict()

    def fit(self, x: pd.DataFrame):
        if self.dequantize_all_floats:
            quantized_columns = [
                col_name for col_name in x.columns if x[col_name].dtype != "category"
            ]
        else:
            # We dequantize (1) integers that have not been converted to categories, (2) floating point that do not have more than 50% of unique values
            # This threshold is inherited from TabPC
            quantized_columns = [
                col_name
                for col_name in x.columns
                if is_integer_dtype(x[col_name])
                or (
                    is_float_dtype(x[col_name])
                    and not prop_unique_higher(x[col_name], 0.5)
                )
            ]

        logging.info(f"Quantized_columns:{quantized_columns}")

        for col_name in quantized_columns:
            self.original_types_[col_name] = x[col_name].dtype
            self.precision_[col_name] = decimals_used(x[col_name])
        logging.info(f"Quantized precision:{self.precision_}")

    def transform(self, x: pd.DataFrame):
        df = x.copy()
        for col, precision in self.precision_.items():
            df[col] = df[col] + (np.random.uniform(size=len(df[col])) - 0.5) * (
                10**-(precision)
            )
        self.inversion_check(x_original=x, x_transformed=df)
        return df

    def reverse_transform(self, x: pd.DataFrame):
        df = x.copy()
        for col_name, precision in self.precision_.items():
            df[col_name] = precise_round(
                df[col_name], precision
            )  # Avoid rounding errors
            if is_integer_dtype(self.original_types_[col_name]):
                df[col_name] = df[col_name].round()
            df[col_name] = df[col_name].astype(self.original_types_[col_name])
        return df
