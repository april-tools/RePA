import logging
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

from .preprocessor import Preprocessor


def prop_unique_higher(series: pd.Series, threshold: float) -> bool:
    """Check if the proportion of unique values is higher than a given threshold.

    Args:
        series: Serie to check
        threshold: Number between 0 and 1 representing the proportion of unique values.

    Returns:
        True if the proportion of unique value is higher than the set threshold
    """
    return (series.dropna().nunique() / series.dropna().size) > threshold


class Dequantization(Preprocessor):
    def __init__(self, dequantize_all_floats: bool = False):
        super().__init__()
        self.dequantize_all_floats = dequantize_all_floats
        self._frac_prec = 12

        self.quantization_step_ = dict()
        self.quantization_base_ = dict()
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
            values = np.sort(x[col_name].dropna().unique())
            diffs = np.diff(values)
            fracs = [
                Fraction(float(d)).limit_denominator(self._frac_prec)
                for d in diffs
                if d > 0
            ]

            den = reduce(lcm, [f.denominator for f in fracs], 1)
            ints = [f.numerator * (den // f.denominator) for f in fracs]

            q = Fraction(reduce(gcd, ints), den)
            self.quantization_step_[col_name] = float(q)
            if values[values >= 0].any():
                self.quantization_base_[col_name] = values[values >= 0].min()
            else:
                self.quantization_base_[col_name] = values.max()

            self.original_types_[col_name] = x[col_name].dtype
        logging.info(f"Quantization precision: {self.quantization_step_}")

    def transform(self, x: pd.DataFrame):
        df = x.copy()
        for col_name, quant_step in self.quantization_step_.items():
            if quant_step != 0:
                df[col_name] = df[col_name] + (
                    np.random.uniform(size=len(df[col_name])) - 0.5
                ) * (quant_step)

        self.inversion_check(x_original=x, x_transformed=df)
        return df

    def reverse_transform(self, x: pd.DataFrame):
        """For every quantized columns, we find the closest quantized value.

        Essentially, we find the two quantized value that bound the dequantized float and
        we pick the one that have the smallest distance. If the values are equal we chose
        the upper bound.

        Args:
            x: Dataframe

        Returns:
            Re-quantized dataframe
        """
        df = x.copy()
        for col_name, quant_step in self.quantization_step_.items():
            if quant_step != 0:
                closest_factors = (
                    df[col_name] - self.quantization_base_[col_name]
                ) // quant_step
                low_bound = (closest_factors * quant_step) + self.quantization_base_[
                    col_name
                ]
                up_bound = low_bound + quant_step

                low_dist = df[col_name] - low_bound
                high_dist = up_bound - df[col_name]

                # WARN: This might be a problem but it keeps the transform deterministic
                df[col_name] = low_bound.where(high_dist > low_dist, other=up_bound)
            if is_integer_dtype(self.original_types_[col_name]):
                df[col_name] = df[col_name].round()
            df[col_name] = df[col_name].astype(self.original_types_[col_name])
        return df
