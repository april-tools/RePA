import pandas as pd
from pandas.api.types import is_float_dtype
from sklearn.preprocessing import QuantileTransformer

from .preprocessor import Preprocessor


class QuantileNormalizer(Preprocessor):
    def __init__(self):
        super().__init__()

        self.transformer_ = None
        self.float_columns_ = None

    def fit(self, x: pd.DataFrame):
        self.float_columns_ = [
            col_name for col_name in x.columns if is_float_dtype(x[col_name])
        ]

        if len(self.float_columns_) > 0:
            # parameters of QT copied from TabDiff (Copied from TabPC)
            self.transformer_ = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=max(min(x.shape[0] // 30, 1000), 10),
                subsample=int(1e9),
            )

            self.transformer_.fit(x[self.float_columns_])

    def transform(self, x):
        df = x.copy()
        if len(self.float_columns_) > 0:
            df[self.float_columns_] = self.transformer_.transform(
                x[self.float_columns_]
            )

        return df

    def reverse_transform(self, x):
        df = x.copy()
        if len(self.float_columns_) > 0:
            df[self.float_columns_] = self.transformer_.inverse_transform(
                x[self.float_columns_]
            )

        return df
