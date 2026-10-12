import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from src.preprocessors.preprocessor import Preprocessor


class CategoricalEncoder(Preprocessor):
    encoders_: dict[str, OrdinalEncoder] = dict()
    all_cols_: list[str]

    def fit(self, x: pd.DataFrame):
        df = x.copy()  # avoid modifying the original dataframe
        self.all_cols_ = list(df.columns.values)
        for col in df.select_dtypes(include=["category"]).columns:
            oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            oe.fit(df[[col]])
            self.encoders_[col] = oe

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        df = x.copy()
        for col, oe in self.encoders_.items():
            encoded_values = oe.transform(df[[col]]).flatten()
            # Replace -1 (unseen categories) with None
            encoded_values[encoded_values == -1] = np.nan
            df[col] = encoded_values
        return df

    def reverse_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        df = x.copy()
        for col, oe in self.encoders_.items():
            # WARN: Int64 is a special integer data type that can handle NA
            df[col] = oe.inverse_transform(df[[col]].astype("Int64")).flatten()

        return df

    def get_feature_info(self):
        from src.dataset.dataset import ContinuousFeature, DiscreteFeature

        features = {}
        for col in self.all_cols_:
            if col in self.encoders_:
                features[col] = DiscreteFeature(
                    num_categories=len(self.encoders_[col].categories_[0])
                )

            else:
                features[col] = ContinuousFeature()
        return features
