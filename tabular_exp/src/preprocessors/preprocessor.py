import logging
from abc import ABC, abstractmethod


class Preprocessor(ABC):
    @abstractmethod
    def fit(self, x):
        raise NotImplementedError()

    @abstractmethod
    def transform(self, x):
        raise NotImplementedError()

    @abstractmethod
    def reverse_transform(self, x):
        raise NotImplementedError()

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def to_dict(self) -> dict:
        d = {"class": self.__class__.__name__}
        configs = self.configs_to_dict()
        if len(configs) > 0:
            d["configs"] = configs
        return d

    def configs_to_dict(self) -> dict | None:
        return None

    def inversion_check(self, *, x_original, x_transformed, throw_error=True):
        x_restored = self.reverse_transform(x_transformed)

        self.equality_check(x_original, x_restored, throw_error=throw_error)

    @staticmethod
    def equality_check(df1, df2, throw_error=True):
        if df1.equals(df2):
            return True

        if df1.shape != df2.shape:
            if throw_error:
                raise ValueError("DataFrames have different shapes")
            return False

        if (df1.isna() != df2.isna()).any().any():
            for col_name in df1.columns:
                logging.debug(
                    f"{col_name}: {df1[col_name].isna().sum()} {df2[col_name].isna().sum()}"
                )
            if throw_error:
                raise ValueError("DataFrames have different NaN positions")
            return False

        if df1.dtypes.to_dict() != df2.dtypes.to_dict():
            if throw_error:
                raise ValueError("DataFrames have different dtypes")
            return False

        problematic_columns = (df1 != df2).any().index.tolist()

        for c in problematic_columns:
            s1 = df1[c].dropna()
            s2 = df2[c].dropna()
            if (s1 != s2).any():
                if s1.dtype in ["categorical", "object", str]:
                    if throw_error:
                        raise ValueError(f"DataFrames differ in column {c}")
                    return False
                else:
                    different_elements = s1 != s2
                    reldelta = (s1 - s2) / (1e-6 + (s1 + s2) / 2).abs()[
                        different_elements
                    ]
                    max_reldelta = (reldelta).max()
                    if max_reldelta > 1e-2:
                        if throw_error:
                            raise ValueError(
                                f"DataFrames differ in column {c} with numerical values differing more than 1e-2"
                            )
                        return False

        return True
