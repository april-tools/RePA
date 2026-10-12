import logging

import pandas as pd
import torch

from .preprocessor import Preprocessor


class ToTensor(Preprocessor):
    columns_names_: list[str] | None
    columns_dtypes_: dict[str, type]

    def fit(self, x: pd.DataFrame):
        self.verbose = False
        self.columns_names_ = list(x.columns)
        self.columns_dtypes_ = x.dtypes.to_dict()

    def transform(self, df: pd.DataFrame) -> torch.Tensor:
        logging.debug(f"Column order before tensorising: {df.columns}")
        x = torch.from_numpy(df.values.astype("float32")).float()
        return x

    def reverse_transform(self, x: torch.Tensor):
        df = pd.DataFrame(x.cpu().numpy(), columns=self.columns_names_)
        df = df.astype(self.columns_dtypes_)
        return df
