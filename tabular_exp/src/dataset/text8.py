import logging
import zipfile
from pathlib import Path

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, TensorDataset

from src.dataset.dataset import TextDatasetInfo


# Code taken from MonarchCicruits: https://github.com/wangben88/MonarchCircuits/blob/master/monarch_hmm/preprocess_text8.py
def encode_and_chunk_text8(data, seq_len, char2idx):
    data = torch.tensor([char2idx[char] for char in data])
    data = data[: seq_len * (len(data) // seq_len)]
    data = data.reshape(-1, seq_len)
    return data


def encode_text8(data, char2idx):
    data = torch.tensor([char2idx[char] for char in data])
    return data


class Text8DataModule(LightningDataModule):
    # Zip file available here: http://mattmahoney.net/dc/text8.zip
    def __init__(self, name: str, root_dir: str, batch_size: int):
        super().__init__()
        self.name = name
        self.batch_size = batch_size
        self.data_dir = Path(root_dir) / name

        self.zip_path = self.data_dir / "text8.zip"
        assert self.zip_path.exists(), f"Missing data zip: {self.zip_path}"
        self.vocab = []
        self.char2idx = {}
        self.idx2char = []

    def setup(self, stage: str):
        rawdata = zipfile.ZipFile(self.zip_path).read("text8").decode("utf-8")
        self.vocab = sorted(list(set(rawdata)))
        self.char2idx, self.idx2char = {}, []
        for i, char in enumerate(self.vocab):
            self.char2idx[char] = i
            self.idx2char.append(char)
        logging.info(f"Vocabulary: {self.char2idx}")
        raw_train = rawdata[:90000000]
        raw_dev = rawdata[90000000:95000000]
        raw_test = rawdata[95000000:]

        seq_len = 256
        self.train_ds = TensorDataset(
            encode_and_chunk_text8(raw_train, seq_len, self.char2idx)
        )
        self.val_ds = TensorDataset(
            encode_and_chunk_text8(raw_dev, seq_len, self.char2idx)
        )

        self.test_ds = TensorDataset(
            encode_and_chunk_text8(raw_test, seq_len, self.char2idx)
        )

        self.data_info = TextDatasetInfo(
            num_features=seq_len,
            num_categories=len(self.vocab),
            feature_order=list(range(seq_len)),
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds, batch_size=self.batch_size, drop_last=True, shuffle=True
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, drop_last=False, shuffle=False
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds, batch_size=self.batch_size, drop_last=False, shuffle=False
        )
