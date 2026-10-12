from copy import deepcopy

from .preprocessor import Preprocessor


class Compose(Preprocessor):
    def __init__(
        self,
        preprocessors: list[Preprocessor],
    ):
        self._preprocessors = [p for p in preprocessors if p is not None]

    def fit(self, x):
        out = deepcopy(x)
        if len(self._preprocessors) == 0:
            return

        for i in range(0, len(self._preprocessors)):
            self._preprocessors[i].fit(out)
            out = self._preprocessors[i].transform(out)

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def transform(self, x):
        out = deepcopy(x)
        if len(self._preprocessors) == 0:
            return out

        for i in range(0, len(self._preprocessors)):
            out = self._preprocessors[i].transform(out)
        return out

    def reverse_transform(self, x):
        out = deepcopy(x)
        if len(self._preprocessors) == 0:
            return out

        for p in self._preprocessors[::-1]:
            out = p.reverse_transform(out)
        return out

    def to_dict(self) -> dict:
        return {
            p.__class__.__name__: p.configs_to_dict()
            for i, p in enumerate(self._preprocessors)
        }
