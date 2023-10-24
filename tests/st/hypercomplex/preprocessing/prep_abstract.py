from abc import abstractmethod
from mindspore import nn, Tensor


class AbstractPreprocessing(nn.Cell):

    def __init__(self, model: nn.Cell) -> None:
        super(AbstractPreprocessing, self).__init__()
        self.model = model

    def construct(self, x: Tensor) -> Tensor:
        prep = self._construct(x)
        out = self.model(prep)
        return out

    @abstractmethod
    def _construct(self, x: Tensor) -> Tensor:
        raise NotImplementedError()
