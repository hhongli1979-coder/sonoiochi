from mindspore import Tensor, ops as P
from mindspore.hypercomplex.utils import to_2channel
from preprocessing.prep_abstract import AbstractPreprocessing


class ColorCombinationPreprocessing(AbstractPreprocessing):

    def _construct(self, x: Tensor) -> Tensor:
        out = P.split(x, axis=1, output_num=x.shape[1])
        out = list(out)
        n_ch = len(out)
        out_x = P.concat([out[i] for i in range(0, n_ch)], axis=1)
        out_y = P.concat([out[(i + 1) % n_ch] for i in range(0, n_ch)], axis=1)
        out = to_2channel(out_x, out_y, dtype=x.dtype)
        return out
