import numpy as onp

import mindspore.numpy as np
from mindspore import Tensor
import mindspore.ops as ops

atom_numbers = 1987
uint32_two = np.array(2, dtype=np.uint32)

def crd_to_uint_crd(crd_to_uint_crd_cof, crd):
    """
    Convert FP32 coordinate to Uint32 coordinate.

    Args:
        atom_numbers (int): the number of atoms N.
        crd_to_uint_crd_cof (Tensor, float32): [3,], the .
        crd (Tensor, float32): [N, 3], the coordinate of each atom.

    Outputs:
        output (uint32)

    Supported Platforms:
        ``GPU``
    """

    return (crd * crd_to_uint_crd_cof).astype(np.uint32) * uint32_two


# Test code
if __name__ == "__main__":
    import numpy as onp
    file_directory = "/home/wangrao/sponge/sponge_ckpt/"
    crd_to_uint_crd_cof = Tensor(onp.load(file_directory+"crd_to_uint_crd_cof.npy")).astype("float32")
    crd = Tensor(onp.load(file_directory+"crd_float.npy")).astype("float32")
    crd_to_uint_crd_cuda = ops.CrdToUintCrd(atom_numbers)
    res = crd_to_uint_crd(crd_to_uint_crd_cof, crd)
    res_gt = crd_to_uint_crd_cuda(crd_to_uint_crd_cof, crd)
    assert (res - res_gt).asnumpy().sum() < 1e-6
