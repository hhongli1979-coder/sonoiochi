import numpy as onp
import os

import mindspore.numpy as mnp
from mindspore import ops, Tensor
from .common import get_atom_list_tensor


CONSTANT_kB = mnp.array(0.00198716, mnp.float64)


def md_temperature(residue_numbers, atom_numbers, start, end, atom_vel_f, atom_mass):
    """
    Calculate the MD Temperature.

    Calculate the temperature.

    Supported Platforms:
        ``GPU``
    """
    idx = get_atom_list_tensor(atom_numbers).reshape(1, -1)
    # (M, 1)
    start = start.reshape(-1, 1)
    end = end.reshape(-1, 1)
    # (M, N)
    mask = mnp.logical_and(idx >= start, idx < end).astype('int32')

    # (1, N, 1)
    res = atom_vel_f * atom_mass.reshape(1, -1, 1)
    res = mnp.tile(res, (residue_numbers, 1, 1))
    momentum = mnp.sum(mnp.expand_dims(mask, -1) * res, 1)
    res_mass = mnp.sum(mask * atom_mass.reshape(1, -1), -1)
    ek = 2. * mnp.sum(momentum * momentum, -1) / res_mass * 0.5 / 3. / CONSTANT_kB / residue_numbers
    return ek.astype(mnp.float32)


if __name__ == '__main__':
    data_root = "/home/wangrao/sponge_tests/mindspore/model_zoo/research/hpc/sponge"
    with open(os.path.join(data_root, "mdtemperature.npy"), 'rb') as f:
        residue_numbers = int(onp.load(f))
        atom_numbers = int(onp.load(f))
        start = Tensor(onp.load(f))
        end = Tensor(onp.load(f))
        atom_vel_f = Tensor(onp.load(f))
        atom_mass = Tensor(onp.load(f))

    actual = md_temperature(residue_numbers, atom_numbers, start, end, atom_vel_f, atom_mass)
    expect = ops.MDTemperature(residue_numbers, atom_numbers)(start, end, atom_vel_f, atom_mass)

    onp.testing.assert_almost_equal(actual.asnumpy(), expect.asnumpy(), decimal=5)
