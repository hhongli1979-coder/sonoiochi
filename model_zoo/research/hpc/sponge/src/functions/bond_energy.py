import numpy as onp
import os

import mindspore.numpy as mnp
from mindspore import ops, Tensor
from mindspore.ops import functional as F

def bond_energy(atom_numbers, bond_numbers, uint_crd_f, scaler_f, atom_a, atom_b, bond_k, bond_r0):
    """
    Calculate the harmonic potential energy between each bonded atom pair.
    Assume our system has N atoms and M harmonic bonds.

    .. math::

        dr = (x_1-x_2, y_1-y_2, z_1-z_2)

    .. math::

        E = k*(|dr| - r_0)^2

    Args:
        atom_numbers (int): the number of atoms N.
        bond_numbers (int): the number of harmonic bonds M.
        uint_crd_f (Tensor, uint32 ) - [N, 3], the unsigned int coordinate value of each atom.
        scaler_f (Tensor, float32): [3,], the 3-D scale factor (x, y, z),
            between the real space float coordinates and the unsigned int coordinates.
        atom_a (Tensor, int32): [M,], the first atom index of each bond.
        atom_b (Tensor, int32): [M,], the second atom index of each bond.
        bond_k (Tensor, float32): [M,], the force constant of each bond.
        bond_r0 (Tensor, float32): [M,], the equlibrium length of each bond.

    Outputs:
        bond_ene (Tensor, float32): [M,], the harmonic potential energy for each bond.

    Supported Platforms:
        ``GPU``
    """
    uint_vec_a = uint_crd_f[atom_a] # (M, 3)
    uint_vec_b = uint_crd_f[atom_b] # (M, 3)

    uint_vec_dr = uint_vec_a - uint_vec_b
    uint_vec_dr = ops.depend(uint_vec_dr, uint_vec_dr)

    int_vec_dr = uint_vec_dr.astype('int32')
    int_vec_dr = ops.depend(int_vec_dr, int_vec_dr)

    vec_dr = int_vec_dr * scaler_f
    dr_dot = mnp.sum(vec_dr * vec_dr, 1)
    tempf = mnp.sqrt(dr_dot) - bond_r0

    return bond_k * tempf * tempf

if __name__ == '__main__':
    data_root = "/home/wangrao/sponge_tests/mindspore/model_zoo/research/hpc/sponge"
    with open(os.path.join(data_root, "bond_energy.npy"), 'rb') as f:
        bond_numbers = int(onp.load(f))
        atom_numbers = int(onp.load(f))
        uint_crd_f = Tensor(onp.load(f))
        scaler_f = Tensor(onp.load(f))
        atom_a = Tensor(onp.load(f))
        atom_b = Tensor(onp.load(f))
        bond_k = Tensor(onp.load(f))
        bond_r0 = Tensor(onp.load(f))

    actual = bond_energy(bond_numbers, atom_numbers,
                        uint_crd_f, scaler_f, atom_a,
                        atom_b, bond_k, bond_r0)
    expect = ops.BondEnergy(bond_numbers, atom_numbers)(
                            uint_crd_f, scaler_f, atom_a,
                            atom_b, bond_k, bond_r0)

    onp.testing.assert_almost_equal(actual.asnumpy(), expect.asnumpy(), decimal=5)
