import numpy as onp
import os

import mindspore.numpy as mnp
from mindspore import ops, Tensor
from .common import get_periodic_displacement

def nb14_lj_energy(nb14_numbers, atom_numbers, uint_crd_f, LJ_type, charge,
                   boxlength, a_14, b_14, lj_scale_factor, LJ_type_A, LJ_type_B):
    """
    Calculate the Lennard-Jones part of 1,4 dihedral energy correction for
    each necessary dihedral terms on the corresponding atoms.

    .. math::
        dr = (x_a-x_b, y_a-y_b, z_a-z-b)
    .. math::
        E = k*(A/|dr|^{12} - B/|dr|^{6})

    Args:
        nb14_numbers (int): the number of necessary dihedral 1,4 terms M.
        atom_numbers (int): the number of atoms N.
        uint_crd_f (Tensor, uint32): [N, 3], the unsigned int coordinate value of each atom.
        LJ_type (Tensor, int32): [N,], the Lennard-Jones type of each atom.
        charge (Tensor, float32): [N,], the charge of each atom.
        boxlength_f (Tensor, float32): [3,], the length of molecular simulation box in 3 dimensions.
        a_14 (Tensor, int32): [M,], the first atom index of each dihedral 1,4 term.
        b_14 (Tensor, int32): [M,], the second atom index of each dihedral 1,4 term.
        lj_scale_factor (Tensor, float32): [M,], the scale factor for the
            Lennard-Jones part of force correction of each dihedral 1,4 term.
        LJ_type_A (Tensor, float32): [Q,], the A parameter in Lennard-Jones scheme of each atom pair type.
            Q is the number of atom pair.
        LJ_type_B (Tensor, float32): [Q,], the B parameter in Lennard-Jones shceme of each atom pair type.
            Q is the number of atom pair.

    Outputs:
        ene (Tensor, float32): [M,], the Lennard-Jones potential
          energy correction for each necessary dihedral 1,4 term.

    Supported Platforms:
        ``GPU``
    """
    r1_xyz = uint_crd_f[a_14] # [uint_x, uint_y, uint_z] (M,3)
    r2_xyz = uint_crd_f[b_14] # [uint_x, uint_y, uint_z] (M,3)
    dr_xyz = get_periodic_displacement(r2_xyz, r1_xyz, boxlength)

    dr2 = dr_xyz * dr_xyz
    dr_2 = 1. / mnp.sum(dr2, 1)
    dr_4 = dr_2 * dr_2
    dr_6 = dr_4 * dr_2
    dr_12 = dr_6 * dr_6 # (M,3)

    r1_lj_type = LJ_type[a_14] # (M,)
    r2_lj_type = LJ_type[b_14] # (M,)

    y = mnp.abs(r2_lj_type - r1_lj_type) # (M,)
    x = r2_lj_type + r1_lj_type # (M,)

    r2_lj_type = mnp.divide(x + y, 2, dtype=mnp.int32)
    x = mnp.divide(x - y, 2, dtype=mnp.int32)
    atom_pair_LJ_type = mnp.divide(r2_lj_type * (r2_lj_type + 1), 2, dtype=mnp.int32) + x # (M,)

    ene_lin = 0.08333333 * LJ_type_A[atom_pair_LJ_type] * dr_12 - \
              0.1666666 * LJ_type_B[atom_pair_LJ_type] * dr_6

    return ene_lin * lj_scale_factor

if __name__ == '__main__':
    data_root = "/home/wangrao/sponge_tests/mindspore/model_zoo/research/hpc/sponge"
    with open(os.path.join(data_root, "nb14_lj_energy.npy"), 'rb') as f:
        nb14_numbers = int(onp.load(f))
        atom_numbers = int(onp.load(f))
        uint_crd_f = Tensor(onp.load(f))
        LJ_type = Tensor(onp.load(f))
        charge = Tensor(onp.load(f))
        boxlength = Tensor(onp.load(f))
        a_14 = Tensor(onp.load(f))
        b_14 = Tensor(onp.load(f))
        lj_scale_factor = Tensor(onp.load(f))
        LJ_type_A = Tensor(onp.load(f))
        LJ_type_B = Tensor(onp.load(f))

    actual = nb14_lj_energy(nb14_numbers, atom_numbers,
                            uint_crd_f, LJ_type, charge, boxlength,
                            a_14, b_14, lj_scale_factor,
                            LJ_type_A, LJ_type_B)
    expect = ops.Dihedral14LJEnergy(nb14_numbers, atom_numbers)(
                                uint_crd_f, LJ_type, charge, boxlength,
                                a_14, b_14, lj_scale_factor,
                                LJ_type_A, LJ_type_B)

    onp.testing.assert_almost_equal(actual.asnumpy(), expect.asnumpy(), decimal=5)
