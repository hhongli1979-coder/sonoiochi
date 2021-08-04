import numpy as onp
import os

import mindspore.numpy as mnp
from mindspore import ops, Tensor
from .common import get_periodic_displacement

def nb14_cf_energy(nb14_numbers, atom_numbers, uint_crd, atom_LJ_type, charge,
                   boxlength_f, nb14_atom_a, nb14_atom_b, cf_scale_factor):
    """
    Calculate the Coulumb part of 1,4 dihedral energy correction for
    each necessary dihedral terms on the corresponding atoms.

    .. math::

        dr = (x_a-x_b, y_a-y_b, z_a-z_b)

    .. math::
        E = k*q_a*q_b/|dr|

    Args:
        nb14_numbers (int): the number of necessary dihedral 1,4 terms M.
        atom_numbers (int): the number of atoms N.
        uint_crd_f (Tensor, uint32): [N, 3], the unsigned int coordinate value of each atom.
        LJ_type (Tensor, int32): [N,], the Lennard-Jones type of each atom.
        charge (Tensor, float32): [N,], the charge of each atom.
        boxlength_f (Tensor, float32): [3,], the length of molecular simulation box in 3 dimensions.
        a_14 (Tensor, int32): [M,], the first atom index of each dihedral 1,4 term.
        b_14 (Tensor, int32): [M,], the second atom index of each dihedral 1,4 term.
        cf_scale_factor (Tensor, float) - [M,], the scale factor for the
            Coulomb part of force correction for each dihedral 1,4 terms.

    Outputs:
        ene (Tensor, float32): [M,], the accumulated potential energy of each atom.

    Supported Platforms:
        ``GPU``
    """
    r1_xyz = uint_crd[nb14_atom_a] # [uint_x, uint_y, uint_z] (M,3)
    r2_xyz = uint_crd[nb14_atom_b] # [uint_x, uint_y, uint_z] (M,3)
    dr_xyz = get_periodic_displacement(r2_xyz, r1_xyz, boxlength_f)
    r_1 = 1. / mnp.norm(dr_xyz, axis=-1)

    r1_charge = charge[nb14_atom_a]
    r2_charge = charge[nb14_atom_b]
    ene_lin = r1_charge * r2_charge * r_1

    return ene_lin * cf_scale_factor

if __name__ == '__main__':
    data_root = "/home/wangrao/sponge_tests/mindspore/model_zoo/research/hpc/sponge"
    with open(os.path.join(data_root, "nb14_cf_energy.npy"), 'rb') as f:
        nb14_numbers = int(onp.load(f))
        atom_numbers = int(onp.load(f))
        uint_crd = Tensor(onp.load(f))
        atom_LJ_type = Tensor(onp.load(f))
        charge = Tensor(onp.load(f))
        boxlength = Tensor(onp.load(f))
        nb14_atom_a = Tensor(onp.load(f))
        nb14_atom_b = Tensor(onp.load(f))
        cf_scale_factor = Tensor(onp.load(f))

    actual = nb14_cf_energy(nb14_numbers, atom_numbers,
                            uint_crd, atom_LJ_type, charge, boxlength,
                            nb14_atom_a, nb14_atom_b, cf_scale_factor)
    expect = ops.Dihedral14CFEnergy(nb14_numbers, atom_numbers)(
                                uint_crd, atom_LJ_type, charge, boxlength,
                                nb14_atom_a, nb14_atom_b, cf_scale_factor)

    onp.testing.assert_almost_equal(actual.asnumpy(), expect.asnumpy(), decimal=5)
