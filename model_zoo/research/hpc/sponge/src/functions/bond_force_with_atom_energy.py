import numpy as onp
from mindspore import numpy as np
from mindspore import Tensor, ops

from .common import get_atom_list_tensor, get_periodic_displacement

def bond_force_with_atom_energy(atom_numbers, bond_numbers, uint_crd_f, scalar_f, atom_a, atom_b, bond_k, bond_r0):
    """
    Calculate bond force and harmonic potential energy together.

    The calculation formula is the same as operator BondForce() and BondEnergy().

    Args:
        atom_numbers (int): the number of atoms N.
        bond_numbers (int): the number of harmonic bonds M.
        uint_crd_f (Tensor, uint32 ) - [N, 3], the unsigned int coordinate value of each atom.
        scalar_f (Tensor, float32): [3,], the 3-D scale factor (x, y, z),
            between the real space float coordinates and the unsigned int coordinates.
        atom_a (Tensor, int32): [M,], the first atom index of each bond.
        atom_b (Tensor, int32): [M,], the second atom index of each bond.
        bond_k (Tensor, float32): [M,], the force constant of each bond.
        bond_r0 (Tensor, float32): [M,], the equlibrium length of each bond.

    Outputs:
        frc_f (Tensor, float32): [N, 3], same as operator BondForce().
        atom_e (Tensor, float32): [N,], same as atom_ene in operator BondAtomEnergy().

    Supported Platforms:
        ``GPU``
    """
    frc = np.zeros(uint_crd_f.shape, np.float32)
    atom_energy = np.zeros(atom_numbers)

    dr = get_periodic_displacement(uint_crd_f[atom_a], uint_crd_f[atom_b], scalar_f)
    abs_r = np.norm(dr, axis=-1)
    r_1 = 1. / abs_r
    tempf = abs_r - bond_r0
    f = 2 * np.expand_dims(tempf * r_1 * bond_k, -1) * dr

    frc = ops.tensor_scatter_add(frc, np.expand_dims(atom_a, -1), -f)
    frc = ops.tensor_scatter_add(frc, np.expand_dims(atom_b, -1), f)

    atom_energy_val = bond_k * tempf * tempf
    atom_energy = ops.tensor_scatter_add(atom_energy, np.expand_dims(atom_a, -1), atom_energy_val)

    return frc, atom_energy


if __name__ == '__main__':
    with open('/home/huangmengxi/model_zoo/research/hpc/sponge/' +
              'bond_force_with_atom_energy_params.npy', 'rb') as f:
        atom_numbers = onp.load(f).tolist()
        bond_numbers = onp.load(f).tolist()
        uint_crd_f = Tensor(onp.load(f))
        scalar_f = Tensor(onp.load(f))
        atom_a = Tensor(onp.load(f))
        atom_b = Tensor(onp.load(f))
        bond_k = Tensor(onp.load(f))
        bond_r0 = Tensor(onp.load(f))

    actual_force, actual_energy = bond_force_with_atom_energy(
        atom_numbers, bond_numbers, uint_crd_f, scalar_f, atom_a, atom_b, bond_k, bond_r0)
    expected_force, expected_energy = ops.BondForceWithAtomEnergy(bond_numbers, atom_numbers)(
        uint_crd_f, scalar_f, atom_a, atom_b, bond_k, bond_r0)
    assert (onp.absolute((actual_force - expected_force).asnumpy()) < 1e-3).all()
    assert (onp.absolute((actual_energy - expected_energy).asnumpy()) < 1e-3).all()
