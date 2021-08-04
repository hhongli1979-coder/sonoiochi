import numpy as onp
from mindspore import numpy as np
from mindspore import Tensor, ops

from .common import get_atom_list_tensor, get_periodic_displacement

def angle_force_with_atom_energy(angle_numbers, uint_crd_f, scalar_f, atom_a, atom_b, atom_c, angle_k, angle_theta0):
    """
    Calculate angle force and potential energy together. Assume the number of angles is M and the
    number of atoms is N.

    The calculation formula is the same as operator AngleForce() and AngleEnergy().

    Args:
        angle_numbers (int): the number of angles M.
        uint_crd_f (Tensor, uint32): [N, 3], the unsigned int coordinate value of each atom.
        scalar_f (Tensor, float32): [3,], the 3-D scale factor between
            the real space float coordinates and the unsigned int coordinates.
        atom_a (Tensor, int32): [M,], the 1st atom index of each angle.
        atom_b (Tensor, int32): [M,], the 2nd and the central atom index of each angle.
        atom_c (Tensor, int32): [M,], the 3rd atom index of each angle.
        angle_k (Tensor, float32): [M,], the force constant for each angle.
        angle_theta0 (Tensor, float32): [M,], the equilibrium position value for each angle.

    Outputs:
        frc_f (Tensor, float32): [N, 3], same as operator AngleForce().
        ene (Tensor, float) - [N,], same as operator AngleAtomEnergy().

    Supported Platforms:
        ``GPU``
    """
    atom_numbers = uint_crd_f.shape[0]
    k2 = angle_k
    frc = np.zeros((atom_numbers, 3))
    atom_energy = np.zeros(atom_numbers)

    drij = get_periodic_displacement(uint_crd_f[atom_a], uint_crd_f[atom_b], scalar_f)
    drkj = get_periodic_displacement(uint_crd_f[atom_c], uint_crd_f[atom_b], scalar_f)

    rij_2 = 1. / np.sum(drij ** 2, -1)
    rkj_2 = 1. / np.sum(drkj ** 2, -1)
    rij_1_rkj_1 = np.sqrt(rij_2 * rkj_2)

    costheta = np.sum(drij * drkj, -1) * rij_1_rkj_1
    costheta = np.clip(costheta, -0.999999, 0.999999)
    theta = np.arccos(costheta)

    dtheta = theta - angle_theta0
    angle_k = -2 * angle_k * dtheta / np.sin(theta)

    common_factor_cross = np.expand_dims(angle_k * rij_1_rkj_1, -1)
    common_factor_self = angle_k * costheta

    fi = np.expand_dims(common_factor_self * rij_2, -1) * drij - common_factor_cross * drkj
    fk = np.expand_dims(common_factor_self * rkj_2, -1) * drkj - common_factor_cross * drij

    frc = ops.tensor_scatter_add(frc, np.expand_dims(atom_a, -1), fi)
    frc = ops.tensor_scatter_add(frc, np.expand_dims(atom_c, -1), fk)
    frc = ops.tensor_scatter_add(frc, np.expand_dims(atom_b, -1), -fi - fk)

    atom_energy_val = k2 * dtheta * dtheta
    atom_energy = ops.tensor_scatter_add(atom_energy, np.expand_dims(atom_a, -1), atom_energy_val)

    return frc, atom_energy


if __name__ == '__main__':
    with open('/home/huangmengxi/model_zoo/research/hpc/sponge/' +
              'angle_force_with_atom_energy_params.npy', 'rb') as f:
        angle_numbers = onp.load(f).tolist()
        uint_crd_f = Tensor(onp.load(f))
        scalar_f = Tensor(onp.load(f))
        atom_a = Tensor(onp.load(f))
        atom_b = Tensor(onp.load(f))
        atom_c = Tensor(onp.load(f))
        angle_k = Tensor(onp.load(f))
        angle_theta0 = Tensor(onp.load(f))

    actual_force, actual_energy = angle_force_with_atom_energy(
        angle_numbers, uint_crd_f, scalar_f, atom_a, atom_b, atom_c, angle_k, angle_theta0)
    expected_force, expected_energy = ops.AngleForceWithAtomEnergy(angle_numbers)(
        uint_crd_f, scalar_f, atom_a, atom_b, atom_c, angle_k, angle_theta0)
    assert (onp.absolute((actual_force - expected_force).asnumpy()) < 1e-3).all()
    assert (onp.absolute((actual_energy - expected_energy).asnumpy()) < 1e-3).all()
