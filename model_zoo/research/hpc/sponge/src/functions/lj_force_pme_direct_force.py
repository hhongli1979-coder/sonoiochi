import numpy as onp
from mindspore import numpy as np
from mindspore import Tensor, ops

from .common import get_neighbour_index, get_periodic_displacement, get_zero_tensor

TWO_DIVIDED_BY_SQRT_PI = 1.1283791670218446
MAX_NUMBER_OF_NEIGHBOR = 800

def lj_force_pme_direct_force(atom_numbers, cutoff, pme_beta, uint_crd, LJtype, charge,
                              scalar, nl_numbers, nl_serial, d_LJ_A, d_LJ_B):
    """
    Calculate the Lennard-Jones force and PME direct force together.

    The calculation formula of Lennard-Jones part is the same as operator
    LJForce(), and the PME direct part is within PME method.

    Agrs:
        atom_numbers(int): the number of atoms, N.
        cutoff_square(float): the square value of cutoff.
        pme_beta(float): PME beta parameter, same as operator PMEReciprocalForce().
        uint_crd (Tensor, uint32): [N, 3], the unsigned int coordinate value of each atom.
        LJtype (Tensor, int32): [N,], the Lennard-Jones type of each atom.
        charge (Tensor, float32): [N,], the charge carried by each atom.
        scaler (Tensor, float32): [3,], the scale factor between real
          space coordinate and its unsigned int value.
        nl_numbers** - (Tensor, int32): [N,], the each atom.
        nl_serial** - (Tensor, int32): [N, 800], the neighbor list of each atom, the max number is 800.
        d_LJ_A (Tensor, float32): [Q,], the Lennard-Jones A coefficient of each kind of atom pair.
          Q is the number of atom pair.
        d_LJ_B (Tensor, float32): [Q,], the Lennard-Jones B coefficient of each kind of atom pair.
          Q is the number of atom pair.

    Outputs:
        frc (Tensor, float32), [N, 3], the force felt by each atom.

    Supported Platforms:
        ``GPU``
    """
    N = uint_crd.shape[0]
    frc = get_zero_tensor((N, 3), np.float32)
    r1 = np.tile(np.expand_dims(uint_crd, 1), (1, MAX_NUMBER_OF_NEIGHBOR, 1))
    r2 = uint_crd[nl_serial]

    dr = get_periodic_displacement(r2, r1, scalar)
    dr_abs = np.norm(dr, axis=-1)
    nl_atom_mask = get_neighbour_index(atom_numbers, nl_serial.shape[1])
    mask = np.logical_and((dr_abs < cutoff), (nl_atom_mask < np.expand_dims(nl_numbers, -1)))

    dr_1 = 1. / dr_abs
    dr_2 = dr_1 * dr_1
    dr_4 = dr_2 * dr_2
    dr_8 = dr_4 * dr_4
    dr_6 = dr_4 * dr_2

    r1_LJ_type = np.expand_dims(LJtype, -1)
    r2_LJ_type = LJtype[nl_serial]
    x = r2_LJ_type + r1_LJ_type
    y = np.absolute(r2_LJ_type - r1_LJ_type)
    r2_LJ_type = (x + y) // 2
    x = (x - y) // 2
    atom_pair_LJ_type = (r2_LJ_type * (r2_LJ_type + 1) // 2) + x

    frc_abs = (-d_LJ_A[atom_pair_LJ_type] * dr_6 + d_LJ_B[atom_pair_LJ_type]) * dr_8
    beta_dr = pme_beta * dr_abs
    frc_cf_abs = beta_dr * TWO_DIVIDED_BY_SQRT_PI * np.exp(-beta_dr * beta_dr) + ops.Erfc()(beta_dr)
    frc_cf_abs *= dr_2 * dr_1

    charge1 = np.tile(np.expand_dims(charge, -1), MAX_NUMBER_OF_NEIGHBOR)
    charge2 = charge[nl_serial]
    frc_cf_abs *= charge1 * charge2

    frc_abs -= frc_cf_abs
    frc_lin = np.expand_dims(frc_abs, -1) * dr
    # apply cutoff mask
    frc_lin = np.where(np.expand_dims(mask, -1), frc_lin, 0)
    frc_record = np.sum(frc_lin, -2)

    frc = ops.tensor_scatter_add(frc, np.expand_dims(nl_serial, -1), -frc_lin)
    frc += frc_record
    return frc


if __name__ == '__main__':
    with open('/home/yanglinfeng/tmp_jh/mindspore/model_zoo/research/hpc/sponge/' +
              'lj_force_with_pme_direct_force_params.npy', 'rb') as f:
        atom_numbers = onp.load(f).tolist()
        cutoff = onp.load(f).tolist()
        pme_beta = onp.load(f).tolist()
        uint_crd = Tensor(onp.load(f))
        LJtype = Tensor(onp.load(f))
        charge = Tensor(onp.load(f))
        scalar = Tensor(onp.load(f))
        nl_numbers = Tensor(onp.load(f))
        nl_serial = Tensor(onp.load(f))
        d_LJ_A = Tensor(onp.load(f))
        d_LJ_B = Tensor(onp.load(f))

    actual = lj_force_pme_direct_force(atom_numbers, cutoff, pme_beta, uint_crd, LJtype,
                                             charge, scalar, nl_numbers, nl_serial, d_LJ_A, d_LJ_B)
    expected = ops.LJForceWithPMEDirectForce(atom_numbers, cutoff, pme_beta)(
        uint_crd, LJtype, charge, scalar, nl_numbers, nl_serial, d_LJ_A, d_LJ_B)
    assert (onp.absolute((actual - expected).asnumpy()) < 1e-3).all()
