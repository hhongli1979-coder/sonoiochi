import numpy as onp

import mindspore.numpy as np
from mindspore import Tensor
import mindspore.ops as ops

from .common import get_neighbour_index, get_periodic_displacement

zero_tensor = Tensor(0).astype("float32")
atom_numbers = 1987
cutoff_square = 100.

def lj_energy(atom_numbers, cutoff_square, uint_crd, atom_LJ_type, charge, scaler,
              nl_atom_numbers, nl_atom_serial, LJ_A, LJ_B):
    """
    Calculate the Van der Waals interaction energy described by Lennard-Jones
    potential for each atom. Assume the number of atoms is N, and the number
    of Lennard-Jones types for all atoms is P, which means there will be
    Q = P*(P+1)/2 types of possible Lennard-Jones interactions for all kinds
    of atom pairs.


    .. math::

        dr = (x_a-x_b, y_a-y_b, z_a-z_b)

    .. math::
        E = A/|dr|^{12} - B/|dr|^{6}

    Agrs:
        atom_numbers(int): the number of atoms, N.
        cutoff_square(float): the square value of cutoff.
        uint_crd (Tensor, uint32): [N, 3], the unsigned int coordinate value of each atom.
        LJtype (Tensor, int32): [N,], the Lennard-Jones type of each atom.
        charge (Tensor, float32): [N,], the charge carried by each atom.
        scaler (Tensor, float32): [3,], the scale factor between real
          space coordinate and its unsigned int value.
        nl_numbers - (Tensor, int32): [N,], the each atom.
        nl_serial - (Tensor, int32): [N, 800], the neighbor list of each atom, the max number is 800.
        d_LJ_A (Tensor, float32): [Q,], the Lennard-Jones A coefficient of each kind of atom pair.
          Q is the number of atom pair.
        d_LJ_B (Tensor, float32): [Q,], the Lennard-Jones B coefficient of each kind of atom pair.
          Q is the number of atom pair.

    Outputs:
        d_LJ_energy_atom (Tensor, float32): [N,], the Lennard-Jones potential energy of each atom.
        d_LJ_energy_sum (float), the sum of Lennard-Jones potential energy of each atom.

    Supported Platforms:
        ``GPU``
    """
    # (N,3)[(N,800)] -> (N,800,3)
    nl_atom_serial_crd = uint_crd[nl_atom_serial]
    # (N,1)[(N,800)] -> N*800
    r2_LJ_type = atom_LJ_type[nl_atom_serial]
    # (N,3) -> (N,1,3)
    crd_expand = np.expand_dims(uint_crd, 1)
    # (N,1,3) - (N,800,3) -> (N,800,3)
    crd_d = get_periodic_displacement(nl_atom_serial_crd, crd_expand, scaler)
    crd_2 = crd_d ** 2
    # (N,800,3) -> (N,800)
    crd_2 = np.sum(crd_2, -1)
    nl_atom_mask = get_neighbour_index(atom_numbers, nl_atom_serial.shape[1])
    mask = np.logical_and((crd_2 < cutoff_square), (nl_atom_mask < np.expand_dims(nl_atom_numbers, -1)))
    dr_2 = 1. / crd_2
    dr_4 = np.power(dr_2, 2.)
    dr_6 = np.power(dr_2, 3.)
    r1_LJ_type = np.expand_dims(atom_LJ_type, -1)
    x = r2_LJ_type + r1_LJ_type
    y = np.absolute(r2_LJ_type - r1_LJ_type)
    r2_LJ_type = (x + y) // 2
    x = (x - y) // 2
    atom_pair_LJ_type = (r2_LJ_type * (r2_LJ_type + 1) // 2) + x
    # (N, 800)
    dr_2 = (0.083333333 * LJ_A[atom_pair_LJ_type] * dr_6 - 0.166666666 * LJ_B[atom_pair_LJ_type]) * dr_6
    ene_lin = np.where(mask, dr_2, zero_tensor)
    ene_lin = np.sum(ene_lin, -1)
    return ene_lin


# Test code
if __name__ == "__main__":
    import numpy as onp
    file_directory = "/home/wangrao/sponge/sponge_ckpt/"
    uint_crd = Tensor(onp.load(file_directory+"uint_crd.npy")).astype("uint32")
    atom_LJ_type = Tensor(onp.load(file_directory+"atom_LJ_type.npy")).astype("int32")
    charge = Tensor(onp.load(file_directory+"charge.npy")).astype("float32")
    scaler = Tensor(onp.load(file_directory+"uint_dr_to_dr_cof.npy")).astype("float32")
    nl_atom_numbers = Tensor(onp.load(file_directory+"nl_atom_numbers.npy")).astype("float32")
    nl_atom_serial = Tensor(onp.load(file_directory+"nl_atom_serial.npy")).astype("int32")
    LJ_A = Tensor(onp.load(file_directory+"LJ_A.npy")).astype("float32")
    LJ_B = Tensor(onp.load(file_directory+"LJ_B.npy")).astype("float32")

    lj_energy_cuda = ops.LJEnergy(atom_numbers, cutoff_square)
    res = lj_energy(atom_numbers, cutoff_square, uint_crd, atom_LJ_type, charge, scaler,
              nl_atom_numbers, nl_atom_serial, LJ_A, LJ_B)
    res_gt = lj_energy_cuda(uint_crd, atom_LJ_type, charge, scaler,
              nl_atom_numbers.astype("int32"), nl_atom_serial, LJ_A, LJ_B)

    assert (res - res_gt).asnumpy().sum() < 1e-3
