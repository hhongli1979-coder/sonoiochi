import numpy as onp

import mindspore.numpy as np
from mindspore import Tensor
import mindspore.ops as ops

from .common import get_full_tensor

standard_normal = ops.StandardNormal()
def md_iteration_leap_frog_liujian(atom_numbers, half_dt, dt, exp_gamma, inverse_mass,
                                   sqrt_mass_inverse, velocity, crd, frc, acc):
    """
    One step of classical leap frog algorithm to solve the finite difference
    Hamiltonian equations of motion for certain system, using Langevin dynamics
    with Liu's thermostat scheme. Assume the number of atoms is N and the target
    control temperature is T.

    Detailed iteration formula can be found in this paper: A unified thermostat
    scheme for efficient configurational sampling for classical/quantum canonical
    ensembles via molecular dynamics. DOI: 10.1063/1.4991621.

    Args:
        atom_numbers (int): the number of atoms N.
        dt (float): time step for finite difference.
        half_dt (float): half of time step for finite difference.
        exp_gamma (float): parameter in Liu's dynamic, equals
        exp (-gamma_ln * dt), where gamma_ln is the firction factor in Langvin
            dynamics.
        inverse_mass (Tensor, float32): [N,], the inverse value of
            mass of each atom.
        sqrt_mass_inverse (Tensor, float32): [N,], the inverse square root value
            of effect mass in Liu's dynamics of each atom.
        vel (Tensor, float32): [N, 3], the velocity of each atom.
        crd (Tensor, float32): [N, 3], the coordinate of each atom.
        frc (Tensor, float32): [N, 3], the force felt by each atom.
        acc (Tensor, float32): [N, 3], the acceleration of each atom.

    Outputs:
        velocity (float)
        updated_crd (float)
        acc (float)

    Supported Platforms:
        ``GPU``
    """
    acc = np.tile(np.expand_dims(inverse_mass, 1), (1, 3)) * frc
    velocity = velocity + get_full_tensor((atom_numbers, 3), dt) * acc
    updated_crd = crd + get_full_tensor((atom_numbers, 3), half_dt) * velocity
    velocity = exp_gamma * velocity + np.expand_dims(sqrt_mass_inverse, 1) * standard_normal((atom_numbers, 3))
    # velocity = get_full_tensor((atom_numbers, 3), exp_gamma) * velocity + np.tile(np.expand_dims(sqrt_mass_inverse, 1), (1, 3))
    updated_crd = updated_crd + half_dt * velocity
    return velocity, updated_crd, acc


# Test code
if __name__ == "__main__":
    import numpy as onp
    file_directory = "/home/wangrao/sponge/sponge_ckpt/"
    atom_numbers = 1987
    half_dt = 0.0102275
    dt = 0.020455
    exp_gamma = 0.9990005
    inverse_mass = Tensor(onp.load(file_directory+"inverse_mass.npy")).astype("float32")
    sqrt_mass_inverse = Tensor(onp.load(file_directory+"sqrt_mass_inverse.npy")).astype("float32")
    velocity = Tensor(onp.load(file_directory+"velocity.npy")).astype("float32")
    crd = Tensor(onp.load(file_directory+"crd.npy")).astype("float32")
    frc = Tensor(onp.load(file_directory+"frc.npy")).astype("float32")
    acc = Tensor(onp.load(file_directory+"acc.npy")).astype("float32")
    rand_state = Tensor(onp.load(file_directory+"rand_state.npy")).astype("float32")
    rand_frc = Tensor(onp.load(file_directory+"random_frc.npy")).astype("float32")

    md_iteration_leap_frog_liujian_cuda = ops.MDIterationLeapFrogLiujian(atom_numbers, half_dt, dt, exp_gamma)
    res = md_iteration_leap_frog_liujian(atom_numbers, half_dt, dt, exp_gamma, inverse_mass,
                                         sqrt_mass_inverse, velocity, crd, frc, acc)
    res_gt = md_iteration_leap_frog_liujian_cuda(inverse_mass, sqrt_mass_inverse, velocity,
                                                 crd, frc, acc, rand_state, rand_frc)
    assert onp.allclose(res.asnumpy(), res_gt.asnumpy(), 1e-3, 1)
