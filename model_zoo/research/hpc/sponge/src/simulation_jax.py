# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
'''Simulation with jax'''
import math

import mindspore.ops as ops
import jax
import jax.numpy as np
from jax import jit
from .angle import Angle
from .bond import Bond
from .dihedral import Dihedral
from .langevin_liujian_md import Langevin_Liujian
from .lennard_jones import Lennard_Jones_Information
from .md_information import md_information
from .nb14 import NON_BOND_14
from .neighbor_list import neighbor_list
from .particle_mesh_ewald import Particle_Mesh_Ewald


PERIODIC_FACTOR_INVERSE = 2.32830643e-10
PI = 3.1415926535
cutoff = 10.0
CONSTANT_kB = np.array(0.00198716, np.float64)
PME_Ma = np.array([1.0 / 6.0, -0.5, 0.5, -1.0 / 6.0])
PME_Mb = np.array([0, 0.5, -1, 0.5])
PME_Mc = np.array([0, 0.5, 0, -0.5])
PME_Md = np.array([0, 1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0])
MAXINT = 1073741824
PME_dMa = np.array([0.5, -1.5, 1.5, -0.5], np.float32)
PME_dMb = np.array([0, 1, -2, 1], np.float32)
PME_dMc = np.array([0, 0.5, 0, -0.5], np.float32)
zero_tensor = np.array(0, np.float32)
atom_numbers = 1987
cutoff_square = 100.
TWO_DIVIDED_BY_SQRT_PI = 1.1283791670218446
MAX_NUMBER_OF_NEIGHBOR = 800
sqrt_pi = 2 / math.sqrt(3.141592654)
uint32_two = np.array(2, dtype=np.uint32)
step = np.array(1, np.int32)


def expc(real, imag):
    t = math.exp(real)
    res_real = math.cos(imag) * t
    res_imag = math.sin(imag) * t
    return res_real, res_imag


def get_zero_tensor(shape, dtype=np.float32):
    return np.zeros(shape, dtype)


def get_full_tensor(shape, fill_value, dtype=np.float32):
    return np.full(shape, fill_value, dtype)


def get_atom_list_tensor(atom_numbers):
    return np.arange(atom_numbers).reshape(-1, 1)


def get_neighbour_index(atom_numbers, neighbour_list_size):
    return np.tile(np.arange(neighbour_list_size), (atom_numbers, 1))


def get_range_tensor(stop):
    return np.arange(stop)


neighbour_index = get_neighbour_index(1987, 800)


def get_periodic_displacement(x, y, scaler):
    int_dr = x - y
    int_dr = int_dr.astype('int32')
    return int_dr * scaler


def get_excluded_index(atom_numbers, excluded_list_size):
    return np.tile(np.arange(excluded_list_size), (atom_numbers, 1)).astype("int32")


def scatter_add(f, base, updates):
    _, grad = jax.vjp(f, base)
    (out,) = grad(updates)
    return base + out


def Scale_List(element_numbers, tensor, scaler):
    """Scale values in `tensor`."""
    if tensor.ndim > 0 and len(tensor) > element_numbers:
        tensor = tensor[:element_numbers]
    return tensor * scaler


def cuCdiv(real1, imag1, real2, imag2):
    """
    Compute the quotient of the given complex numbers.
    Assuming that `x` is the complex number composed of
    the real part `real1` and imaginary part `imag1`,
    while `y` consists of `real2` and `imag2`,
    the result is computed by the equation `x / y`.
    """
    divisor = real2 * real2 + imag2 * imag2
    res_real = (real1 * real2 + imag1 * imag2) / divisor
    res_imag = (imag1 * real2 - real1 * imag2) / divisor
    return res_real, res_imag


def PME_Atom_Near(uint_crd, PME_atom_near, PME_Nin, periodic_factor_inverse_x,
                  periodic_factor_inverse_y, periodic_factor_inverse_z, atom_numbers,
                  fftx, ffty, fftz, PME_kxyz, PME_uxyz):
    # N = atom_numbers
    # PME_frxyz (N, 3)
    # PME_uxyz (N, 3) uint_vector
    # PME_atom_near (N, 64)
    # uint_crd (N, 3) uint32
    periodic_factor_inverse_xyz = np.asarray(
        (periodic_factor_inverse_x, periodic_factor_inverse_y, periodic_factor_inverse_z))
    # (N, 3)
    tempf = uint_crd.astype('float32') * periodic_factor_inverse_xyz
    tempu = tempf.astype('int32')
    tempu = ops.depend(tempu, tempu)
    PME_frxyz = tempf - tempu

    cond = np.not_equal(PME_uxyz.astype(np.int32), tempu).any(axis=1, keepdims=True)
    PME_uxyz = np.where(cond, tempu, PME_uxyz)

    # (N, 1, 3)
    tempu = tempu.reshape(atom_numbers, 1, 3)
    kxyz = tempu - PME_kxyz.astype(np.int32)
    kxyz_plus = kxyz + np.array([fftx, ffty, fftz])
    kxyz = np.where(kxyz < 0, kxyz_plus, kxyz)

    kxyz  = kxyz * np.asarray((PME_Nin, fftz, 1), np.int32).reshape(1, 1, 3)
    temp_near = np.sum(kxyz.astype(np.float32), -1).astype(np.int32)
    PME_atom_near = np.where(cond, temp_near, PME_atom_near)

    return PME_frxyz, PME_uxyz, PME_atom_near


def PME_Q_Spread(PME_atom_near, charge, PME_frxyz, PME_Q, PME_kxyz, atom_numbers):
    # N = atom_numbers
    # PME_atom_near (N, 64)
    # PME_frxyz (N, 3)
    # PME_Q (PME_NALL,) PME_NALL = fftx * ffty * fftz
    # PME_kxyz (64, 3)
    # charge (N,)

    PME_kxyz = PME_kxyz.astype(np.int32)
    pme_ma = PME_Ma[PME_kxyz]
    pme_mb = PME_Mb[PME_kxyz]
    pme_mc = PME_Mc[PME_kxyz]
    pme_md = PME_Md[PME_kxyz]

    tempf = PME_frxyz.reshape(atom_numbers, 1, 3) # (N, 1, 3)
    tempf2 = tempf * tempf # (N, 1, 3)
    temp_charge = charge.reshape(atom_numbers, 1) # (N, 1)

    tempf = pme_ma * tempf * tempf2 + pme_mb * tempf2 + pme_mc * tempf + pme_md # (N, 64, 3)

    tempQ = temp_charge * tempf[..., 0] * tempf[..., 1] * tempf[..., 2] # (N, 64)
    index = PME_atom_near.ravel() # (N * 64,)
    tempQ = tempQ.ravel() # (N * 64,)
    PME_Q = scatter_add(lambda a: a[index], PME_Q, tempQ)
    # PME_Q = ops.tensor_scatter_add(PME_Q, np.expand_dims(index, -1), tempQ)
    return PME_Q


def PME_Direct_Energy(atom_numbers, nl_numbers, nl_serial, uint_crd, boxlength, charge, beta, cutoff_square):
    r2 = uint_crd[nl_serial]

    dr_xyz = get_periodic_displacement(r2, np.expand_dims(uint_crd, 1), boxlength)
    dr2 = np.sum(dr_xyz * dr_xyz, -1)

    dr_abs = np.sqrt(dr2)
    charge_i = charge.reshape(-1, 1)
    charge_j = charge[nl_serial]

    ene_temp = charge_i * charge_j * jax.scipy.special.erf(beta * dr_abs)
    where_zeros = dr_abs == 0.
    # dr_abs = jax.ops.index_update(dr_abs, where_zeros, 1.)
    dr_abs = dr_abs + where_zeros.astype(dr_abs.dtype)
    ene_temp = ene_temp / dr_abs

    idx = get_neighbour_index(atom_numbers, nl_serial.shape[1])
    mask = np.logical_and(dr2 < cutoff_square, idx < np.expand_dims(nl_numbers, -1))

    ene_lin = np.sum(ene_temp * mask)
    return ene_lin


def get_pme_kxyz():
    k = np.arange(4)
    x = np.repeat(k, 16).reshape(64, 1)
    y = np.tile(np.repeat(k, 4), (4, 1)).reshape(64, 1)
    z = np.tile(k, (16, 1)).reshape(64, 1)
    pme_kxyz = np.column_stack((x, y, z)).astype('uint32')
    return pme_kxyz

PME_KXYZ = get_pme_kxyz()


def M_(u, n):
    if n == 2:
        if u > 2 or u < 0:
            return 0
        return 1 - abs(u - 1)
    return u / (n - 1) * M_(u, n - 1) + (n - u) / (n - 1) * M_(u - 1, n - 1)


def getb(k, nfft, b_order):
    tempc2_real = 0.
    tempc2_imag = 0.
    tempc_real = 0.
    tempc_imag = 2 * (b_order - 1) * PI * k / nfft
    res_real, res_imag = expc(tempc_real, tempc_imag)
    for kk in range(b_order - 1):
        tempc_real = 0
        tempc_imag = 2 * PI * k / nfft * kk
        tempc_real, tempc_imag = expc(tempc_real, tempc_imag)
        tempf = M_(kk + 1, b_order)
        tempc2_real += tempf * tempc_real
        tempc2_imag += tempf * tempc_imag
    res_real, res_imag = cuCdiv(res_real, res_imag, tempc2_real, tempc2_imag)
    return res_real * res_real + res_imag * res_imag


def get_pme_bc(fftx, ffty, fftz, box, beta):
    # box (3,)
    z_range = fftz

    B1 = list(map(lambda i: getb(i, fftx, 4), range(fftx)))
    B2 = list(map(lambda i: getb(i, ffty, 4), range(ffty)))
    B3 = list(map(lambda i: getb(i, fftz, 4), range(z_range)))

    mprefactor = PI * PI / -beta / beta
    volume = box[0] * box[1] * box[2]

    kxend = int(fftx / 2)
    kxrp_l = np.arange(kxend + 1)
    kxrp_r = np.arange(fftx - kxend -1, 0, -1)
    # (fftx, 1, 1)
    kxrp = np.hstack((kxrp_l, kxrp_r)).reshape(-1, 1, 1) / box[0]

    kyend = int(ffty / 2)
    kyrp_l = np.arange(kyend + 1)
    kyrp_r = np.arange(ffty - kyend -1, 0, -1)
    # (1, ffty, 1)
    kyrp = np.hstack((kyrp_l, kyrp_r)).reshape(1, -1, 1) / box[1]

    # (1, 1, fftz / 2 + 1)
    kzrp = np.arange(z_range).reshape(1, 1, -1) / box[2]

    # (fftx, ffty, fftz / 2 + 1)
    msq = kxrp * kxrp + kyrp * kyrp + kzrp * kzrp
    B1 = np.broadcast_to(np.array(B1).reshape(-1, 1, 1), msq.shape).ravel()
    B2 = np.broadcast_to(np.array(B2).reshape(1, -1, 1), msq.shape).ravel()
    B3 = np.broadcast_to(np.array(B3).reshape(1, 1, -1), msq.shape).ravel()
    msq = msq.ravel()

    PME_BC = np.zeros_like(msq)
    msq = msq[1:]
    PME_BC = jax.ops.index_update(PME_BC, jax.ops.index[1:], 1.0 / PI / msq * np.exp(mprefactor * msq) / volume)
    PME_BC = PME_BC * B1 * B2 * B3

    return PME_BC


def PME_Energy_Reciprocal(real, imag, BC):
    return np.sum((real * real + imag * imag) * BC)


def PME_Energy_Product(tensor1, tensor2):
    return np.sum(tensor1 * tensor2)


def PME_Excluded_Energy_Correction(atom_numbers, uint_crd, scaler, charge, pme_beta,sqrt_pi, excluded_list_start,
                                   excluded_list, excluded_atom_numbers):
    # excluded_list_start (N,)
    # excluded_list (E,)
    # excluded_atom_numbers (N,)
    # charge (N,)
    # uint_crd (N, 3)
    start = excluded_list_start # (N,)
    end = start + excluded_atom_numbers # (N,)
    index = get_excluded_index(atom_numbers, excluded_list.size)
    # (N, N)
    mask = np.logical_and(index >= start.reshape(-1, 1), index < end.reshape(-1, 1)).astype('int32')

    excluded_crd = uint_crd[excluded_list]

    # (N, 3) -> (N, 1, 3)
    r1 = np.expand_dims(uint_crd, 1)
    # (E, 3) -> (1, E, 3)
    r2 = np.expand_dims(excluded_crd, 0)

    # (N, E, 3)
    dr_xyz = get_periodic_displacement(r2, r1, scaler)
    # (N, E)
    dr2 = np.sum(dr_xyz * dr_xyz, -1)
    dr_abs = np.sqrt(dr2)
    beta_dr = pme_beta * dr_abs

    # (N,) -> (N, 1)
    charge_i = charge.reshape(-1, 1)
    # (1, E)
    charge_j = charge[excluded_list]

    # (N, E)
    ene_lin = charge_i * charge_j * jax.scipy.special.erf(beta_dr)
    where_zeros = dr_abs == 0.
    # dr_abs = jax.ops.index_update(dr_abs, where_zeros, 1.)
    dr_abs = dr_abs + where_zeros.astype(dr_abs.dtype)
    ene_lin = ene_lin / dr_abs * mask

    return 0. - np.sum(ene_lin * mask)

key = jax.random.PRNGKey(1)

# @jit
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
    nl_atom_mask = neighbour_index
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


# @jit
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
    velocity = velocity + dt * acc
    updated_crd = crd + half_dt * velocity
    #velocity = exp_gamma * velocity + np.expand_dims(sqrt_mass_inverse, 1) * standard_normal((atom_numbers, 3))
    # TODO: revert back to random force use standard_normal
    velocity = exp_gamma * velocity + \
               np.tile(np.expand_dims(sqrt_mass_inverse, 1), (1, 3)) * \
               jax.random.normal(key, (atom_numbers, 3), dtype="float32")
    updated_crd = updated_crd + half_dt * velocity
    return velocity, updated_crd, acc


# @jit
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


# @jit
def pme_excluded_force(atom_numbers, excluded_numbers, beta, uint_crd, scaler, charge,
                       excluded_list_start, excluded_list, excluded_atom_numbers):
    """
    Calculate the excluded part of long-range Coulumb force using
    PME(Particle Meshed Ewald) method. Assume the number of atoms is
    N, and the length of excluded list is E.

    Args:
        atom_numbers (int): the number of atoms, N.
        excluded_numbers (int): the length of excluded list, E.
        beta (float): the PME beta parameter, determined by the
          non-bond cutoff value and simulation precision tolerance.
        uint_crd (Tensor, uint32): [N, 3], the unsigned int coordinates value of each atom.
        scaler (Tensor, float32): [3,], the scale factor between real space
          coordinates and its unsigned int value.
        charge (Tensor, float32): [N,], the charge carried by each atom.
        excluded_list_start (Tensor, int32): [N,], the start excluded index
          in excluded list for each atom.
        excluded_list (Tensor, int32): [E,], the contiguous join of excluded
          list of each atom. E is the number of excluded atoms.
        excluded_atom_numbers (Tensor, int32): [N,], the number of atom excluded
          in excluded list for each atom.

    Outputs:
        force (Tensor, float32): [N, 3], the force felt by each atom.

    Supported Platforms:
        ``GPU``
    """
    excluded_list_end = excluded_list_start + excluded_atom_numbers
    # (N,) -> (N, 1)
    excluded_list_start = np.expand_dims(excluded_list_start, -1)
    excluded_list_end = np.expand_dims(excluded_list_end, -1)
    index = get_excluded_index(atom_numbers, excluded_list.size)
    # (N, E)
    mask = np.logical_and(index >= excluded_list_start, index < excluded_list_end)
    # (N, 3) -> (E, 3)
    excluded_crd = uint_crd[excluded_list]
    # (1, E, 3) - (N, 1, 3) -> (N, E, 3)
    crd_d = get_periodic_displacement(np.expand_dims(excluded_crd, 0), np.expand_dims(uint_crd, 1), scaler)
    crd_2 = crd_d ** 2
    # (N, E, 3) -> (N, E)
    crd_sum = np.sum(crd_2, -1)
    crd_abs = np.sqrt(crd_sum)
    crd_beta = crd_abs * beta
    frc_abs = crd_beta * sqrt_pi * np.exp(-crd_beta ** 2) + jax.scipy.special.erfc(crd_beta)
    frc_abs = (frc_abs - 1.) / crd_sum / crd_abs
    frc_abs = np.where(mask, frc_abs, zero_tensor)
    # (N,) -> (E,)
    excluded_charge = charge[excluded_list]
    # (N, 1) * (1, E) -> (N, E)
    charge_mul = np.expand_dims(charge, 1) * np.expand_dims(excluded_charge, 0)
    frc_abs = -charge_mul * frc_abs
    # (N, E, 1) * (N, E, 3) -> (N, E, 3)
    frc_lin = np.expand_dims(frc_abs, 2) * crd_d
    # (N, E, 3) -> (N, 3)
    frc_outer = np.sum(frc_lin, axis=1)
    # (N, E, 3) -> (E, 3)
    frc_inner = -np.sum(frc_lin, axis=0)
    res = scatter_add(lambda a: a[excluded_list], frc_outer, frc_inner)
    return res


# @jit
def dihedral_14_ljcf_force_with_atom_energy(atom_numbers, uint_crd, LJ_type, charge, boxlength, a_14, b_14,
                                            lj_scale_factor, cf_scale_factor, LJ_type_A, LJ_type_B):
    """
    Calculate the Lennard-Jones and Coulumb energy correction and force correction
    for each necessary dihedral 1,4 terms together and add them to the total force
    and potential energy for each atom.

    The calculation formula of force correction is the same as operator
    :class:`Dihedral14LJForceWithDirectCF`, and the energy correction part is the same
    as operator :class:`Dihedral14LJEnergy` and :class:`Dihedral14CFEnergy`.

    Args:
        nb14_numbers (int): the number of necessary dihedral 1,4 terms M.
        atom_numbers (int): the number of atoms N.
        uint_crd (Tensor, uint32): [N, 3], the unsigned int coordinate value of each atom.
        LJ_type (Tensor, int32): [N,], the Lennard-Jones type of each atom.
        charge (Tensor, float32): [N,], the charge of each atom.
        boxlength (Tensor, float32): [3,], the length of molecular simulation box in 3 dimensions.
        a_14 (Tensor, int32): [M,], the first atom index of each dihedral 1,4 term.
        b_14 (Tensor, int32): [M,], the second atom index of each dihedral 1,4 term.
        lj_scale_factor (Tensor, float32): [M,], the scale factor for the
          Lennard-Jones part of force correction of each dihedral 1,4 term.
        cf_scale_factor (Tensor,float) - [M,], the scale factor for the
          Coulomb part of force correction for each dihedral 1,4 terms.
        LJ_type_A (Tensor, float32): [Q,], the A parameter in Lennard-Jones scheme of each atom pair type.
          Q is the number of atom pair.
        LJ_type_B (Tensor, float32): [Q,], the B parameter in Lennard-Jones shceme of each atom pair type.
          Q is the number of atom pair.

    Outputs:
        frc (Tensor, float32): [N, 3], the force felt by each atom.
        atom_energy (Tensor, float32): [N,], the accumulated potential energy for each atom.

    Supported Platforms:
        ``GPU``
    """
    # (N, 3) -> (M, 3)
    r1 = uint_crd[a_14]
    r2 = uint_crd[b_14]
    crd_scaled = get_periodic_displacement(r2, r1, boxlength)
    crd_2 = crd_scaled ** 2

    # (M, 3) -> (M, )
    dr2 = np.sum(crd_2, 1)
    dr_2 = 1.0 / dr2
    dr_4 = dr_2 * dr_2
    dr_8 = dr_4 * dr_4
    dr_14 = dr_8 * dr_4 * dr_2
    dr_1 = dr_2 ** 0.5
    frc_cf_abs = cf_scale_factor * dr_2 * dr_1
    charge_mul = charge[a_14] * charge[b_14]
    frc_cf_abs = -charge_mul * frc_cf_abs

    r1_LJ_type = LJ_type[a_14]
    r2_LJ_type = LJ_type[b_14]
    x = r2_LJ_type + r1_LJ_type
    y = np.absolute(r2_LJ_type - r1_LJ_type)
    r2_LJ_type = (x + y) // 2
    x = (x - y) // 2
    # (M, )
    atom_pair_LJ_type = (r2_LJ_type * (r2_LJ_type + 1) // 2) + x
    frc_abs = -LJ_type_A[atom_pair_LJ_type] * dr_14 + LJ_type_B[atom_pair_LJ_type] * dr_8
    frc_abs = frc_abs * lj_scale_factor
    frc_abs = frc_abs + frc_cf_abs

    # (M, 3)
    frc_abs_3 = np.expand_dims(frc_abs, -1) * crd_scaled
    # TODO: Test time cost with this inside/outside graph
    frc = np.zeros((atom_numbers, 3))
    frc = scatter_add(lambda a: a[b_14], frc, -frc_abs_3)
    frc = scatter_add(lambda a: a[a_14], frc, frc_abs_3)

    ene_lin = charge_mul * dr_1
    ene_lin = ene_lin * cf_scale_factor
    ene_lin2 = 0.08333333 * LJ_type_A[atom_pair_LJ_type] * dr_4 * dr_8 - \
               0.1666666 * LJ_type_B[atom_pair_LJ_type] * dr_4 * dr_2
    ene_lin2 = ene_lin2 * lj_scale_factor
    ene_lin_sum = ene_lin + ene_lin2
    atom_energy = np.zeros((atom_numbers,))
    atom_energy = scatter_add(lambda a: a[a_14], atom_energy, ene_lin_sum)
    return frc, atom_energy


# @jit
def pme_final(pme_atom_near, charge, pme_Q, pme_frxyz, pme_kxyz, pme_inverse_box_vector, atom_numbers):
    dQf = -pme_Q[pme_atom_near] * np.expand_dims(charge, -1)     # N * 64

    fxyz = np.expand_dims(pme_frxyz, -2)
    fxyz_2 = fxyz ** 2

    # N * 64 * 3
    pme_kxyz = pme_kxyz.astype(np.int32)
    xyz = (PME_Ma[pme_kxyz] * fxyz * fxyz_2 + PME_Mb[pme_kxyz] * fxyz_2 +
           PME_Mc[pme_kxyz] * fxyz + PME_Md[pme_kxyz])
    dxyz = PME_dMa[pme_kxyz] * fxyz_2 + PME_dMb[pme_kxyz] * fxyz + PME_dMc[pme_kxyz]
    Qxyz = dxyz * pme_inverse_box_vector

    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    Qx, Qy, Qz = Qxyz[..., 0], Qxyz[..., 1], Qxyz[..., 2]

    Qx *= y * z * dQf
    Qy *= x * z * dQf
    Qz *= x * y * dQf

    force = np.stack((Qx, Qy, Qz), axis=-1)
    return np.sum(force, axis=1)


# @jit
def pme_reciprocal_force(
    atom_numbers, beta, fftx, ffty, fftz, box_length_0, box_length_1, box_length_2, uint_crd, charge):
    """
    Calculate the reciprocal part of long-range Coulumb force using
    PME(Particle Meshed Ewald) method. Assume the number of atoms is N.

    The detailed calculation formula of PME(Particle Meshed Ewald) method
    can be found in this paper: A Smooth Particle Mesh Ewald Method. DOI:
    10.1063/1.470117.

    Args:
        atom_numbers (int): the number of atoms, N.
        beta (float): the PME beta parameter, determined by the
                       non-bond cutoff value and simulation precision tolerance.
        fftx (int): the number of points for Fourier transform in dimension X.
        ffty (int): the number of points for Fourier transform in dimension Y.
        fftz (int): the number of points for Fourier transform in dimension Z.
        box_length_0 (float): the value of boxlength idx 0
        box_length_1 (float): the value of boxlength idx 1
        box_length_2 (float): the value of boxlength idx 2
        uint_crd (Tensor, uint32): [N, 3], the unsigned int coordinates value of each atom.
        charge (Tensor, float32): [N,], the charge carried by each atom.

    Outputs:
        force (Tensor, float32): [N, 3], the force felt by each atom.

    Supported Platforms:
        ``GPU``
    """
    pme_Nall = fftx * ffty * fftz
    pme_Nfft = fftx * ffty * (fftz // 2 + 1)
    pme_Nin = ffty * fftz
    pme_atom_near = np.zeros((atom_numbers, 64), np.int32)
    pme_uxyz = np.full((atom_numbers, 3), MAXINT, np.uint32)
    pme_kxyz = PME_KXYZ
    pme_BC = get_pme_bc(fftx, ffty, fftz, (box_length_0, box_length_1, box_length_2), beta)
    pme_inverse_box_vector = np.asarray((fftx / box_length_0, ffty / box_length_1, fftz / box_length_2))

    pme_frxyz, pme_uxyz, pme_atom_near = PME_Atom_Near(
        uint_crd, pme_atom_near, pme_Nin, PERIODIC_FACTOR_INVERSE * fftx, PERIODIC_FACTOR_INVERSE * ffty,
        PERIODIC_FACTOR_INVERSE * fftz, atom_numbers, fftx, ffty, fftz, pme_kxyz, pme_uxyz)

    pme_Q = np.zeros(pme_Nall, np.float32)
    pme_Q = PME_Q_Spread(pme_atom_near, charge, pme_frxyz, pme_Q, pme_kxyz, atom_numbers)

    pme_Q = pme_Q.reshape(fftx, ffty, fftz)
    pme_BC = pme_BC.reshape(fftx, ffty, fftz)
    pme_FQ = np.fft.fftn(pme_Q)
    pme_FQ *= pme_BC
    pme_Q = np.fft.ifftn(pme_FQ)
    pme_Q = pme_Q.ravel()

    return pme_final(
        pme_atom_near, charge, pme_Q, pme_frxyz, pme_kxyz, pme_inverse_box_vector, atom_numbers)


# @jit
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
    frc = np.zeros((N, 3), np.float32)
    r1 = np.tile(np.expand_dims(uint_crd, 1), (1, MAX_NUMBER_OF_NEIGHBOR, 1))
    r2 = uint_crd[nl_serial]

    dr = get_periodic_displacement(r2, r1, scalar)
    dr_abs = np.linalg.norm(dr, axis=-1)
    nl_atom_mask = neighbour_index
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
    frc_cf_abs = beta_dr * TWO_DIVIDED_BY_SQRT_PI * np.exp(-beta_dr * beta_dr) + jax.scipy.special.erfc(beta_dr)
    frc_cf_abs *= dr_2 * dr_1

    charge1 = np.tile(np.expand_dims(charge, -1), MAX_NUMBER_OF_NEIGHBOR)
    charge2 = charge[nl_serial]
    frc_cf_abs *= charge1 * charge2

    frc_abs -= frc_cf_abs
    frc_lin = np.expand_dims(frc_abs, -1) * dr
    # apply cutoff mask
    frc_lin = np.where(np.expand_dims(mask, -1), frc_lin, 0)
    frc_record = np.sum(frc_lin, -2)

    frc = scatter_add(lambda a: a[nl_serial], frc, -frc_lin)
    frc += frc_record
    return frc


# @jit
def angle_energy(angle_numbers, uint_crd_f, scalar_f, atom_a, atom_b, atom_c, angle_k, angle_theta0):
    """
    Calculate the energy caused by 3-atoms angle term. Assume the number of angles is M and the
    number of atoms is N.

    .. math::
        dr_{ab} = (x_b-x_a, y_b-y_a, z_b-z_a)
    .. math::
        dr_{cb} = (x_b-x_c, y_b-y_c, z_b-z_c)
    .. math::
        theta = arccos(inner_product(dr_{ab}, dr_{cb})/|dr_{ab}|/|dr_{cb}|)
    .. math::
        E = k*(theta - theta_0)^2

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
        ene (Tensor, float32): [M,], the potential energy for each angle term.

    Supported Platforms:
        ``GPU``
    """
    drij = get_periodic_displacement(uint_crd_f[atom_a], uint_crd_f[atom_b], scalar_f)
    drkj = get_periodic_displacement(uint_crd_f[atom_c], uint_crd_f[atom_b], scalar_f)

    rij_2 = 1 / np.sum(drij ** 2, -1)
    rkj_2 = 1 / np.sum(drkj ** 2, -1)
    rij_1_rkj_1 = np.sqrt(rij_2 * rkj_2)

    costheta = np.sum(drij * drkj, -1) * rij_1_rkj_1
    costheta = np.clip(costheta, -0.999999, 0.999999)
    theta = np.arccos(costheta)

    dtheta = theta - angle_theta0
    return angle_k * dtheta * dtheta


# @jit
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

    idx = np.arange(atom_numbers).reshape(-1, 1)
    mask_a = np.equal(atom_a, idx).astype(np.float32)
    mask_b = np.equal(atom_b, idx).astype(np.float32)
    mask_c = np.equal(atom_c, idx).astype(np.float32)

    frc = np.sum(np.expand_dims(mask_a, -1) * fi, -2)
    frc += np.sum(np.expand_dims(mask_c, -1) * fk, -2)
    frc -= np.sum(np.expand_dims(mask_b, -1) * (fi + fk), -2)

    atom_energy_val = k2 * dtheta * dtheta
    atom_energy = np.sum(mask_a * atom_energy_val, -1)

    return frc, atom_energy


# @jit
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

    dr = get_periodic_displacement(uint_crd_f[atom_a], uint_crd_f[atom_b], scalar_f)
    abs_r = np.linalg.norm(dr, axis=-1)
    r_1 = 1. / abs_r
    tempf = abs_r - bond_r0
    f = 2 * np.expand_dims(tempf * r_1 * bond_k, -1) * dr

    idx = np.arange(uint_crd_f.shape[0]).reshape(-1, 1)
    mask_a = np.equal(atom_a, idx).astype(np.float32)
    mask_b = np.equal(atom_b, idx).astype(np.float32)

    frc = np.sum(np.expand_dims(mask_a, -1) * (-f), -2)
    frc += np.sum(np.expand_dims(mask_b, -1) * f, -2)

    atom_energy_val = bond_k * tempf * tempf
    atom_energy = np.sum(mask_a * atom_energy_val, -1)

    return frc, atom_energy


# @jit
def dihedral_energy(dihedral_numbers, uint_crd_f, scalar_f, atom_a, atom_b, atom_c, atom_d, ipn, pk, gamc, gams, pn):
    """
    Calculate the potential energy caused by dihedral terms for each 4-atom pair.
    Assume our system has N atoms and M dihedral terms.

    .. math::

        E = k(1 + cos(n*phi - phi_0))

    Args:
        dihedral_numbers (int) - the number of dihedral terms M.
        uint_crd_f (Tensor, uint32): [N, 3], the unsigned int coordinates
            value of each atom.
        scalar_f (Tensor, float32): [3,], the 3-D scale factor between
            the real space float coordinates and the unsigned int coordinates.
        atom_a (Tensor, int32): [M,], the 1st atom index of each dihedral.
        atom_b (Tensor, int32): [M,], the 2nd atom index of each dihedral.
        atom_c (Tensor, int32): [M,], the 3rd atom index of each dihedral.
        atom_d (Tensor, int32): [M,], the 4th atom index of each dihedral.
            4 atoms are connected in the form a-b-c-d.
        ipn (Tensor, int32): [M,], the period of dihedral angle of each dihedral.
        pk (Tensor, float32): [M,], the force constant of each dihedral.
        gamc (Tensor, float32): [M,], k*cos(phi_0) of each dihedral.
        gams (Tensor, float32): [M,], k*sin(phi_0) of each dihedral.
        pn (Tensor, float32): [M,], the floating point form of ipn.

    Outputs:
        ene (Tensor, float32): [M,], the potential energy for each
          dihedral term.

    Supported Platforms:
        ``GPU``
    """
    drij = get_periodic_displacement(uint_crd_f[atom_a], uint_crd_f[atom_b], scalar_f)
    drkj = get_periodic_displacement(uint_crd_f[atom_c], uint_crd_f[atom_b], scalar_f)
    drkl = get_periodic_displacement(uint_crd_f[atom_c], uint_crd_f[atom_d], scalar_f)

    r1 = np.cross(drij, drkj)
    r2 = np.cross(drkl, drkj)

    r1_1 = 1. / np.linalg.norm(r1, axis=-1)
    r2_1 = 1. / np.linalg.norm(r2, axis=-1)
    r1_1_r2_1 = r1_1 * r2_1

    phi = np.sum(r1 * r2, -1) * r1_1_r2_1
    phi = np.clip(phi, -0.999999, 0.999999)
    phi = np.arccos(phi)

    sign = np.sum(np.cross(r2, r1) * drkj, -1)
    phi = np.copysign(phi, sign)

    phi = np.pi - phi
    nphi = pn * phi

    cos_nphi = np.cos(nphi)
    sin_nphi = np.sin(nphi)

    return pk + cos_nphi * gamc + sin_nphi * gams


# @jit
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
    mask = np.logical_and(idx >= start, idx < end).astype('int32')

    # (1, N, 1)
    res = atom_vel_f * atom_mass.reshape(1, -1, 1)
    res = np.tile(res, (residue_numbers, 1, 1))
    momentum = np.sum(np.expand_dims(mask, -1) * res, 1)
    res_mass = np.sum(mask * atom_mass.reshape(1, -1), -1)
    ek = 2. * np.sum(momentum * momentum, -1) / res_mass * 0.5 / 3. / CONSTANT_kB / residue_numbers
    return ek.astype(np.float32)


# @jit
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
    # uint_vec_dr = ops.depend(uint_vec_dr, uint_vec_dr)

    int_vec_dr = uint_vec_dr.astype('int32')
    # int_vec_dr = ops.depend(int_vec_dr, int_vec_dr)

    vec_dr = int_vec_dr * scaler_f
    dr_dot = np.sum(vec_dr * vec_dr, 1)
    tempf = np.sqrt(dr_dot) - bond_r0

    return bond_k * tempf * tempf


# @jit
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
    r_1 = 1. / np.linalg.norm(dr_xyz, axis=-1)

    r1_charge = charge[nb14_atom_a]
    r2_charge = charge[nb14_atom_b]
    ene_lin = r1_charge * r2_charge * r_1

    return ene_lin * cf_scale_factor


# @jit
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
    dr_2 = 1. / np.sum(dr2, 1)
    dr_4 = dr_2 * dr_2
    dr_6 = dr_4 * dr_2
    dr_12 = dr_6 * dr_6 # (M,3)

    r1_lj_type = LJ_type[a_14] # (M,)
    r2_lj_type = LJ_type[b_14] # (M,)

    y = np.abs(r2_lj_type - r1_lj_type) # (M,)
    x = r2_lj_type + r1_lj_type # (M,)

    r2_lj_type = np.divide(x + y, 2).astype(np.int32)
    x = np.divide(x - y, 2).astype(np.int32)
    atom_pair_LJ_type = np.divide(r2_lj_type * (r2_lj_type + 1), 2).astype(np.int32) + x # (M,)

    ene_lin = 0.08333333 * LJ_type_A[atom_pair_LJ_type] * dr_12 - \
              0.1666666 * LJ_type_B[atom_pair_LJ_type] * dr_6

    return ene_lin * lj_scale_factor


# @jit
def dihedral_force_with_atom_energy(dihedral_numbers, uint_crd_f, scaler_f,
                                    atom_a, atom_b, atom_c, atom_d,
                                    ipn, pk, gamc, gams, pn):
    """
    Calculate dihedral force and potential energy together.

    The calculation formula is the same as operator DihedralForce() and DihedralEnergy().

    Args:
        dihedral_numbers(int): the number of dihedral terms M.
        dihedral_numbers (int) - the number of dihedral terms M.
        uint_crd_f (Tensor, uint32): [N, 3], the unsigned int coordinates
          value of each atom.
        scaler_f (Tensor, float32): [3,], the 3-D scale factor between
          the real space float coordinates and the unsigned int coordinates.
        atom_a (Tensor, int32): [M,], the 1st atom index of each dihedral.
        atom_b (Tensor, int32): [M,], the 2nd atom index of each dihedral.
        atom_c (Tensor, int32): [M,], the 3rd atom index of each dihedral.
        atom_d (Tensor, int32): [M,], the 4th atom index of each dihedral.
          4 atoms are connected in the form a-b-c-d.
        ipn (Tensor, int32): [M,], the period of dihedral angle of each dihedral.
        pk (Tensor, float32): [M,], the force constant of each dihedral.
        gamc (Tensor, float32): [M,], k*cos(phi_0) of each dihedral.
        gams (Tensor, float32): [M,], k*sin(phi_0) of each dihedral.
        pn (Tensor, float32): [M,], the floating point form of ipn.

    Outputs:
        frc_f (Tensor, float32): [N, 3], same as operator DihedralForce().
        ene (Tensor, float32): [N,], same as operator DihedralAtomEnergy().

    Supported Platforms:
        ``GPU``
    """
    uint_crd_i = uint_crd_f[atom_a] # (M, 3)
    uint_crd_j = uint_crd_f[atom_b] # (M, 3)
    uint_crd_k = uint_crd_f[atom_c] # (M, 3)
    uint_crd_l = uint_crd_f[atom_d] # (M, 3)

    drij = get_periodic_displacement(uint_crd_i, uint_crd_j, scaler_f) # (M, 3) float32
    drkj = get_periodic_displacement(uint_crd_k, uint_crd_j, scaler_f) # (M, 3) float32
    drkl = get_periodic_displacement(uint_crd_k, uint_crd_l, scaler_f) # (M, 3) float32

    def vecmul(veca, vecb):
        """
        veca - [M, 3]
        vecb - [M, 3]
        Returns:
            Tensor - [M, 1]
        """
        return np.sum(veca * vecb, 1, keepdims=True)

    r1 = np.cross(drij, drkj) # (M, 3)
    r2 = np.cross(drkl, drkj) # (M, 3)

    r1_1 = 1. / np.linalg.norm(r1, axis=-1).reshape(-1, 1)
    r2_1 = 1. / np.linalg.norm(r2, axis=-1).reshape(-1, 1)
    r1_2 = r1_1 * r1_1 # (M, 1)
    r2_2 = r2_1 * r2_1 # (M, 1)
    r1_1_r2_1 = r1_1 * r2_1 # (M, 1)

    phi = vecmul(r1, r2) * r1_1_r2_1 # (M, 1)
    phi = np.clip(phi, -0.999999, 0.999999)
    phi = np.arccos(phi) # (M, 1)

    phi = PI - phi # (M, 1)

    ipn = ipn.reshape(-1 ,1)
    pk = pk.reshape(-1, 1)
    gamc = gamc.reshape(-1, 1)
    gams = gams.reshape(-1, 1)
    pn = pn.reshape(-1, 1)
    nphi = pn * phi # (M, 1)

    cos_phi = np.cos(phi) # (M, 1)
    sin_phi = np.sin(phi) # (M, 1)
    cos_nphi = np.cos(nphi) # (M, 1)
    sin_nphi = np.sin(nphi) # (M, 1)

    ipn = np.where(ipn % 2 == 0, ipn * 0, ipn)
    lower = gamc * (pn - ipn + ipn * cos_phi)
    upper = pn * (gamc * sin_nphi - gams * cos_nphi) / sin_phi # (M, 1)
    dE_dphi = np.where(np.abs(sin_phi) < 1e-6, lower, upper) # (M, 1)

    dphi_dr1 = r1_1_r2_1 * r2 + cos_phi * r1_2 * r1 # (M, 3)
    dphi_dr2 = r1_1_r2_1 * r1 + cos_phi * r2_2 * r2 # (M, 3)

    dE_dri = dE_dphi * np.cross(drkj, dphi_dr1)
    dE_drl = dE_dphi * np.cross(dphi_dr2, drkj)
    dE_drj_part = dE_dphi * (np.cross(drij, dphi_dr1) + (np.cross(drkl, dphi_dr2)))

    fi = dE_dri
    fj = dE_drj_part - dE_dri
    fk = -dE_drl - dE_drj_part
    fl = dE_drl

    idx = get_atom_list_tensor(uint_crd_f.shape[0])
    mask_a = np.equal(atom_a, idx).astype(np.float32)
    mask_b = np.equal(atom_b, idx).astype(np.float32)
    mask_c = np.equal(atom_c, idx).astype(np.float32)
    mask_d = np.equal(atom_d, idx).astype(np.float32)
    frc_f = np.sum(np.expand_dims(mask_a, -1) * fi, 1)
    frc_f += np.sum(np.expand_dims(mask_b, -1) * fj, 1)
    frc_f += np.sum(np.expand_dims(mask_c, -1) * fk, 1)
    frc_f += np.sum(np.expand_dims(mask_d, -1) * fl, 1)

    temp = pk + cos_nphi * gamc + sin_nphi * gams
    ene = np.sum(np.expand_dims(mask_a, -1) * temp, 1)

    return frc_f, ene.ravel()


# @jit
def pme_energy(atom_numbers, excluded_numbers, beta, fftx, ffty, fftz,
               box_length_0, box_length_1, box_length_2,
               uint_crd, charge, nl_numbers, nl_serial, scaler,
               excluded_list_start, excluded_list, excluded_atom_numbers):
    """
    Calculate the Coulumb energy of the system using PME method.

    .. math::

        E = sum_{ij} q_iq_j/r_{ij}

    Args:
        atom_numbers (int): the number of atoms, N.
        excluded_numbers (int): the length of excluded list, E.
        beta (float): the PME beta parameter, determined by the
                       non-bond cutoff value and simulation precision tolerance.
        fftx (int): the number of points for Fourier transform in dimension X.
        ffty (int): the number of points for Fourier transform in dimension Y.
        fftz (int): the number of points for Fourier transform in dimension Z.
        box_length_0 (float): the value of boxlength idx 0
        box_length_1 (float): the value of boxlength idx 1
        box_length_2 (float): the value of boxlength idx 2
        uint_crd (Tensor, uint32): [N, 3], the unsigned int coordinates value of each atom.
        charge (Tensor, float32): [N,], the charge carried by each atom.
        nl_numbers - (Tensor, int32): [N,], the each atom.
        nl_serial - (Tensor, int32): [N, 800], the neighbor list of each atom, the max number is 800.
        scaler (Tensor, float32): [3,], the scale factor between real space
          coordinates and its unsigned int value.
        excluded_list_start (Tensor, int32): [N,], the start excluded index
          in excluded list for each atom.
        excluded_list (Tensor, int32): [E,], the contiguous join of excluded
          list of each atom. E is the number of excluded atoms.
        excluded_atom_numbers (Tensor, int32): [N,], the number of atom excluded
          in excluded list for each atom.

    Outputs:
        reciprocal_ene  (float) - the reciprocal term of PME energy.
        self_ene (float) - the self term of PME energy.
        direct_ene (float) - the direct term of PME energy.
        correction_ene (float) - the correction term of PME energy.

    Supported Platforms:
        ``GPU``
    """
    PME_Nin = ffty * fftz
    PME_Nall = fftx * ffty * fftz

    PME_kxyz = get_pme_kxyz() # (64, 3)
    box = (box_length_0, box_length_1, box_length_2)
    PME_BC = get_pme_bc(fftx, ffty, fftz, box, beta)

    PME_uxyz = get_full_tensor((atom_numbers, 3), 2 ** 30, np.uint32)
    PME_atom_near = get_zero_tensor((atom_numbers, 64), np.int32)
    PME_frxyz, PME_uxyz, PME_atom_near = PME_Atom_Near(uint_crd, PME_atom_near, PME_Nin,
                                                       PERIODIC_FACTOR_INVERSE * fftx,
                                                       PERIODIC_FACTOR_INVERSE * ffty,
                                                       PERIODIC_FACTOR_INVERSE * fftz, atom_numbers,
                                                       fftx, ffty, fftz, PME_kxyz, PME_uxyz)

    PME_Q = get_full_tensor(PME_Nall, 0, np.float32)
    PME_Q = PME_Q_Spread(PME_atom_near, charge, PME_frxyz, PME_Q, PME_kxyz, atom_numbers)

    PME_Q = PME_Q.reshape(fftx, ffty, fftz).astype('float32')
    PME_FQ = np.fft.fftn(PME_Q)

    reciprocal_ene = PME_Energy_Reciprocal(PME_FQ.real.ravel(), PME_FQ.imag.ravel(), PME_BC)

    self_ene = PME_Energy_Product(charge, charge)
    self_ene = Scale_List(1, self_ene, -beta / np.sqrt(PI))

    direct_ene = PME_Direct_Energy(atom_numbers, nl_numbers, nl_serial, uint_crd, scaler, charge, beta,
                                   cutoff * cutoff)

    correction_ene = PME_Excluded_Energy_Correction(atom_numbers, uint_crd, scaler, charge, beta, np.sqrt(PI),
                                                    excluded_list_start, excluded_list, excluded_atom_numbers)

    return np.atleast_1d(reciprocal_ene), np.atleast_1d(self_ene), \
           np.atleast_1d(direct_ene), np.atleast_1d(correction_ene)

def crd_to_uint_crd(crd_to_uint_crd_cof, crd):
    return (crd * crd_to_uint_crd_cof).astype(np.uint32) * uint32_two


def not_excluded_mask(atom_numbers, excluded_list_start, excluded_list, excluded_numbers):
    not_excluded = np.full((atom_numbers, atom_numbers), True, np.bool_)
    for i, v in enumerate(excluded_list_start):
        if excluded_numbers[i] > 0:
            excluded_serial = excluded_list[np.arange(v, v + excluded_numbers[i], step)]
            not_excluded = jax.ops.index_update(not_excluded, jax.ops.index[i, excluded_serial], False)
    return not_excluded


def find_atom_neighbors(atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_skin_square):
    dr = get_periodic_displacement(uint_crd, np.expand_dims(uint_crd, -2), uint_dr_to_dr_cof)
    dr_x = dr[..., 0]
    dr_y = dr[..., 1]
    dr_z = dr[..., 2]
    dr2 = dr_x ** 2 + dr_y ** 2 + dr_z ** 2
    atom_idx = get_range_tensor(atom_numbers)
    nl_mask = np.logical_and(atom_idx.reshape(-1, 1) < atom_idx, dr2 < cutoff_skin_square)
    return nl_mask


def delete_excluded_atoms_serial_in_neighbor_list(
    atom_numbers, max_neighbor_numbers, nl_mask, not_excluded):
    mask = np.logical_and(nl_mask, not_excluded)
    serial_idx = get_neighbour_index(atom_numbers, atom_numbers)
    nl_serial = np.where(mask, serial_idx, atom_numbers)
    nl_serial = np.sort(nl_serial, -1)[:, : max_neighbor_numbers]
    nl_numbers = np.sum(mask, -1)
    return nl_numbers, nl_serial


def crd_periodic_map(crd, box_length):
    crd_x = crd[:, 0]
    crd_y = crd[:, 1]
    crd_z = crd[:, 2]

    box_length_x = box_length[0]
    box_length_y = box_length[1]
    box_length_z = box_length[2]

    crd = jax.ops.index_update(crd, jax.ops.index[:, 0], np.where(crd_x < 0, crd_x + box_length_x, crd_x))
    crd_x = crd[:, 0]
    crd = jax.ops.index_update(crd, jax.ops.index[:, 0], np.where(crd_x > box_length_x, crd_x - box_length_x, crd_x))

    crd = jax.ops.index_update(crd, jax.ops.index[:, 1], np.where(crd_y < 0, crd_y + box_length_y, crd_y))
    crd_y = crd[:, 1]
    crd = jax.ops.index_update(crd, jax.ops.index[:, 1], np.where(crd_y > box_length_y, crd_y - box_length_y, crd_y))

    crd = jax.ops.index_update(crd, jax.ops.index[:, 2], np.where(crd_z < 0, crd_z + box_length_z, crd_z))
    crd_z = crd[:, 2]
    crd = jax.ops.index_update(crd, jax.ops.index[:, 2], np.where(crd_z > box_length_z, crd_z - box_length_z, crd_z))

    return crd


def find_atom_in_grid_serial(grid_length_inverse, crd, grid_N, Nxy, atom_in_grid_serial):
    grid_idx = (crd * grid_length_inverse).astype(np.int32)
    grid_idx = np.where(grid_idx < grid_N, grid_idx, 0)
    atom_in_grid_serial = grid_idx[..., 2] * Nxy + grid_idx[..., 1] * grid_N[0] + grid_idx[..., 0]
    return atom_in_grid_serial


class controller:
    '''controller'''

    def __init__(self, args_opt):
        self.input_file = args_opt.i
        self.initial_coordinates_file = args_opt.c
        self.amber_parm = args_opt.amber_parm
        self.restrt = args_opt.r
        self.mdcrd = args_opt.x
        self.mdout = args_opt.o
        self.mdbox = args_opt.box

        self.Command_Set = {}
        self.md_task = None
        self.commands_from_in_file()

    def commands_from_in_file(self):
        '''command from in file'''
        file = open(self.input_file, 'r')
        context = file.readlines()
        file.close()
        self.md_task = context[0].strip()
        for val in context:
            if "=" in val:
                assert len(val.strip().split("=")) == 2
                flag, value = val.strip().split("=")
                value = value.replace(",", '')
                flag = flag.replace(" ", "")
                if flag not in self.Command_Set:
                    self.Command_Set[flag] = value
                else:
                    print("ERROR COMMAND FILE")


class Simulation():
    '''simulation'''

    def __init__(self, args_opt):
        super(Simulation, self).__init__()
        self.control = controller(args_opt)
        self.md_info = md_information(self.control)
        self.bond = Bond(self.control, self.md_info)
        self.angle = Angle(self.control)
        self.dihedral = Dihedral(self.control)
        self.nb14 = NON_BOND_14(self.control, self.dihedral, self.md_info.atom_numbers)
        self.nb_info = neighbor_list(self.control, self.md_info.atom_numbers, self.md_info.box_length)
        self.LJ_info = Lennard_Jones_Information(self.control)
        self.liujian_info = Langevin_Liujian(self.control, self.md_info.atom_numbers)
        self.pme_method = Particle_Mesh_Ewald(self.control, self.md_info)
        self.bond_energy_sum = np.array(0, np.int32)
        self.angle_energy_sum = np.array(0, np.int32)
        self.dihedral_energy_sum = np.array(0, np.int32)
        self.nb14_lj_energy_sum = np.array(0, np.int32)
        self.nb14_cf_energy_sum = np.array(0, np.int32)
        self.lj_energy_sum = np.array(0, np.int32)
        self.ee_ene = np.array(0, np.int32)
        self.total_energy = np.array(0, np.int32)
        # Init scalar
        self.ntwx = self.md_info.ntwx
        self.atom_numbers = self.md_info.atom_numbers
        self.residue_numbers = self.md_info.residue_numbers
        self.bond_numbers = self.bond.bond_numbers
        self.angle_numbers = self.angle.angle_numbers
        self.dihedral_numbers = self.dihedral.dihedral_numbers
        self.nb14_numbers = self.nb14.nb14_numbers
        self.nxy = self.nb_info.Nxy
        self.grid_numbers = self.nb_info.grid_numbers
        self.max_atom_in_grid_numbers = self.nb_info.max_atom_in_grid_numbers
        self.max_neighbor_numbers = self.nb_info.max_neighbor_numbers
        self.excluded_atom_numbers = self.nb_info.excluded_atom_numbers
        self.refresh_count = self.nb_info.refresh_count[0]
        self.refresh_interval = self.nb_info.refresh_interval
        self.skin = self.nb_info.skin
        self.cutoff = self.nb_info.cutoff
        self.cutoff_square = self.nb_info.cutoff_square
        self.cutoff_with_skin = self.nb_info.cutoff_with_skin
        self.half_cutoff_with_skin = self.nb_info.half_cutoff_with_skin
        self.cutoff_with_skin_square = self.nb_info.cutoff_with_skin_square
        self.half_skin_square = self.nb_info.half_skin_square
        self.beta = self.pme_method.beta
        self.fftx = self.pme_method.fftx
        self.ffty = self.pme_method.ffty
        self.fftz = self.pme_method.fftz
        self.box_length_0 = self.md_info.box_length[0]
        self.box_length_1 = self.md_info.box_length[1]
        self.box_length_2 = self.md_info.box_length[2]
        self.random_seed = self.liujian_info.rand_seed
        self.dt = self.liujian_info.dt
        self.half_dt = self.liujian_info.half_dt
        self.exp_gamma = self.liujian_info.exp_gamma
        self.init_Tensor()
        self.update = False

    def init_Tensor(self):
        '''init tensor'''
        self.crd = np.asarray(self.md_info.coordinate, np.float32).reshape([self.atom_numbers, 3])
        self.crd_to_uint_crd_cof = np.asarray(self.md_info.crd_to_uint_crd_cof, np.float32)
        self.uint_dr_to_dr_cof = np.asarray(self.md_info.uint_dr_to_dr_cof, np.float32)
        self.box_length = np.array(self.md_info.box_length, np.float32)
        self.charge = np.asarray(self.md_info.h_charge, dtype=np.float32)
        self.old_crd = np.zeros([self.atom_numbers, 3], dtype=np.float32)
        self.last_crd = np.zeros([self.atom_numbers, 3], dtype=np.float32)
        self.uint_crd = np.zeros([self.atom_numbers, 3], dtype=np.uint32)
        self.mass_inverse = np.array(self.md_info.h_mass_inverse, np.float32)
        self.res_start = np.array(self.md_info.h_res_start, np.int32)
        self.res_end = np.array(self.md_info.h_res_end, np.int32)
        self.mass = np.array(self.md_info.h_mass, np.float32)
        self.velocity = np.array(self.md_info.velocity, np.float32)
        self.acc = np.zeros([self.atom_numbers, 3], np.float32)
        self.bond_atom_a = np.asarray(self.bond.h_atom_a, np.int32)
        self.bond_atom_b = np.array(np.asarray(self.bond.h_atom_b, np.int32), np.int32)
        self.bond_k = np.asarray(self.bond.h_k, np.float32)
        self.bond_r0 = np.asarray(self.bond.h_r0, np.float32)
        self.angle_atom_a = np.asarray(self.angle.h_atom_a, np.int32)
        self.angle_atom_b = np.asarray(self.angle.h_atom_b, np.int32)
        self.angle_atom_c = np.asarray(self.angle.h_atom_c, np.int32)
        self.angle_k = np.asarray(self.angle.h_angle_k, np.float32)
        self.angle_theta0 = np.asarray(self.angle.h_angle_theta0, np.float32)
        self.dihedral_atom_a = np.asarray(self.dihedral.h_atom_a, np.int32)
        self.dihedral_atom_b = np.asarray(self.dihedral.h_atom_b, np.int32)
        self.dihedral_atom_c = np.asarray(self.dihedral.h_atom_c, np.int32)
        self.dihedral_atom_d = np.asarray(self.dihedral.h_atom_d, np.int32)
        self.pk = np.asarray(self.dihedral.pk, np.float32)
        self.gamc = np.asarray(self.dihedral.gamc, np.float32)
        self.gams = np.asarray(self.dihedral.gams, np.float32)
        self.pn = np.asarray(self.dihedral.pn, np.float32)
        self.ipn = np.asarray(self.dihedral.ipn, np.int32)
        self.nb14_atom_a = np.asarray(self.nb14.h_atom_a, np.int32)
        self.nb14_atom_b = np.asarray(self.nb14.h_atom_b, np.int32)
        self.lj_scale_factor = np.asarray(self.nb14.h_lj_scale_factor, np.float32)
        self.cf_scale_factor = np.asarray(self.nb14.h_cf_scale_factor, np.float32)
        self.grid_N = np.array(self.nb_info.grid_N, np.int32)
        self.grid_length_inverse = np.array(self.nb_info.grid_length_inverse, np.float32)
        self.bucket = np.asarray(self.nb_info.bucket, np.int32).reshape(
            [self.grid_numbers, self.max_atom_in_grid_numbers])
        self.atom_numbers_in_grid_bucket = np.array(self.nb_info.atom_numbers_in_grid_bucket, np.int32)
        self.atom_in_grid_serial = np.zeros([self.nb_info.atom_numbers,], np.int32)
        self.pointer = np.asarray(self.nb_info.pointer, np.int32).reshape([self.grid_numbers, 125])
        self.nl_atom_numbers = np.zeros([self.atom_numbers,], np.int32)
        self.nl_atom_serial = np.zeros([self.atom_numbers, self.max_neighbor_numbers], np.int32)
        self.excluded_list_start = np.asarray(self.nb_info.excluded_list_start, np.int32)
        self.excluded_list = np.asarray(self.nb_info.excluded_list, np.int32)
        self.excluded_numbers = np.asarray(self.nb_info.excluded_numbers, np.int32)
        self.need_refresh_flag = np.asarray([0], np.int32)
        self.atom_LJ_type = np.asarray(self.LJ_info.atom_LJ_type, dtype=np.int32)
        self.LJ_A = np.asarray(self.LJ_info.LJ_A, dtype=np.float32)
        self.LJ_B = np.asarray(self.LJ_info.LJ_B, dtype=np.float32)
        self.sqrt_mass = np.array(self.liujian_info.h_sqrt_mass, np.float32)
        self.rand_state = np.array(self.liujian_info.rand_state, np.float32)
        self.zero_fp_tensor = np.asarray([0,], np.float32)
        self.not_excluded = not_excluded_mask(
            self.atom_numbers, self.excluded_list_start, self.excluded_list, self.excluded_numbers)


    def simulation_beforce_caculate_force(self, crd):
        '''simulation before calculate force'''
        crd_to_uint_crd_cof = 0.5 * self.crd_to_uint_crd_cof
        uint_crd = crd_to_uint_crd(crd_to_uint_crd_cof, crd)
        return uint_crd

    def simulation_caculate_force(self, uint_crd, scaler, nl_atom_numbers, nl_atom_serial):
        '''simulation calculate force'''
        bond_f, _ = bond_force_with_atom_energy(self.atom_numbers, self.bond_numbers,
                                                uint_crd, scaler, self.bond_atom_a,
                                                self.bond_atom_b, self.bond_k,
                                                self.bond_r0)

        angle_f, _ = angle_force_with_atom_energy(self.angle_numbers, uint_crd,
                                                  scaler, self.angle_atom_a,
                                                  self.angle_atom_b, self.angle_atom_c,
                                                  self.angle_k, self.angle_theta0)

        dihedral_f, _ = dihedral_force_with_atom_energy(self.dihedral_numbers,
                                                        uint_crd, scaler,
                                                        self.dihedral_atom_a,
                                                        self.dihedral_atom_b,
                                                        self.dihedral_atom_c,
                                                        self.dihedral_atom_d, self.ipn,
                                                        self.pk, self.gamc, self.gams,
                                                        self.pn)

        nb14_f, _ = dihedral_14_ljcf_force_with_atom_energy(self.atom_numbers, uint_crd,
                                                            self.atom_LJ_type, self.charge,
                                                            scaler, self.nb14_atom_a, self.nb14_atom_b,
                                                            self.lj_scale_factor, self.cf_scale_factor,
                                                            self.LJ_A, self.LJ_B)

        lj_f = lj_force_pme_direct_force(self.atom_numbers, self.cutoff_square, self.beta,
                                         uint_crd, self.atom_LJ_type, self.charge, scaler,
                                         nl_atom_numbers, nl_atom_serial, self.LJ_A, self.LJ_B)

        pme_excluded_f = pme_excluded_force(self.atom_numbers, self.excluded_atom_numbers, self.beta,
                                            uint_crd, scaler, self.charge, self.excluded_list_start,
                                            self.excluded_list, self.excluded_numbers)

        pme_reciprocal_f = pme_reciprocal_force(self.atom_numbers, self.beta, self.fftx, self.ffty,
                                                self.fftz, self.box_length_0, self.box_length_1,
                                                self.box_length_2, uint_crd, self.charge)
        force = bond_f + angle_f + dihedral_f + nb14_f + lj_f + pme_excluded_f + pme_reciprocal_f
        return force

    def simulation_caculate_energy(self, uint_crd, uint_dr_to_dr_cof, nl_atom_numbers, nl_atom_serial):
        '''simulation calculate energy'''
        bond_e = bond_energy(self.atom_numbers, self.bond_numbers, uint_crd, uint_dr_to_dr_cof,
                                  self.bond_atom_a, self.bond_atom_b, self.bond_k, self.bond_r0)
        bond_energy_sum = bond_e.sum(keepdims=True)

        angle_e = angle_energy(self.angle_numbers, uint_crd, uint_dr_to_dr_cof,
                                         self.angle_atom_a, self.angle_atom_b, self.angle_atom_c,
                                         self.angle_k, self.angle_theta0)
        angle_energy_sum = angle_e.sum(keepdims=True)

        dihedral_e = dihedral_energy(self.dihedral_numbers, uint_crd, uint_dr_to_dr_cof,
                                          self.dihedral_atom_a, self.dihedral_atom_b,
                                          self.dihedral_atom_c, self.dihedral_atom_d,
                                          self.ipn, self.pk, self.gamc, self.gams,
                                          self.pn)
        dihedral_energy_sum = dihedral_e.sum(keepdims=True)

        nb14_lj_e = nb14_lj_energy(self.nb14_numbers, self.atom_numbers, uint_crd,
                                        self.atom_LJ_type, self.charge, uint_dr_to_dr_cof,
                                        self.nb14_atom_a, self.nb14_atom_b, self.lj_scale_factor, self.LJ_A,
                                        self.LJ_B)
        nb14_cf_e = nb14_cf_energy(self.nb14_numbers, self.atom_numbers, uint_crd,
                                        self.atom_LJ_type, self.charge, uint_dr_to_dr_cof,
                                        self.nb14_atom_a, self.nb14_atom_b, self.cf_scale_factor)
        nb14_lj_energy_sum = nb14_lj_e.sum(keepdims=True)
        nb14_cf_energy_sum = nb14_cf_e.sum(keepdims=True)

        lj_e = lj_energy(self.atom_numbers, self.cutoff_square, uint_crd,
                              self.atom_LJ_type, self.charge, uint_dr_to_dr_cof,
                              nl_atom_numbers, nl_atom_serial, self.LJ_A,
                              self.LJ_B)
        lj_energy_sum = lj_e.sum(keepdims=True)
        reciprocal_e, self_e, direct_e, correction_e = pme_energy(self.atom_numbers,
                                                                  self.excluded_numbers,
                                                                  self.beta, self.fftx,
                                                                  self.ffty, self.fftz,
                                                                  self.box_length_0,
                                                                  self.box_length_1,
                                                                  self.box_length_2,
                                                                  uint_crd, self.charge,
                                                                  nl_atom_numbers,
                                                                  nl_atom_serial,
                                                                  uint_dr_to_dr_cof,
                                                                  self.excluded_list_start,
                                                                  self.excluded_list,
                                                                  self.excluded_numbers)

        ee_ene = reciprocal_e + self_e + direct_e + correction_e
        total_energy = bond_energy_sum + angle_energy_sum + dihedral_energy_sum + \
                       nb14_lj_energy_sum + nb14_cf_energy_sum + lj_energy_sum + ee_ene
        return bond_energy_sum, angle_energy_sum, dihedral_energy_sum, nb14_lj_energy_sum, nb14_cf_energy_sum, \
               lj_energy_sum, ee_ene, total_energy

    def simulation_temperature(self, velocity):
        '''caculate temperature'''
        res_ek_energy = md_temperature(self.residue_numbers, self.atom_numbers, \
                                       self.res_start, self.res_end, velocity, self.mass)
        temperature = res_ek_energy.sum()
        return temperature

    def simulation_md_iteration_leap_frog_liujian(self, inverse_mass, sqrt_mass_inverse, crd, frc, velocity):
        '''simulation leap frog iteration liujian'''
        return md_iteration_leap_frog_liujian(self.atom_numbers, self.half_dt,
                                              self.dt, self.exp_gamma, inverse_mass,
                                              sqrt_mass_inverse, velocity,
                                              crd, frc, self.acc)


    def neighbor_list_update(self, grid_numbers, atom_numbers, not_first_time, Nxy, excluded_atom_numbers,
        cutoff_square, half_skin_square, cutoff_with_skin, half_cutoff_with_skin, cutoff_with_skin_square,
        refresh_interval, cutoff, skin, max_atom_in_grid_numbers, max_neighbor_numbers,
        atom_numbers_in_grid_bucket, bucket, crd, box_length, grid_N, grid_length_inverse, atom_in_grid_serial,
        old_crd, crd_to_uint_crd_cof, uint_crd, gpointer, nl_atom_numbers, nl_atom_serial, uint_dr_to_dr_cof,
        not_excluded, need_refresh_flag, refresh_count):
        half_crd_to_uint_crd_cof = 0.5 * crd_to_uint_crd_cof
        if not_first_time:
            if refresh_interval > 0:
                refresh_cond = refresh_count % refresh_interval == 0
                trans_vec = np.full(3, -skin, np.float32)
                crd = np.where(refresh_cond, crd + trans_vec, crd)
                crd = np.where(refresh_cond, crd_periodic_map(crd, box_length), crd)
                crd = np.where(refresh_cond, crd - trans_vec, crd)
                old_crd = np.where(refresh_cond, jax.ops.index_update(old_crd, jax.ops.index[...], crd), old_crd)

                uint_crd = np.where(refresh_cond, crd_to_uint_crd(half_crd_to_uint_crd_cof, crd), uint_crd)

                nl_mask = find_atom_neighbors(
                    atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_square)

                nl_atom_numbers_updated, nl_atom_serial_updated = delete_excluded_atoms_serial_in_neighbor_list(
                    atom_numbers, max_neighbor_numbers, nl_mask, not_excluded)
                nl_atom_numbers = np.where(refresh_cond, nl_atom_numbers_updated, nl_atom_numbers)
                nl_atom_serial_updated = np.where(refresh_cond, nl_atom_serial_updated, nl_atom_serial)

                refresh_count += 1
            else:
                r1 = crd - old_crd
                r1_2 = np.sum(r1, -1)
                if (r1_2 > half_skin_square).any():
                    trans_vec = np.full(3, skin, np.float32)
                    crd += trans_vec
                    crd = crd_periodic_map(crd, box_length)
                    crd -= trans_vec
                    old_crd = jax.ops.index_update(old_crd, jax.ops.index[...], crd)

                    uint_crd = crd_to_uint_crd(half_crd_to_uint_crd_cof, crd)

                    nl_mask = find_atom_neighbors(
                        atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_with_skin_square)

                    nl_atom_numbers, nl_atom_serial = delete_excluded_atoms_serial_in_neighbor_list(
                        atom_numbers, max_neighbor_numbers, nl_mask, not_excluded)

                    need_refresh_flag[0] = 0
        else:
            trans_vec = np.full(3, skin, np.float32)
            crd = crd_periodic_map(crd, box_length)
            crd += trans_vec
            old_crd = jax.ops.index_update(old_crd, jax.ops.index[...], crd)

            uint_crd = crd_to_uint_crd(half_crd_to_uint_crd_cof, crd)

            nl_mask = find_atom_neighbors(
                atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_with_skin_square)

            nl_atom_numbers, nl_atom_serial = delete_excluded_atoms_serial_in_neighbor_list(
                atom_numbers, max_neighbor_numbers, nl_mask, not_excluded)

        return nl_atom_numbers, nl_atom_serial, crd, old_crd, need_refresh_flag, refresh_count

    def Main_Print(self, *args):
        """compute the temperature"""
        steps, temperature, total_potential_energy, sigma_of_bond_ene, sigma_of_angle_ene, sigma_of_dihedral_ene, \
        nb14_lj_energy_sum, nb14_cf_energy_sum, LJ_energy_sum, ee_ene = list(args)
        if steps == 0:
            print("_steps_ _TEMP_ _TOT_POT_ENE_ _BOND_ENE_ "
                  "_ANGLE_ENE_ _DIHEDRAL_ENE_ _14LJ_ENE_ _14CF_ENE_ _LJ_ENE_ _CF_PME_ENE_")

        # temperature = temperature.asnumpy()
        # total_potential_energy = total_potential_energy.asnumpy()
        print("{:>7.0f} {:>7.3f} {:>11.3f}".format(steps, float(temperature), float(total_potential_energy)),
              end=" ")
        if self.bond.bond_numbers > 0:
            # sigma_of_bond_ene = sigma_of_bond_ene.asnumpy()
            print("{:>10.3f}".format(float(sigma_of_bond_ene)), end=" ")
        if self.angle.angle_numbers > 0:
            # sigma_of_angle_ene = sigma_of_angle_ene.asnumpy()
            print("{:>11.3f}".format(float(sigma_of_angle_ene)), end=" ")
        if self.dihedral.dihedral_numbers > 0:
            # sigma_of_dihedral_ene = sigma_of_dihedral_ene.asnumpy()
            print("{:>14.3f}".format(float(sigma_of_dihedral_ene)), end=" ")
        if self.nb14.nb14_numbers > 0:
            # nb14_lj_energy_sum = nb14_lj_energy_sum.asnumpy()
            # nb14_cf_energy_sum = nb14_cf_energy_sum.asnumpy()
            print("{:>10.3f} {:>10.3f}".format(float(nb14_lj_energy_sum), float(nb14_cf_energy_sum)), end=" ")
        # LJ_energy_sum = LJ_energy_sum.asnumpy()
        # ee_ene = ee_ene.asnumpy()
        print("{:>7.3f}".format(float(LJ_energy_sum)), end=" ")
        print("{:>12.3f}".format(float(ee_ene)))
        if self.file is not None:
            self.file.write("{:>7.0f} {:>7.3f} {:>11.3f} {:>10.3f} {:>11.3f} {:>14.3f} {:>10.3f} {:>10.3f} {:>7.3f}"
                            " {:>12.3f}\n".format(steps, float(temperature), float(total_potential_energy),
                                                  float(sigma_of_bond_ene), float(sigma_of_angle_ene),
                                                  float(sigma_of_dihedral_ene), float(nb14_lj_energy_sum),
                                                  float(nb14_cf_energy_sum), float(LJ_energy_sum), float(ee_ene)))
        # if self.datfile is not None:
            # self.datfile.write(self.crd.asnumpy())

    def Main_Initial(self):
        """main initial"""
        if self.control.mdout:
            self.file = open(self.control.mdout, 'w')
            self.file.write("_steps_ _TEMP_ _TOT_POT_ENE_ _BOND_ENE_ "
                            "_ANGLE_ENE_ _DIHEDRAL_ENE_ _14LJ_ENE_ _14CF_ENE_ _LJ_ENE_ _CF_PME_ENE_\n")
        if self.control.mdcrd:
            self.datfile = open(self.control.mdcrd, 'wb')

    def Main_Destroy(self):
        """main destroy"""
        if self.file is not None:
            self.file.close()
            print("Save .out file successfully!")
        if self.datfile is not None:
            self.datfile.close()
            print("Save .dat file successfully!")
