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
'''main'''
import argparse
import time
from functools import partial

from src.simulation_jax import Simulation
from src.mdnn import Mdnn, TransCrdToCV
# import mindspore.context as context
# from mindspore import Tensor
# from mindspore import load_checkpoint
import jax
import jax.numpy as np

parser = argparse.ArgumentParser(description='SPONGE Controller')
parser.add_argument('--i', type=str, default=None, help='Input file')
parser.add_argument('--amber_parm', type=str, default=None, help='Paramter file in AMBER type')
parser.add_argument('--c', type=str, default=None, help='Initial coordinates file')
parser.add_argument('--r', type=str, default="restrt", help='')
parser.add_argument('--x', type=str, default="mdcrd", help='')
parser.add_argument('--o', type=str, default="mdout", help='Output file')
parser.add_argument('--box', type=str, default="mdbox", help='')
parser.add_argument('--device_id', type=int, default=0, help='GPU device id')
parser.add_argument('--u', type=bool, default=False, help='If use mdnn to update the atom charge')
parser.add_argument('--checkpoint', type=str, default="", help='Checkpoint file')
args_opt = parser.parse_args()

# context.set_context(mode=context.GRAPH_MODE, device_target="GPU", device_id=args_opt.device_id, save_graphs=False)

if __name__ == "__main__":
    simulation = Simulation(args_opt)

    @jax.jit
    def construct(nl_atom_numbers, nl_atom_serial, crd, old_crd, need_refresh_flag, refresh_count, velocity):
        '''construct'''
        nl_atom_numbers, nl_atom_serial, crd, old_crd, need_refresh_flag, refresh_count = simulation.neighbor_list_update(
            simulation.grid_numbers, simulation.atom_numbers, 1, simulation.nxy, simulation.excluded_atom_numbers,
            simulation.cutoff_square, simulation.half_skin_square, simulation.cutoff_with_skin,
            simulation.half_cutoff_with_skin, simulation.cutoff_with_skin_square, simulation.refresh_interval,
            simulation.cutoff, simulation.skin, simulation.max_atom_in_grid_numbers, simulation.max_neighbor_numbers,
            simulation.atom_numbers_in_grid_bucket,
            simulation.bucket,
            crd,
            simulation.box_length,
            simulation.grid_N,
            simulation.grid_length_inverse,
            simulation.atom_in_grid_serial,
            old_crd,
            simulation.crd_to_uint_crd_cof,
            simulation.uint_crd,
            simulation.pointer,
            nl_atom_numbers,
            nl_atom_serial,
            simulation.uint_dr_to_dr_cof,
            simulation.not_excluded,
            need_refresh_flag,
            refresh_count)
        uint_crd = simulation.simulation_beforce_caculate_force(crd)
        force = simulation.simulation_caculate_force(uint_crd, simulation.uint_dr_to_dr_cof, nl_atom_numbers,
                                                nl_atom_serial)
        bond_energy_sum, angle_energy_sum, dihedral_energy_sum, nb14_lj_energy_sum, nb14_cf_energy_sum, \
        lj_energy_sum, ee_ene, total_energy = simulation.simulation_caculate_energy(uint_crd, simulation.uint_dr_to_dr_cof,
                                                                                    nl_atom_numbers, nl_atom_serial)
        temperature = simulation.simulation_temperature(velocity)
        velocity, crd, _ = simulation.simulation_md_iteration_leap_frog_liujian(simulation.mass_inverse,
                                                                                simulation.sqrt_mass, crd, force, velocity)
        return temperature, total_energy, bond_energy_sum, angle_energy_sum, dihedral_energy_sum, nb14_lj_energy_sum, \
                nb14_cf_energy_sum, lj_energy_sum, ee_ene, nl_atom_numbers, nl_atom_serial, crd, old_crd, need_refresh_flag, \
                refresh_count, velocity

    start = time.time()
    compiler_time = 0
    save_path = args_opt.o
    simulation.Main_Initial()
    nl_atom_numbers, nl_atom_serial, crd, old_crd, need_refresh_flag, refresh_count, velocity =\
    simulation.nl_atom_numbers, simulation.nl_atom_serial, simulation.crd, simulation.old_crd, \
    simulation.need_refresh_flag, simulation.refresh_count, simulation.velocity
    for steps in range(simulation.md_info.step_limit):
        print_step = steps % simulation.ntwx
        if steps == simulation.md_info.step_limit - 1:
            print_step = 0
        temperature, total_potential_energy, sigma_of_bond_ene, sigma_of_angle_ene, sigma_of_dihedral_ene, \
        nb14_lj_energy_sum, nb14_cf_energy_sum, LJ_energy_sum, ee_ene, nl_atom_numbers, nl_atom_serial, crd, \
        old_crd, need_refresh_flag, refresh_count, velocity = construct(nl_atom_numbers, nl_atom_serial, crd, old_crd,
                                                                        need_refresh_flag, refresh_count, velocity)

        if steps == 0:
            compiler_time = time.time()
        if steps % simulation.ntwx == 0 or steps == simulation.md_info.step_limit - 1:
            simulation.Main_Print(steps, temperature, total_potential_energy, sigma_of_bond_ene, sigma_of_angle_ene,
                                  sigma_of_dihedral_ene, nb14_lj_energy_sum, nb14_cf_energy_sum, LJ_energy_sum, ee_ene)

    end = time.time()
    print("Main time(s):", end - start)
    print("Main time(s) without compiler:", end - compiler_time)
    simulation.Main_Destroy()
