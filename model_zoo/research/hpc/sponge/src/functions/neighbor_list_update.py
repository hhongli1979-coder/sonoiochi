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
'''neighbor list update'''
from mindspore import numpy as np
from mindspore import ops, Tensor
from .common import get_periodic_displacement, get_range_tensor, get_neighbour_index
from .crd_to_uint_crd import crd_to_uint_crd

step = Tensor(1, np.int32)

def not_excluded_mask(atom_numbers, excluded_list_start, excluded_list, excluded_numbers):
    not_excluded = np.full((atom_numbers, atom_numbers), True, np.bool_)
    for i, v in enumerate(excluded_list_start):
        if excluded_numbers[i] > 0:
            excluded_serial = excluded_list[ops.tensor_range(v, v + excluded_numbers[i], step)]
            not_excluded[i, excluded_serial] = False
    return not_excluded


def find_atom_neighbors(atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_skin_square):
    dr = get_periodic_displacement(uint_crd, np.expand_dims(uint_crd, -2), uint_dr_to_dr_cof)
    dr2 = np.sum(dr ** 2, -1)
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
    crd = np.where(crd < 0, crd + box_length, crd)
    crd = np.where(crd > box_length, crd - box_length, crd)
    return crd


def find_atom_in_grid_serial(grid_length_inverse, crd, grid_N, Nxy, atom_in_grid_serial):
    grid_idx = (crd * grid_length_inverse).astype(np.int32)
    grid_idx = np.where(grid_idx < grid_N, grid_idx, 0)
    atom_in_grid_serial = grid_idx[..., 2] * Nxy + grid_idx[..., 1] * grid_N[0] + grid_idx[..., 0]
    return atom_in_grid_serial


def neighbor_list_update(
        grid_numbers, atom_numbers, not_first_time, Nxy, excluded_atom_numbers,
        cutoff_square, half_skin_square, cutoff_with_skin, half_cutoff_with_skin, cutoff_with_skin_square,
        refresh_interval, cutoff, skin, max_atom_in_grid_numbers, max_neighbor_numbers,
        atom_numbers_in_grid_bucket, bucket, crd, box_length, grid_N, grid_length_inverse, atom_in_grid_serial,
        old_crd, crd_to_uint_crd_cof, uint_crd, gpointer, nl_atom_numbers, nl_atom_serial, uint_dr_to_dr_cof,
        not_excluded, need_refresh_flag, refresh_count):
    '''neighbor list update'''
    half_crd_to_uint_crd_cof = 0.5 * crd_to_uint_crd_cof
    if not_first_time:
        if refresh_interval > 0:
            refresh_cond = (refresh_count % refresh_interval) == 0
            trans_vec = np.full(3, -skin, np.float32)
            crd = np.where(refresh_cond, crd + trans_vec, crd)
            crd = np.where(refresh_cond, crd_periodic_map(crd, box_length), crd)
            crd = np.where(refresh_cond, crd - trans_vec, crd)
            old_crd = np.where(refresh_cond, crd, old_crd)

            uint_crd = np.where(refresh_cond,
                                crd_to_uint_crd(half_crd_to_uint_crd_cof, crd).astype(np.int32),
                                uint_crd.astype(np.int32)).astype(np.uint32)

            nl_mask = find_atom_neighbors(
                atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_square)

            nl_atom_numbers_updated, nl_atom_serial_updated = delete_excluded_atoms_serial_in_neighbor_list(
                atom_numbers, max_neighbor_numbers, nl_mask, not_excluded)
            nl_atom_numbers = np.where(refresh_cond, nl_atom_numbers_updated, nl_atom_numbers)
            nl_atom_serial = np.where(refresh_cond, nl_atom_serial_updated, nl_atom_serial)

            refresh_count += 1
        else:
            r1 = crd - old_crd
            r1_2 = np.sum(r1, -1)
            if (r1_2 > half_skin_square).any():
                trans_vec = np.full(3, skin, np.float32)
                crd += trans_vec
                crd = crd_periodic_map(crd, box_length)
                crd -= trans_vec
                old_crd[...] = crd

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
        old_crd[...] = crd

        uint_crd = crd_to_uint_crd(half_crd_to_uint_crd_cof, crd)

        nl_mask = find_atom_neighbors(
            atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_with_skin_square)

        nl_atom_numbers, nl_atom_serial = delete_excluded_atoms_serial_in_neighbor_list(
            atom_numbers, max_neighbor_numbers, nl_mask, not_excluded)

    return nl_atom_numbers, nl_atom_serial, crd, old_crd, need_refresh_flag, refresh_count
