import numpy as onp
from mindspore import numpy as np
from mindspore import ops, Tensor, Parameter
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

    crd[:, 0] = np.where(crd_x < 0, crd_x + box_length_x, crd_x)
    crd_x = crd[:, 0]
    crd[:, 0] = np.where(crd_x > box_length_x, crd_x - box_length_x, crd_x)

    crd[:, 1] = np.where(crd_y < 0, crd_y + box_length_y, crd_y)
    crd_y = crd[:, 1]
    crd[:, 1] = np.where(crd_y > box_length_y, crd_y - box_length_y, crd_y)

    crd[:, 2] = np.where(crd_z < 0, crd_z + box_length_z, crd_z)
    crd_z = crd[:, 2]
    crd[:, 2] = np.where(crd_z > box_length_z, crd_z - box_length_z, crd_z)

    return crd


def find_atom_in_grid_serial(grid_length_inverse, crd, grid_N, Nxy, atom_in_grid_serial):
    grid_idx = (crd * grid_length_inverse).astype(np.int32)
    grid_idx = np.where(grid_idx < grid_N, grid_idx, 0)
    atom_in_grid_serial = grid_idx[..., 2] * Nxy + grid_idx[..., 1] * grid_N[0] + grid_idx[..., 0]
    return atom_in_grid_serial


def neighbor_list_update(grid_numbers, atom_numbers, not_first_time, Nxy, excluded_atom_numbers,
    cutoff_square, half_skin_square, cutoff_with_skin, half_cutoff_with_skin, cutoff_with_skin_square,
    refresh_interval, cutoff, skin, max_atom_in_grid_numbers, max_neighbor_numbers,
    atom_numbers_in_grid_bucket, bucket, crd, box_length, grid_N, grid_length_inverse, atom_in_grid_serial,
    old_crd, crd_to_uint_crd_cof, uint_crd, gpointer, nl_atom_numbers, nl_atom_serial, uint_dr_to_dr_cof,
    not_excluded, need_refresh_flag, refresh_count):
    half_crd_to_uint_crd_cof = 0.5 * crd_to_uint_crd_cof
    if not_first_time:
        if refresh_interval > 0:
            if refresh_count % refresh_interval == 0:
                trans_vec = np.full(3, -skin, np.float32)
                crd += trans_vec
                crd = crd_periodic_map(crd, box_length)
                crd -= trans_vec
                old_crd[...] = crd

                uint_crd = crd_to_uint_crd(half_crd_to_uint_crd_cof, crd)

                nl_mask = find_atom_neighbors(
                    atom_numbers, uint_crd, uint_dr_to_dr_cof, cutoff_square)

                nl_atom_numbers, nl_atom_serial = delete_excluded_atoms_serial_in_neighbor_list(
                    atom_numbers, max_neighbor_numbers, nl_mask, not_excluded)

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


if __name__ == '__main__':
    for i in range(10):
        with open('/home/huangmengxi/model_zoo/research/hpc/sponge/refresh_neighbor_list_no_[' + str(i) + '].npy', 'rb') as f:
            grid_numbers = onp.load(f).tolist()
            atom_numbers = onp.load(f).tolist()
            not_first_time = onp.load(f).tolist()
            Nxy = onp.load(f).tolist()
            excluded_atom_numbers = onp.load(f).tolist()
            cutoff_square = onp.load(f).tolist()
            half_skin_square = onp.load(f).tolist()
            cutoff_with_skin = onp.load(f).tolist()
            half_cutoff_with_skin = onp.load(f).tolist()
            cutoff_with_skin_square = onp.load(f).tolist()
            refresh_interval = onp.load(f).tolist()
            cutoff = onp.load(f).tolist()
            skin = onp.load(f).tolist()
            max_atom_in_grid_numbers = onp.load(f).tolist()
            max_neighbor_numbers = onp.load(f).tolist()
            atom_numbers_in_grid_bucket = Tensor(onp.load(f))
            bucket = Tensor(onp.load(f))
            crd = Tensor(onp.load(f))
            box_length = Tensor(onp.load(f))
            grid_N = Tensor(onp.load(f))
            grid_length_inverse = Tensor(onp.load(f))
            atom_in_grid_serial = Tensor(onp.load(f))
            old_crd = Tensor(onp.load(f))
            crd_to_uint_crd_cof = Tensor(onp.load(f))
            uint_crd = Tensor(onp.load(f))
            gpointer = Tensor(onp.load(f))
            nl_atom_numbers = Tensor(onp.load(f))
            nl_atom_serial = Tensor(onp.load(f))
            uint_dr_to_dr_cof = Tensor(onp.load(f))
            excluded_list_start = Tensor(onp.load(f))
            excluded_list = Tensor(onp.load(f))
            excluded_numbers = Tensor(onp.load(f))
            need_refresh_flag = Tensor(onp.load(f))
            refresh_count = Tensor(onp.load(f))

        atom_numbers_in_grid_bucket_tensor = Tensor(atom_numbers_in_grid_bucket)
        bucket_tensor = Tensor(bucket)
        crd_tensor = Parameter(Tensor(crd))
        box_length_tensor = Tensor(box_length)
        grid_N_tensor = Tensor(grid_N)
        grid_length_inverse_tensor = Tensor(grid_length_inverse)
        atom_in_grid_serial_tensor = Tensor(atom_in_grid_serial)
        old_crd_tensor = Parameter(Tensor(old_crd))
        crd_to_uint_crd_cof_tensor = Tensor(crd_to_uint_crd_cof)
        uint_crd_tensor = Parameter(Tensor(uint_crd))
        gpointer_tensor = Tensor(gpointer)
        nl_atom_numbers_tensor = Parameter(Tensor(nl_atom_numbers))
        nl_atom_serial_tensor = Parameter(Tensor(nl_atom_serial))
        uint_dr_to_dr_cof_tensor = Tensor(uint_dr_to_dr_cof)
        excluded_list_start_tensor = Tensor(excluded_list_start)
        excluded_list_tensor = Tensor(excluded_list)
        excluded_numbers_tensor = Tensor(excluded_numbers)
        need_refresh_flag_tensor = Tensor(need_refresh_flag)
        refresh_count_tensor = Parameter(Tensor(refresh_count))

        not_excluded = not_excluded_mask(atom_numbers, excluded_list_start, excluded_list, excluded_numbers)

        nl_atom_numbers_actual, nl_atom_serial_actual, crd_actual, old_crd_actual, \
        need_refresh_flag_actual, refresh_count_actual = neighbor_list_update(
            grid_numbers, atom_numbers, not_first_time, Nxy, excluded_atom_numbers,
            cutoff_square, half_skin_square, cutoff_with_skin, half_cutoff_with_skin, cutoff_with_skin_square,
            refresh_interval, cutoff, skin, max_atom_in_grid_numbers, max_neighbor_numbers,
            atom_numbers_in_grid_bucket, bucket, crd, box_length, grid_N, grid_length_inverse, atom_in_grid_serial,
            old_crd, crd_to_uint_crd_cof, uint_crd, gpointer, nl_atom_numbers, nl_atom_serial, uint_dr_to_dr_cof,
            not_excluded, need_refresh_flag, refresh_count)

        neighbor_list_update_op = ops.NeighborListUpdate(
            grid_numbers, atom_numbers, not_first_time, Nxy, excluded_atom_numbers,
            cutoff_square, half_skin_square, cutoff_with_skin, half_cutoff_with_skin, cutoff_with_skin_square,
            refresh_interval, cutoff, skin, max_atom_in_grid_numbers, max_neighbor_numbers)
        res = neighbor_list_update_op(
        atom_numbers_in_grid_bucket_tensor, bucket_tensor, crd_tensor, box_length_tensor, grid_N_tensor,
        grid_length_inverse_tensor, atom_in_grid_serial_tensor, old_crd_tensor, crd_to_uint_crd_cof_tensor,
        uint_crd_tensor, gpointer_tensor, nl_atom_numbers_tensor, nl_atom_serial_tensor,
        uint_dr_to_dr_cof_tensor, excluded_list_start_tensor, excluded_list_tensor, excluded_numbers_tensor,
        need_refresh_flag_tensor, refresh_count_tensor)

        assert (nl_atom_numbers_actual.asnumpy() != nl_atom_numbers_tensor.asnumpy()).sum() <= 1

        for i, j in zip(
            (crd_actual, old_crd_actual, need_refresh_flag_actual, refresh_count_actual),
            (crd_tensor, old_crd_tensor, need_refresh_flag_tensor, refresh_count_tensor)):
            assert (i.asnumpy() == j.asnumpy()).all()

        serial_idx = onp.tile(onp.arange(max_neighbor_numbers), (atom_numbers, 1))
        nl_atom_serial_tensor = onp.where(serial_idx >= nl_atom_numbers_tensor.asnumpy().reshape(-1, 1),
                                    atom_numbers, nl_atom_serial_tensor.asnumpy())

        assert ((onp.sort(nl_atom_serial_actual.asnumpy(), -1) != onp.sort(nl_atom_serial_tensor, -1)).any(-1)).sum() <= 1
