
class Constant:
    """
    The class for constant.
    """
    MAX_INT64 = 2 ** 63 - 1
    EIGHT_BIT = 8
    RESERVED_UB = 1024 * 8
    VNHW_MIN_NUM = 256
    TILING_NUM = 34
    TOPK_THRESHOLD = 16
    MAX_ELE_LAST_LARGE_SIZE = 512
    MERGED_SHAPE_MIN_SIZE = 7
    MERGED_SHAPE_TOTAL_SIZE = 512
    VNHWC_NUM = 256
    BLOCK_NUM = 16

dtype_rate = 2
aicore_num = 32

input_shape = [1, 1, 96, 224]
axis_vec = [3]
is_vconcat_int = 1

import functools

for i in range(len(axis_vec)):
    if (axis_vec[i] < 0):
        axis_vec[i] = axis_vec[i] + len(input_shape)

# append the dim for other dtype
input_shape.append(dtype_rate)

status_vec = []
for i in range(len(input_shape)):
    if i in axis_vec:
        status_vec.append(1)
    else:
        status_vec.append(0)

modified_input = []
modified_axis = []
for i in range(len(input_shape)):
    if (input_shape[i] == 1):
        continue
    else:
        modified_input.append(input_shape[i])
        modified_axis.append(status_vec[i])

merged_shape = []
merged_axis = []
axis_num = 0
previous_status = modified_axis[0]
# modified_input [17, 6, 14, 2]
# modified_axis  [0, 0 , 1, 0]

for i in range(len(modified_axis)):
    if (axis_num == 0):
        axis_num = modified_input[i]
        continue
    if (previous_status == modified_axis[i]):
        axis_num = modified_input[i] * axis_num
        if (i == len(modified_axis) - 1):
            merged_shape.append(axis_num)
            merged_axis.append(modified_axis[i])
        continue
    else:
        merged_shape.append(axis_num)
        axis_num = modified_input[i]
        merged_axis.append(previous_status)
        previous_status = modified_axis[i]
        if (i == len(modified_axis) - 1):
            merged_shape.append(axis_num)
            merged_axis.append(modified_axis[i])


# split dim base on aicore num
if (len(merged_shape) < Constant.MERGED_SHAPE_MIN_SIZE and len(merged_shape) > 0):
    split_dim = 1
    for i in range(aicore_num // 2):
        cu_split_core_dim = aicore_num - i
        if (merged_shape[0] % cu_split_core_dim == 0):
            split_dim = cu_split_core_dim
            break
    if (split_dim != 1 and merged_shape[0] / split_dim != 1):
        merged_shape.insert(0, split_dim)
        merged_shape[1] = int(merged_shape[1] / split_dim)
        axis_status = merged_axis[0]
        merged_axis.insert(0, axis_status)

# after split the core dim, when first is big, will split again
# int64_t total_num = std::accumulate(merged_shape.begin(), merged_shape.end(), 1, std::multiplies<int64_t>());
total_num = functools.reduce(lambda x, y: x*y, merged_shape)
if (len(merged_shape) < Constant.MERGED_SHAPE_MIN_SIZE and total_num / merged_shape[0] < Constant.MERGED_SHAPE_TOTAL_SIZE and
    merged_shape[0] > modified_input[0] and modified_input[0] > aicore_num):
    split_dim = modified_input[0]
    merged_shape.insert(0, split_dim)
    merged_shape[1] = int(merged_shape[1] / split_dim)
    axis_status = merged_axis[0]
    merged_axis.insert(0, axis_status)

max_len = 61440
max_len_for_last_large_size = 512

axis_size = len(merged_axis)
shape_size = len(merged_shape)
tiling_key = None
# charge tiling_key base on last dim size
if (merged_axis[axis_size - 1] == 1):
    if (merged_shape[shape_size - 1] > max_len_for_last_large_size):
        tiling_key = 6
        max_len = max_len_for_last_large_size
    elif (merged_shape[shape_size - 1] <= max_len_for_last_large_size and
            merged_shape[shape_size - 1] > 128):
        tiling_key = 5
    else:
        tiling_key = 4
else:
    if (merged_shape[shape_size - 1] > max_len_for_last_large_size):
        tiling_key = 3
        max_len = max_len_for_last_large_size
    elif (merged_shape[shape_size - 1] <= max_len_for_last_large_size and
            merged_shape[shape_size - 1] > 16 and
            merged_shape[shape_size - 1] % 16 != 0):
        tiling_key = 2
    elif (merged_shape[shape_size - 1] <= max_len_for_last_large_size and
            merged_shape[shape_size - 1] > 16 and
            merged_shape[shape_size - 1] % 16 == 0):
        tiling_key = 1
    else:
        tiling_key = 0

# topk tiling charge
if (merged_shape[shape_size - 1] < Constant.TOPK_THRESHOLD and total_num > 128 and
    is_vconcat_int == 1):
    tiling_key = 11

count = 0
inner_real_count = 0
inner_first_dim = 0
mid_inner_loop = 1
last_align_size = 1
for i in range((shape_size - 1), -1, -1):
    if (count == 0):
        inner_real_count = merged_shape[i]
        count = (merged_shape[i] + Constant.BLOCK_NUM - 1) // Constant.BLOCK_NUM * Constant.BLOCK_NUM
        if (merged_axis[axis_size - 1] == 1):
            if (merged_shape[shape_size - 1] > 128):
                count = (merged_shape[i] + Constant.VNHWC_NUM - 1) // Constant.VNHWC_NUM * Constant.VNHWC_NUM
        last_align_size = count
        continue
    if ((mid_inner_loop + Constant.VNHWC_NUM - 1) / Constant.VNHWC_NUM * Constant.VNHWC_NUM * last_align_size > max_len and
        tiling_key == 4):
        inner_first_dim = i + 1
        break
    # when tiling_key = 11, use topk to reverse, need tatol num of inner_shape[1:] < 2048
    if (tiling_key == 11):
        if (inner_real_count > 2048):
            inner_first_dim = i + 1
            break
    if (count > max_len):
        inner_first_dim = i + 1
        break
    if (i == 0 and inner_real_count > 64):
        inner_first_dim = 1
        break
    mid_inner_loop = mid_inner_loop * merged_shape[i]
    count = count * merged_shape[i]
    inner_real_count = inner_real_count * merged_shape[i]

inner_shape = []
inner_axis = []
outer_shape = []
outer_axis = []
# max process dim numbers is 7
inner_fill_num = 7 - (shape_size - inner_first_dim)
outer_fill_num = 7 - inner_first_dim
inner_real_dims = 0
for i in range(7):
    if (i < inner_fill_num):
        inner_shape.append(1)
        inner_axis.append(0)
    else:
        inner_real_dims = inner_real_dims + 1
        inner_shape.append(merged_shape[i - inner_fill_num + inner_first_dim])
        inner_axis.append(merged_axis[i - inner_fill_num + inner_first_dim])

# modify the inner_shape
if (inner_axis[6] == inner_axis[5] and (tiling_key == 4 or tiling_key == 5)):
    inner_fill_num = inner_fill_num - 1
    inner_axis[4] = inner_axis[5]
    inner_axis[5] = 0
    inner_shape[4] = inner_shape[5]
    inner_shape[5] = 1
    inner_real_dims = inner_real_dims + 1

outer_real_dims = 0
for i in range(7):
    if (i < outer_fill_num):
        outer_shape.append(1)
        outer_axis.append(0)
    else:
        outer_real_dims = outer_real_dims + 1
        outer_shape.append(merged_shape[i - outer_fill_num])
        outer_axis.append(merged_axis[i - outer_fill_num])        

if (inner_shape[6] == 1):
    tiling_key = 0
split_part_num = max_len // (count // inner_shape[inner_fill_num])
print(count, inner_shape[inner_fill_num])
split_dim = inner_shape[inner_fill_num]
if (split_part_num > split_dim):
    split_part_num = split_dim

is_split_axi_reverse  = inner_axis[inner_fill_num]
print(tiling_key,
  inner_shape[0],
  inner_shape[1],
   inner_shape[2],
   inner_shape[3],
   inner_shape[4],
   inner_shape[5],
   inner_shape[6],
   inner_axis[0],
   inner_axis[1],
   inner_axis[2],
   inner_axis[3],
   inner_axis[4],
   inner_axis[5],
   inner_axis[6],
   outer_shape[0],
   outer_shape[1],
   outer_shape[2],
   outer_shape[3],
   outer_shape[4],
   outer_shape[5],
   outer_shape[6],
   outer_axis[0],
   outer_axis[1],
   outer_axis[2],
   outer_axis[3],
   outer_axis[4],
   outer_axis[5],
   outer_axis[6],
   is_split_axi_reverse,
   split_part_num,
   split_dim,
   inner_real_dims,
   outer_real_dims)
