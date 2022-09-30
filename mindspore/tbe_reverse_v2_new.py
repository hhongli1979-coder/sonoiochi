
import functools
from impl import constant_util as constant
from impl.batch_multi_class_nms_topk import sort_within_ub
from impl.util import util_tik_comm_func
from impl.util.platform_adapter import tbe_platform
from impl.util.platform_adapter import tik
from impl.util.platform_adapter import register_operator
from impl.util.platform_adapter import tbe_context
from impl.util.util_common import div_align_scalar as div_align
from impl.util.util_common import ceil_div_scalar as ceil_div


# 'pylint:disable=too-few-public-methods,too-many-instance-attributes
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


# 'pylint: disable=too-many-lines,too-many-instance-attributes,too-many-statements,too-many-arguments,too-many-locals
class ReverseExt2:
    """
    Function: use to store reverse_ext2 schedule parameters
    Modify : 2021-04-09
    """
    def __init__(self, shape_x, dtype_x, axis, kernel_name):
        """
        init scatter_nd base parameters

        Parameters
        ----------
        shape_x: tuple or list
            the shape of input tensor
        dtype_x: string
            the dtype of input tensor
        axis: dict
            the axis list for reverse
        kernel_name: str
            kernel name, default value is "reverse_ext2"

        Returns
        -------
        None
        """
        self.tik_instance = tik.Tik()
        self.aicore_num = tbe_platform.get_soc_spec(tbe_platform.CORE_NUM)
        self.ub_size_bytes = tbe_platform.get_soc_spec(tbe_platform.UB_SIZE) - Constant.RESERVED_UB
        self.shape_x = list(shape_x)
        self.inner_dtype = "float16"
        self.inner_bytes_size = tbe_platform.get_bit_len(self.inner_dtype) // Constant.EIGHT_BIT
        self.input_bytes_size = tbe_platform.get_bit_len(dtype_x) // Constant.EIGHT_BIT
        self.dtype_rate = self.input_bytes_size // self.inner_bytes_size
        self.shape_new = list(shape_x)
        self.shape_new[-1] = self.shape_new[-1]*self.dtype_rate
        self.ub_element_number = self.ub_size_bytes // self.inner_bytes_size
        self.avaliable_ub = self.ub_element_number // 2
        self.block_num = constant.BLOCK_SIZE // self.inner_bytes_size
        self.vector_num = self.block_num * 8
        self.process_num = 0

        self.axis = axis
        self.input_data = self.tik_instance.Tensor(self.inner_dtype, self.shape_new, name="input_data",
                                                   scope=tik.scope_gm)

        self.output_data = self.tik_instance.Tensor(self.inner_dtype, self.shape_new, name="output_data",
                                                    scope=tik.scope_gm)

        # assist data for topk (1023, 1022, 1021 ......  2, 1, 0)
        # assist_data = list(range(2048))
        self.assist_num_gm = self.tik_instance.Tensor(self.inner_dtype, (2048,), name="assist_num_gm",
                                                      scope=tik.scope_gm)

        self.kernel_name = kernel_name
        self.inner_shape_0 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_shape_0")
        self.inner_shape_1 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_shape_1")
        self.inner_shape_2 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_shape_2")
        self.inner_shape_3 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_shape_3")
        self.inner_shape_4 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_shape_4")
        self.inner_shape_5 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_shape_5")
        self.inner_shape_6 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_shape_6")
        self.inner_dividends_0 = self.tik_instance.Scalar(dtype="int64", name="inner_dividends_0")
        self.inner_dividends_1 = self.tik_instance.Scalar(dtype="int64", name="inner_dividends_1")
        self.inner_dividends_2 = self.tik_instance.Scalar(dtype="int64", name="inner_dividends_2")
        self.inner_dividends_3 = self.tik_instance.Scalar(dtype="int64", name="inner_dividends_3")
        self.inner_dividends_4 = self.tik_instance.Scalar(dtype="int64", name="inner_dividends_4")
        self.inner_dividends_5 = self.tik_instance.Scalar(dtype="int64", name="inner_dividends_5")
        self.inner_dividends_6 = self.tik_instance.Scalar(dtype="int64", name="inner_dividends_6")
        self.inner_axis_0 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_axis_0")
        self.inner_axis_1 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_axis_1")
        self.inner_axis_2 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_axis_2")
        self.inner_axis_3 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_axis_3")
        self.inner_axis_4 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_axis_4")
        self.inner_axis_5 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_axis_5")
        self.inner_axis_6 = self.tik_instance.Scalar(dtype="int64", name="tiling_inner_axis_6")

        self.is_split_axi_reverse = self.tik_instance.Scalar("int64", name="tiling_is_split_axi_reverse")
        self.split_part_num = self.tik_instance.Scalar("int64", name="tiling_split_part_num")
        self.split_dim = self.tik_instance.Scalar("int64", name="tiling_split_dim")
        self.tiling_key = self.tik_instance.Scalar("int64", name="tiling_tiling_key")
        self.inner_real_dims = self.tik_instance.Scalar("int64", name="inner_real_dims")
        self.outer_real_dims = self.tik_instance.Scalar("int64", name="outer_real_dims")
        self.outer_shape = self.tik_instance.ScalarArray(dtype="int64", length=7, name="outer_shape",
                                                         init_value=1)

        self.outer_dividends = self.tik_instance.ScalarArray(dtype="int64", length=7, name="outer_dividends",
                                                             init_value=1)
        self.outer_axis = self.tik_instance.ScalarArray(dtype="int64", length=7, name="outer_axis",
                                                        init_value=1)
        self.inner_shape = [
            self.inner_shape_0, self.inner_shape_1, self.inner_shape_2, self.inner_shape_3, self.inner_shape_4,
            self.inner_shape_5, self.inner_shape_6
        ]
        self.inner_dividends = None
        self.inner_total_num_list = None
        self.inner_loop = None
        self.inner_axis = None
        self.move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
        self.current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")

        self.core_outer_num = None
        self.core_outer_start = None
        self.input_data_ub = None
        self.output_data_ub = None
        # max_vnchw_block_num must be 256 align
        self.max_vnchw_block_num = (self.avaliable_ub // 16 // 256) * 256
        self.axis_tmp_scalar = self.tik_instance.Scalar("int64", name="axis_tmp_scalar")
        self.outer_total_num = self.tik_instance.Scalar(dtype="int64", name="outer_total_num")

        # get vconcat support info
        if tbe_platform.api_check_support("tik.vconcat"):
            self.is_vconcat_int = 1
        else:
            self.is_vconcat_int = 0
        self.max_elements = self.max_vnchw_block_num * 16
        self.max_elements_last_large_size = Constant.MAX_ELE_LAST_LARGE_SIZE


    def execute_tilling(self):
        """
        execute_tilling, copy tiling and read
        """
        with self.tik_instance.new_stmt_scope():
            self.set_tiling_param()
        self.inner_total_num_list = []
        for i, _ in enumerate(self.inner_shape):
            inner_shape_offset = self.tik_instance.Scalar(dtype="int64", name="inner_shape_offset_" + str(i))
            inner_shape_offset.set_as(functools.reduce(lambda x, y: x * y, self.inner_shape[0:i + 1]))
            self.inner_total_num_list.append(inner_shape_offset)

    def core_scudule_tilling(self, _core_idx):
        """
        core_scudule_tilling
        """
        self.core_outer_num = self.tik_instance.Scalar("int64", name="core_outer_num")
        self.core_outer_start = self.tik_instance.Scalar("int64", name="core_outer_start")
        outer_num = self.outer_total_num
        self.core_outer_num.set_as((outer_num + self.aicore_num - 1) // self.aicore_num)
        self.core_outer_start.set_as(_core_idx * self.core_outer_num)
        with self.tik_instance.if_scope(outer_num % self.aicore_num != 0):
            with self.tik_instance.if_scope(_core_idx >= (outer_num % self.aicore_num)):
                self.core_outer_num.set_as(self.core_outer_num - 1)
                self.core_outer_start.set_as(_core_idx * self.core_outer_num + outer_num % self.aicore_num)

    def set_tiling_param(self):
        """
        set_tiling_param
        """
        input_shape = self.shape_x
        axis_vec = self.axis

        for i in range(len(axis_vec)):
            if (axis_vec[i] < 0):
                axis_vec[i] = axis_vec[i] + len(input_shape)
        
        # append the dim for other dtype
        input_shape.append(self.dtype_rate)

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
            for i in range(self.aicore_num // 2):
                cu_split_core_dim = self.aicore_num - i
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
            merged_shape[0] > modified_input[0] and modified_input[0] > self.aicore_num):
            split_dim = modified_input[0]
            merged_shape.insert(0, split_dim)
            merged_shape[1] = int(merged_shape[1] / split_dim)
            axis_status = merged_axis[0]
            merged_axis.insert(0, axis_status)

        max_len = self.max_elements
        max_len_for_last_large_size = self.max_elements_last_large_size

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
            self.is_vconcat_int == 1):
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
        split_dim = inner_shape[inner_fill_num]
        if (split_part_num > split_dim):
            split_part_num = split_dim

        self.tiling_key.set_as(tiling_key)
        self.inner_real_dims.set_as(inner_real_dims)
        self.outer_real_dims.set_as(outer_real_dims)
        self.inner_shape_0.set_as(inner_shape[0])
        self.inner_shape_1.set_as(inner_shape[1])
        self.inner_shape_2.set_as(inner_shape[2])
        self.inner_shape_3.set_as(inner_shape[3])
        self.inner_shape_4.set_as(inner_shape[4])
        self.inner_shape_5.set_as(inner_shape[5])
        self.inner_shape_6.set_as(inner_shape[6])

        self.inner_axis_0.set_as(inner_axis[0])
        self.inner_axis_1.set_as(inner_axis[1])
        self.inner_axis_2.set_as(inner_axis[2])
        self.inner_axis_3.set_as(inner_axis[3])
        self.inner_axis_4.set_as(inner_axis[4])
        self.inner_axis_5.set_as(inner_axis[5])
        self.inner_axis_6.set_as(inner_axis[6])

        self.outer_shape[0].set_as(outer_shape[0])
        self.outer_shape[1].set_as(outer_shape[1])
        self.outer_shape[2].set_as(outer_shape[2])
        self.outer_shape[3].set_as(outer_shape[3])
        self.outer_shape[4].set_as(outer_shape[4])
        self.outer_shape[5].set_as(outer_shape[5])
        self.outer_shape[6].set_as(outer_shape[6])

        self.outer_axis[0].set_as(outer_axis[0])
        self.outer_axis[1].set_as(outer_axis[1])
        self.outer_axis[2].set_as(outer_axis[2])
        self.outer_axis[3].set_as(outer_axis[3])
        self.outer_axis[4].set_as(outer_axis[4])
        self.outer_axis[5].set_as(outer_axis[5])
        self.outer_axis[6].set_as(outer_axis[6])

        self.is_split_axi_reverse.set_as(inner_axis[inner_fill_num])
        self.split_part_num.set_as(split_part_num)
        self.split_dim.set_as(split_dim)


        self.tik_instance.scalar_max(self.inner_real_dims, self.inner_real_dims, 2)
        # update outer_shape/outer_axis with real dims
        with self.tik_instance.for_range(0, self.outer_real_dims) as real_idx:
            self.outer_shape[real_idx].set_as(self.outer_shape[7 - self.outer_real_dims + real_idx])
            self.outer_axis[real_idx].set_as(self.outer_axis[7 - self.outer_real_dims + real_idx])

        # update outer_dividends for case than last dim do not reverse
        self.axis_tmp_scalar.set_as(1)
        with self.tik_instance.for_range(0, self.outer_real_dims) as real_idx:
            dividends_idx = self.outer_real_dims - 1 - real_idx
            self.outer_dividends[dividends_idx].set_as(self.axis_tmp_scalar)
            self.axis_tmp_scalar.set_as(self.axis_tmp_scalar * self.outer_shape[dividends_idx])
        # update outer_dividends for case than last dim do not reverse end
        self.outer_total_num.set_as(self.axis_tmp_scalar)

    def axis_compute_for_new(self, index, current_index, move_out_index, loop_shape, axies, dividends):
        """
        axis_compute_for_new
        """
        current_index.set_as(self.outer_axis[0])
        move_out_index.set_as(0)
        # first idx
        idx_tmp_not_axis = (index // dividends[0] * dividends[0]) * (1 - axies[0])
        for axis_id in range(6):
            idx_tmp_not_axis = idx_tmp_not_axis \
                               + ((index % dividends[axis_id]) // dividends[axis_id + 1] * dividends[axis_id + 1]) \
                               * (1 - axies[axis_id + 1])

        idx_tmp_axis = ((loop_shape[0] - 1 - index // dividends[0]) * dividends[0]) * axies[0]
        for axis_id in range(6):
            idx_tmp_axis = idx_tmp_axis \
                           + ((loop_shape[axis_id + 1] - 1 - (index % dividends[axis_id]) // dividends[axis_id + 1])
                              * dividends[axis_id + 1]) * axies[axis_id + 1]
        move_out_index.set_as(move_out_index + idx_tmp_not_axis + idx_tmp_axis)

    def axis_compute(self, index, current_index, move_out_index, loop_shape, axies, dividends):
        """
        axis_compute_for_new
        """
        current_index.set_as(index)
        move_out_index.set_as(0)
        for axis_id in range(7):
            with self.tik_instance.if_scope(axies[axis_id] == 0):
                move_out_index.set_as(move_out_index + current_index // dividends[axis_id] * dividends[axis_id])
            with self.tik_instance.if_scope(axies[axis_id] != 0):
                move_out_index.set_as(move_out_index +
                                      (loop_shape[axis_id] - 1 - current_index // dividends[axis_id]) *
                                      dividends[axis_id])
            current_index.set_as(current_index - current_index // dividends[axis_id] * dividends[axis_id])

    def axis_compute_with_scalar_array(self, index, current_index, move_out_index,
                                       loop_shape, axies, dividends, real_dims):
        """
        axis_compute_with_scalar_array
        """
        current_index.set_as(index)
        move_out_index.set_as(0)
        with self.tik_instance.for_range(0, real_dims) as axis_id:
            self.axis_tmp_scalar.set_as(current_index // dividends[axis_id] * dividends[axis_id])
            with self.tik_instance.if_scope(axies[axis_id] == 0):
                move_out_index.set_as(move_out_index + self.axis_tmp_scalar)
            with self.tik_instance.if_scope(axies[axis_id] != 0):
                move_out_index.set_as(
                    move_out_index
                    + (loop_shape[axis_id] - 1) * dividends[axis_id]
                    - self.axis_tmp_scalar)
            current_index.set_as(current_index - self.axis_tmp_scalar)

    def tiling_rules(self):
        """
        tiling_rules
        tiling_0: do not reverse with last dim, and last dim < 16
        tiling_1: do not reverse with last dim, and last dim is 16 align and < 512
        tiling_2: do not reverse with last dim, and last dim is not 16 align and < 512
        tiling_3: do not reverse with last dim, and last dim > 512
        tiling_4: do reverse with last dim, and last dim < 128
        tiling_5: do reverse with last dim, and last dim > 128 and < 512
        tiling_6: do reverse with last dim, and last dim > 512
        tiling_11: do reverse with topk, when last dim is less
        """
        # apply for scalar array
        self.inner_loop = self.tik_instance.ScalarArray(dtype="int64", length=7, name="inner_loop",
                                                        init_value=self.inner_shape)
        inner_axis = [self.inner_axis_0, self.inner_axis_1, self.inner_axis_2, self.inner_axis_3, self.inner_axis_4,
                      self.inner_axis_5, self.inner_axis_6]
        self.inner_axis = self.tik_instance.ScalarArray(dtype="int64", length=7, name="inner_axis",
                                                        init_value=inner_axis)
        self.inner_dividends = self.tik_instance.ScalarArray(dtype="int64", length=7, name="inner_dividends",
                                                             init_value=1)
        # update inner_loop with real dims
        with self.tik_instance.for_range(0, self.inner_real_dims) as real_idx:
            self.inner_loop[real_idx].set_as(self.inner_loop[7 - self.inner_real_dims + real_idx])
            self.inner_axis[real_idx].set_as(self.inner_axis[7 - self.inner_real_dims + real_idx])

        # add new performance case: use proposal topk to reverse
        self.axis_tmp_scalar.set_as(1)
        with self.tik_instance.for_range(0, self.inner_real_dims) as real_idx:
            dividends_idx = self.inner_real_dims - 1 - real_idx
            self.inner_dividends[dividends_idx].set_as(self.axis_tmp_scalar)
            self.axis_tmp_scalar.set_as(self.axis_tmp_scalar * self.inner_loop[dividends_idx])

        # if inner is less 512 change to tiling 4 or 0
        with self.tik_instance.if_scope(self.outer_real_dims != 0):
            with self.tik_instance.if_scope(tik.all(self.tiling_key == 11, self.axis_tmp_scalar < 512)):
                self.tiling_key.set_as(0)
                with self.tik_instance.if_scope(self.inner_axis_6 == 1):
                    self.tiling_key.set_as(4)
        if self.is_vconcat_int == 1:
            with self.tik_instance.if_scope(self.tiling_key == 11):
                with self.tik_instance.new_stmt_scope():
                    self.tiling_topk_compute()

        # update inner_dividends for case than last dim do not reverse
        self.axis_tmp_scalar.set_as(1)
        with self.tik_instance.for_range(0, self.inner_real_dims - 1) as real_idx:
            inner_dividends_idx = self.inner_real_dims - 2 - real_idx
            self.inner_dividends[inner_dividends_idx].set_as(self.axis_tmp_scalar)
            self.axis_tmp_scalar.set_as(self.axis_tmp_scalar * self.inner_loop[inner_dividends_idx])
        # update inner_dividends for case than last dim do not reverse end

        max_split_part_num = self.tik_instance.Scalar(dtype="int64", name="max_split_part_num")
        with self.tik_instance.if_scope(self.split_dim == self.inner_total_num_list[-1]):
            self.split_dim.set_as(1)
            self.split_part_num.set_as(1)
        with self.tik_instance.if_scope(self.tiling_key == 0):
            with self.tik_instance.new_stmt_scope():
                mid_split_num = self.inner_total_num_list[-2] // self.split_dim
                max_split_part_num.set_as(self.max_vnchw_block_num // mid_split_num)
                self.tik_instance.scalar_min(self.split_part_num, self.split_dim, max_split_part_num)
                with self.tik_instance.for_range(self.core_outer_start,
                                                 self.core_outer_num + self.core_outer_start) as index:
                    current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
                    move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
                    self.axis_compute_with_scalar_array(
                        index, current_index, move_out_index, self.outer_shape, self.outer_axis,
                        self.outer_dividends, self.outer_real_dims)
                    self.reverse_non_last_axis_small(index, move_out_index)
        with self.tik_instance.if_scope(self.tiling_key == 1):
            with self.tik_instance.new_stmt_scope():
                with self.tik_instance.for_range(self.core_outer_start,
                                                 self.core_outer_num + self.core_outer_start) as index:
                    current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
                    move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
                    self.axis_compute_with_scalar_array(
                        index, current_index, move_out_index, self.outer_shape, self.outer_axis,
                        self.outer_dividends, self.outer_real_dims)
                    self.reverse_non_last_axis_16_aligned(index, move_out_index)
        with self.tik_instance.if_scope(self.tiling_key == 2):
            with self.tik_instance.new_stmt_scope():
                with self.tik_instance.for_range(self.core_outer_start,
                                                 self.core_outer_num + self.core_outer_start) as index:
                    current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
                    move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
                    self.axis_compute_with_scalar_array(
                        index, current_index, move_out_index, self.outer_shape, self.outer_axis,
                        self.outer_dividends, self.outer_real_dims)
                    self.reverse_non_last_axis(index, move_out_index)
        with self.tik_instance.if_scope(self.tiling_key == 3):
            with self.tik_instance.new_stmt_scope():
                self.tiling_reverse_non_last_axis_large_compute()

        # update inner_dividends for case than last dim do reverse
        self.axis_tmp_scalar.set_as(1)
        with self.tik_instance.for_range(0, self.inner_real_dims - 2) as real_idx:
            inner_dividends_idx = self.inner_real_dims - 3 - real_idx
            self.inner_dividends[inner_dividends_idx].set_as(self.axis_tmp_scalar)
            self.axis_tmp_scalar.set_as(self.axis_tmp_scalar * self.inner_loop[inner_dividends_idx])
        # update inner_dividends for case than last dim do reverse end

        with self.tik_instance.if_scope(self.tiling_key == 4):
            with self.tik_instance.new_stmt_scope():
                mid_split_num = self.inner_total_num_list[-2] // self.split_dim
                last_dim_block = ceil_div(self.inner_shape[-1], self.block_num)
                block_num_align = div_align(self.max_vnchw_block_num // last_dim_block,
                                            Constant.VNHW_MIN_NUM, div_mode="floor")
                max_split_part_num.set_as(block_num_align // mid_split_num)
                self.tik_instance.scalar_min(self.split_part_num, self.split_dim, max_split_part_num)
                with self.tik_instance.for_range(self.core_outer_start,
                                                 self.core_outer_num + self.core_outer_start) as index:
                    current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
                    move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
                    self.axis_compute_with_scalar_array(
                        index, current_index, move_out_index, self.outer_shape, self.outer_axis,
                        self.outer_dividends, self.outer_real_dims)
                    self.reverse_small_shape(index, move_out_index)
        with self.tik_instance.if_scope(self.tiling_key == 5):
            with self.tik_instance.new_stmt_scope():
                mid_split_num = self.inner_total_num_list[-2] // self.split_dim
                last_dim_block = div_align(self.inner_shape[-1], Constant.VNHW_MIN_NUM) // self.block_num
                max_split_part_num.set_as(
                    div_align(self.max_vnchw_block_num // last_dim_block, 16, "floor") // mid_split_num)
                self.tik_instance.scalar_min(self.split_part_num, self.split_dim, max_split_part_num)
                with self.tik_instance.for_range(self.core_outer_start,
                                                 self.core_outer_num + self.core_outer_start) as index:
                    current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
                    move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
                    self.axis_compute_with_scalar_array(
                        index, current_index, move_out_index, self.outer_shape, self.outer_axis,
                        self.outer_dividends, self.outer_real_dims)
                    self.large_reverse(index, move_out_index)
        with self.tik_instance.if_scope(self.tiling_key == 6):
            with self.tik_instance.new_stmt_scope():
                with self.tik_instance.for_range(self.core_outer_start,
                                                 self.core_outer_num + self.core_outer_start) as index:
                    current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
                    move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
                    self.axis_compute_with_scalar_array(
                        index, current_index, move_out_index, self.outer_shape, self.outer_axis,
                        self.outer_dividends, self.outer_real_dims)
                    self.reverse_last_axis_large(index, move_out_index)

    def op_run(self):
        """
        op_run: core scedule and cut core
        """
        with self.tik_instance.for_range(0, self.aicore_num, block_num=self.aicore_num) as core_index:
            self.execute_tilling()
            self.core_scudule_tilling(core_index)
            self.tiling_rules()

        opt_config = {"out_of_bound_sync_check": True, "enable_const_fold": True}

        # tbe_context.get_context().add_compile_info("global_variable_link", True)

        # add compile info
        # dtype_rate mean input_dtype byte // inner_dtype(fp16)
        # input_dtype is fp16/int16 dtype_rate == 1
        # input_dtype is fp32/int32 dtype_rate == 2
        
        # tbe_context.get_context().add_compile_info("vars", {
        #     "core_num": self.aicore_num,
        #     "max_elements": self.max_vnchw_block_num * 16,
        #     "max_elements_last_large_size": Constant.MAX_ELE_LAST_LARGE_SIZE,
        #     "dtype_rate": dtype_rate,
        #     "topk_threshold": Constant.TOPK_THRESHOLD,
        #     "is_vconcat": self.is_vconcat_int
        # })
        # print("core_num", self.aicore_num,"max_elements", self.max_vnchw_block_num * 16,
        #     "max_elements_last_large_size", Constant.MAX_ELE_LAST_LARGE_SIZE,
        #     "dtype_rate", dtype_rate,
        #     "topk_threshold", Constant.TOPK_THRESHOLD,
        #     "is_vconcat", self.is_vconcat_int)
        self.tik_instance.BuildCCE(kernel_name=self.kernel_name,
                                   inputs=[self.input_data, self.assist_num_gm],
                                   outputs=[self.output_data],config=opt_config)

        return self.tik_instance

    def reverse_non_last_axis(self, outer_move_in=0, outer_move_out=0):
        """
        reverse_non_last_axis for tiling 2
        """
        self.input_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                      name="input_data_ub",
                                                      scope=tik.scope_ubuf)
        self.output_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                       name="output_data_ub",
                                                       scope=tik.scope_ubuf)
        phase = self.tik_instance.Scalar("int64", name="phase")
        with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
            phase.set_as(self.inner_total_num_list[-2] // self.split_dim * (self.split_dim - self.split_part_num))
        with self.tik_instance.else_scope():
            phase.set_as(0)
        total_num = self.inner_total_num_list[-1]

        move_in_bias = self.tik_instance.Scalar("int32", name="bias")
        move_in_bias.set_as(
            self.inner_total_num_list[-1] // self.split_dim * self.split_part_num)

        loop_times = self.tik_instance.Scalar("int32", name="loop_times")
        loop_times.set_as((self.split_dim + self.split_part_num - 1) // self.split_part_num)

        block_num = self.tik_instance.Scalar("int32", name="block_num")
        block_num.set_as((self.inner_shape[-1] + 15) // 16)
        split_part_num = self.tik_instance.Scalar("int32", name="tmp_split_num")
        split_part_num.set_as(self.split_part_num)
        move_num = self.inner_total_num_list[-2] // self.split_dim * split_part_num
        mid_loop = self.inner_total_num_list[-2] // self.split_dim * split_part_num
        index_lenth = self.inner_total_num_list[-1]

        # for copy_in_info
        stride_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        single_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
        single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)
        with self.tik_instance.for_range(0, loop_times) as split_id:
            bias = self.tik_instance.Scalar("int32", name="bias")
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                split_part_num.set_as(self.split_dim - self.split_part_num * split_id)
                with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
                    phase.set_as(
                        self.inner_total_num_list[-2] // self.split_dim *
                        (self.split_dim - split_part_num))
                with self.tik_instance.else_scope():
                    phase.set_as(0)

                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(0)
                with self.tik_instance.else_scope():
                    bias.set_as(total_num - mid_loop * self.inner_shape[-1])
                stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
                single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)
            with self.tik_instance.else_scope():
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(total_num - (split_id + 1) * mid_loop * self.inner_shape[-1])
                with self.tik_instance.else_scope():
                    bias.set_as(split_id * mid_loop * self.inner_shape[-1])

            with self.tik_instance.if_scope(stride_copy > 0):
                with self.tik_instance.for_range(0, 16) as index:
                    self.tik_instance.data_move(self.input_data_ub[index * block_num * 16],
                                                self.input_data[split_id * move_in_bias + outer_move_in * index_lenth
                                                                + index * self.inner_shape[-1]],
                                                0, stride_copy, block_num,
                                                self.inner_shape[-1] - block_num, block_num * 15)
            with self.tik_instance.for_range(0, single_copy) as index:
                self.tik_instance.data_move(
                    self.input_data_ub[index * block_num * 16 + stride_copy * 16 * block_num * 16],
                    self.input_data[split_id * move_in_bias + outer_move_in * index_lenth +
                                    index * self.inner_shape[-1] + stride_copy * 16 * self.inner_shape[-1]],
                    0, 1, block_num, 0, 0)

            current_index = self.tik_instance.Scalar(dtype="int32", name="current_index")
            move_out_index = self.tik_instance.Scalar(dtype="int32", name="move_out_index")
            with self.tik_instance.for_range(0, move_num) as index:
                self.axis_compute_with_scalar_array(
                    index, current_index, move_out_index,
                    self.inner_loop, self.inner_axis, self.inner_dividends,
                    self.inner_real_dims - 1)

                move_out_index = move_out_index - phase
                self.tik_instance.data_move(self.output_data_ub[move_out_index * block_num * 16],
                                            self.input_data_ub[index * block_num * 16], 0, 1, block_num, 0, 0)

            with self.tik_instance.if_scope(move_num % 16 != 0):
                with self.tik_instance.if_scope(move_num // 16 > 0):
                    with self.tik_instance.for_range(0, 16) as index:
                        self.tik_instance.data_move(
                            self.output_data[bias + outer_move_out * index_lenth + index * self.inner_shape[-1]],
                            self.output_data_ub[index * block_num * 16],
                            0, move_num // 16, block_num, block_num * 15, self.inner_shape[-1] - block_num)
                    self.tik_instance.data_move(self.output_data[bias + outer_move_out * index_lenth],
                                                self.output_data_ub, 0, move_num // 16, 1,
                                                block_num * 15 + block_num - 1,
                                                self.inner_shape[-1] - 1)

                with self.tik_instance.for_range(0, move_num % 16 - 1) as index:
                    self.tik_instance.data_move(
                        self.output_data[bias + outer_move_out * index_lenth +
                                         move_num // 16 * 16 * self.inner_shape[-1] + index * self.inner_shape[-1]],
                        self.output_data_ub[(move_num // 16 * 16 + index) * block_num * 16], 0, 1, block_num, 0, 0)
                self.tik_instance.data_move(
                    self.output_data[bias + outer_move_out * index_lenth +
                                     (move_num // 16 * 16 + move_num % 16 - 1) * self.inner_shape[-1]],
                    self.output_data_ub[(move_num // 16 * 16 + move_num % 16 - 1) * block_num * 16],
                    0, 1, block_num - 1, 0, 0)

            with self.tik_instance.else_scope():
                with self.tik_instance.if_scope(move_num // 16 > 0):
                    with self.tik_instance.for_range(0, 15) as index:
                        self.tik_instance.data_move(
                            self.output_data[bias + outer_move_out * index_lenth + index * self.inner_shape[-1]],
                            self.output_data_ub[index * block_num * 16],
                            0, move_num // 16, block_num, block_num * 15, self.inner_shape[-1] - block_num)
                    self.tik_instance.data_move(
                        self.output_data[bias + outer_move_out * index_lenth + 15 * self.inner_shape[-1]],
                        self.output_data_ub[15 * block_num * 16], 0, move_num // 16 - 1,
                        block_num, block_num * 15, self.inner_shape[-1] - block_num)
                    self.tik_instance.data_move(self.output_data[bias + outer_move_out * index_lenth],
                                                self.output_data_ub, 0, move_num // 16, 1,
                                                block_num * 15 + block_num - 1,
                                                self.inner_shape[-1] - 1)

                self.tik_instance.data_move(
                    self.output_data[bias + outer_move_out * index_lenth + self.inner_shape[-1] * (move_num - 1)],
                    self.output_data_ub[(move_num - 1) * block_num * 16], 0, 1, block_num - 1, 0, 0)

            with self.tik_instance.for_range(0, 16) as last_loop:
                self.input_data_ub[last_loop].set_as(self.output_data_ub[(move_num - 1) * block_num * 16 +
                                                                         self.inner_shape[-1] - 16 + last_loop])
            self.tik_instance.data_move(
                self.output_data[bias + outer_move_out * index_lenth + self.inner_shape[-1] * move_num - 16],
                self.input_data_ub, 0, 1, 1, 0, 0)

    def reverse_non_last_axis_16_aligned(self, outer_move_in=0, outer_move_out=0):
        """
        reverse_non_last_axis_16_aligned for tiling 1
        """
        self.input_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                      name="input_data_ub",
                                                      scope=tik.scope_ubuf)
        self.output_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                       name="output_data_ub",
                                                       scope=tik.scope_ubuf)

        phase = self.tik_instance.Scalar("int64", name="phase")
        with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
            phase.set_as(
                self.inner_total_num_list[-2] // self.split_dim *
                (self.split_dim - self.split_part_num))
        with self.tik_instance.else_scope():
            phase.set_as(0)
        total_num = self.inner_total_num_list[-1]

        move_in_bias = self.tik_instance.Scalar("int32", name="bias")
        move_in_bias.set_as(
            self.inner_total_num_list[-1] // self.split_dim * self.split_part_num)

        loop_times = self.tik_instance.Scalar("int32", name="loop_times")
        with self.tik_instance.if_scope(self.split_dim % self.split_part_num == 0):
            loop_times.set_as(self.split_dim // self.split_part_num)
        with self.tik_instance.else_scope():
            loop_times.set_as(self.split_dim // self.split_part_num + 1)

        block_num = self.tik_instance.Scalar("int32", name="block_num")
        with self.tik_instance.if_scope(self.inner_shape[-1] % 16 == 0):
            block_num.set_as(self.inner_shape[-1] // 16)
        with self.tik_instance.else_scope():
            block_num.set_as((self.inner_shape[-1] // 16 + 1))
        split_part_num = self.tik_instance.Scalar("int32", name="tmp_split_num")
        split_part_num.set_as(self.split_part_num)

        with self.tik_instance.for_range(0, loop_times) as split_id:
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                split_part_num.set_as(self.split_dim - self.split_part_num * split_id)
                with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
                    phase.set_as(
                        self.inner_total_num_list[-2] // self.split_dim *
                        (self.split_dim - split_part_num))
                with self.tik_instance.else_scope():
                    phase.set_as(0)

            move_num = self.inner_total_num_list[-2] // self.split_dim * split_part_num
            mid_loop = self.inner_total_num_list[-2] // self.split_dim * split_part_num

            index_lenth = self.inner_total_num_list[-1]

            current_index = self.tik_instance.Scalar(dtype="int32", name="current_index")
            move_out_index = self.tik_instance.Scalar(dtype="int32", name="move_out_index")

            bias = self.tik_instance.Scalar("int32", name="bias")
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(0)
                with self.tik_instance.else_scope():
                    bias.set_as(total_num - mid_loop * self.inner_shape[-1])
            with self.tik_instance.else_scope():
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(total_num - (split_id + 1) * mid_loop * self.inner_shape[-1])
                with self.tik_instance.else_scope():
                    bias.set_as(split_id * mid_loop * self.inner_shape[-1])

            self.tik_instance.data_move(self.input_data_ub,
                                        self.input_data[split_id * move_in_bias + outer_move_in * index_lenth], 0, 1,
                                        move_num * block_num, 0, 0)

            with self.tik_instance.for_range(0, move_num) as index:
                self.axis_compute_with_scalar_array(
                    index, current_index, move_out_index,
                    self.inner_loop, self.inner_axis, self.inner_dividends,
                    self.inner_real_dims - 1)
                move_out_index = move_out_index - phase
                self.tik_instance.data_move(self.output_data_ub[move_out_index * block_num * 16],
                                            self.input_data_ub[index * block_num * 16], 0, 1, block_num, 0, 0)

            self.tik_instance.data_move(self.output_data[bias + outer_move_out * index_lenth], self.output_data_ub, 0,
                                        1, move_num * block_num, 0, 0)

    def reverse_non_last_axis_small(self, outer_move_in=0, outer_move_out=0):
        """
        reverse_non_last_axis_small for tiling 0
        """
        input_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                 name="input_data_ub",
                                                 scope=tik.scope_ubuf)
        output_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                  name="output_data_ub",
                                                  scope=tik.scope_ubuf)

        phase = self.tik_instance.Scalar("int64", name="phase")
        with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
            phase.set_as(
                self.inner_total_num_list[-2] // self.split_dim * (self.split_dim - self.split_part_num))
        with self.tik_instance.else_scope():
            phase.set_as(0)

        total_num = self.inner_total_num_list[-1]

        move_in_bias = self.tik_instance.Scalar("int32", name="move_in_bias")
        move_in_bias.set_as(self.inner_total_num_list[-1] // self.split_dim * self.split_part_num)

        mat_num = self.tik_instance.Scalar("int32", name="mat_num")

        loop_times = self.tik_instance.Scalar("int32", name="loop_times")
        loop_times.set_as(ceil_div(self.split_dim, self.split_part_num))

        block_num = 1
        split_part_num = self.tik_instance.Scalar("int32", name="tmp_split_num")
        split_part_num.set_as(self.split_part_num)

        # for copy_in_info
        stride_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        single_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
        single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)
        with self.tik_instance.for_range(0, loop_times) as split_id:
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                split_part_num.set_as(self.split_dim - self.split_part_num * split_id)
                with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
                    phase.set_as(
                        self.inner_total_num_list[-2] // self.split_dim *
                        (self.split_dim - split_part_num))
                with self.tik_instance.else_scope():
                    phase.set_as(0)
                stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
                single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)

            move_num = self.inner_total_num_list[-2] // self.split_dim * split_part_num
            mid_loop = self.inner_total_num_list[-2] // self.split_dim * split_part_num

            index_lenth = self.inner_total_num_list[-1]

            current_index = self.tik_instance.Scalar(dtype="int32", name="current_index")
            move_out_index = self.tik_instance.Scalar(dtype="int32", name="move_out_index")

            bias = self.tik_instance.Scalar("int32", name="bias")
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(0)
                with self.tik_instance.else_scope():
                    bias.set_as(total_num - mid_loop * self.inner_shape[-1])
            with self.tik_instance.else_scope():
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(total_num - (split_id + 1) * mid_loop * self.inner_shape[-1])
                with self.tik_instance.else_scope():
                    bias.set_as(split_id * mid_loop * self.inner_shape[-1])

            with self.tik_instance.if_scope(stride_copy > 0):
                with self.tik_instance.for_range(0, 16) as index:
                    self.tik_instance.data_move(input_data_ub[index * block_num * 16],
                                                self.input_data[split_id * move_in_bias + outer_move_in * index_lenth
                                                                + index * self.inner_shape[-1]],
                                                0, stride_copy, block_num,
                                                self.inner_shape[-1] - block_num, block_num * 15)
            with self.tik_instance.for_range(0, single_copy) as index:
                self.tik_instance.data_move(
                    input_data_ub[index * block_num * 16 + stride_copy * 16 * 16],
                    self.input_data[split_id * move_in_bias + outer_move_in * index_lenth +
                                    index * self.inner_shape[-1] + stride_copy * 16 * self.inner_shape[-1]],
                    0, 1, block_num, 0, 0)

            with self.tik_instance.for_range(0, move_num) as index:
                self.axis_compute_with_scalar_array(
                    index, current_index, move_out_index,
                    self.inner_loop, self.inner_axis, self.inner_dividends,
                    self.inner_real_dims - 1)
                move_out_index = move_out_index - phase
                self.tik_instance.data_move(output_data_ub[move_out_index * block_num * 16],
                                            input_data_ub[index * block_num * 16], 0, 1, block_num, 0, 0)

            mat_num.set_as((mid_loop + 255) // 256)

            src_list = [output_data_ub[i * 16 * 16 * block_num * mat_num] for i in range(16)]
            dst_list = [input_data_ub[i * 16] for i in range(16)]
            self.tik_instance.vnchwconv(True, False, dst_list, src_list, 16 * block_num * mat_num, 16, 1)

            self.tik_instance.data_move(output_data_ub, input_data_ub, 0, 16 * mat_num, self.inner_shape[-1],
                                        16 - self.inner_shape[-1], 0)

            src_list = [output_data_ub[i * 16] for i in range(16)]
            dst_list = [input_data_ub[i * 16 * self.inner_shape[-1] * mat_num] for i in range(16)]
            self.tik_instance.vnchwconv(True, False, dst_list, src_list, self.inner_shape[-1] * mat_num, 1, 16)

            with self.tik_instance.if_scope(self.inner_total_num_list[-1] > 16):
                move_out_num = mid_loop * self.inner_shape[-1]
                with self.tik_instance.if_scope(move_out_num % 16 == 0):
                    self.tik_instance.data_move(self.output_data[outer_move_out * total_num + bias],
                                                input_data_ub, 0, 1,
                                                move_out_num // 16, 0, 0)
                with self.tik_instance.else_scope():
                    self.tik_instance.data_move(self.output_data[outer_move_out * total_num + bias],
                                                input_data_ub, 0, 1,
                                                move_out_num // 16, 0, 0)
                    with self.tik_instance.for_range(0, 16) as refill_id:
                        input_data_ub[refill_id].set_as(input_data_ub[move_out_num - 16 + refill_id])

                    self.tik_instance.data_move(self.output_data[outer_move_out * total_num
                                                                 + bias + move_out_num - 16],
                                                input_data_ub, 0, 1, 1, 0, 0)
            with self.tik_instance.else_scope():
                self.tik_instance.data_move(self.output_data[outer_move_out * total_num + bias], input_data_ub, 0, 1,
                                            1, 0, 0)

    def tiling_reverse_non_last_axis_large_compute(self):
        """
        tiling_reverse_non_last_axis_large_compute
        base last dim size, run diff staged
        """
        staged_list = (4, 2, 1)
        for i, current_staged in enumerate(staged_list):
            if i == 0:
                pre_staged = self.inner_shape[-1] + 1
            else:
                pre_staged = staged_list[i - 1] * 3200 * 2
            min_staged = 3200 * current_staged * 2
            if i == len(staged_list) - 1:
                min_staged = 0
            # outer loop
            with self.tik_instance.if_scope(tik.all(self.inner_shape[-1] >= min_staged,
                                                    self.inner_shape[-1] < pre_staged)):
                with self.tik_instance.for_range(self.core_outer_start,
                                                 self.core_outer_num + self.core_outer_start) as index:
                    current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
                    move_out_index = self.tik_instance.Scalar(dtype="int64", name="move_out_index")
                    self.axis_compute_with_scalar_array(
                        index, current_index, move_out_index, self.outer_shape, self.outer_axis,
                        self.outer_dividends, self.outer_real_dims)
                    # inner compute
                    self.reverse_non_last_axis_large(index, move_out_index, 3200 * current_staged)

    def reverse_non_last_axis_large(self, outer_move_in=0, outer_move_out=0, process_num=3200):
        """
        reverse_non_last_axis_large for tiling 3
        """
        self.process_num = process_num
        offset_after_first_copy = self.tik_instance.Scalar("int32",
                                                           name="offset_after_first_copy",
                                                           init_value=self.block_num)
        with self.tik_instance.if_scope(self.inner_shape[-1] % self.block_num != 0):
            offset_after_first_copy.set_as(self.inner_shape[-1] % self.block_num)

        data_ub_one_block = self.tik_instance.Tensor(self.inner_dtype, (self.block_num,),
                                                     name="data_ub_one_block",
                                                     scope=tik.scope_ubuf)
        self.tik_instance.data_move(data_ub_one_block, self.input_data[outer_move_in * self.inner_shape[-1]], 0, 1, 1,
                                    0, 0)
        self.tik_instance.data_move(self.output_data[outer_move_out * self.inner_shape[-1]], data_ub_one_block, 0, 1,
                                    1, 0, 0)
        new_copy_num = ((self.inner_shape[-1] - 1) // self.block_num) * self.block_num
        copy_loop = new_copy_num // self.process_num
        copy_tail = new_copy_num % self.process_num

        src_origin_offset = outer_move_in * self.inner_shape[-1] + offset_after_first_copy
        dst_origin_offset = outer_move_out * self.inner_shape[-1] + offset_after_first_copy
        with self.tik_instance.for_range(0, copy_loop, thread_num=2) as index:
            data_ub = self.tik_instance.Tensor("int16", (self.process_num,), name="data_ub", scope=tik.scope_ubuf)
            self.tik_instance.data_move(data_ub, self.input_data[src_origin_offset + index * self.process_num], 0, 1,
                                        self.process_num // self.block_num, 0, 0)
            self.tik_instance.data_move(self.output_data[dst_origin_offset + index * self.process_num], data_ub, 0, 1,
                                        self.process_num // self.block_num, 0, 0)
        with self.tik_instance.if_scope(copy_tail != 0):
            data_ub_tail = self.tik_instance.Tensor("int16", (self.process_num,),
                                                    name="data_ub_tail",
                                                    scope=tik.scope_ubuf)
            self.tik_instance.data_move(data_ub_tail,
                                        self.input_data[src_origin_offset + copy_loop * self.process_num], 0, 1,
                                        copy_tail // self.block_num, 0, 0)
            self.tik_instance.data_move(self.output_data[dst_origin_offset + copy_loop * self.process_num],
                                        data_ub_tail, 0, 1, copy_tail // self.block_num, 0, 0)

    def reverse_last_axis_large(self, outer_move_in=0, outer_move_out=0):
        """
        reverse_last_axis_large for tiling 6
        """
        self.process_num = 10240
        offset_after_first_copy = self.tik_instance.Scalar("int32",
                                                           name="offset_after_first_copy",
                                                           init_value=self.block_num)
        with self.tik_instance.if_scope(self.inner_shape[-1] % (self.block_num * 16) != 0):
            offset_after_first_copy.set_as(self.inner_shape[-1] % (self.block_num * 16))
        with self.tik_instance.else_scope():
            offset_after_first_copy.set_as(256)

        data_ub_16_block_a = self.tik_instance.Tensor(self.inner_dtype, (self.block_num * 16,),
                                                      name="data_ub_16_block_a",
                                                      scope=tik.scope_ubuf)

        data_ub_16_block_b = self.tik_instance.Tensor(self.inner_dtype, (self.block_num * 16,),
                                                      name="data_ub_16_block_b",
                                                      scope=tik.scope_ubuf)
        self.tik_instance.data_move(data_ub_16_block_a,
                                    self.input_data[(outer_move_in + 1) * self.inner_shape[-1] - 256], 0, 1, 16, 0, 0)

        src_list = [data_ub_16_block_a[i * 16] for i in range(16)]
        dst_list = [data_ub_16_block_b[i * 16] for i in range(15, -1, -1)]
        self.tik_instance.vnchwconv(True, False, dst_list, src_list, 1, 0, 0)

        src_list = [data_ub_16_block_b[i * 16] for i in range(16)]
        dst_list = [data_ub_16_block_a[i * 16] for i in range(15, -1, -1)]
        self.tik_instance.vnchwconv(True, False, dst_list, src_list, 1, 0, 0)

        self.tik_instance.data_move(self.output_data[outer_move_out * self.inner_shape[-1]], data_ub_16_block_a, 0, 1,
                                    16, 0, 0)

        new_copy_num = ((self.inner_shape[-1] - 1) // (self.block_num * 16)) * self.block_num * 16

        copy_loop = new_copy_num // self.process_num
        copy_tail = self.tik_instance.Scalar("int32", name="copy_tail")
        with self.tik_instance.if_scope(new_copy_num < self.process_num):
            copy_tail.set_as(new_copy_num)
        with self.tik_instance.else_scope():
            copy_tail.set_as(new_copy_num % self.process_num)

        with self.tik_instance.for_range(0, copy_loop, thread_num=2) as index:
            data_ub_a = self.tik_instance.Tensor(self.inner_dtype, (self.process_num,),
                                                 name="data_ub_a", scope=tik.scope_ubuf)
            data_ub_b = self.tik_instance.Tensor(self.inner_dtype, (self.process_num,),
                                                 name="data_ub_b", scope=tik.scope_ubuf)
            self.tik_instance.data_move(
                data_ub_a, self.input_data[(outer_move_in + 1) * self.inner_shape[-1] -
                                           (index + 1) * self.process_num - offset_after_first_copy], 0, 1,
                self.process_num // self.block_num, 0, 0)

            src_list = [data_ub_a[i * 16] for i in range(16)]
            dst_list = [data_ub_b[i * 16] for i in range(15, -1, -1)]
            self.tik_instance.vnchwconv(True, False, dst_list, src_list, self.process_num // 256, 16, 16)

            src_list = [data_ub_b[i * 16] for i in range(16)]
            dst_list = [data_ub_a[i * 16] for i in range(15, -1, -1)]
            self.tik_instance.vnchwconv(True, False, dst_list, src_list, self.process_num // 256, 16, 16)

            with self.tik_instance.for_range(0, self.process_num // 256) as reorder_index:
                self.tik_instance.data_move(data_ub_b[(self.process_num // 256 - reorder_index - 1) * 256],
                                            data_ub_a[reorder_index * 256], 0, 1, 16, 0, 0)

            self.tik_instance.data_move(
                self.output_data[outer_move_out * self.inner_shape[-1] + offset_after_first_copy +
                                 index * self.process_num], data_ub_b, 0, 1, self.process_num // self.block_num, 0, 0)

        with self.tik_instance.if_scope(copy_tail != 0):
            copy_tail_vnchw_stride = self.tik_instance.Scalar("int32", name="copy_tail_vnchw_stride", init_value=16)
            with self.tik_instance.if_scope(copy_tail // Constant.VNHW_MIN_NUM == 1):
                copy_tail_vnchw_stride.set_as(0)
            data_ub_tail_a = self.tik_instance.Tensor(self.inner_dtype, (self.process_num,),
                                                      name="data_ub_tail_a",
                                                      scope=tik.scope_ubuf)

            data_ub_tail_b = self.tik_instance.Tensor(self.inner_dtype, (self.process_num,),
                                                      name="data_ub_tail_b",
                                                      scope=tik.scope_ubuf)

            self.tik_instance.data_move(data_ub_tail_a, self.input_data[outer_move_in * self.inner_shape[-1]], 0, 1,
                                        copy_tail // self.block_num, 0, 0)

            src_list = [data_ub_tail_a[i * 16] for i in range(16)]
            dst_list = [data_ub_tail_b[i * 16] for i in range(15, -1, -1)]
            self.tik_instance.vnchwconv(True, False, dst_list, src_list, copy_tail // Constant.VNHW_MIN_NUM,
                                        copy_tail_vnchw_stride, copy_tail_vnchw_stride)

            src_list = [data_ub_tail_b[i * 16] for i in range(16)]
            dst_list = [data_ub_tail_a[i * 16] for i in range(15, -1, -1)]
            self.tik_instance.vnchwconv(True, False, dst_list, src_list, copy_tail // Constant.VNHW_MIN_NUM,
                                        copy_tail_vnchw_stride, copy_tail_vnchw_stride)

            with self.tik_instance.for_range(0, copy_tail // Constant.VNHW_MIN_NUM) as reorder_index:
                self.tik_instance.data_move(
                    data_ub_tail_b[(copy_tail // Constant.VNHW_MIN_NUM - 1 - reorder_index) * 256],
                    data_ub_tail_a[reorder_index * Constant.VNHW_MIN_NUM], 0, 1, 16, 0, 0)

            self.tik_instance.data_move(self.output_data[(outer_move_out + 1) * self.inner_shape[-1] - copy_tail],
                                        data_ub_tail_b, 0, 1, copy_tail // self.block_num, 0, 0)

    def large_reverse(self, outer_move_in=0, outer_move_out=0):
        """
        large_reverse for tiling 5
        """
        self.input_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                      name="input_data_ub",
                                                      scope=tik.scope_ubuf)
        self.output_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                       name="output_data_ub",
                                                       scope=tik.scope_ubuf)

        phase = self.tik_instance.Scalar("int64", name="phase")

        phase.set_as(
            self.inner_total_num_list[-3] // self.split_dim *
            (self.split_dim - self.split_part_num))
        total_num = self.inner_total_num_list[-1]

        move_in_bias = self.tik_instance.Scalar("int32", name="bias")
        move_in_bias.set_as(
            self.inner_total_num_list[-1] // self.split_dim * self.split_part_num)

        loop_times = self.tik_instance.Scalar("int32", name="loop_times")
        loop_times.set_as(ceil_div(self.split_dim, self.split_part_num))

        block_num = self.tik_instance.Scalar("int32", name="block_num")
        with self.tik_instance.if_scope(self.inner_shape[-1] % 256 == 0):
            block_num.set_as(self.inner_shape[-1] // 256 * 16)
        with self.tik_instance.else_scope():
            block_num.set_as((self.inner_shape[-1] // 256 + 1) * 16)

        split_part_num = self.tik_instance.Scalar("int32", name="tmp_split_num")
        split_part_num.set_as(self.split_part_num)
        # for copy_in_info
        stride_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        single_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
        single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)

        move_num = self.tik_instance.Scalar("int32", name="move_num")
        inner_shape_2 = self.tik_instance.Scalar("int32", name="inner_shape_2")
        inner_shape_2.set_as(self.inner_shape[-2])
        move_num.set_as(self.inner_total_num_list[-3] // self.split_dim * split_part_num)
        with self.tik_instance.if_scope(move_num == 0):
            move_num.set_as(1)
            inner_shape_2.set_as(split_part_num)

        # first vnchw repeat stride
        first_vnchw_repeat_stride = self.tik_instance.Scalar("int32", name="first_vnchw_repeat_stride", init_value=16)
        first_vnchw_repeat = self.tik_instance.Scalar("int32", name="first_vnchw_repeat")
        first_vnchw_repeat.set_as(self.inner_total_num_list[-2] // self.split_dim * split_part_num * block_num // 16)
        with self.tik_instance.if_scope(first_vnchw_repeat == 1):
            first_vnchw_repeat_stride.set_as(0)

        with self.tik_instance.for_range(0, loop_times) as split_id:
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                split_part_num.set_as(self.split_dim - self.split_part_num * split_id)
                phase.set_as(
                    self.inner_total_num_list[-3] // self.split_dim *
                    (self.split_dim - split_part_num))
                stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
                single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)
                first_vnchw_repeat.set_as(
                    self.inner_total_num_list[-2] // self.split_dim * split_part_num * block_num // 16)
                with self.tik_instance.if_scope(first_vnchw_repeat == 1):
                    first_vnchw_repeat_stride.set_as(0)
                move_num.set_as(self.inner_total_num_list[-3] // self.split_dim * split_part_num)
                with self.tik_instance.if_scope(move_num == 0):
                    move_num.set_as(1)
                    inner_shape_2.set_as(split_part_num)

            mid_loop = self.inner_total_num_list[-2] // self.split_dim * split_part_num

            index_lenth = self.inner_total_num_list[-1]

            reorder_pieces = block_num // 16

            current_index = self.tik_instance.Scalar(dtype="int32", name="current_index")
            move_out_index = self.tik_instance.Scalar(dtype="int32", name="move_out_index")
            copy_block_num = (self.inner_shape[-1] + 15) / 16
            with self.tik_instance.if_scope(stride_copy > 0):
                with self.tik_instance.for_range(0, 16) as index:
                    self.tik_instance.data_move(self.input_data_ub[index * block_num * 16],
                                                self.input_data[split_id * move_in_bias + outer_move_in * index_lenth
                                                                + index * self.inner_shape[-1]],
                                                0, stride_copy, copy_block_num,
                                                self.inner_shape[-1] - copy_block_num,
                                                block_num * 16 - copy_block_num)
            with self.tik_instance.for_range(0, single_copy) as index:
                self.tik_instance.data_move(
                    self.input_data_ub[index * block_num * 16 + stride_copy * 16 * block_num * 16],
                    self.input_data[split_id * move_in_bias + outer_move_in * index_lenth +
                                    index * self.inner_shape[-1] + stride_copy * 16 * self.inner_shape[-1]],
                    0, 1, copy_block_num, 0, 0)

            with self.tik_instance.for_range(0, move_num) as index:
                self.axis_compute_with_scalar_array(
                    index, current_index, move_out_index,
                    self.inner_loop, self.inner_axis, self.inner_dividends,
                    self.inner_real_dims - 2)

                move_out_index = move_out_index - phase
                with self.tik_instance.for_range(0, reorder_pieces) as block_index:
                    self.tik_instance.data_move(
                        self.output_data_ub[move_out_index * inner_shape_2 * block_num * 16 +
                                            block_index * 256],
                        self.input_data_ub[index * inner_shape_2 * block_num * 16 +
                                           (reorder_pieces - 1 - block_index) * 256],
                        0, inner_shape_2, 16,
                        (reorder_pieces - 1) * 16, (reorder_pieces - 1) * 16)

            src_list = [self.output_data_ub[i * 16] for i in range(16)]
            dst_list = [self.input_data_ub[i * 16] for i in range(15, -1, -1)]

            self.tik_instance.vnchwconv(False, False, dst_list, src_list,
                                        first_vnchw_repeat, first_vnchw_repeat_stride, first_vnchw_repeat_stride)

            src_list = [self.input_data_ub[i * 16] for i in range(16)]
            dst_list = [self.output_data_ub[i * 16] for i in range(15, -1, -1)]

            self.tik_instance.vnchwconv(False, False, dst_list, src_list,
                                        first_vnchw_repeat, first_vnchw_repeat_stride, first_vnchw_repeat_stride)

            bias = self.tik_instance.Scalar("int32", name="bias")
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(0)
                with self.tik_instance.else_scope():
                    bias.set_as(total_num - mid_loop * self.inner_shape[-1])
            with self.tik_instance.else_scope():
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(total_num - (split_id + 1) * mid_loop * self.inner_shape[-1])
                with self.tik_instance.else_scope():
                    bias.set_as(split_id * mid_loop * self.inner_shape[-1])

            with self.tik_instance.if_scope(self.inner_shape[-1] % 256 == 0):
                self.tik_instance.data_move(self.output_data[bias + outer_move_out * index_lenth],
                                            self.output_data_ub,
                                            0, 1, mid_loop * self.inner_shape[-1] // 16, 0, 0)

            with self.tik_instance.else_scope():
                width = self.tik_instance.Scalar(dtype="int32", name="width")
                width.set_as((mid_loop + 15) // 16 * block_num)

                src_list = [self.output_data_ub[i * width * 16] for i in range(16)]
                dst_list = [self.input_data_ub[i * 16] for i in range(16)]
                self.tik_instance.vnchwconv(False, False, dst_list, src_list, width, 16, 1)

                redundant_part = block_num * 16 - self.inner_shape[-1]
                self.tik_instance.data_move(self.output_data_ub, self.input_data_ub[redundant_part * 16], 0,
                                            width // block_num, block_num * 16 - redundant_part, redundant_part, 0)

                adjusted_width = ((width // block_num) * self.inner_shape[-1] // 256 + 1) * 16
                src_list = [self.output_data_ub[i * 16] for i in range(16)]
                dst_list = [self.input_data_ub[i * adjusted_width * 16] for i in range(16)]

                self.tik_instance.vnchwconv(False, False, dst_list, src_list, adjusted_width, 1, 16)

                cols = self.tik_instance.Scalar("int32", name="cols")
                with self.tik_instance.if_scope(mid_loop % 16 == 0):
                    cols.set_as(mid_loop // 16)
                with self.tik_instance.else_scope():
                    cols.set_as(mid_loop // 16 + 1)

                loop = self.tik_instance.Scalar("int32", name="loop")
                with self.tik_instance.if_scope(mid_loop % cols == 0):
                    loop.set_as(mid_loop // cols)
                with self.tik_instance.else_scope():
                    loop.set_as(mid_loop // cols + 1)

                last_row_valid_data = mid_loop - (loop - 1) * cols

                with self.tik_instance.for_range(0, loop - 1) as index:
                    self.tik_instance.data_move(
                        self.output_data[bias + index * cols * self.inner_shape[-1] + outer_move_out * index_lenth],
                        self.input_data_ub[index * adjusted_width * 16], 0, 1, adjusted_width, 0, 0)
                self.tik_instance.data_move(
                    self.output_data[bias + (loop - 1) * cols * self.inner_shape[-1] + outer_move_out * index_lenth],
                    self.input_data_ub[(loop - 1) * adjusted_width * 16], 0, 1,
                    last_row_valid_data * self.inner_shape[-1] // 16, 0, 0)
                move_out_num = adjusted_width * 16 * (loop - 1) + last_row_valid_data * self.inner_shape[-1]
                with self.tik_instance.for_range(0, 16) as refill_id:
                    self.input_data_ub[refill_id].set_as(self.input_data_ub[move_out_num - 16 + refill_id])
                self.tik_instance.data_move(
                    self.output_data[outer_move_out * index_lenth + bias + mid_loop * self.inner_shape[-1] - 16],
                    self.input_data_ub, 0, 1, 1, 0, 0)

    def reverse_small_shape(self, outer_move_in=0, outer_move_out=0):
        """
        reverse_small_shape for tiling 4
        """
        self.input_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                      name="input_data_ub",
                                                      scope=tik.scope_ubuf)
        self.output_data_ub = self.tik_instance.Tensor(self.inner_dtype, (self.avaliable_ub,),
                                                       name="output_data_ub",
                                                       scope=tik.scope_ubuf)
        phase = self.tik_instance.Scalar("int64", name="phase")
        with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
            phase.set_as(
                self.inner_total_num_list[-3] // self.split_dim *
                (self.split_dim - self.split_part_num))
        with self.tik_instance.else_scope():
            phase.set_as(0)
        total_num = self.inner_total_num_list[-1]

        move_in_bias = self.tik_instance.Scalar("int32", name="bias")
        move_in_bias.set_as(
            self.inner_total_num_list[-1] // self.split_dim * self.split_part_num)

        loop_times = self.tik_instance.Scalar("int32", name="loop_times")
        with self.tik_instance.if_scope(self.split_dim % self.split_part_num == 0):
            loop_times.set_as(self.split_dim // self.split_part_num)
        with self.tik_instance.else_scope():
            loop_times.set_as(self.split_dim // self.split_part_num + 1)

        mat_num = self.tik_instance.Scalar("int64", name="mat_num")

        block_num = self.tik_instance.Scalar("int32", name="block_num")
        block_num.set_as((self.inner_shape[-1] + 15) // 16)

        split_part_num = self.tik_instance.Scalar("int32", name="tmp_split_num")
        split_part_num.set_as(self.split_part_num)

        # for copy_in_info
        stride_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        single_copy = self.tik_instance.Scalar("int32", name="stride_copy")
        stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
        single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)

        move_num = self.tik_instance.Scalar("int32", name="move_num")
        inner_shape_2 = self.tik_instance.Scalar("int32", name="inner_shape_2")
        inner_shape_2.set_as(self.inner_shape[-2])
        move_num.set_as(self.inner_total_num_list[-3] // self.split_dim * split_part_num)
        with self.tik_instance.if_scope(move_num == 0):
            move_num.set_as(1)
            inner_shape_2.set_as(split_part_num)

        with self.tik_instance.for_range(0, loop_times) as split_id:
            mid_loop = self.inner_total_num_list[-2] // self.split_dim * split_part_num

            index_lenth = self.inner_total_num_list[-1]

            current_index = self.tik_instance.Scalar(dtype="int32", name="current_index")
            move_out_index = self.tik_instance.Scalar(dtype="int32", name="move_out_index")
            bias = self.tik_instance.Scalar("int32", name="bias")
            bias.set_as(split_id * mid_loop * self.inner_shape[-1])
            with self.tik_instance.if_scope(split_id == loop_times - 1):
                split_part_num.set_as(self.split_dim - self.split_part_num * split_id)
                with self.tik_instance.if_scope(self.is_split_axi_reverse != 0):
                    phase.set_as(
                        self.inner_total_num_list[-3] // self.split_dim *
                        (self.split_dim - split_part_num))
                with self.tik_instance.else_scope():
                    phase.set_as(0)
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(0)
                stride_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) // 16)
                single_copy.set_as((self.inner_total_num_list[-2] // self.split_dim * split_part_num) % 16)
                with self.tik_instance.if_scope(move_num == 0):
                    move_num.set_as(1)
                    inner_shape_2.set_as(split_part_num)
            with self.tik_instance.else_scope():
                with self.tik_instance.if_scope(self.is_split_axi_reverse):
                    bias.set_as(total_num - (split_id + 1) * mid_loop * self.inner_shape[-1])

            with self.tik_instance.if_scope(stride_copy > 0):
                with self.tik_instance.for_range(0, 16) as index:
                    self.tik_instance.data_move(self.input_data_ub[index * block_num * 16],
                                                self.input_data[split_id * move_in_bias + outer_move_in * index_lenth
                                                                + index * self.inner_shape[-1]],
                                                0, stride_copy, block_num,
                                                self.inner_shape[-1] - block_num, block_num * 15)

            with self.tik_instance.for_range(0, single_copy) as index:
                self.tik_instance.data_move(
                    self.input_data_ub[index * block_num * 16 + stride_copy * 16 * block_num * 16],
                    self.input_data[split_id * move_in_bias + outer_move_in * index_lenth +
                                    index * self.inner_shape[-1] + stride_copy * 16 * self.inner_shape[-1]],
                    0, 1, block_num, 0, 0)

            with self.tik_instance.for_range(0, move_num) as index:
                self.axis_compute_with_scalar_array(
                    index, current_index, move_out_index,
                    self.inner_loop, self.inner_axis, self.inner_dividends,
                    self.inner_real_dims - 2)

                move_out_index = move_out_index - phase
                self.tik_instance.data_move(
                    self.output_data_ub[move_out_index * inner_shape_2 * block_num * 16],
                    self.input_data_ub[index * inner_shape_2 * block_num * 16], 0,
                    inner_shape_2 * block_num, 1, 0, 0)

            mat_num.set_as((mid_loop + 255) // 256)

            src_list = [self.output_data_ub[i * 16 * 16 * block_num * mat_num] for i in range(16)]
            dst_list = [self.input_data_ub[i * 16] for i in range(15, -1, -1)]

            last_block_num = self.tik_instance.Scalar("int32", name="block_num")
            last_block_num.set_as(self.inner_shape[-1] - self.inner_shape[-1] // 16 * 16)
            with self.tik_instance.if_scope(self.inner_shape[-1] % 16 == 0):
                last_block_num.set_as(16)

            self.tik_instance.vnchwconv(True, False, dst_list, src_list, 16 * block_num * mat_num, 16, 1)
            with self.tik_instance.for_range(0, block_num - 1) as data_move_index:
                self.tik_instance.data_move(
                    self.output_data_ub[(self.inner_shape[-1] - data_move_index * 16 - 16) * 16],
                    self.input_data_ub[data_move_index * 16 * 16],
                    0, 16 * mat_num, 16, 16 * (block_num - 1), last_block_num + (block_num - 2) * 16)
            self.tik_instance.data_move(self.output_data_ub,
                                        self.input_data_ub[block_num * 16 * 16 - last_block_num * 16], 0, 16 * mat_num,
                                        last_block_num, 16 - last_block_num + (block_num - 1) * 16,
                                        16 * (block_num - 1))

            src_list = [self.output_data_ub[i * 16] for i in range(16)]
            dst_list = [self.input_data_ub[i * 16 * self.inner_shape[-1] * mat_num] for i in range(16)]
            self.tik_instance.vnchwconv(True, False, dst_list, src_list, self.inner_shape[-1] * mat_num, 1, 16)

            move_out_num = mid_loop * self.inner_shape[-1]
            with self.tik_instance.if_scope(self.inner_total_num_list[-1] > 16):
                self.tik_instance.data_move(self.output_data[outer_move_out * total_num + bias],
                                            self.input_data_ub, 0, 1,
                                            move_out_num // 16, 0, 0)
                with self.tik_instance.if_scope(move_out_num % 16 != 0):
                    with self.tik_instance.for_range(0, 16) as refill_id:
                        self.input_data_ub[refill_id].set_as(self.input_data_ub[move_out_num - 16 + refill_id])

                    self.tik_instance.data_move(self.output_data[outer_move_out * total_num
                                                                 + bias + move_out_num - 16],
                                                self.input_data_ub, 0, 1, 1, 0, 0)
            with self.tik_instance.else_scope():
                self.tik_instance.data_move(self.output_data[outer_move_out * total_num + bias],
                                            self.input_data_ub, 0, 1,
                                            (move_out_num + 15) // 16, 0, 0)

        return self.tik_instance

    def gen_assist_data(self, assist_ub, max_topk_size=1024):
        """
        gen_assist_data
        """
        with self.tik_instance.new_stmt_scope():
            inner_loop_tmp = self.tik_instance.ScalarArray(dtype="int64", length=7, name="inner_loop_tmp")
            with self.tik_instance.for_range(0, self.inner_real_dims) as real_idx:
                inner_loop_tmp[real_idx].set_as(self.inner_loop[real_idx])
            inner_loop_tmp[0].set_as(max_topk_size // self.inner_dividends[0])

            assist_ub_copy = self.tik_instance.Tensor(assist_ub.dtype, (max_topk_size,),
                                                      name="assist_ub_copy", scope=tik.scope_ubuf)
            self.tik_instance.data_move(assist_ub_copy, self.assist_num_gm, 0, 1, ceil_div(max_topk_size, 16), 0, 0)

            # self.inner_dividends to ub int32
            inner_dividends_ub_int = self.tik_instance.Tensor("int32", (self.block_num * self.block_num,),
                                                              name="inner_dividends_ub_int", scope=tik.scope_ubuf)
            inner_dividends_ub_fp16 = self.tik_instance.Tensor(assist_ub.dtype, (self.block_num * self.block_num,),
                                                               name="inner_dividends_ub_int", scope=tik.scope_ubuf)
            inner_shape_ub_int = self.tik_instance.Tensor("int32", (self.block_num * self.block_num,),
                                                          name="inner_shape_ub_int", scope=tik.scope_ubuf)

            # init inner_dividends_ub_int to value 0
            util_tik_comm_func.tik_func_vector(self.tik_instance, inner_dividends_ub_int, 0,
                                               self.block_num * self.block_num)

            with self.tik_instance.for_range(0, self.inner_real_dims) as real_idx:
                gen_assist_scalar_32 = self.tik_instance.Scalar("int32", name="gen_assist_scalar_32")
                gen_assist_scalar_32.set_as(inner_loop_tmp[real_idx] - 1)
                util_tik_comm_func.tik_func_vector(self.tik_instance, inner_shape_ub_int[real_idx * self.block_num],
                                                   gen_assist_scalar_32, self.block_num)
                gen_assist_scalar_32.set_as(self.inner_dividends[real_idx])
                util_tik_comm_func.tik_func_vector(self.tik_instance,
                                                   inner_dividends_ub_int[real_idx * self.block_num],
                                                   gen_assist_scalar_32, self.block_num)

            util_tik_comm_func.tik_func_vconv(self.tik_instance, inner_dividends_ub_fp16, inner_dividends_ub_int,
                                              self.block_num * self.block_num)
            assist_ub_tmp1 = self.tik_instance.Tensor(assist_ub.dtype, (max_topk_size,),
                                                      name="assist_ub_tmp1", scope=tik.scope_ubuf)
            assist_ub_int32 = self.tik_instance.Tensor("int32", (max_topk_size,),
                                                       name="assist_ub_int32", scope=tik.scope_ubuf)
            assist_ub_int32_tmp1 = self.tik_instance.Tensor("int32", (max_topk_size,),
                                                            name="assist_ub_int32_tmp1", scope=tik.scope_ubuf)
            assist_ub_int32_tmp2 = self.tik_instance.Tensor("int32", (self.block_num,),
                                                            name="assist_ub_int32_tmp2", scope=tik.scope_ubuf)

            util_tik_comm_func.tik_func_vector(self.tik_instance, assist_ub_int32, 0, max_topk_size)
            with self.tik_instance.for_range(0, self.inner_real_dims) as real_idx:
                util_tik_comm_func.tik_func_vcomple(self.tik_instance, "vdiv",
                                                    assist_ub_tmp1,
                                                    assist_ub_copy,
                                                    inner_dividends_ub_fp16[real_idx * self.block_num],
                                                    max_topk_size,
                                                    src1_blk=0, src1_rep=0)
                util_tik_comm_func.tik_func_vconv(self.tik_instance, assist_ub_int32_tmp1, assist_ub_tmp1,
                                                  max_topk_size, mode="floor")
                util_tik_comm_func.tik_func_vcomple(self.tik_instance, "vmul",
                                                    assist_ub_int32_tmp1,
                                                    assist_ub_int32_tmp1,
                                                    inner_dividends_ub_int[real_idx * self.block_num],
                                                    max_topk_size,
                                                    src1_blk=0, src1_rep=0)
                util_tik_comm_func.tik_func_vconv(self.tik_instance, assist_ub_tmp1, assist_ub_int32_tmp1,
                                                  max_topk_size)
                with self.tik_instance.if_scope(self.inner_axis[real_idx] == 1):
                    util_tik_comm_func.tik_func_vcomple(self.tik_instance, "vmul",
                                                        assist_ub_int32_tmp2,
                                                        inner_shape_ub_int[real_idx * self.block_num],
                                                        inner_dividends_ub_int[real_idx * self.block_num],
                                                        self.block_num)
                    util_tik_comm_func.tik_func_vcomple(self.tik_instance, "vsub",
                                                        assist_ub_int32_tmp1,
                                                        assist_ub_int32_tmp2,
                                                        assist_ub_int32_tmp1,
                                                        max_topk_size, src0_blk=0, src0_rep=0)
                util_tik_comm_func.tik_func_vcomple(self.tik_instance, "vsub",
                                                    assist_ub_copy,
                                                    assist_ub_copy,
                                                    assist_ub_tmp1,
                                                    max_topk_size)
                util_tik_comm_func.tik_func_vcomple(self.tik_instance, "vadd",
                                                    assist_ub_int32,
                                                    assist_ub_int32,
                                                    assist_ub_int32_tmp1,
                                                    max_topk_size)
            util_tik_comm_func.tik_func_vector(self.tik_instance, assist_ub_int32_tmp2, max_topk_size, self.block_num)
            util_tik_comm_func.tik_func_vcomple(self.tik_instance, "vsub",
                                                assist_ub_int32,
                                                assist_ub_int32_tmp2,
                                                assist_ub_int32,
                                                max_topk_size, src0_blk=0, src0_rep=0)
            util_tik_comm_func.tik_func_vconv(self.tik_instance, assist_ub, assist_ub_int32,
                                              max_topk_size)

    def reverse_with_topk(self, max_topk_size=1024, align_num=16):
        """
        reverse_with_topk
        use topi to do reverse
        ex:
            input = [[1,2,3,4,5,6],[11,12,13,14,15,16]] axis = -1
            output = [[6,5,4,3,2,1],[16,15,14,13,12,11]]

            process as follows:
               gen assist score ub  [7,8,9,10,11,12,1,2,3,4,5,6]
               topk input with score ub will get the output
        """
        assist_ub = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size,),
                                             name="assist_ub", scope=tik.scope_ubuf)
        assist_ub_tail = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size,),
                                                  name="assist_ub_tail", scope=tik.scope_ubuf)
        util_tik_comm_func.tik_func_vector(self.tik_instance, assist_ub, -1.0, max_topk_size)
        util_tik_comm_func.tik_func_vector(self.tik_instance, assist_ub_tail, -1.0, max_topk_size)
        # split num in inner loop
        inner_first_dim_cut_num = self.tik_instance.Scalar("int64", name="inner_first_dim_cut_num")
        inner_first_dim_cut_num.set_as(max_topk_size // self.inner_dividends[0])
        inner_first_dim_cut_num.set_as(inner_first_dim_cut_num // align_num * align_num)
        self.tik_instance.scalar_min(inner_first_dim_cut_num, inner_first_dim_cut_num, self.inner_loop[0])
        # gen assist data
        with self.tik_instance.new_stmt_scope():
            assist_ub_tmp = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size,),
                                                     name="assist_ub_tmp", scope=tik.scope_ubuf)
            self.gen_assist_data(assist_ub_tmp, max_topk_size=max_topk_size)
            one_topk_num = inner_first_dim_cut_num * self.inner_dividends[0]
            with self.tik_instance.if_scope(one_topk_num >= self.vector_num):
                self.tik_instance.vmuls(self.vector_num, assist_ub, assist_ub_tmp, 1.0,
                                        one_topk_num // self.vector_num,
                                        1, 1, 8, 8)
            with self.tik_instance.if_scope(one_topk_num % self.vector_num != 0):
                ub_offset = (one_topk_num // self.vector_num) * self.vector_num
                self.tik_instance.vmuls(one_topk_num % self.vector_num,
                                        assist_ub[ub_offset], assist_ub_tmp[ub_offset], 1.0,
                                        1,
                                        1, 1, 8, 8)

        inner_first_dim_cut_last_num = self.tik_instance.Scalar("int64", name="inner_first_dim_cut_last_num")
        inner_first_dim_cut_last_num.set_as(
            ceil_div(self.inner_loop[0] % inner_first_dim_cut_num, align_num) * align_num)
        inner_first_dim_cut_last_offset = self.tik_instance.Scalar("int64", name="inner_first_dim_cut_last_offset")
        inner_first_dim_cut_last_offset.set_as(self.inner_loop[0] - inner_first_dim_cut_last_num)
        # gen tail assist data
        one_topk_num = inner_first_dim_cut_last_num * self.inner_dividends[0]
        with self.tik_instance.if_scope(one_topk_num >= self.vector_num):
            self.tik_instance.vmuls(self.vector_num, assist_ub_tail, assist_ub, 1.0,
                                    one_topk_num // self.vector_num,
                                    1, 1, 8, 8)
        with self.tik_instance.if_scope(one_topk_num % self.vector_num != 0):
            ub_offset = (one_topk_num // self.vector_num) * self.vector_num
            self.tik_instance.vmuls(one_topk_num % self.vector_num,
                                    assist_ub_tail[ub_offset], assist_ub[ub_offset], 1.0,
                                    1,
                                    1, 1, 8, 8)

        inner_first_dim_cut_full_size = self.inner_loop[0] // inner_first_dim_cut_num

        inner_first_dim_cut_full_floor_loop = inner_first_dim_cut_full_size // 4
        inner_first_dim_cut_full_ceil_loop = ceil_div(inner_first_dim_cut_full_size, 4)
        inner_first_dim_cut_full_ceil_tail_size = inner_first_dim_cut_full_size % 4

        def _run_inner_reverse(in_offset, out_offset, reverse_num, do_inner_first_num, ub_list):
            input_ub, topk_ub_1, output_ub, assist_score_ub = ub_list
            # step 1 copy 4 line in ub
            with self.tik_instance.if_scope(self.inner_axis[0] == 0):
                with self.tik_instance.new_stmt_scope(disable_sync=True):
                    with self.tik_instance.for_range(0, do_inner_first_num) as _copy_idx:
                        burst_len = (reverse_num + self.block_num - 1) // self.block_num
                        src_offset = in_offset + _copy_idx * reverse_num
                        self.tik_instance.data_move(input_ub[_copy_idx * max_topk_size],
                                                    self.input_data[src_offset],
                                                    0, 1, burst_len, 0, 0)
            with self.tik_instance.if_scope(self.inner_axis[0] == 1):
                with self.tik_instance.new_stmt_scope(disable_sync=True):
                    with self.tik_instance.for_range(0, do_inner_first_num) as _copy_idx:
                        burst_len = (reverse_num + self.block_num - 1) // self.block_num
                        src_offset = in_offset + _copy_idx * reverse_num
                        input_ub_offset = do_inner_first_num - 1 - _copy_idx
                        self.tik_instance.data_move(input_ub[input_ub_offset * max_topk_size],
                                                    self.input_data[src_offset],
                                                    0, 1, burst_len, 0, 0)
            # step 2 trans to proposal format
            for i in range(4):
                self.tik_instance.vconcat(topk_ub_1, input_ub[max_topk_size * i:], max_topk_size // 16, i)
            self.tik_instance.vconcat(topk_ub_1, assist_score_ub, max_topk_size // 16, 4)
            # step 3 sort proposal ub to a ordered queue
            sort_within_ub(self.tik_instance, topk_ub_1, ceil_div(max_topk_size, 16) * 16)
            # step 4 extract the proposal ub to 4 ub
            for i in range(4):
                self.tik_instance.vextract(output_ub[max_topk_size * i:], topk_ub_1, max_topk_size // 16, i)
            # step 5 copy output to gm
            with self.tik_instance.if_scope(reverse_num % self.block_num == 0):
                with self.tik_instance.new_stmt_scope(disable_sync=True):
                    with self.tik_instance.for_range(0, do_inner_first_num) as _copy_idx:
                        burst_len = reverse_num // self.block_num
                        gm_out_offset = out_offset + _copy_idx * reverse_num
                        self.tik_instance.data_move(self.output_data[gm_out_offset],
                                                    output_ub[_copy_idx * max_topk_size],
                                                    0, 1, burst_len, 0, 0)
            with self.tik_instance.if_scope(reverse_num % self.block_num != 0):
                with self.tik_instance.for_range(0, do_inner_first_num) as _copy_idx:
                    burst_len = reverse_num // self.block_num
                    gm_out_offset = out_offset + _copy_idx * reverse_num
                    self.tik_instance.data_move(self.output_data[gm_out_offset],
                                                output_ub[_copy_idx * max_topk_size],
                                                0, 1, burst_len, 0, 0)
                    tail_block_num = self.tik_instance.Tensor(self.input_data.dtype, (self.block_num,),
                                                              name="tail_block_num", scope=tik.scope_ubuf)
                    with self.tik_instance.for_range(0, self.block_num) as block_idx:
                        tail_block_num[block_idx].set_as(
                            output_ub[_copy_idx * max_topk_size + reverse_num - self.block_num + block_idx])
                    self.tik_instance.data_move(self.output_data[gm_out_offset + reverse_num - self.block_num],
                                                tail_block_num,
                                                0, 1, 1, 0, 0)

        # outer loop
        with self.tik_instance.for_range(self.core_outer_start,
                                         self.core_outer_num + self.core_outer_start) as outer_idx:
            outer_current_index = self.tik_instance.Scalar(dtype="int64", name="current_index")
            outer_move_out_index = self.tik_instance.Scalar(dtype="int64", name="outer_move_out_index")
            self.axis_compute_with_scalar_array(
                outer_idx, outer_current_index, outer_move_out_index, self.outer_shape, self.outer_axis,
                self.outer_dividends, self.outer_real_dims)
            # inner first loop
            with self.tik_instance.for_range(0, inner_first_dim_cut_full_ceil_loop) as inner_first_dim_idx:
                inner_first_in_idx = self.tik_instance.Scalar(dtype="int64", name="inner_first_in_idx")
                inner_first_num = self.tik_instance.Scalar(dtype="int64", name="inner_first_num", init_value=4)
                inner_first_in_idx.set_as(inner_first_dim_idx * inner_first_dim_cut_num * 4)
                inner_first_out_index = self.tik_instance.Scalar(dtype="int64", name="inner_first_out_index")
                inner_first_out_index.set_as(inner_first_in_idx)
                with self.tik_instance.if_scope(inner_first_dim_cut_full_floor_loop == inner_first_dim_idx):
                    inner_first_num.set_as(inner_first_dim_cut_full_ceil_tail_size)
                with self.tik_instance.if_scope(self.inner_axis[0] == 1):
                    inner_first_out_index.set_as(
                        self.inner_loop[0] - (inner_first_in_idx + inner_first_num * inner_first_dim_cut_num))
                    self.tik_instance.scalar_max(inner_first_out_index, inner_first_out_index, 0)
                input_offset = \
                    outer_idx * self.inner_total_num_list[-1] + inner_first_in_idx * self.inner_dividends[0]
                output_offset = \
                    outer_move_out_index * self.inner_total_num_list[-1] \
                    + inner_first_out_index * self.inner_dividends[0]
                process_num = inner_first_dim_cut_num * self.inner_dividends[0]
                input_ub_ping = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size * 4,),
                                                         name="input_ub_ping", scope=tik.scope_ubuf)
                topk_ub_1_ping = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size * 8,),
                                                          name="topk_ub_1_ping", scope=tik.scope_ubuf)
                output_ub_ping = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size * 4,),
                                                          name="output_ub_ping", scope=tik.scope_ubuf)
                ping_ub_list = [input_ub_ping, topk_ub_1_ping, output_ub_ping, assist_ub]
                _run_inner_reverse(input_offset, output_offset, process_num, inner_first_num, ping_ub_list)

            with self.tik_instance.if_scope(inner_first_dim_cut_last_num != 0):
                inner_first_in_idx = inner_first_dim_cut_last_offset
                inner_first_out_index = self.tik_instance.Scalar(dtype="int64", name="inner_first_out_index")
                inner_first_out_index.set_as(inner_first_in_idx)
                with self.tik_instance.if_scope(self.inner_axis[0] == 1):
                    inner_first_out_index.set_as(0)
                input_offset = \
                    outer_idx * self.inner_total_num_list[-1] + inner_first_in_idx * self.inner_dividends[0]
                output_offset = \
                    outer_move_out_index * self.inner_total_num_list[-1] \
                    + inner_first_out_index * self.inner_dividends[0]
                process_num = inner_first_dim_cut_last_num * self.inner_dividends[0]
                input_ub_ping = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size * 4,),
                                                         name="input_ub_ping", scope=tik.scope_ubuf)
                topk_ub_1_ping = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size * 8,),
                                                          name="topk_ub_1_ping", scope=tik.scope_ubuf)
                output_ub_ping = self.tik_instance.Tensor(self.input_data.dtype, (max_topk_size * 4,),
                                                          name="output_ub_ping", scope=tik.scope_ubuf)
                ping_ub_list = [input_ub_ping, topk_ub_1_ping, output_ub_ping, assist_ub_tail]
                _run_inner_reverse(input_offset, output_offset, process_num, 1, ping_ub_list)

    def tiling_topk_compute(self):
        """
        tiling_topk_compute
        """
        align_num = self.tik_instance.Scalar(dtype="int32", name="align_num")
        with self.tik_instance.for_range(0, self.block_num) as _idx:
            align_idx = self.block_num - _idx
            with self.tik_instance.if_scope((self.inner_dividends[0] * align_idx) % self.block_num == 0):
                align_num.set_as(align_idx)

        with self.tik_instance.if_scope(self.inner_dividends[0] * align_num > 1024):
            with self.tik_instance.if_scope(align_num > (2048 // self.inner_dividends[0])):
                align_num.set_as(2048 // self.inner_dividends[0])
            with self.tik_instance.if_scope(align_num > self.inner_loop[0]):
                align_num.set_as(self.inner_loop[0])
            with self.tik_instance.new_stmt_scope():
                self.reverse_with_topk(max_topk_size=2048, align_num=align_num)
        with self.tik_instance.if_scope(self.inner_dividends[0] * align_num <= 1024):
            with self.tik_instance.if_scope(align_num > (1024 // self.inner_dividends[0])):
                align_num.set_as(1024 // self.inner_dividends[0])
            with self.tik_instance.if_scope(align_num > self.inner_loop[0]):
                align_num.set_as(self.inner_loop[0])
            with self.tik_instance.new_stmt_scope():
                self.reverse_with_topk(max_topk_size=1024, align_num=align_num)
