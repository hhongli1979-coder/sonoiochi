# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
from impl.util.platform_adapter import tik
from impl.util.platform_adapter import tbe_platform


class Constant:
    """
    The class for constant
    """
    # max int64
    MAX_INT64 = 2**64 - 1
    TILING_ARG_NUM = 16
    # C0 size
    C0_SIZE = 16
    # batch size
    BATCH_SIZE = 64
    # one block size takes up 32b
    BLOCK_SIZE = 32
    # 1 block has 32// 4 fp32 elements
    FP32_BLOCK_ELES = BLOCK_SIZE // 4
    INT64_BLOCK_ELES = BLOCK_SIZE // 8
    FP32_VEC_REPEAT_MASK = FP32_BLOCK_ELES * 8
    # roi elements nums
    ROI_ELE_NUMS = 6
    ZERO = 0.0
    # reserved ub size
    RESERVED_UB_SIZE = 10240
    # data_move stride limit [0,65535]
    STRIDE_MAX = 65535
    TWO_PI = 2*3.14159265358979


class TbeRoiAlignRotated():
    """

    """
    def __init__(self, features, rois, pooled_height, pooled_width, spatial_scale, sample_num, kernel_name):
        self.tik_instance = tik.Tik()
        self.core_nums = tbe_platform.get_soc_spec(tbe_platform.CORE_NUM)
        self.ub_size_bytes = tbe_platform.get_soc_spec(tbe_platform.UB_SIZE)
        self.tiling_dtype = "int64"
        self.dtype = "float32"
        self.pooled_width = pooled_width
        self.pooled_height = pooled_height
        self.spatial_scale = spatial_scale
        # 只支持>0
        self.sample_num = sample_num
        self.roi_bin_grid_h = self.sample_num
        self.roi_bin_grid_w = self.sample_num
        self.rec_roi_bin_grid_h = 1 / self.roi_bin_grid_h
        self.rec_roi_bin_grid_w = 1 / self.roi_bin_grid_w
        self.count = self.roi_bin_grid_h * self.roi_bin_grid_w
        self.features_shape = features.get("shape")
        self.rois_shape = rois.get("shape")
        self.in_height = self.features_shape[2]
        self.in_width = self.features_shape[3]
        self.c1_num = self.features_shape[1]
        self.rois_n = self.rois_shape[0]
        self.output_shape = [self.rois_n, self.c1_num, self.pooled_height, self.pooled_width, Constant.C0_SIZE]
        self.vec_cal_size = (self.c1_num * Constant.C0_SIZE)
        self.kernel_name = kernel_name

        self.features_gm = self.tik_instance.Tensor(self.dtype,
                                                    self.features_shape,
                                                    name="features_gm",
                                                    scope=tbe_platform.scope_gm)
        self.rois_gm = self.tik_instance.Tensor(self.dtype,
                                                self.rois_shape,
                                                name="rois_gm",
                                                scope=tbe_platform.scope_gm)
        self.output_gm = self.tik_instance.Tensor(self.dtype,
                                                  self.output_shape,
                                                  name="output_gm",
                                                  scope=tbe_platform.scope_gm)
        self.num_per_core = int((self.rois_n + self.core_nums - 1) // self.core_nums)
        self.used_core_num = int((self.rois_n + self.num_per_core - 1) // self.num_per_core)
        self.num_tail_core = int(self.rois_n - (self.used_core_num - 1) * self.num_per_core)    
        self.rois_valid_in_block = self.tik_instance.Scalar(dtype="int32", init_value=Constant.BATCH_SIZE, name="rois_valid_in_block")
        self.rois_valid = self.tik_instance.Scalar(dtype="int32", name="rois_valid")




    def roi_align_rotated_compute_tiling(self):
        """

        """
        tik_instance = self.tik_instance
        with tik_instance.for_range(0, self.core_nums, block_num=self.core_nums) as core_idx:
            self._calc_buffer_scalar_verify()
            with self.tik_instance.if_scope(core_idx < self.used_core_num):
                start_idx = self.tik_instance.Scalar(init_value=core_idx * self.num_per_core,
                                                     dtype="int32",
                                                     name="start_idx")
                with self.tik_instance.if_scope(core_idx == self.used_core_num - 1):
                    self.rois_valid.set_as(self.num_tail_core)
                with self.tik_instance.else_scope():
                    self.rois_valid.set_as(self.num_per_core)
                self._compute_mode_1(start_idx)

    def roi_align_rotated_compute(self):
        """
        """
        tik_instance = self.tik_instance
        self.roi_align_rotated_compute_tiling()

        tik_instance.BuildCCE(kernel_name=self.kernel_name,
                              inputs=[self.features_gm, self.rois_gm],
                              outputs=[self.output_gm])

        return tik_instance

    def _calc_buffer_scalar_verify(self):
        tik_instance = self.tik_instance
        # ub init
        self.rois_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE, Constant.ROI_ELE_NUMS],
                                           name="rois_ub",
                                           scope=tbe_platform.scope_ubuf)
        self.center_w_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE], name="center_w_ub", scope=tbe_platform.scope_ubuf)
        self.center_h_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE], name="center_h_ub", scope=tbe_platform.scope_ubuf)
        self.roi_width_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE], name="roi_width_ub", scope=tbe_platform.scope_ubuf)
        self.roi_height_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE], name="roi_height_ub", scope=tbe_platform.scope_ubuf)
        self.theta_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE], name="theta_ub", scope=tbe_platform.scope_ubuf)
        self.feture_index_fp32 = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                                     name="feture_index_fp32",
                                                     scope=tbe_platform.scope_ubuf)
        self.feture_index_int32 = tik_instance.Tensor("int32", [Constant.BATCH_SIZE],
                                                      name="feture_index_int32",
                                                      scope=tbe_platform.scope_ubuf)
        self.roi_start_h_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                              name="roi_start_h_ub",
                                              scope=tbe_platform.scope_ubuf)
        self.roi_start_w_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                              name="roi_start_w_ub",
                                              scope=tbe_platform.scope_ubuf)
        self.vmax_1_fp32 = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                               name="vmax_0_fp32",
                                               scope=tbe_platform.scope_ubuf)
        self.bin_size_h_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                                  name="bin_size_h_ub",
                                                  scope=tbe_platform.scope_ubuf)
        self.bin_size_w_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                                  name="bin_size_w_ub",
                                                  scope=tbe_platform.scope_ubuf)
        self.cos_fp32_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                                 name="cos_fp32_ub",
                                                 scope=tbe_platform.scope_ubuf)
        self.sin_fp32_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                                 name="sin_fp32_ub",
                                                 scope=tbe_platform.scope_ubuf)
        self.x_power_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                                    name="x_power_ub",
                                                    scope=tbe_platform.scope_ubuf)
        self.iter_value_ub = tik_instance.Tensor(self.dtype, [Constant.BATCH_SIZE],
                                                 name="iter_value_ub",
                                                 scope=tbe_platform.scope_ubuf)
        self.cos_int32_ub = tik_instance.Tensor("int32", [Constant.BATCH_SIZE],
                                                 name="cos_int32_ub",
                                                 scope=tbe_platform.scope_ubuf)


    def _get_feature_data(self, fetures_index, h, w, out_ub):
        tik_instance = self.tik_instance
        gm_offset = (fetures_index * self.c1_num * self.in_height * self.in_width + h * self.in_width + w) * Constant.C0_SIZE
        nburst = self.c1_num
        burst = Constant.C0_SIZE // Constant.FP32_BLOCK_ELES
        src_stride = (self.in_height * self.in_width - 1) * burst
        if (src_stride <= Constant.STRIDE_MAX):
            tik_instance.data_move(out_ub, self.features_gm[gm_offset], 0, nburst, burst, src_stride, 0)
        else:
            with tik_instance.for_range(0, self.c1_num) as data_move_i:
                ub_offset = data_move_i * Constant.C0_SIZE
                gm_offset = (fetures_index * self.c1_num * self.in_height * self.in_width + h * self.in_width +
                             w + data_move_i * self.in_height * self.in_width) * Constant.C0_SIZE
                tik_instance.data_move(out_ub[ub_offset], self.features_gm[gm_offset], 0, 1, burst, 0, 0)


    def _move_sum_out(self, i, j):
        tik_instance = self.tik_instance
        out_ub_offset = (i * self.pooled_width + j) * Constant.C0_SIZE
        nburst = self.c1_num
        burst = Constant.C0_SIZE // Constant.FP32_BLOCK_ELES
        dst_stride = (self.pooled_height * self.pooled_width - 1) * burst
        if(dst_stride <= Constant.STRIDE_MAX):
            tik_instance.data_move(self.out_ub[out_ub_offset], self.sum_out_ub, 0, nburst, burst, 0, dst_stride)
        else:
            with tik_instance.for_range(0, self.c1_num) as data_move_i:
                in_ub_offset = data_move_i * Constant.C0_SIZE
                out_ub_offset = (i * self.pooled_width +
                                 j + data_move_i * self.pooled_height * self.pooled_width) * Constant.C0_SIZE
                tik_instance.data_move(self.out_ub[out_ub_offset], self.sum_out_ub[in_ub_offset], 0, 1, burst, 0, 0)

    def _vec_cal(self, cal_type, cal_ele_nums, dst, src_0, src_1=None, scalar_value=None):
        tik_instance = self.tik_instance
        cal_repeats = cal_ele_nums // Constant.FP32_VEC_REPEAT_MASK
        cal_repeats = cal_ele_nums // Constant.FP32_VEC_REPEAT_MASK
        cal_remain = cal_ele_nums % Constant.FP32_VEC_REPEAT_MASK
        if (cal_repeats > 0):
            if cal_type == "vec_muls":
                tik_instance.vec_muls(Constant.FP32_VEC_REPEAT_MASK, dst, src_0, scalar_value, cal_repeats, 8, 8)
            if cal_type == "vec_add":
                tik_instance.vec_add(Constant.FP32_VEC_REPEAT_MASK, dst, src_0, src_1, cal_repeats, 8, 8, 8)
            if cal_type == "vector_dup":
                tik_instance.vector_dup(Constant.FP32_VEC_REPEAT_MASK, dst, scalar_value, cal_repeats, 1, 8)
        offset = Constant.FP32_VEC_REPEAT_MASK * cal_repeats
        if (cal_remain > 0):
            if cal_type == "vec_muls":
                tik_instance.vec_muls(cal_remain, dst[offset], src_0[offset], scalar_value, 1, 8, 8)
            if cal_type == "vec_add":
                tik_instance.vec_add(cal_remain, dst[offset], src_0[offset], src_1[offset], 1, 8, 8, 8)
            if cal_type == "vector_dup":
                tik_instance.vector_dup(cal_remain, dst, scalar_value, 1, 1, 8)

    def _bilinear_interpolate(self):
        tik_instance = self.tik_instance
        with tik_instance.if_scope(self.x_float <= 0.0):
            self.x_float.set_as(0.0)
        with tik_instance.if_scope(self.y_float <= 0.0):
            self.y_float.set_as(0.0)
        tik_instance.scalar_conv("floor", self.y_low_int, self.y_float)
        tik_instance.scalar_conv("floor", self.x_low_int, self.x_float)
        with tik_instance.if_scope(self.y_low_int >= self.in_height - 1):
            self.y_high_int.set_as(self.in_height - 1)
            self.y_low_int.set_as(self.in_height - 1)
            tik_instance.scalar_conv("none", self.y_float, self.y_low_int)
        with tik_instance.else_scope():
            self.y_high_int.set_as(self.y_low_int + 1)
        with tik_instance.if_scope(self.x_low_int >= self.in_width - 1):
            self.x_high_int.set_as(self.in_width - 1)
            self.x_low_int.set_as(self.in_width - 1)
            tik_instance.scalar_conv("none", self.x_float, self.x_low_int)
        with tik_instance.else_scope():
            self.x_high_int.set_as(self.x_low_int + 1)
        self.ly.set_as(self.y_float - self.y_low_int)
        self.lx.set_as(self.x_float - self.x_low_int)
        self.hy.set_as(1.0 - self.ly)
        self.hx.set_as(1.0 - self.lx)
        w1 = self.hy * self.hx * (1 / self.count)
        w2 = self.hy * self.lx * (1 / self.count)
        w3 = self.ly * self.hx * (1 / self.count)
        w4 = self.ly * self.lx * (1 / self.count)

        self._get_feature_data(self.fetures_index, self.y_low_int, self.x_low_int, self.feature_ub_1)
        self._get_feature_data(self.fetures_index, self.y_low_int, self.x_high_int, self.feature_ub_2)
        self._get_feature_data(self.fetures_index, self.y_high_int, self.x_low_int, self.feature_ub_3)
        self._get_feature_data(self.fetures_index, self.y_high_int, self.x_high_int, self.feature_ub_4)

        self._vec_cal("vec_muls", self.vec_cal_size, self.feature_ub_1, self.feature_ub_1, scalar_value=w1)
        self._vec_cal("vec_muls", self.vec_cal_size, self.feature_ub_2, self.feature_ub_2, scalar_value=w2)
        self._vec_cal("vec_muls", self.vec_cal_size, self.feature_ub_3, self.feature_ub_3, scalar_value=w3)
        self._vec_cal("vec_muls", self.vec_cal_size, self.feature_ub_4, self.feature_ub_4, scalar_value=w4)
        




    def _common_compute(self):
        """

        """
        tik_instance = self.tik_instance
        with tik_instance.for_range(0, self.pooled_height) as ph:
            self.ph_fp.set_as(self.roi_start_h + ph * self.bin_size_h)
            with tik_instance.for_range(0, self.pooled_width) as pw:
                self.pw_fp.set_as(self.roi_start_w + pw * self.bin_size_w)

                self._vec_cal("vector_dup", self.vec_cal_size, self.sum_out_ub, self.sum_out_ub, scalar_value=0.0)
                with tik_instance.for_range(0, self.roi_bin_grid_h) as iy:
                    self.iy_fp.set_as(iy)
                    self.yy.set_as(self.ph_fp + (self.iy_fp + 0.5) * self.bin_size_h * self.rec_roi_bin_grid_h)
                    with tik_instance.for_range(0, self.roi_bin_grid_w) as ix:
                        self.ix_fp.set_as(ix)
                        self.xx.set_as(self.pw_fp + (self.ix_fp + 0.5) * self.bin_size_w * self.rec_roi_bin_grid_w)
                        self.x_float.set_as(self.xx * self.cosscalar_theta - self.yy * self.sinscalar_theta + self.roi_center_w)
                        self.y_float.set_as(self.xx * self.sinscalar_theta + self.yy * self.cosscalar_theta + self.roi_center_h)
                        with tik_instance.if_scope(self.y_float < -1.0):
                            tik_instance.tik_continue()
                        with tik_instance.if_scope(self.y_float > self.in_height):
                            tik_instance.tik_continue()
                        with tik_instance.if_scope(self.x_float < -1.0):
                            tik_instance.tik_continue()
                        with tik_instance.if_scope(self.x_float > self.in_width):
                            tik_instance.tik_continue()
                        self._bilinear_interpolate()

                        self._vec_cal("vec_add", self.vec_cal_size, self.sum_out_ub, self.sum_out_ub, self.feature_ub_1)
                        self._vec_cal("vec_add", self.vec_cal_size, self.sum_out_ub, self.sum_out_ub, self.feature_ub_2)
                        self._vec_cal("vec_add", self.vec_cal_size, self.sum_out_ub, self.sum_out_ub, self.feature_ub_3)
                        self._vec_cal("vec_add", self.vec_cal_size, self.sum_out_ub, self.sum_out_ub, self.feature_ub_4)

                self._move_sum_out(ph, pw)

    def _cos_sin(self):
        tik_instance = self.tik_instance
        # 处理theta
        tik_instance.vec_muls(64, self.cos_fp32_ub, self.theta_ub, 1 / Constant.TWO_PI, 1, 8, 8)
        tik_instance.vec_conv(64, "round", self.cos_int32_ub, self.cos_fp32_ub, 1, 8, 8)
        tik_instance.vec_conv(64, "none", self.cos_fp32_ub, self.cos_int32_ub, 1, 8, 8)
        tik_instance.vec_muls(64, self.cos_fp32_ub, self.cos_fp32_ub, Constant.TWO_PI, 1, 8, 8)
        tik_instance.vec_sub(64, self.theta_ub, self.theta_ub, self.cos_fp32_ub, 1, 8, 8, 8)
        # self.cos_fp32_ub = 1
        tik_instance.vector_dup(64, self.cos_fp32_ub, 1.0, 1, 1, 8)
        # x_power_ub = x*x
        tik_instance.vec_mul(64, self.x_power_ub, self.theta_ub, self.theta_ub, 1, 8, 8, 8)
        # self.cos_fp32_ub_2 = x*-0.5
        tik_instance.vec_muls(64, self.iter_value_ub, self.x_power_ub, -0.5, 1, 8, 8)
        # self.cos_fp32_ub = 1+self.iter_value_ub
        tik_instance.vec_add(64, self.cos_fp32_ub, self.cos_fp32_ub, self.iter_value_ub, 1, 8, 8, 8)
        iter_list = (4, 6, 8, 10, 12, 14)
        for i in iter_list:
            #tbe.vmul(input_x_power, iter_value)
            tik_instance.vec_mul(64, self.iter_value_ub, self.iter_value_ub, self.x_power_ub, 1, 8, 8, 8)
            #iter_value = tbe.vmuls(, -1.0/(i*(i-1)))
            tik_instance.vec_muls(64, self.iter_value_ub, self.iter_value_ub, -1.0/(i*(i-1)), 1, 8, 8)
            tik_instance.vec_add(64, self.cos_fp32_ub, self.cos_fp32_ub, self.iter_value_ub, 1, 8, 8, 8)

        # self.cos_fp32_ub = 1
        tik_instance.vector_dup(64, self.sin_fp32_ub, 1.0, 1, 1, 8)
        # self.sin_fp32_ub_2 = x*-1/6
        tik_instance.vec_muls(64, self.iter_value_ub, self.x_power_ub, -1/6, 1, 8, 8)
        # self.sin_fp32_ub = 1+self.iter_value_ub
        tik_instance.vec_add(64, self.sin_fp32_ub, self.sin_fp32_ub, self.iter_value_ub, 1, 8, 8, 8)
        iter_list = (5, 7, 9, 11, 13, 15)
        for i in iter_list:
            tik_instance.vec_mul(64, self.iter_value_ub, self.iter_value_ub, self.x_power_ub, 1, 8, 8, 8)
            tik_instance.vec_muls(64, self.iter_value_ub, self.iter_value_ub, -1.0/(i*(i-1)), 1, 8, 8)
            tik_instance.vec_add(64, self.sin_fp32_ub, self.sin_fp32_ub, self.iter_value_ub, 1, 8, 8, 8)
        tik_instance.vec_mul(64, self.sin_fp32_ub, self.sin_fp32_ub, self.theta_ub, 1, 8, 8, 8)
        

    def _get_size_paras(self):
        """
        get satart point, bin_size
        """
        tik_instance = self.tik_instance
        tik_instance.vec_muls(64, self.roi_width_ub, self.roi_width_ub, self.spatial_scale, 1, 8, 8)
        tik_instance.vec_muls(64, self.roi_height_ub, self.roi_height_ub, self.spatial_scale, 1, 8, 8)
        tik_instance.vec_muls(64, self.center_h_ub, self.center_h_ub, self.spatial_scale, 1, 8, 8)
        tik_instance.vec_muls(64, self.center_w_ub, self.center_w_ub, self.spatial_scale, 1, 8, 8)

        tik_instance.vector_dup(64, self.vmax_1_fp32, 1.0, 1, 1, 8)
        tik_instance.vec_max(64, self.roi_width_ub, self.roi_width_ub, self.vmax_1_fp32, 1, 8, 8, 8)
        tik_instance.vec_max(64, self.roi_height_ub, self.roi_height_ub, self.vmax_1_fp32, 1, 8, 8, 8)
        tik_instance.vec_muls(64, self.bin_size_h_ub, self.roi_height_ub, 1.0 / self.pooled_height, 1, 8, 8)
        tik_instance.vec_muls(64, self.bin_size_w_ub, self.roi_width_ub, 1.0 / self.pooled_height, 1, 8, 8)

        tik_instance.vec_muls(64, self.roi_start_h_ub, self.roi_height_ub, -0.5, 1, 8, 8)
        tik_instance.vec_muls(64, self.roi_start_w_ub, self.roi_width_ub, -0.5, 1, 8, 8)
        self._cos_sin()


    def _compute_mode_1(self, start_idx):
        """
        """
        tik_instance = self.tik_instance
        rois_batch_num = (self.rois_valid + Constant.BATCH_SIZE - 1) // Constant.BATCH_SIZE
        with tik_instance.if_scope(self.rois_valid != 0):
            with tik_instance.for_range(0, rois_batch_num) as roi_64_number:
                with tik_instance.if_scope(roi_64_number == (rois_batch_num - 1)):
                    self.rois_valid_in_block.set_as(self.rois_valid - roi_64_number * Constant.BATCH_SIZE)
                tik_instance.vector_dup(Constant.BATCH_SIZE, self.center_w_ub, 0.0, 1, 1, 8)
                tik_instance.vector_dup(Constant.BATCH_SIZE, self.center_h_ub, 0.0, 1, 1, 8)
                tik_instance.vector_dup(Constant.BATCH_SIZE, self.roi_width_ub, 0.0, 1, 1, 8)
                tik_instance.vector_dup(Constant.BATCH_SIZE, self.roi_height_ub, 0.0, 1, 1, 8)
                tik_instance.vector_dup(Constant.BATCH_SIZE, self.feture_index_fp32, 0.0, 1, 1, 8)
                tik_instance.vector_dup(Constant.BATCH_SIZE, self.theta_ub, 0.0, 1, 1, 8)
                tik_instance.data_move(
                    self.rois_ub, self.rois_gm[(start_idx + roi_64_number * Constant.BATCH_SIZE) * Constant.ROI_ELE_NUMS], 0, 1,
                    (self.rois_valid_in_block * Constant.ROI_ELE_NUMS + Constant.FP32_BLOCK_ELES - 1) // Constant.FP32_BLOCK_ELES, 0, 0)
                with tik_instance.for_range(0, self.rois_valid_in_block) as j:
                    self.feture_index_fp32[j].set_as(self.rois_ub[j, 0])
                    self.center_w_ub[j].set_as(self.rois_ub[j, 1])
                    self.center_h_ub[j].set_as(self.rois_ub[j, 2])
                    self.roi_width_ub[j].set_as(self.rois_ub[j, 3])
                    self.roi_height_ub[j].set_as(self.rois_ub[j, 4])
                    self.theta_ub[j].set_as(self.rois_ub[j, 5])
                tik_instance.vec_conv(64, "floor", self.feture_index_int32[0], self.feture_index_fp32[0], 1, 8, 8)
                self._get_size_paras()
                with tik_instance.for_range(0, self.rois_valid_in_block, thread_num=2) as roi_idx:
                    self.feature_ub_1 = tik_instance.Tensor(self.dtype, [self.c1_num, Constant.C0_SIZE],
                                                    name="feature_ub_1",
                                                    scope=tbe_platform.scope_ubuf)
                    self.feature_ub_2 = tik_instance.Tensor(self.dtype, [self.c1_num, Constant.C0_SIZE],
                                                    name="feature_ub_2",
                                                    scope=tbe_platform.scope_ubuf)
                    self.feature_ub_3 = tik_instance.Tensor(self.dtype, [self.c1_num, Constant.C0_SIZE],
                                                    name="feature_ub_3",
                                                    scope=tbe_platform.scope_ubuf)
                    self.feature_ub_4 = tik_instance.Tensor(self.dtype, [self.c1_num, Constant.C0_SIZE],
                                                    name="feature_ub_4",
                                                    scope=tbe_platform.scope_ubuf)
                    self.out_ub = tik_instance.Tensor(self.dtype, [self.c1_num,self.pooled_height, 
                                                                   self.pooled_width, Constant.C0_SIZE],
                                                      name="out_ub",
                                                      scope=tbe_platform.scope_ubuf)
                    self.sum_out_ub = tik_instance.Tensor(self.dtype, [self.c1_num, Constant.C0_SIZE],
                                                        name="sum_out_ub",
                                                        scope=tbe_platform.scope_ubuf)
                    out_ub_eles = self.c1_num*self.pooled_height*self.pooled_width*Constant.C0_SIZE
                    
                    self._vec_cal("vector_dup", out_ub_eles, self.out_ub, self.out_ub, scalar_value=0.0)
                    
                    self.move_out_idx = self.tik_instance.Scalar(dtype="int32", name="move_out_idx")
                    self.fetures_index = self.tik_instance.Scalar(dtype="int32", name="fetures_index")
                    self.roi_start_w = self.tik_instance.Scalar(dtype="float32")
                    self.roi_start_h = self.tik_instance.Scalar(dtype="float32")
                    self.bin_size_w = self.tik_instance.Scalar(dtype="float32")
                    self.bin_size_h = self.tik_instance.Scalar(dtype="float32")
                    self.roi_center_w = self.tik_instance.Scalar(dtype="float32")
                    self.roi_center_h = self.tik_instance.Scalar(dtype="float32")
                    self.cosscalar_theta = self.tik_instance.Scalar(dtype="float32")
                    self.sinscalar_theta = self.tik_instance.Scalar(dtype="float32")
                    self.yy = self.tik_instance.Scalar(dtype="float32")
                    self.xx = self.tik_instance.Scalar(dtype="float32")
                    self.y_float = self.tik_instance.Scalar(dtype="float32")
                    self.x_float= self.tik_instance.Scalar(dtype="float32")
                    self.y_low_int = self.tik_instance.Scalar(dtype="int32")
                    self.x_low_int= self.tik_instance.Scalar(dtype="int32")
                    self.y_high_int = self.tik_instance.Scalar(dtype="int32")
                    self.x_high_int= self.tik_instance.Scalar(dtype="int32")
                    self.ly= self.tik_instance.Scalar(dtype="float32")
                    self.lx= self.tik_instance.Scalar(dtype="float32")
                    self.hy= self.tik_instance.Scalar(dtype="float32")
                    self.hx= self.tik_instance.Scalar(dtype="float32")
                    self.ph_fp= self.tik_instance.Scalar(dtype="float32")
                    self.pw_fp= self.tik_instance.Scalar(dtype="float32")
                    self.iy_fp= self.tik_instance.Scalar(dtype="float32")
                    self.ix_fp= self.tik_instance.Scalar(dtype="float32")

                    self.move_out_idx.set_as(start_idx + roi_64_number * Constant.BATCH_SIZE + roi_idx)
                    self.fetures_index.set_as(self.feture_index_int32[roi_idx])
                    self.roi_start_w.set_as(self.roi_start_w_ub[roi_idx])
                    self.roi_start_h.set_as(self.roi_start_h_ub[roi_idx])
                    self.bin_size_w.set_as(self.bin_size_w_ub[roi_idx])
                    self.bin_size_h.set_as(self.bin_size_h_ub[roi_idx])
                    self.roi_center_w.set_as(self.center_w_ub[roi_idx])
                    self.roi_center_h.set_as(self.center_h_ub[roi_idx])
                    self.cosscalar_theta.set_as(self.cos_fp32_ub[roi_idx])
                    self.sinscalar_theta.set_as(self.sin_fp32_ub[roi_idx])
                    self._common_compute()
                    output_gm_offset = self.move_out_idx*out_ub_eles
                    tik_instance.data_move(self.output_gm[output_gm_offset], self.out_ub, 0, 1, out_ub_eles//Constant.FP32_BLOCK_ELES, 0, 0)
                    
