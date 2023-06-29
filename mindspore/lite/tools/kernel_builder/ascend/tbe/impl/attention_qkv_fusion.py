#!/usr/bin/python
# -*- coding: utf-8 -*-
# Copyright 2022 Huawei Technologies Co., Ltd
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
import math
import functools
import numpy as np
from impl.util.attention_qkv_util import Constant
from impl.util.platform_adapter import tbe_platform
from impl.util.platform_adapter import tik
from impl.util.platform_adapter import para_check
from impl.util.platform_adapter import PlatformApi
from impl.swin_transformer_ln_qkv import ceil_div
from impl.swin_transformer_ln_qkv import get_loop_info


def nz_shape_2_nd_shape(shape):
    n1, m1, m0, n0 = shape
    return (m1 * m0, n1 * n0)


# 'pylint: disable=unused-argument,unused-variable,too-many-arguments,too-many-locals
def check_supported(x1, x2, bias, y, transpose_x1, transpose_x2, kernel_name):
    x1_shape = tuple(x1.get("shape"))
    x2_shape = tuple(x2.get("shape"))
    y_shape = tuple(y.get("shape"))
    bias_shape = tuple(bias.get("shape"))

    if len(bias_shape) != 1:
        return False

    if len(x1_shape) != 4 or len(x1_shape) != 5:
        return False

    if len(x2_shape) != 4 or len(x2_shape) != 5:
        return False

    if not transpose_x1:
        x1_k_num, x1_m_num, x1_m0, x1_k0 = x1_shape
    else:
        x1_m_num, x1_k_num, x1_k0, x1_m0 = x1_shape

    if not transpose_x2:
        x2_n_num, x2_k_num, x2_k0, x2_n0 = x2_shape
    else:
        x2_k_num, x2_n_num, x2_n0, x2_k0 = x2_shape

    if x1_k0 != 16 or x1_m0 != 16 or x2_k0 != 16 or x2_n0 != 16:
        return False

    if x1_k_num != x2_k_num:
        return False

    bias_n = bias_shape[0]
    if bias_n != x2_n_num * x2_n0:
        return False

    # check y elements num
    y_nz_shape = (x2_n_num, x1_m_num, x1_m0, x2_n0)
    y_nd_shape = nz_shape_2_nd_shape(y_nz_shape)

    y_nd_elements = functools.reduce(lambda a, b: a * b, y_nd_shape)
    y_elements = functools.reduce(lambda a, b: a * b, y_shape)

    if y_nd_elements != y_elements:
        return False
    return True


class TikComputeInterface:
    def __init__(self, tik_inst):
        self.tik_inst = tik_inst
        self.max_repeat = 255
        self.mask_cmd = {
            "float16": 128,
            "float32": 64
        }

    def start_tik_compute(self, element_num, dtype, func, args=None, begin_index=0):
        mask = self.mask_cmd.get(dtype)
        repeat_num = element_num // mask
        last_num = element_num - repeat_num * mask
        loop_times, last_repeat = get_loop_info(repeat_num, self.max_repeat)
        for loop_index in range(loop_times):
            start_index = loop_index * self.max_repeat * mask + begin_index
            if loop_index != (loop_times - 1):
                func(mask, start_index, self.max_repeat, args)
            else:
                func(mask, start_index, last_repeat, args)
        if last_num != 0:
            start_index = repeat_num * mask + begin_index
            func(last_num, start_index, 1, args)

    def tik_dup(self, mask, start_index, repeat_num, args):
        dst, dup_data = args
        dst_flatten = dst.reshape((dst.size,))
        self.tik_inst.vector_dup(mask, dst_flatten[start_index], dup_data, repeat_num, 1, 8)

    def tik_vconv(self, mask, start_index, repeat_num, args):
        dst, src = args
        dst_flatten = dst.reshape((dst.size,))
        src_flatten = src.reshape((dst.size,))
        if dst.dtype == "float32" and src.dtype == "float16":
            stride_params = [1, 1, 8, 4]
        else:
            stride_params = [1, 1, 4, 8]
        self.tik_inst.vconv(mask, "", dst_flatten[start_index:, ], src_flatten[start_index:, ],
                            repeat_num, *stride_params)


class TilingHelper:
    def __init__(self, x1, x2, bias, y, transpose_x1, transpose_x2, kernel_name):
        self.kernel_name = kernel_name
        # sys info
        self.core_num = tbe_platform.get_soc_spec(tbe_platform.CORE_NUM)
        self.ub_size = PlatformApi.get_soc_spec(PlatformApi.UB_SIZE)
        self.l1_size = PlatformApi.get_soc_spec(PlatformApi.L1_SIZE)
        self.l0a_size = PlatformApi.get_soc_spec(PlatformApi.L0A_SIZE)
        self.l0b_size = PlatformApi.get_soc_spec(PlatformApi.L0B_SIZE)
        self.l0c_size = PlatformApi.get_soc_spec(PlatformApi.L0C_SIZE)

        print(f"core_num: , {self.core_num}, ub_size: {self.ub_size}, l1_size: {self.l1_size}, "
              f"l0a_size: {self.l0a_size}"
              f"l0b_size: {self.l0b_size}"
              f"l0c_size: {self.l0c_size}")

        self.x1_shape = x1.get("shape")
        self.x2_shape = x2.get("shape")
        self.bias_shape = bias.get("shape")
        self.y_shape = y.get("shape")

        if len(self.x1_shape) == 4:
            self.batch_num = 1
        elif len(self.x1_shape) == 5:
            self.batch_num = self.x1_shape[0]

        self.transpose_x1 = transpose_x1
        self.transpose_x2 = transpose_x2
        self.fp16_size = 2

        self.m0 = 16
        self.k0 = 16
        self.n0 = 16

        if not self.transpose_x1:
            self.k_num, self.m_num = self.x1_shape[:2]
        else:
            self.m_num, self.k_num = self.x1_shape[:2]

        if not self.transpose_x2:
            self.n_num = self.x2_shape[0]
        else:
            self.n_num = self.x2_shape[1]

        self.m1 = None
        self.k1 = None
        self.n1 = None
        self.m1_loop = None
        self.m_l1_loop = None
        self.k1_loop = None
        self.k_l1_loop = None
        self.n1_loop = None
        self.n_l1_loop = None

        self.l0c_nz_shape = (self.n_num, self.m_num, self.m0, self.n0)
        print(f"x1_shape: {self.x1_shape}, x2_shape: {self.x2_shape}, "
              f"y_shape: {self.y_shape}, l0c_nz_shape: {self.l0c_nz_shape}")

        # for (m, k) x (k, n), when the m or n is very large, we split m or n to multiple piece
        # for pangu, the m is 1 and n is very big. so we split the n
        self.each_core_n_num = ceil_div(self.n_num, self.core_num)
        self.core_num, self.last_core_n_num = get_loop_info(self.n_num, self.each_core_n_num)
        print(f"n_num: {self.n_num}, self.each_core_n_num: {self.each_core_n_num}")

        self.x1_element = functools.reduce(lambda a, b: a * b, self.x1_shape)
        self.x2_element = functools.reduce(lambda a, b: a * b, self.x2_shape)

        self.bias_element = functools.reduce(lambda a, b: a * b, self.bias_shape)
        self.y_element = functools.reduce(lambda a, b: a * b, self.y_shape)

        self.tiling_compute()

    def tiling_compute(self):
        # ====== aim ======
        # load l1 times less ---> min(k_l1_loop * m_l1_loop * n_l1_loop)
        # m1, k1, n1 large enough

        # ===== limit =====
        # ---- stack limit ----
        # only 32 instruction can be in stack

        # --- mmad limit ---
        # m1 * m0 < 4096 ---> m1 < 256
        # k1 * k0 < 4096 ---> k1 < 256
        # n1 * n0 < 4096 ---> n1 < 256

        # --- l0 space limit ---
        # m1 * k1 * m0 * k0 <= half_l0a(32Kb) // fp16_size ==> m1 * k1 <= 64
        # n1 * k1 * k0 * n0 <= half_l0b // fp16_size ==> n1 * k1 <= 64

        # --- l1 space limit ---
        # m1 * m1_loop * k1 * k1_loop * m0 * k0 + k1 * k1_loop * n1 * n1_loop * k0 * n0 <= half_l1 // fp16_size --->
        # k1 * k1_loop * (m1 * m1_loop + n1 * n1_loop) <= 512 * 1024 // 2 // 256 = 1024
        # k1 * k1_loop * (m1 * m1_loop + n1 * n1_loop) <= 1024

        # k1_loop * (1 + 5 * n1_loop) <= 128
        #

        # m_num == m_l1_loop * m_l1_num ---> m_num == m_l1_loop * m1_loop * m1 == 1
        # k_num == k_l1_loop * k_l1_num ---> k_num == k_l1_loop * k1_loop * k1 == 320
        # each_core_n_num == n_l1_loop * n_l1_num ---> each_core_n_num == n_l1_loop * n1_loop * n1 == 5

        # k_l1_loop * k1_loop == 40
        # n_l1_loop * n1_loop == 1

        if self.x1_shape == (320, 1, 16, 16) and self.x2_shape == (320, 160, 16, 16):
            self.m1 = 1
            self.k1 = 8
            self.n1 = 1

            self.m1_loop = 1
            self.m_l1_loop = 1

            self.k1_loop = 1
            self.k_l1_loop = 40

            self.n1_loop = 5
            self.n_l1_loop = 1
        elif self.x1_shape == (320, 1, 16, 16) and self.x2_shape == (320, 320, 16, 16):
            self.m1 = 1
            self.k1 = 8
            self.n1 = 5

            self.m1_loop = 1
            self.m_l1_loop = 1

            self.k1_loop = 1
            self.k_l1_loop = 40

            self.n1_loop = 1
            self.n_l1_loop = 2
        elif self.x1_shape == (320, 1, 16, 16) and self.x2_shape == (320, 80, 16, 16):
            self.core_num = 20
            self.each_core_n_num = 4

            self.m1 = 1
            self.k1 = 8
            self.n1 = 2

            self.m1_loop = 1
            self.m_l1_loop = 1

            self.k1_loop = 1
            self.k_l1_loop = 40

            self.n1_loop = 1
            self.n_l1_loop = 2

        return

    def tiling_parameter(self):
        return [self.core_num, self.m_num, self.k_num, self.each_core_n_num,
                self.m_l1_loop, self.k_l1_loop, self.n_l1_loop,
                self.m1_loop, self.k1_loop, self.n1_loop,
                self.m1, self.k1, self.n1, self.m0, self.k0, self.n0, self.transpose_x1, self.transpose_x2,
                self.bias_shape]


class MatMulImpl:
    def __init__(self, tik_inst, tiling_parameter):
        core_num, m_num, k_num, n_num, m_l1_loop, k_l1_loop, n_l1_loop, \
        m1_loop, k1_loop, n1_loop, m1, k1, n1, m0, k0, n0, transpose_x1, \
        transpose_x2, bias_shape = tiling_parameter
        # init attr
        self.tik_inst = tik_inst
        # init tik fun
        self.tik_func = TikComputeInterface(self.tik_inst)

        self.fp16_size = 2
        self.gm_type = "float16"
        self.l1_type = "float16"
        self.l0a_type = "float16"
        self.l0b_type = "float16"
        self.l0c_type = "float32"
        self.ub_type = "float16"
        self.thread_num = 2

        self.core_num = core_num
        self.m_num = m_num
        self.k_num = k_num
        self.n_num = n_num
        self.m_l1_loop = m_l1_loop
        self.k_l1_loop = k_l1_loop
        self.n_l1_loop = n_l1_loop
        self.m1_loop = m1_loop
        self.k1_loop = k1_loop
        self.n1_loop = n1_loop
        self.m1 = m1
        self.k1 = k1
        self.n1 = n1
        self.m0 = m0
        self.k0 = k0
        self.n0 = n0
        self.transpose_x1 = transpose_x1
        self.transpose_x2 = transpose_x2
        self.bias_shape = bias_shape

        # k_num = k_l1_loop * k_l1_num; m_num = m_l1_loop * m_l1_num
        self.k_l1_num = self.k_num // self.k_l1_loop
        self.m_l1_num = self.m_num // self.m_l1_loop
        self.n_l1_num = self.n_num // self.n_l1_loop

        print(f"m_num: {self.m_num}, k_num: {self.k_num}, n_num: {self.n_num}, "
              f"m_l1_num: {self.m_l1_num}, k_l1_num: {self.k_l1_num}, n_l1_num: {self.n_l1_num}")

        x1_l1_shape = (self.k_l1_num, self.m_l1_num, self.m0, self.k0)
        self.x1_l1_elements = functools.reduce(lambda a, b: a * b, x1_l1_shape)
        x2_l1_shape = (self.n_l1_num, self.k_l1_num, self.k0, self.n0)
        self.x2_l1_elements = functools.reduce(lambda a, b: a * b, x2_l1_shape)

        self.bias_element = functools.reduce(lambda a, b: a * b, self.bias_shape)

        x1_l0a_shape = (self.k1, self.m1, self.m0, self.k0)
        self.x1_l0a_elements = functools.reduce(lambda a, b: a * b, x1_l0a_shape)
        x2_l0b_shape = (self.n1, self.k1, self.k0, self.n0)
        self.x2_l0b_elements = functools.reduce(lambda a, b: a * b, x2_l0b_shape)

        # (m, n) -> Nz shape: (n_num, m_num, m0, n0)
        y_nz_shape = (self.n_num, self.m_num, self.m0, self.n0)
        self.l0c_nz_element = functools.reduce(lambda a, b: a * b, y_nz_shape)

        # === l1 ===
        # init input l1 tensor
        # self.x1_l1 = [None] * self.thread_num
        # self.x2_l1 = [None] * self.thread_num
        # for thread_id in range(self.thread_num):
        #     x1_name = "x1_l1_{}".format(thread_id)
        #     self.x1_l1[thread_id] = self.tik_inst.Tensor(self.l1_type, (self.x1_l1_elements,), tik.scope_cbuf,
        #     x1_name)
        #     x2_name = "x2_l1_{}".format(thread_id)
        #     self.x2_l1[thread_id] = self.tik_inst.Tensor(self.l1_type, (self.x2_l1_elements,), tik.scope_cbuf,
        #     x2_name)

        self.x1_l1 = None
        self.x2_l1 = None

        # === l0 ===
        # init input l0 tensor
        # self.x1_l0a = [None] * self.thread_num
        # self.x2_l0b = [None] * self.thread_num
        # for thread_id in range(self.thread_num):
        #     x1_name = "x1_l0a_{}".format(thread_id)
        #     self.x1_l0a[thread_id] = self.tik_inst.Tensor(self.l0a_type, (self.x1_l0a_elements,), tik.scope_ca,
        #                                                   x1_name)
        #     x2_name = "x2_l0b_{}".format(thread_id)
        #     self.x2_l0b[thread_id] = self.tik_inst.Tensor(self.l0b_type, (self.x2_l0b_elements,), tik.scope_cb,
        #                                                   x2_name)

        # self.x1_l0a = None
        self.x1_l0a = self.tik_inst.Tensor(self.l0a_type, (self.x1_l0a_elements,), tik.scope_ca, "x1_l0a")
        # self.x2_l0b = None
        self.x2_l0b = self.tik_inst.Tensor(self.l0b_type, (self.x2_l0b_elements,), tik.scope_cb, "x2_l0b")

        # init output l0 tensor
        self.y_l0c = self.tik_inst.Tensor(self.l0c_type, (self.l0c_nz_element,), tik.scope_cc, "y_l0c")

        # === ub ===
        # init bias ub tensor
        self.bias_ub = self.tik_inst.Tensor(self.ub_type, self.bias_shape, tik.scope_ubuf, "bias_ub")
        self.bias_ub_fp32 = self.tik_inst.Tensor(self.l0c_type, self.bias_shape, tik.scope_ubuf, "bias_ub")
        # init output ub tensor
        self.y_nz_ub = self.tik_inst.Tensor(self.ub_type, (self.l0c_nz_element,), tik.scope_ubuf, "y_ub")

    def malloc_l1_buffer(self):
        if self.x1_l1 is None:
            self.x1_l1 = self.tik_inst.Tensor(self.l1_type, (self.x1_l1_elements,), tik.scope_cbuf, "x1_l1")
        if self.x2_l1 is None:
            self.x2_l1 = self.tik_inst.Tensor(self.l1_type, (self.x2_l1_elements,), tik.scope_cbuf, "x2_l1")

    # def malloc_l0_buffer(self):
    #     if self.x1_l0a is None:
    #         self.x1_l0a = self.tik_inst.Tensor(self.l0a_type, (self.x1_l0a_elements,), tik.scope_ca, "x1_l0a")
    #     if self.x2_l0b is None:
    #         self.x2_l0b = self.tik_inst.Tensor(self.l0b_type, (self.x2_l0b_elements,), tik.scope_cb, "x2_l0b")

    def load_x1_l1(self, x1_gm, m_l1_loop_idx, k_l1_loop_idx):
        # move x1_gm to x1_l1
        if self.transpose_x1:
            # (m_num, k_num, k0, m0)
            # (m_l1_loop, m_l1_num, k_l1_loop, k_l1_num, k0, m0)
            # aim: (m_l1_loop, m_l1_num, k_l1_loop, k_l1_num, k0, m0) ->
            #   -> (m_l1_loop_index, m_l1_num, k_l1_loop_index, k_l1_num, k0, m0)
            #   -> (m_l1_num, k_l1_num, k0, m0)
            block = self.k_l1_num * self.k0 * self.m0
            m_l1_num_stride = self.k_l1_loop * block
            m_l1_loop_stride = self.m_l1_num * m_l1_num_stride
            with self.tik_inst.for_range(0, self.m_l1_num) as m1_idx:
                dst_offset = m1_idx * block
                src_offset = m_l1_loop_idx * m_l1_loop_stride + m1_idx * m_l1_num_stride + k_l1_loop_idx * block
                self.tik_inst.data_move(self.x1_l1[dst_offset:], x1_gm[src_offset:], 0, 1,
                                        block * self.fp16_size // 32, 0, 0)
        else:
            # (k_num, m_num, m0, k0)  because ->  k_num = k_l1_loop * k_l1_num; m_num = m_l1_loop * m_l1_num
            # so -> (k_l1_loop, k_l1_num, m_l1_loop, m_l1_num, m0, k0)
            # because -> k_l1_num = k1_loop * k1; m_l1_num = m1_loop * m1
            # so -> (k_l1_loop, k1_loop, k1, m_l1_loop, m1_loop, m1, m0, k0)
            # aim: (k_l1_loop, k_l1_num, m_l1_loop, m_l1_num, m0, k0)
            #   -> (k1_l1_loop_index, k_l1_num, m1_l1_loop_index, m_l1_num, m0, k0)
            #   -> (k_l1_num, m_l1_num, m0, k0)
            block = self.m_l1_num * self.m0 * self.k0
            k_l1_num_stride = self.m_l1_loop * block
            k1_l1_loop_stride = self.k_l1_num * k_l1_num_stride
            with self.tik_inst.for_range(0, self.k_l1_num) as k1_idx:
                dst_offset = k1_idx * block
                src_offset = k_l1_loop_idx * k1_l1_loop_stride + k1_idx * k_l1_num_stride + m_l1_loop_idx * block
                self.tik_inst.data_move(self.x1_l1[dst_offset:], x1_gm[src_offset:], 0, 1,
                                        block * self.fp16_size // 32, 0, 0)

    def load_x2_l1(self, x2_gm, core_idx, k_l1_loop_idx, n_l1_loop_idx):
        # move x2_gm to x2_l1
        if self.transpose_x2:
            # x2 origin shape (n, k)
            # Nz shape: (k_num, n_total_num, n0, k0) for n_total_num = n_num * core_num
            # (k_num, core_num, n_num, n0, k0)
            # because -> n_num = n_l1_loop * n_l1_num; k_num = k_l1_loop * k_l1_num
            # so -> (k_l1_loop, k_l1_num, n_l1_loop, n_l1_num, n0, k0)
            # aim: (k_l1_loop, k_l1_num, core_num, n_l1_loop, n_l1_num, n0, k0)
            #   -> (k_l1_loop_idx, k_l1_num, core_idx, n_l1_loop_idx, n_l1_num, n0, k0)
            #   -> (k_l1_num, n_l1_num, n0, k0)
            block = self.n_l1_num * self.n0 * self.k0
            core_stride = self.n_l1_loop * block
            k_l1_num_stride = self.core_num * block
            k1_l1_loop_stride = self.k_l1_num * k_l1_num_stride
            with self.tik_inst.for_range(0, self.k_l1_num) as k1_idx:
                dst_offset = k1_idx * block
                src_offset = k_l1_loop_idx * k1_l1_loop_stride + k1_idx * k_l1_num_stride + \
                             core_idx * core_stride + n_l1_loop_idx * block
                self.tik_inst.data_move(self.x2_l1[dst_offset:], x2_gm[src_offset:], 0, 1,
                                        block * self.fp16_size // 32, 0, 0)
        else:
            # x2 origin shape (k, n)
            # Nz shape (n_total_num, k_num, k0, n0)
            # (core_num, n_num, k_num, k0, n0)
            # because -> n_num = n_l1_loop * n_l1_num; k_num = k_l1_loop * k_l1_num
            # aim: (core_num, n_l1_loop, n_l1_num, k_l1_loop, k_l1_num, k0, n0)
            #   -> (core_idx, n_l1_loop_idx, n_l1_num, k_l1_loop_idx, k_l1_num, k0, n0)
            #   -> (n_l1_num, k_l1_num, k0, n0)
            block = self.k_l1_num * self.k0 * self.n0
            n_l1_num_stride = self.k_l1_loop * block
            n_l1_loop_stride = self.n_l1_num * n_l1_num_stride
            core_stride = self.n_l1_loop * n_l1_loop_stride
            with self.tik_inst.for_range(0, self.n_l1_num) as n1_idx:
                dst_offset = n1_idx * block
                src_offset = core_idx * core_stride + n_l1_loop_idx * n_l1_loop_stride + n1_idx * n_l1_num_stride \
                             + k_l1_loop_idx * block
                self.tik_inst.data_move(self.x2_l1[dst_offset:], x2_gm[src_offset:], 0, 1,
                                        block * self.fp16_size // 32, 0, 0)

    def load_x1_l0a(self, m1_loop_idx, k1_loop_idx):
        # move x1_l1 to x1_l0a
        if self.transpose_x1:
            # x1_l1 shape: (m_l1_num, k_l1_num, k0, m0)
            # because -> m_l1_num = m1_loop * m1; k_l1_num = k1_loop * k1
            # so -> (m1_loop, m1, k1_loop, k1, k0, m0)
            # aim: (m1_loop, m1, k1_loop, k1, k0, m0)
            #   -> (m1_loop_idx, m1, k1_loop_idx, k1, k0, m0)
            #   -> (m1, k1, k0, m0)
            #   -> (m1, k1, m0, k0)
            block = self.k1 * self.k0 * self.m0
            m1_stride = self.k1_loop * block
            m1_loop_stride = self.m1 * m1_stride
            with self.tik_inst.for_range(0, self.m1) as m1_idx:
                dst_offset = m1_idx * block
                src_offset = m1_loop_idx * m1_loop_stride + m1_idx * m1_stride + k1_loop_idx * block
                self.tik_inst.load2dv1(self.x1_l0a[dst_offset:], self.x1_l1[src_offset:], 0,
                                       self.k1, 1, 0, self.transpose_x1)
        else:
            # x1_l1 shape: (k_l1_num, m_l1_num, m0, k0)
            # because -> m_l1_num = m1_loop * m1; k_l1_num = k1_loop * k1
            # so -> (k1_loop, k1, m1_loop, m1, m0, k0)
            # aim: (k1_loop, k1, m1_loop, m1, m0, k0)
            #   -> (k1_loop_idx, k1, m1_loop_idx, m1, m0, k0)
            #   -> (k1, m1, m0, k0)
            #   -> (m1, k1, m0, k0)
            block = self.m0 * self.k0
            m1_loop_stride = self.m1 * block
            k1_stride = self.m1_loop * m1_loop_stride
            k1_loop_stride = self.k1 * k1_stride
            dst_m1_stride = self.k1 * block
            with self.tik_inst.for_range(0, self.m1) as m1_idx:
                with self.tik_inst.for_range(0, self.k1) as k1_idx:
                    dst_offset = m1_idx * dst_m1_stride + k1_idx * block
                    src_offset = k1_loop_idx * k1_loop_stride + k1_idx * k1_stride + \
                                 m1_loop_idx * m1_loop_stride + m1_idx * block
                    self.tik_inst.load2dv1(self.x1_l0a[dst_offset:],
                                           self.x1_l1[src_offset:],
                                           0, 1, 1, 0, self.transpose_x1)

    def load_x2_l0b(self, k1_loop_idx, n1_loop_idx):
        # move x2_l1 to x2_l0b
        # if self.transpose_x2:
        # x2_l1(Zn): (k1, n1, n0, k0) -> x2_l0b(Zn): (k1, n1, n0, k0)
        # else:
        # x2_l1(Zz): (k1, n1, k0, n0) -> x2_l0b(Zn): (k1, n1, n0, k0)

        if self.transpose_x2:
            # Nz shape: (k_l1_num, n_l1_num, n0, k0)
            # because -> n_l1_num = n1_loop * n1; k_l1_num = k1_loop * k1
            # so -> (k1_loop, k1, n1_loop, n1, n0, k0)
            # aim: (k1_loop, k1, n1_loop, n1, n0, k0)
            #   -> (k1_loop_idx, k1, n1_loop_idx, n1, n0, k0)
            #   -> (k1, n1, n0, k0)
            block = self.n1 * self.n0 * self.k0
            k1_stride = self.n1_loop * block
            k1_loop_stride = self.k1 * k1_stride
            with self.tik_inst.for_range(0, self.k1) as k1_idx:
                dst_offset = k1_idx * block
                src_offset = k1_loop_idx * k1_loop_stride + k1_idx * k1_stride + n1_loop_idx * block
                self.tik_inst.load2dv1(self.x2_l0b[dst_offset:], self.x2_l1[src_offset:], 0,
                                       self.n1, 1, 0, not self.transpose_x2)
        else:
            # Nz shape: (n_l1_num, k_l1_num, k0, n0)
            # because -> n_l1_num = n1_loop * n1; k_l1_num = k1_loop * k1
            # so -> (n1_loop, n1, k1_loop, k1, k0, n0)
            # aim: (n1_loop, n1, k1_loop, k1, k0, n0)
            #   -> (n1_loop_idx, n1, k1_loop_idx, k1, k0, n0)
            #   -> (n1, k1, k0, n0)
            #   -> (k1, n1, n0, k0)
            block = self.n0 * self.k0
            k1_loop_stride = self.k1 * block
            n1_stride = self.k1_loop * k1_loop_stride
            n1_loop_stride = self.n1 * n1_stride
            dst_k1_stride = self.n1 * block
            with self.tik_inst.for_range(0, self.k1) as k1_idx:
                with self.tik_inst.for_range(0, self.n1) as n1_idx:
                    dst_offset = k1_idx * dst_k1_stride + n1_idx * block
                    src_offset = n1_loop_idx * n1_loop_stride + n1_idx * n1_stride + \
                                 k1_loop_idx * k1_loop_stride + k1_idx * block
                    self.tik_inst.load2dv1(self.x2_l0b[dst_offset:],
                                           self.x2_l1[src_offset:],
                                           0, 1, 1, 0, not self.transpose_x2)

    def init_y_l0c(self):
        # (n, ) -> (m_l1_loop, m1_loop, n_l1_loop,  n1_loop, n1, m1, m0, n0)
        # (n, ) -> (m_l1_loop, m1_loop, n_num, m1, m0, n0)
        # broadcast_ub_to_l0c : (n, ) == (n_num, n0) -> (n_num, m0, n0)
        with self.tik_inst.for_range(0, self.m_l1_loop * self.m1_loop * self.n_num) as index:
            l0c_offset = index * self.m0 * self.n0
            self.tik_inst.broadcast_ub_to_l0c(self.y_l0c[l0c_offset:], self.bias_ub_fp32, 1, 1, 0, self.m1 - 1)

    def load_bias_ub(self, bias_gm):
        self.tik_inst.data_move(self.bias_ub, bias_gm, 0, 1, self.bias_element * self.fp16_size // 32, 0, 0)

    def init_bias_data(self):
        # (m_l1_loop, m1_loop, n_l1_loop,  n1_loop, n1, m1, m0, n0)
        self.tik_func.start_tik_compute(self.n_num * self.n0, "float32",
                                        self.tik_func.tik_vconv,
                                        args=(self.bias_ub_fp32, self.bias_ub))

    def matmul_func(self, n_l1_loop_idx, n1_loop_idx, m_l1_loop_idx, m1_loop_idx):
        # x1_l0a(Zz): (m1, k1, m0, k0)  X  x2_l0b(Zn): (k1, n1, n0, k0) = y_l0c(Nz): (n1, m1, m0, n0)
        # important: mmad first ans need clear the y_l0c buffer
        # shape (m_l1_loop_idx, m1_loop_idx, n_l1_loop_idx,  n1_loop_idx, n1, m1, m0, n0)
        # shape (m_l1_loop, m1_loop, n_l1_loop,  n1_loop, n1, m1, m0, n0)
        # aim: 1.init_y_l0c 2. data move out easy

        block = self.n1 * self.m1 * self.m0 * self.n0
        n_l1_loop_stride = self.n1_loop * block
        m1_loop_stride = self.n_l1_loop * n_l1_loop_stride
        m_l1_loop_stride = self.m1_loop * m1_loop_stride

        y_l0c_offset = m_l1_loop_idx * m_l1_loop_stride + m1_loop_idx * m1_loop_stride + \
                       n_l1_loop_idx * n_l1_loop_stride + n1_loop_idx * block

        self.tik_inst.mmad(self.y_l0c[y_l0c_offset], self.x1_l0a[0], self.x2_l0b[0], self.m1 * self.m0,
                           self.k1 * self.k0, self.n1 * self.n0, 1)

    def l0c_2_ub(self):
        # mmad result shape: (m_l1_loop, m1_loop, n_l1_loop,  n1_loop, n1, m1, m0, n0)
        # tensor_mov from fp32 to fp16 is ok, why? is there a data type cast here.
        self.tik_inst.tensor_mov(self.y_nz_ub, self.y_l0c, 'm', 1, self.m_num * self.n_num, 0, 0)

    def nz_ub_2_nd_gm(self, y_gm, core_idx):
        # mmad result shape: (m_l1_loop, m1_loop, n_l1_loop, n1_loop, n1, m1, m0, n0)
        # -> src: (m_l1_loop, m1_loop, n_num, m1, m0, n0)
        # -> src: (1(core_idx), m_l1_loop, m1_loop, n_num, m1, m0, n0)
        # -> dst: (m_l1_loop, m1_loop, m1, m0, core_num(core_idx), n_num, n0)
        core_stride = self.n_num * self.n0
        m0_stride = self.core_num * core_stride
        m1_stride = self.m0 * m0_stride
        dst_m_outer_loop_stride = self.m1 * m1_stride
        src_m1_stride = self.m0 * self.n0
        src_n_num_stride = self.m1 * src_m1_stride
        src_m_outer_loop_stride = self.n_num * src_n_num_stride

        with self.tik_inst.for_range(0, self.m_l1_loop * self.m1_loop) as m_outer_loop_idx:
            with self.tik_inst.for_range(0, self.n_num) as n_num_idx:
                with self.tik_inst.for_range(0, self.m1) as m1_idx:
                    with self.tik_inst.for_range(0, self.m0) as m0_idx:
                        src_offset = m_outer_loop_idx * src_m_outer_loop_stride + n_num_idx * src_n_num_stride + \
                                     m1_idx * src_m1_stride + m0_idx * self.n0
                        dst_offset = m_outer_loop_idx * dst_m_outer_loop_stride + m1_idx * m1_stride + \
                                     m0_idx * m0_stride + core_idx * core_stride + n_num_idx * self.n0
                        self.tik_inst.data_move(y_gm[dst_offset:], self.y_nz_ub[src_offset:], 0, 1, 1, 0, 0)


class PanguQKVFusionImpl(TilingHelper):
    def __init__(self, x1, x2, bias, y, transpose_x1, transpose_x2, kernel_name):
        super().__init__(x1, x2, bias, y, transpose_x1, transpose_x2, kernel_name)
        # tik instance
        self.tik_inst = tik.Tik(disable_debug=False)
        # init tik fun
        self.tik_func = TikComputeInterface(self.tik_inst)
        self.fractal_num = 16
        self.fractal_square = self.fractal_num * self.fractal_num
        self.gm_type = "float16"
        self.l1_type = "float16"
        self.l0a_type = "float16"
        self.l0b_type = "float16"
        self.l0c_type = "float32"
        self.ub_type = "float16"

        # === gm ===
        # init input gm tensor
        self.x1_gm = self.tik_inst.Tensor(self.gm_type, (self.x1_element,), tik.scope_gm, "x1_gm")
        self.x2_gm = self.tik_inst.Tensor(self.gm_type, (self.x2_element,), tik.scope_gm, "x2_gm")
        self.bias_gm = self.tik_inst.Tensor(self.gm_type, self.bias_shape, tik.scope_gm, "bias_gm")
        self.inputs = [self.x1_gm, self.x2_gm, self.bias_gm]

        # init output gm tensor
        self.y_gm = self.tik_inst.Tensor(self.gm_type, (self.y_element,), tik.scope_gm, "y_gm")
        self.outputs = [self.y_gm]

    def compute(self):
        if self.each_core_n_num == self.last_core_n_num:
            with self.tik_inst.for_range(0, self.core_num, block_num=self.core_num) as core_index:
                self.start_compute_each_core(core_index)
        else:
            with self.tik_inst.for_range(0, self.core_num, block_num=self.core_num) as core_index:
                with self.tik_inst.if_scope(core_index < self.core_num - 1):
                    self.start_compute_each_core(core_index)
                with self.tik_inst.else_scope():
                    self.start_compute_each_core(core_index)
        self.tik_inst.BuildCCE(kernel_name=self.kernel_name,
                               inputs=self.inputs,
                               outputs=self.outputs,
                               # this will save ccec file, and the pipline will be in sync
                               # config={"tbe_debug_level": 2}
                               )
        return self.tik_inst

    def start_compute_each_core(self, core_idx):
        matmul_impl = MatMulImpl(self.tik_inst, self.tiling_parameter())
        self.bias_init(matmul_impl)
        self.compute_matmul(core_idx, matmul_impl)
        self.move_data_out(core_idx, matmul_impl)

    def bias_init(self, matmul_impl: MatMulImpl):
        matmul_impl.load_bias_ub(self.bias_gm)
        matmul_impl.init_bias_data()
        matmul_impl.init_y_l0c()

    def move_data_out(self, core_idx, matmul_impl: MatMulImpl):
        matmul_impl.l0c_2_ub()
        matmul_impl.nz_ub_2_nd_gm(self.y_gm, core_idx)

    def compute_matmul(self, core_idx, matmul_impl: MatMulImpl):
        # 0 load_l1 -> begin pingpong
        with self.tik_inst.for_range(0, self.m_l1_loop) as m_l1_loop_idx:
            with self.tik_inst.for_range(0, self.n_l1_loop) as n_l1_loop_idx:
                with self.tik_inst.for_range(0, self.k_l1_loop, thread_num=2) as k_l1_loop_idx:
                    l1_loop_idx = (m_l1_loop_idx, k_l1_loop_idx, n_l1_loop_idx)
                    self.load_l1(core_idx, l1_loop_idx, matmul_impl)
                    self.compute_l1_matmul(l1_loop_idx, matmul_impl)

    def load_l1(self, core_idx, l1_loop_idx, matmul_impl: MatMulImpl):
        m_l1_loop_idx, k_l1_loop_idx, n_l1_loop_idx = l1_loop_idx
        matmul_impl.malloc_l1_buffer()
        matmul_impl.load_x1_l1(self.x1_gm, m_l1_loop_idx, k_l1_loop_idx)
        matmul_impl.load_x2_l1(self.x2_gm, core_idx, k_l1_loop_idx, n_l1_loop_idx)

    def compute_l1_matmul(self, l1_loop_idx, matmul_impl: MatMulImpl):
        m_l1_loop_idx, k_l1_loop_idx, n_l1_loop_idx = l1_loop_idx
        with self.tik_inst.for_range(0, self.m1_loop) as m1_loop_idx:
            with self.tik_inst.for_range(0, self.n1_loop) as n1_loop_idx:
                with self.tik_inst.for_range(0, self.k1_loop) as k1_loop_idx:
                    # matmul_impl.malloc_l0_buffer()
                    matmul_impl.load_x1_l0a(m1_loop_idx, k1_loop_idx)
                    matmul_impl.load_x2_l0b(k1_loop_idx, n1_loop_idx)
                    matmul_impl.matmul_func(n_l1_loop_idx, n1_loop_idx, m_l1_loop_idx, m1_loop_idx)


# 'pylint: disable = unused-argument
# 'pylint: disable=too-many-arguments,too-many-locals
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT, para_check.REQUIRED_OUTPUT,
                            para_check.REQUIRED_ATTR_BOOL, para_check.REQUIRED_ATTR_BOOL, para_check.KERNEL_NAME)
def attention_qkv_fusion(x1, x2, bias, y, transpose_x1=False, transpose_x2=False, kernel_name="attention_qkv_fusion"):
    """
    Parameters
    ----------
    x1: dict
        shape and dtype of input x1, only support float16
    x2: dict
        shape and dtype of input x2(weight), only support float16
    bias: dict
        shape and dtype of input bias, only support float16
    y: dict
        shape and dtype of output, only support float16
    transpose_x1: bool
        if x1 transpose
    transpose_x2: bool
        if x2 transpose
    kernel_name: str
        cce kernel name, default value is "attention_qkv_fusion"
    Returns
    -------
    None
    """
    obj = PanguQKVFusionImpl(x1, x2, bias, y, transpose_x1, transpose_x2, kernel_name)
    return obj.compute()
