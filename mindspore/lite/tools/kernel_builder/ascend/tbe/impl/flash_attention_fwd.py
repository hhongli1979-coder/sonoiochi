# Copyright 2023 Huawei Technologies Co., Ltd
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
"""The forward tik ops of flash attention"""

from abc import ABCMeta
from abc import abstractmethod
from collections import namedtuple
from collections import defaultdict
from functools import partial

from tbe import tik
from tbe.common.platform import get_soc_spec
from tbe.common.platform import set_current_compile_soc_info
import te.platform as tbe_platform

BLOCK_NUM = 16
FP16 = "float16"
INT8 = "int8"
INT32 = "int32"
FP32 = "float32"
REPEAT_SZ = 128
BLK_STRIDE = 1
REPEAT_STRIDE = 8
TRANS_CUBE_TGT = 8
FP16_MIN_VAL = -65504.0
MASK_FILL_VALUE = -10000.0
GM = tik.scope_gm
L1 = tik.scope_cbuf
L1OUT = tik.scope_cbuf_out
UB = tik.scope_ubuf
L0A = tik.scope_ca
L0B = tik.scope_cb
L0C = tik.scope_cc
DTYPE_SIZE = {
    "int8": 1,
    "float16": 2,
    "int16": 2,
    "float32": 4,
}

set_current_compile_soc_info("Ascend910")  # 310 is default
TilingPara = namedtuple("TilingPara", "Br last_Br Bc last_Bc Tr Tc")


class TilingStrategy(metaclass=ABCMeta):
    """Tiling strategy interface. All implementations should be defined in this module,
    otherwise, the UT will fail.
    """

    _strategies = {}

    def __init__(self, Nq, N, head_dim) -> None:
        super().__init__()
        self.Nq = Nq
        self.N = N
        self.Br = None
        self.last_Br = None
        self.Bc = None
        self.last_Bc = None
        self.Tr = None
        self.Tc = None
        self.d = head_dim

    def __init_subclass__(cls, **kwargs):
        TilingStrategy._strategies[cls.strategy_name()] = cls

    @classmethod
    @abstractmethod
    def strategy_name(cls):
        """strategy name"""
        raise NotImplementedError

    @classmethod
    def from_strategy_name(cls, stgy_name: str):
        """from strategy name"""
        stgy_clz = TilingStrategy._strategies.get(stgy_name)
        if stgy_clz is None:
            raise Exception(f"Strategy:{stgy_name} not supported")

        return stgy_clz

    @abstractmethod
    def tiling(self) -> TilingPara:
        """tiling"""
        raise NotImplementedError

    def gen_tiling_para(self) -> TilingPara:
        """gen tiling para"""
        return TilingPara(self.Br, self.last_Br, self.Bc, self.last_Bc, self.Tr, self.Tc)


class WukongTiling(TilingStrategy):
    """A tiling strategy implementation for wukonghuahua model shape"""

    @classmethod
    def strategy_name(cls):
        return "wukong"

    def tiling(self) -> TilingPara:
        """
        反向的空间分布待详细分析
        N = (4096, 1024, 256, 64) 或 77
        Nq = (4096, 1024, 256, 64)
        d = dv = (40, 80, 160， 160)
        """
        if self.N <= 77:  # [77, 64]
            # cross-attention or self-attention of (64, 64, 160)
            self.Bc = self.N
            self.Tc = self.N // self.Bc
            if self.d <= 80:  # [40, 80]
                # 内存瓶颈为在ub中对P*V结果[Br, dv]进行cast
                self.Br = min(self.Nq, 64)
                self.Tr = self.Nq // self.Br
            else:
                self.Br = min(self.Nq, 64)
                self.Tr = self.Nq // self.Br
        else:
            # self-attention
            if self.N == 256:
                self.Bc = 64
                self.Tc = 1
                # 内存瓶颈为在ub中对Q*K的结果[Br, Bc]进行cast
                self.Br = 64
                self.Tr = self.Nq // self.Br
            else:
                self.Bc = 64
                self.Tc = self.N // self.Bc
                self.Br = 64
                self.Tr = self.Nq // self.Br

        self.last_Br = self.Br
        self.last_Bc = self.Bc

        return self.gen_tiling_para()


class XunfeiTiling(TilingStrategy):
    """A tiling strategy implementation for xunfei ipt model shape"""

    @classmethod
    def strategy_name(cls):
        return "xunfei"

    def tiling(self) -> TilingPara:
        self.Br = min(128, self.Nq)
        self.Bc = min(128, self.N)

        self.Tr = self.Nq // self.Br
        self.Tc = self.N // self.Bc

        if self.Nq % self.Br != 0:
            self.last_Br = self.Nq - self.Tr * self.Br
            self.Tr += 1
        else:
            self.last_Br = self.Br
        if self.N % self.Bc != 0:
            self.last_Bc = self.N - self.Tc * self.Bc
            self.Tc += 1
        else:
            self.last_Bc = self.Bc

        return self.gen_tiling_para()


class TikOpsUtils:
    """Utils function class about tik ops"""

    def __init__(self, tik_instance):
        self.tik_instance = tik_instance
        self.dtype = "float16"
        self.cont_data_mv_1_bust = partial(self.tik_instance.data_move, sid=0, nburst=1,
                                           src_stride=0,
                                           dst_stride=0)

    def MK_TO_K1MK0(self, mk_input_tensor, workspace_tensor=None):
        """change data shape from (M, K) to (K1, M, K0), K1 = K // K0, the effect is equant to:
        new_tensor =  np.stack(np.hsplit(mk_input_tensor, K1), axis=0)

        :param mk_input_tensor: input tensor in GM with shape: (M, K)
        :param workspace_tensor: workspace tensor with shape: (K1, M, K0)
        tensor will be changed, otherwise the new data will be copied to the workspace tensor,
        and input tensor will stay unchanged.
        :return: Tensor with shape (K1,M, K0)
        """
        dtype = mk_input_tensor.dtype
        m, k = mk_input_tensor.shape
        K0 = 16
        K1 = k // K0
        M = self.up_align_to_K0(m)
        try:
            dtype_size = DTYPE_SIZE[dtype]
        except KeyError:
            raise ValueError("The argument 'dtype' is not valid.")
        if workspace_tensor is not None:
            with self.tik_instance.for_range(0, K1) as i:
                self.tik_instance.data_move(
                    workspace_tensor[i * M * K0:],
                    mk_input_tensor[i * K0:],
                    0,
                    M,
                    K0 * dtype_size // 32,
                    (K1 - 1) * K0 * dtype_size // 32,
                    0,
                )
            return workspace_tensor.reshape((K1, M, K0))

        with self.tik_instance.new_stmt_scope(disable_sync=False):
            tmp_ub = self.tik_instance.Tensor(
                dtype, (K1, M, K0), name="tmp_ub", scope=UB)
            # data_move(m,k) --> (k1,m,K0)
            with self.tik_instance.for_range(0, K1) as i:
                self.tik_instance.data_move(
                    tmp_ub[i * M * K0:],
                    mk_input_tensor[i * K0:],
                    0,
                    M,
                    K0 * dtype_size // 32,
                    (K1 - 1) * K0 * dtype_size // 32,
                    0,
                )
            self.cont_data_mv_1_bust(
                dst=mk_input_tensor, src=tmp_ub, burst=K1 * M * K0 * dtype_size // 32)
            return mk_input_tensor.reshape((K1, M, K0))

    def transpose_matrix(self, src_ub, dst_ub, N, nk0=False):
        """ transpose matrix, default support shape: (16, n) -> (n, 16)
        if nk0 is true, support shape: (n, 16) -> (16, n)
        """
        K0 = 16
        rep_times = N // K0
        if nk0:
            src_list = [src_ub[16 * i] for i in range(16)]
            dst_list = [dst_ub[N * i] for i in range(16)]
        else:
            src_list = [src_ub[N * i] for i in range(16)]
            dst_list = [dst_ub[16 * i] for i in range(16)]

        dst_rep_stride = K0
        src_rep_stride = 1
        if rep_times == 1:
            dst_rep_stride = 0
            src_rep_stride = 0

        if nk0:
            src_rep_stride, dst_rep_stride = dst_rep_stride, src_rep_stride

        self.tik_instance.vec_trans_scatter(
            False, False, dst_list, src_list, rep_times, dst_rep_stride, src_rep_stride
        )
        return dst_ub

    def KN_TO_K1NK0(self, kn_input_tensor, workspace_tensor=None):
        """change data shape from (K,N) to (K1, N, K0), K1 = K // K0, the effect is equvilent to:
        new_tensor =  np.reshape(kn_input_tensor, newshape=(K1, K0, N)).swapaxes(1, 2)

        :param kn_input_tensor: input tensor with shape: (K, N)
        :param workspace_tensor: workspace tensor with shape: (K1, N, K0)
        tensor will be changed, otherwise the new data will be copied to the workspace tensor,
        and input tensor will stay unchanged.
        :return: Tensor with shape: (K1, N, K0)
        """
        dtype = kn_input_tensor.dtype
        k, n = kn_input_tensor.shape
        K0 = 16
        K1 = k // K0
        N = n
        try:
            dtype_size = DTYPE_SIZE[dtype]
        except KeyError:
            raise ValueError("The argument 'dtype' is not valid.")
        with self.tik_instance.for_range(0, K1) as index:
            k1nk0_ub = self.tik_instance.Tensor(dtype, (N, K0), UB, "k1nk0_ub")
            src_ub = self.tik_instance.Tensor(dtype, (K0, N), UB, "src_ub")
            burst_len = K0 * N * dtype_size // 32
            self.cont_data_mv_1_bust(dst=src_ub, src=kn_input_tensor[index * K0 * N],
                                     burst=burst_len)
            k1nk0_ub = self.transpose_matrix(src_ub, k1nk0_ub, N)
            if workspace_tensor is None:
                self.cont_data_mv_1_bust(dst=kn_input_tensor[index * K0 * N], src=k1nk0_ub,
                                         burst=burst_len)
            else:
                self.cont_data_mv_1_bust(dst=workspace_tensor[index * K0 * N], src=k1nk0_ub,
                                         burst=burst_len)
        if workspace_tensor is None:
            return kn_input_tensor.reshape((K1, N, K0))

        return workspace_tensor.reshape((K1, N, K0))

    def N1MN0_TO_MN(self, N1MN0_input):
        """change data shape from (N1, M, N0) to (M, N), N0=16, N = N1 * K0, the effect is equant to:
        N1MN0_input = np.concatenate(list(map(np.squeeze, np.split(N1MN0_input, N1))), axis=1)

        :param N1MN0_input: input tensor with shape (N, M, N0) in GM or L1.
        :return:
        """
        dtype = N1MN0_input.dtype
        N1, M, N0 = N1MN0_input.shape
        try:
            dtype_size = DTYPE_SIZE[dtype]
        except KeyError:
            raise ValueError("The argument 'dtype' is not valid.")
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            tmp_ub = self.tik_instance.Tensor(
                dtype, (M, N1 * N0), name="tmp_ub", scope=UB)
            # data_move (n1,m,n0) --> (m,n)
            with self.tik_instance.for_range(0, N1) as i:
                self.tik_instance.data_move(
                    tmp_ub[i * N0:],
                    N1MN0_input[i * M * N0:],
                    0,
                    M,
                    N0 * dtype_size // 32,
                    0,
                    (N1 - 1) * N0 * dtype_size // 32,
                )
            # data_move out
            self.cont_data_mv_1_bust(
                dst=N1MN0_input, src=tmp_ub, burst=M * N1 * N0 * dtype_size // 32)
        return N1MN0_input.reshape((M, N1 * N0))

    def broadcast(self, vec_ub, shape):
        """ broadcast a vector to a matrix
        :param vec_ub: a tensor in UB with shape of (M,), and dtype is float16
        :param shape: the target shape, a tuple with value (M, N)，M and N are integer multiples of 16
        :return: a tensor in UB with shape of (M, N)
        """
        M, N = shape
        dst_ub = self.tik_instance.Tensor(FP16, shape, name="dst_ub", scope=UB)

        with self.tik_instance.new_stmt_scope(disable_sync=False):
            # (M,) -> (2, M) -> (4, M) -> (8, M) -> (16, M)
            tmp_ub1 = self.tik_instance.Tensor(
                FP16, (16, M), name="tmp_ub1", scope=UB)
            self.tik_instance.data_move(tmp_ub1, vec_ub, 0, 1, M // 16, 0, 0)
            times = self.tik_instance.Scalar(
                "int32", name="times", init_value=1)
            with self.tik_instance.for_range(begint=0, endt=16):
                with self.tik_instance.if_scope(times <= 8):
                    offset = times * M
                    burst = times * M // 16
                    self.cont_data_mv_1_bust(
                        dst=tmp_ub1[offset], src=tmp_ub1, burst=burst)
                with self.tik_instance.else_scope():
                    self.tik_instance.tik_break()
                times.set_as(times * 2)

            # (16, M) -> (M, 16)
            tmp_ub2 = self.tik_instance.Tensor(
                FP16, (M, 16), name="tmp_ub2", scope=UB)
            tmp_ub2_transposed = self.transpose_matrix(tmp_ub1, tmp_ub2, M)

            # (M, 16) -> (M, 32) -> (M, 64) -> ... -> (M, N)
            self.tik_instance.data_move(
                dst_ub, tmp_ub2_transposed, 0, M, 1, 0, N // 16 - 1)
            times.set_as(1)
            with self.tik_instance.for_range(begint=0, endt=N):
                offset = times * 16
                with self.tik_instance.if_scope(offset * 2 <= N):
                    burst = offset // 16
                    src_stride = N // 16 - burst
                    dst_stride = N // 16 - burst
                    self.tik_instance.data_move(dst_ub[offset], dst_ub, 0, M, burst, src_stride,
                                                dst_stride)
                with self.tik_instance.else_scope():
                    burst = (N - offset) // 16
                    src_stride = N // 16 - burst
                    dst_stride = N // 16 - burst
                    with self.tik_instance.if_scope(burst > 0):
                        self.tik_instance.data_move(dst_ub[offset], dst_ub, 0, M, burst, src_stride,
                                                    dst_stride)
                    self.tik_instance.tik_break()
                times.set_as(times * 2)
        return dst_ub

    def broadcast_row(self, vec_ub, shape):
        """broadcast row"""
        M, N = shape
        dst_ub = self.tik_instance.Tensor(FP16, shape, name="dst_ub", scope=UB)
        self.tik_instance.data_move(dst_ub, vec_ub, 0, 1, N // 16, 0, 0)
        times = self.tik_instance.Scalar("int32", name="times", init_value=1)
        # (1, N) -> (2, M) -> (4, N) -> ... -> (M, N)
        with self.tik_instance.for_range(begint=0, endt=M):
            with self.tik_instance.if_scope(times * 2 <= M):
                burst = times * N // 16
                offset = times * N
                self.tik_instance.data_move(
                    dst_ub[offset], dst_ub, 0, 1, burst, 0, 0)
            with self.tik_instance.else_scope():
                burst = (M - times) * N // 16
                offset = times * N
                with self.tik_instance.if_scope(burst > 0):
                    self.tik_instance.data_move(
                        dst_ub[offset], dst_ub, 0, 1, burst, 0, 0)
                self.tik_instance.tik_break()
            times.set_as(times * 2)
        return dst_ub

    def get_K0(self, dtype=None):
        """get K0"""
        if dtype is None:
            dtype = self.dtype
        try:
            dtype_size = DTYPE_SIZE[dtype]
        except KeyError:
            raise ValueError("The argument 'dtype' is not valid.")
        return 32 // dtype_size

    def up_align_to_K0(self, n, dtype=None):
        """byte alignment by dtype"""
        if dtype is None:
            dtype = self.dtype
        try:
            dtype_size = DTYPE_SIZE[dtype]
        except KeyError:
            raise ValueError("The argument 'dtype' is not valid.")
        K0 = 32 // dtype_size
        return (n + K0 - 1) // K0 * K0

    def calc_vec_rec(self, vec_ub, vec_len):
        """cal the reciprocal of a vector"""
        dtype = vec_ub.dtype
        vec_len_aligned = self.up_align_to_K0(vec_len)
        vec_rec_ub = self.tik_instance.Tensor(
            dtype, (vec_len_aligned,), scope=UB, name="li_new_rec_ub")
        try:
            dtype_size = DTYPE_SIZE[dtype]
        except KeyError:
            raise ValueError("The argument 'dtype' is not valid.")
        mask_len = 256 // dtype_size
        block_len = 32 // dtype_size
        work_size = 8 // dtype_size

        with self.tik_instance.new_stmt_scope(disable_sync=False):
            repeat_times = vec_len // mask_len
            if repeat_times > 0:
                dst_rep_stride = 8
                src_rep_stride = 8

                src_extent_size = (repeat_times - 1) * \
                    src_rep_stride * block_len + mask_len
                wk_size_unit = (
                    (src_extent_size + block_len - 1) // block_len) * block_len
                wk_size = work_size * wk_size_unit
                # 定义work_tensor
                work_tensor_ub = self.tik_instance.Tensor(
                    "float32", (wk_size,), name="work_tensor_ub", scope=UB
                )
                # 如果work_tensor有索引，需要写成 work_tensor[index:]
                self.tik_instance.vec_rec_high_preci(
                    mask_len,
                    vec_rec_ub[0:],
                    vec_ub[0:],
                    work_tensor_ub[0:],
                    repeat_times,
                    dst_rep_stride,
                    src_rep_stride,
                )

            mask_len = vec_len - repeat_times * mask_len
            if mask_len > 0:
                wk_size = work_size * \
                    ((mask_len + block_len - 1) // block_len) * block_len
                work_tensor_ub2 = self.tik_instance.Tensor(
                    "float32", (wk_size,), name="work_tensor_ub2", scope=UB
                )
                self.tik_instance.vec_rec_high_preci(
                    mask_len,
                    vec_rec_ub[repeat_times * 128:],
                    vec_ub[repeat_times * 128:],
                    work_tensor_ub2[0:],
                    1,
                    0,
                    0,
                )
        return vec_rec_ub

    def row_sum_cube_impl(self, matrix_l1_K1MK0_ed, rowsum_ub, m, k, precision_type):
        """用cube实现矩阵行和：右乘一个shape=(n,1)全一矩阵
        :param matrix_l1_K1MK0_ed: input tensor with shape (K1, M, K0)
        :param rowsum_ub: output tensor stores the row sum of input tensor.
        :param m: actual tensor height
        :param k: actual tensor width
        :return: row sum of the output tensor
        """
        K1, M, K0 = matrix_l1_K1MK0_ed.shape
        K = K1 * K0

        # 构造全一右矩阵，由于cube无法处理shape=(n, 1)，所以shape=(n, 16)，全一矩阵不需分形
        right_all_one_matrix_ub = self.tik_instance.Tensor(
            FP16, (K, 16), name="right_all_one_matrix_ub", scope=UB
        )
        self.tik_instance.h_duplicate(right_all_one_matrix_ub, 1.0)
        right_all_one_matrix_l1 = self.tik_instance.Tensor(
            FP16, (K1 * K0, 16), name="right_all_one_matrix_l1", scope=L1
        )
        self.cont_data_mv_1_bust(
            dst=right_all_one_matrix_l1, src=right_all_one_matrix_ub, burst=K)

        # 调用matmul实现rowsum，结果shape=(m, 16)，取每行的第一个数
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            row_sum_ub_N1MN0 = self.matmul_compute(matrix_l1_K1MK0_ed, right_all_one_matrix_l1, m, k, 16,
                                                   N1MN0_to_MN=False, precision_type=precision_type)
            row_sum_ub_MN_ed = row_sum_ub_N1MN0.reshape((M, 16))
            if precision_type == FP32:
                for idx in range(0, m):
                    cur_row_sum = self.tik_instance.Scalar(
                        FP32, init_value=row_sum_ub_MN_ed[idx, 0])
                    rowsum_ub[idx].set_as(cur_row_sum)
            else:
                row_sum_ub_trans = self.tik_instance.Tensor(
                    FP16, (16, M), name="row_sum_ub_trans", scope=UB)
                row_sum_ub_trans = self.transpose_matrix(
                    row_sum_ub_MN_ed, row_sum_ub_trans, M, True)
                self.cont_data_mv_1_bust(
                    dst=rowsum_ub, src=row_sum_ub_trans, burst=M // 16)

        return rowsum_ub

    def matmul_compute(self, A_l1, B_l1, m, k, n, N1MN0_to_MN=True, precision_type=FP16):
        """calculate matrix multiplication A_l1 * B_l1, and move the result to C_ub,
        then rearrange C_ub
        :param A_l1: input tensor in L1 with shape of (K1, M, K0)
        :param B_l1: input tensor in L1 with shape of (K1, N, K0)
        :param m: the actual number of rows of A_l1
        :param k: the actual number of cols of A_l1
        :param n: the actual number of cols of B_l1
        :param N1MN0_to_MN: Whether reorder the result tensor.
        :return: C_ub with tensor with shape of (M, N) if N1MN0_to_MN else (N1, M, N0)
        """
        M = self.up_align_to_K0(m)
        N = self.up_align_to_K0(n)
        C_ub = self.tik_instance.Tensor(
            precision_type, (N // 16, M, 16), name="C_ub", scope=UB)
        try:
            dtype_size = DTYPE_SIZE[FP32]
        except KeyError:
            raise ValueError("The argument 'dtype' is not valid.")
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            # matmul
            C_l0c = self.tik_instance.Tensor(
                FP32, (N // 16, M, 16), scope=L0C, name="C_l0c"
            )  # n1mn0 (n0=16)
            self.tik_instance.matmul(C_l0c, A_l1, B_l1, m, k, n)
            # L0C -> ub, fp32 -> fp16 (tensor_mov可做随路转换)
            self.tik_instance.tensor_mov(
                C_ub, C_l0c, "m", 1, M * N * dtype_size // 1024, 0, 0)
        if N1MN0_to_MN:
            return self.N1MN0_TO_MN(C_ub)
        return C_ub

    def move_vector_from_gm_to_ub(self, dst_tensor, src_tensor, gm_offset, vec_len):
        """load the vector from gm to ub
        :param dst_tensor:
        :param src_tensor:
        :param gm_offset:
        :return:
        """
        try:
            dtype_size = DTYPE_SIZE[src_tensor.dtype]
        except KeyError:
            raise ValueError("The argument 'src_tensor dtype' is not valid.")
        a_burst_num = 32 // dtype_size
        full_tik_blk_num, tail_num = divmod(vec_len, a_burst_num)
        with self.tik_instance.if_scope(full_tik_blk_num > 0):
            self.cont_data_mv_1_bust(dst=dst_tensor, src=src_tensor[gm_offset],
                                     burst=full_tik_blk_num)
        # 地址回退处理尾部数据
        with self.tik_instance.if_scope(tail_num > 0):
            offset = vec_len - a_burst_num
            last_blk_ub = self.tik_instance.Tensor(
                FP16, (a_burst_num,), name="last_blk_ub", scope=UB)
            self.cont_data_mv_1_bust(
                dst=last_blk_ub, src=src_tensor[gm_offset + offset], burst=1)
            # offset非32bytes对齐，无法用datamove
            with self.tik_instance.for_range(0, a_burst_num) as idx:
                dst_tensor[offset + idx].set_as(last_blk_ub[idx])

    def move_vector_from_ub_to_gm(self, dst_tensor, src_tensor, gm_offset, block_h):
        """write the vector back to gm
        :param dst_tensor:
        :param src_tensor:
        :param gm_offset:
        :param block_h:
        :return:
        """
        try:
            dtype_size = DTYPE_SIZE[src_tensor.dtype]
        except KeyError:
            raise ValueError("The argument 'src_tensor dtype' is not valid.")
        a_burst_num = 32 // dtype_size
        full_tik_blk_num = block_h // a_burst_num
        with self.tik_instance.if_scope(full_tik_blk_num > 0):
            self.cont_data_mv_1_bust(dst=dst_tensor[gm_offset], src=src_tensor,
                                     burst=full_tik_blk_num)
        tail_num = block_h % a_burst_num
        with self.tik_instance.if_scope(tail_num > 0):
            offset = block_h - a_burst_num
            tmp_ub = self.tik_instance.Tensor(
                FP16, (a_burst_num,), name="tmp_ub", scope=UB)
            with self.tik_instance.for_range(0, a_burst_num) as idx:
                tmp_ub[idx].set_as(src_tensor[offset + idx])
            self.cont_data_mv_1_bust(
                dst=dst_tensor[gm_offset + offset], src=tmp_ub, burst=1)

    def scale_compute_vector(self, Sij_ub, dim):
        """scale compute vector"""
        scale_value = dim ** -0.5
        scale = self.tik_instance.Scalar(dtype=FP16)
        scale.set_as(scale_value)
        self.tik_instance.h_mul(Sij_ub, Sij_ub, scale)
        return Sij_ub


class FlashAttention(metaclass=ABCMeta):
    """The base class of FlashAttention"""

    def __init__(self, q, k, v, dim_mask, attn_mask, dropout_mask, alibi_mask, kernel_name,
                 tiling_stgy_cls,
                 prev_block_num=65536,
                 next_block_num=65536,
                 high_precision=False,
                 disable_debug=True):
        """
        Init parameter shape
        :param q: with shape: (B, h, N, d)
        :param k: with shape: (B, h, N, d)
        :param v: with shape: (B, h, N, d)
        :param dim_mask: with shape: (x, ) x equals length last dim that not padded to 16.
        :param attn_mask: with shape: (1, N, N) or (B, N, N)
        :param dropout_mask: with shape: (B, h, N, N)
        :param alibi_mask: with shape: (B, h, 1, N)
        :param kernel_name:
        :param tiling_stgy_cls:
        :param prev_block_num:
        :param next_block_num:
        :param disable_debug:
        """
        self.tik_instance = tik.Tik(disable_debug=disable_debug)
        self.core_num = get_soc_spec(tbe_platform.CORE_NUM)
        self.M = tbe_platform.get_soc_spec(tbe_platform.L1_SIZE)
        self.kernel_name = kernel_name
        self.cont_data_mv_1_bust = partial(self.tik_instance.data_move, sid=0, nburst=1,
                                           src_stride=0,
                                           dst_stride=0)
        self.tik_ops_utils = TikOpsUtils(self.tik_instance)
        self.parser_input_shape(alibi_mask, attn_mask,
                                dim_mask, dropout_mask, k, q, v)

        batch_size, h, Nq, d = self.q_shape
        self.head_num = h
        self.B, self.Nq, self.d = batch_size * h, Nq, d
        self.N = self.k_shape[2]

        self.l_shape = [batch_size, h, self.Nq]
        self.m_shape = [batch_size, h, self.Nq]
        self.O_shape = [batch_size, h, self.Nq, self.d]
        self.actual_d = self.d

        self.K0 = 16
        self.prev_block_num = prev_block_num
        self.next_block_num = next_block_num
        self.high_precision = high_precision
        if self.high_precision:
            self.precision_type = FP32
        else:
            self.precision_type = FP16

        if tiling_stgy_cls is None:
            self.tiling_stgy = XunfeiTiling(self.Nq, self.N, self.d)
        else:
            self.tiling_stgy: TilingStrategy = tiling_stgy_cls(
                self.Nq, self.N, self.d)
        self.Br = None
        self.last_Br = None
        self.Bc = None
        self.last_Bc = None
        self.Tr = None
        self.Tc = None
        self.Q_gm = None
        self.K_gm = None
        self.V_gm = None
        self.dim_mask_gm = None
        self.att_mask_gm = None
        self.drop_mask_gm = None
        self.alibi_mask_gm = None

    @staticmethod
    def get_gm_offset(batch_start, batch_idx, h, w, block_h, block_idx):
        """get gm offset"""
        gm_offset = (batch_start + batch_idx) * h * w + block_idx * block_h * w
        return gm_offset

    @staticmethod
    def get_alibi_gm_offset(batch_start, batch_idx, w, block_w, block_idx):
        """get alibi gm offset"""
        gm_offset = (batch_start + batch_idx) * w + block_idx * block_w
        return gm_offset

    @staticmethod
    def get_drop_mask_gm_offset(batch_start, batch_idx, h, w, block_h, block_h_idx, block_w, block_w_idx):
        """get drop mask gm offset"""
        gm_offset = (batch_start + batch_idx) * h * w + \
            block_h_idx * (w * block_h) + block_w_idx * block_w
        return gm_offset

    @abstractmethod
    def define_custom_inputs(self):
        """define custom inputs"""
        raise NotImplementedError

    @abstractmethod
    def define_outputs(self):
        """define outputs"""
        raise NotImplementedError

    @abstractmethod
    def collect_inputs(self):
        """collect inputs"""
        raise NotImplementedError

    @abstractmethod
    def collect_outputs(self):
        """collect outputs"""
        raise NotImplementedError

    def get_core_bath_info(self):
        """
        Get batch start and batch number of each NPU core.
        :return: Tensor([[core_1_batch_start, core_1_batch_num],...,[core_m_batch_start,
        core_m_batch_num]]), Tensor([[[core_1_batch_1_Tr_start, core_1_batch_1_Tr_end],...[core_1_batch_n_Tr_start,
        core_1_batch_n_Tr_end]],...,[[core_m_batch_1_Tr_start, core_m_batch_1_Tr_end],...[core_m_batch_n_Tr_start,
        core_m_batch_n_Tr_end]]
        """
        if self.core_num > self.B * self.Tr:
            self.core_num = self.B * self.Tr

        task_idx_to_batch_tr_idx = dict()
        for task_idx in range(self.B * self.Tr):
            batch_idx = task_idx // self.Tr
            tr_idx = task_idx % self.Tr
            task_idx_to_batch_tr_idx[task_idx] = [batch_idx, tr_idx]

        core_idx_to_batch_idx = defaultdict(lambda: [100000, -1])
        core_idx_to_tr_idx = defaultdict(
            lambda: defaultdict(lambda: [100000, -1]))
        task_start = 0
        avg_task_num_per_core, remain_task = divmod(
            self.B * self.Tr, self.core_num)

        for core_idx in range(self.core_num):
            cur_core_task_num = avg_task_num_per_core
            if core_idx < remain_task:
                cur_core_task_num += 1
            task_end = task_start + cur_core_task_num
            for task_idx in range(task_start, task_end):
                try:
                    batch_idx, tr_idx = task_idx_to_batch_tr_idx[task_idx]
                except KeyError:
                    raise ValueError("The argument 'task_idx' is not valid.")
                batch_start_end_pair = core_idx_to_batch_idx[core_idx]
                if batch_idx < batch_start_end_pair[0]:
                    batch_start_end_pair[0] = batch_idx
                if batch_idx > batch_start_end_pair[1]:
                    batch_start_end_pair[1] = batch_idx
                tr_start_end_pair = core_idx_to_tr_idx[core_idx][batch_idx]
                if tr_idx < tr_start_end_pair[0]:
                    tr_start_end_pair[0] = tr_idx
                if tr_idx > tr_start_end_pair[1]:
                    tr_start_end_pair[1] = tr_idx
            task_start = task_end

        core_idx_to_batch_info = self.tik_instance.Tensor(
            "int32", (self.core_num, 2), name="core_idx_to_batch_info", scope=UB
        )
        core_idx_to_tr_info = self.tik_instance.Tensor(
            "int32", (self.core_num, self.B, 2), name="core_idx_to_tr_info", scope=UB
        )
        for core_idx in core_idx_to_batch_idx:
            batch_start, batch_end = core_idx_to_batch_idx[core_idx]
            core_idx_to_batch_info[core_idx, 0] = batch_start
            core_idx_to_batch_info[core_idx, 1] = batch_end - batch_start + 1
            for batch_idx in core_idx_to_tr_idx[core_idx]:
                tr_start, tr_end = core_idx_to_tr_idx[core_idx][batch_idx]
                core_idx_to_tr_info[core_idx, batch_idx, 0] = tr_start
                core_idx_to_tr_info[core_idx, batch_idx, 1] = tr_end + 1
        return core_idx_to_batch_info, core_idx_to_tr_info

    def get_attn_mask_gm_offset(self, batch_start, batch_idx, h, w, block_h, block_h_idx, block_w, block_w_idx):
        """get attn mask gm offset"""
        if self.att_mask_shape[0] == 1:
            gm_offset = block_h_idx * (w * block_h) + block_w_idx * block_w
        else:
            gm_offset = ((batch_start + batch_idx) // self.head_num) * h * w \
                + block_h_idx * (w * block_h) + block_w_idx * block_w
        return gm_offset

    def parser_input_shape(self, alibi_mask, attn_mask, dim_mask, dropout_mask, k, q, v):
        """parser input shape"""
        self.has_dim_mask = False
        self.has_attn_mask = True
        self.has_drop_mask = False
        self.has_alibi_mask = False
        if isinstance(q, dict):
            self.q_shape = q["shape"]
            self.k_shape = k["shape"]
            self.v_shape = v["shape"]
            self.att_mask_shape = attn_mask["shape"]
        else:
            self.q_shape = q.shape
            self.k_shape = k.shape
            self.v_shape = v.shape
            self.att_mask_shape = attn_mask.shape

    def define_inputs_outputs(self):
        """define inputs outputs"""
        self.define_common_inputs()

        self.define_custom_inputs()

        self.define_outputs()

    def init(self):
        """init parameters"""
        tiling_para: TilingPara = self.tiling_stgy.tiling()

        self.Br = tiling_para.Br
        self.last_Br = tiling_para.last_Br
        self.Bc = tiling_para.Bc
        self.last_Bc = tiling_para.last_Bc
        self.Tr = tiling_para.Tr
        self.Tc = tiling_para.Tc

        self.define_inputs_outputs()

    def define_common_inputs(self):
        """define common input gm tensors"""
        self.Q_gm = self.tik_instance.Tensor(
            FP16, self.q_shape, name="Q_gm", scope=GM)
        self.K_gm = self.tik_instance.Tensor(
            FP16, self.k_shape, name="K_gm", scope=GM)
        self.V_gm = self.tik_instance.Tensor(
            FP16, self.v_shape, name="V_gm", scope=GM)
        if self.has_dim_mask:
            self.dim_mask_gm = self.tik_instance.Tensor(INT8, self.dim_mask_shape,
                                                        name="mask_gm", scope=GM)
        if self.has_attn_mask:
            self.att_mask_gm = self.tik_instance.Tensor(FP16, self.att_mask_shape,
                                                        name="att_mask_gm", scope=GM)
        if self.has_drop_mask:
            self.drop_mask_gm = self.tik_instance.Tensor(FP16, self.drop_mask_shape,
                                                         name="drop_mask_gm", scope=GM)
        if self.has_alibi_mask:
            self.alibi_mask_gm = self.tik_instance.Tensor(FP16, self.alibi_mask_shape,
                                                          name="alibi_mask_gm", scope=GM)

    def do_alibi_mask(self, Sij_ub, alibi_mask_gm_offset, m_aligned, n_aligned):
        """load alibi mask from gm to ub, then add Sij"""
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            alibi_mask_ub = self.tik_instance.Tensor(FP16, (1, n_aligned),
                                                     scope=UB, name="alibi_mask_ub")
            self.tik_instance.data_move(alibi_mask_ub, self.alibi_mask_gm[alibi_mask_gm_offset], 0, 1,
                                        n_aligned // 16, 0, 0)
            alibi_mask_ub_broadcast = self.tik_ops_utils.broadcast_row(
                alibi_mask_ub, (m_aligned, n_aligned))
            self.tik_instance.h_add(Sij_ub, Sij_ub, alibi_mask_ub_broadcast)

    def do_att_mask(self, Sij_ub, attn_mask_gm_offset, q_blk_height, kv_blk_height,
                    q_blk_h_aligned, kv_blk_h_aligned):
        """load attn mask from gm to ub, then mul it by MASK_FILL_VALUE and add Sij"""
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            att_mask_ub = self.tik_instance.Tensor(FP16, (q_blk_h_aligned, kv_blk_h_aligned),
                                                   scope=UB, name="att_mask_ub")
            self.tik_instance.data_move(att_mask_ub, self.att_mask_gm[attn_mask_gm_offset], 0,
                                        q_blk_height, kv_blk_height // 16, (self.N - kv_blk_height) // 16, 0)
            # this mul is done out of transormer layer and used for every attention
            self.tik_instance.h_add(Sij_ub, Sij_ub, att_mask_ub)

    def do_dropout_mask(self, Pij_ub, dropout_mask_gm_offset, kv_blk_h_aligned, kv_blk_height,
                        q_blk_h_aligned, q_blk_height, precision_type=FP16):
        """load drop mask from gm to ub, then mul it by Pij"""
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            dropout_mask_ub = self.tik_instance.Tensor(FP16, (q_blk_h_aligned, kv_blk_h_aligned),
                                                       scope=UB, name="drop_mask_ub")
            self.tik_instance.data_move(dropout_mask_ub, self.drop_mask_gm[dropout_mask_gm_offset], 0,
                                        q_blk_height, kv_blk_height // 16, (self.N - kv_blk_height) // 16, 0)
            if precision_type == FP32:
                dropout_mask_ub_fp32 = self.tik_instance.Tensor(FP32, (q_blk_h_aligned, kv_blk_h_aligned),
                                                                scope=UB, name="dropout_mask_ub_fp32")
                self.tik_instance.h_cast(
                    dropout_mask_ub_fp32, dropout_mask_ub, "none")
                self.tik_instance.h_mul(Pij_ub, Pij_ub, dropout_mask_ub_fp32)
            else:
                self.tik_instance.h_mul(Pij_ub, Pij_ub, dropout_mask_ub)

    @abstractmethod
    def compute_one_core(self, batch_start_s, batch_num_s, core_idx_to_tr_info, core_idx):
        """compute one core"""
        raise NotImplementedError

    def compute_process(self):
        """The compute process of FlashAttention"""
        self.init()

        core_idx_to_batch_info, core_idx_to_tr_info = self.get_core_bath_info()
        with self.tik_instance.for_range(begint=0, endt=self.core_num, name="core_index",
                                         block_num=self.core_num) as core_idx:
            batch_start_s = self.tik_instance.Scalar(
                "int32", name="batch_start_s")
            batch_num_s = self.tik_instance.Scalar("int32", name="batch_num_s")

            batch_start_s.set_as(core_idx_to_batch_info[core_idx, 0])
            batch_num_s.set_as(core_idx_to_batch_info[core_idx, 1])

            self.compute_one_core(batch_start_s, batch_num_s,
                                  core_idx_to_tr_info, core_idx)

        self.tik_instance.BuildCCE(
            kernel_name=self.kernel_name,
            inputs=self.collect_inputs(),
            outputs=self.collect_outputs(),
            config={"dump_cce_code": False,
                    "save_temp_cce_file": True, "enable_const_fold": True},
            enable_l2=True
        )


class FlashAttentionFwd(FlashAttention):
    """The implementation of flash attention forward
    This function contains the flash attention forward implementation used in flash attention (see paper)
    `FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness <https://arxiv.org/pdf/2205.14135.pdf>`
    """

    def __init__(self, query, key, value,
                 dim_mask, attn_mask, dropout_mask, alibi_mask,
                 kernel_name,
                 tiling_stgy: TilingStrategy,
                 prev_block_num=65536,
                 next_block_num=65536, high_precision=False, disable_debug=True):
        super(FlashAttentionFwd, self).__init__(query, key, value, dim_mask, attn_mask, dropout_mask, alibi_mask,
                                                kernel_name,
                                                tiling_stgy, prev_block_num, next_block_num, high_precision,
                                                disable_debug)
        self.O_gm = None
        self.l_gm = None
        self.m_gm = None
        self.O_gm_workspace = None

    def define_custom_inputs(self):
        """define custom inputs"""

    def define_outputs(self):
        """define outputs"""
        self.O_gm = self.tik_instance.Tensor(
            FP16, self.O_shape, name="O_gm", scope=GM, is_atomic_add=True)
        if self.high_precision:
            self.O_gm_workspace = self.tik_instance.Tensor(FP32, self.O_shape, name="O_gm_workspace", scope=GM,
                                                           is_workspace=True)
        self.l_gm = self.tik_instance.Tensor(self.precision_type, self.l_shape, name="l_gm", scope=GM,
                                             is_atomic_add=True, is_workspace=True)
        self.m_gm = self.tik_instance.Tensor(
            FP16, self.m_shape, name="m_gm", scope=GM, is_atomic_add=True, is_workspace=True)

    def softmax_compute(self, Sij_ub, mij_ub, lij_ub, m, n):
        """Refer to Algorithm 2 line12"""
        # mij = rowmax(Sij) 计算Sij每行的最大值
        self.tik_instance.h_reduce_max(mij_ub, Sij_ub[:, 0:n], 1)
        m_aligned = self.tik_ops_utils.up_align_to_K0(m)
        n_aligned = self.tik_ops_utils.up_align_to_K0(n)
        # Sij - mij
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            broadcast_mij_ub = self.tik_ops_utils.broadcast(
                mij_ub, (m_aligned, n_aligned))
            self.tik_instance.h_sub(Sij_ub, Sij_ub, broadcast_mij_ub)
        # exp
        if self.high_precision:
            Sij_ub_fp32 = self.tik_instance.Tensor(
                FP32, (m_aligned, n_aligned), name="Sij_ub_fp32", scope=tik.scope_ubuf
            )
            with self.tik_instance.new_stmt_scope(disable_sync=False):
                self.tik_instance.h_cast(Sij_ub_fp32, Sij_ub, "none")
                self.tik_instance.h_exp(Sij_ub_fp32, Sij_ub_fp32)
                self.tik_instance.h_cast(Sij_ub, Sij_ub_fp32, "none")
        else:
            self.tik_instance.h_exp(Sij_ub, Sij_ub)

        # cube impl rowsum
        Sij_l1_K1MK0_ws = self.tik_instance.Tensor(FP16, (n_aligned // 16, m_aligned, 16),
                                                   name="Sij_l1_K1MK0_ws", scope=L1)
        Sij_l1_K1MK0_ed = self.tik_ops_utils.MK_TO_K1MK0(
            Sij_ub, Sij_l1_K1MK0_ws)
        Sij_row_sum_ub = self.tik_ops_utils.row_sum_cube_impl(
            Sij_l1_K1MK0_ed, lij_ub, m, n, self.precision_type)

        if self.high_precision:
            return Sij_ub_fp32, mij_ub, Sij_row_sum_ub

        return Sij_ub, mij_ub, Sij_row_sum_ub

    def update_m_l(self, mi_old_ub, mij_ub, li_old_ub, lij_ub, vec_len):
        """Refer to Algorithm 2 line13
        mi_new = max(mi, mij), li_new = exp(mi-mi_new)*li + exp(mij - mi_new) * lij
        """
        dtype = li_old_ub.dtype
        vec_len_aligned = self.tik_ops_utils.up_align_to_K0(vec_len)
        mi_new_ub = self.tik_instance.Tensor(
            FP16, (vec_len_aligned,), name="mi_new_ub", scope=UB)
        li_new_ub = self.tik_instance.Tensor(
            dtype, (vec_len_aligned,), name="li_new_ub", scope=UB)
        self.tik_instance.h_max(mi_new_ub, mi_old_ub, mij_ub)

        self.tik_instance.h_sub(mi_old_ub, mi_old_ub, mi_new_ub)  # mi-mi_new
        self.tik_instance.h_exp(mi_old_ub, mi_old_ub)  # exp(mi-mi_new)

        self.tik_instance.h_sub(mij_ub, mij_ub, mi_new_ub)  # mij-mi_new
        self.tik_instance.h_exp(mij_ub, mij_ub)  # exp(mij-mi_new)

        with self.tik_instance.new_stmt_scope(disable_sync=False):
            mul_li_ub = self.tik_instance.Tensor(
                dtype, (vec_len_aligned,), scope=UB, name="mul_li_ub")
            mul_lij_ub = self.tik_instance.Tensor(
                dtype, (vec_len_aligned,), scope=UB, name="mul_lij_ub")
            if self.high_precision:
                self.tik_instance.h_cast(mul_li_ub, mi_old_ub, "none")
                self.tik_instance.h_cast(mul_lij_ub, mij_ub, "none")
                self.tik_instance.h_mul(mul_li_ub, mul_li_ub, li_old_ub)
                self.tik_instance.h_mul(mul_lij_ub, mul_lij_ub, lij_ub)
            else:
                self.tik_instance.h_mul(mul_li_ub, mi_old_ub, li_old_ub)
                self.tik_instance.h_mul(mul_lij_ub, mij_ub, lij_ub)
            self.tik_instance.h_add(li_new_ub, mul_li_ub, mul_lij_ub)
        return mi_new_ub, li_new_ub

    def update_o_m_l_fp32(self,
                          Pij_ub_fp32,
                          Vj_l1_K1NK0_ed,
                          Pij_ub,
                          mij_ub,
                          lij_ub,
                          batch_start,
                          batch_idx,
                          kv_blk_idx,
                          kv_blk_height,
                          q_blk_idx,
                          block_h):
        """ load o m l from gm and update them in ub, then write them back to gm
        :param Pij_Vj_ub: input tensor with shape of (q_blk_h_aligned, self.d)
        :param mij_ub: input tensor with shape of (Br)
        :param lij_ub: input tensor with shape of (Br)
        :param batch_start:
        :param batch_idx:
        :param kv_blk_idx:
        :param q_blk_idx:
        :param block_h:
        :return: None
        """
        vec_gm_offset = (batch_start + batch_idx) * \
            self.Nq + q_blk_idx * self.Br
        o_gm_offset = self.get_gm_offset(
            batch_start, batch_idx, self.Nq, self.d, self.Br, q_blk_idx)
        block_h_aligned = self.tik_ops_utils.up_align_to_K0(block_h)
        block_k_aligned_aligned = self.tik_ops_utils.up_align_to_K0(
            kv_blk_height)
        try:
            dtype_size = DTYPE_SIZE[FP32]
        except KeyError:
            raise ValueError("The argument 'FP32' is not valid.")
        with self.tik_instance.if_scope(tik.any(kv_blk_idx == 0, kv_blk_idx + self.prev_block_num == q_blk_idx)):
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.l_gm, lij_ub, vec_gm_offset, block_h)
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.m_gm, mij_ub, vec_gm_offset, block_h)
            li_new_rec_ub = self.tik_ops_utils.calc_vec_rec(lij_ub, block_h)
            for i in range(block_h):
                src_scalar = self.tik_instance.Scalar(
                    init_value=li_new_rec_ub[i], dtype=FP32)
                self.tik_instance.h_mul(
                    Pij_ub_fp32[i, :], Pij_ub_fp32[i, :], src_scalar)

            self.tik_instance.h_cast(Pij_ub, Pij_ub_fp32, "none")
            Pij_l1_K1MK0_ed = self.tik_instance.Tensor(
                FP16, (block_k_aligned_aligned // 16, block_h_aligned, 16), name="Pij_l1_K1MK0_ed", scope=L1
            )
            Pij_l1_K1MK0_ed = self.tik_ops_utils.MK_TO_K1MK0(
                Pij_ub, workspace_tensor=Pij_l1_K1MK0_ed)
            Pij_Vj_matmul_res_ub = self.tik_ops_utils.matmul_compute(Pij_l1_K1MK0_ed, Vj_l1_K1NK0_ed, block_h,
                                                                     kv_blk_height, self.actual_d, N1MN0_to_MN=True,
                                                                     precision_type=self.precision_type)  # Pij*Vj
            self.cont_data_mv_1_bust(dst=self.O_gm_workspace[o_gm_offset],
                                     src=Pij_Vj_matmul_res_ub,
                                     burst=block_h * self.d * dtype_size // 32)

        with self.tik_instance.else_scope():
            mi_ub = self.tik_instance.Tensor(
                FP16, (block_h_aligned,), name="mi_old_ub", scope=UB)
            li_ub = self.tik_instance.Tensor(
                FP32, (block_h_aligned,), name="li_ub", scope=UB)
            self.tik_ops_utils.move_vector_from_gm_to_ub(
                mi_ub, self.m_gm, vec_gm_offset, block_h)
            self.tik_ops_utils.move_vector_from_gm_to_ub(
                li_ub, self.l_gm, vec_gm_offset, block_h)
            mi_new_ub, li_new_ub = self.update_m_l(
                mi_ub, mij_ub, li_ub, lij_ub, block_h)
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.l_gm, li_new_ub, vec_gm_offset, block_h)
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.m_gm, mi_new_ub, vec_gm_offset, block_h)

            exp_m_old_fp32 = self.tik_instance.Tensor(
                FP32, (block_h_aligned,), scope=UB, name="exp_m_old_fp32")
            exp_m_cur_fp32 = self.tik_instance.Tensor(
                FP32, (block_h_aligned,), scope=UB, name="exp_m_cur_fp32")
            self.tik_instance.h_cast(exp_m_old_fp32, mi_ub, "none")
            self.tik_instance.h_cast(exp_m_cur_fp32, mij_ub, "none")

            li_new_rec_ub = self.tik_ops_utils.calc_vec_rec(li_new_ub, block_h)
            self.tik_instance.h_mul(
                exp_m_cur_fp32, exp_m_cur_fp32, li_new_rec_ub)
            for i in range(block_h):
                src_scalar = self.tik_instance.Scalar(
                    init_value=exp_m_cur_fp32[i], dtype=FP32)
                self.tik_instance.h_mul(
                    Pij_ub_fp32[i, :], Pij_ub_fp32[i, :], src_scalar)

            self.tik_instance.h_cast(Pij_ub, Pij_ub_fp32, "none")
            # ub -> l1
            Pij_l1_K1MK0_ed = self.tik_instance.Tensor(
                FP16, (block_k_aligned_aligned // 16, block_h_aligned, 16), name="Pij_l1_K1MK0_ed", scope=L1
            )
            Pij_l1_K1MK0_ed = self.tik_ops_utils.MK_TO_K1MK0(
                Pij_ub, workspace_tensor=Pij_l1_K1MK0_ed)
            Pij_Vj_matmul_res_ub = self.tik_ops_utils.matmul_compute(Pij_l1_K1MK0_ed, Vj_l1_K1NK0_ed, block_h,
                                                                     kv_blk_height, self.actual_d, N1MN0_to_MN=True,
                                                                     precision_type=self.precision_type)  # Pij*Vj
            Oi_ub = self.tik_instance.Tensor(
                FP32, (block_h_aligned, self.d), scope=UB, name="Oi_ub")
            self.cont_data_mv_1_bust(dst=Oi_ub, src=self.O_gm_workspace[o_gm_offset],
                                     burst=block_h * self.d * dtype_size // 32)

            self.tik_instance.h_mul(li_new_rec_ub, li_new_rec_ub, li_ub)
            self.tik_instance.h_mul(
                li_new_rec_ub, li_new_rec_ub, exp_m_old_fp32)

            with self.tik_instance.new_stmt_scope(disable_sync=False):
                with self.tik_instance.for_range(begint=0, endt=block_h) as i:
                    src_scalar = self.tik_instance.Scalar(
                        init_value=li_new_rec_ub[i], dtype=FP32)
                    self.tik_instance.h_mul(
                        Oi_ub[i, :], Oi_ub[i, :], src_scalar)

            self.tik_instance.h_add(Oi_ub, Oi_ub, Pij_Vj_matmul_res_ub)
            self.cont_data_mv_1_bust(dst=self.O_gm_workspace[o_gm_offset],
                                     src=Oi_ub,
                                     burst=block_h * self.d * dtype_size // 32)

    def update_o_gm(self, block_h, li_new_rec_ub, o_gm_offset, ub_data):
        """Load o from gm and update it, then write it back to gm"""
        block_h_aligned = self.tik_ops_utils.up_align_to_K0(block_h)
        half_block_h1 = self.tik_ops_utils.up_align_to_K0(block_h // 2)
        half_block_h2 = block_h_aligned - half_block_h1
        # double buffer: vec and mte3 parallel
        with self.tik_instance.for_range(0, 2, thread_num=2) as t_idx:
            with self.tik_instance.if_scope(t_idx == 0):
                row_begin = 0
                row_end = half_block_h1
                broadcast_li_new_rec_ub = self.tik_ops_utils.broadcast(
                    li_new_rec_ub[row_begin:row_end], (half_block_h1, self.d)
                )
                self.tik_instance.h_mul(ub_data[row_begin:row_end, :],
                                        ub_data[row_begin:row_end, :],
                                        broadcast_li_new_rec_ub)
                if half_block_h1 <= block_h:
                    self.cont_data_mv_1_bust(dst=self.O_gm[o_gm_offset],
                                             src=ub_data[row_begin:row_end, :],
                                             burst=half_block_h1 * self.d // 16)
                else:
                    self.cont_data_mv_1_bust(dst=self.O_gm[o_gm_offset],
                                             src=ub_data[row_begin:row_end, :],
                                             burst=block_h * self.d // 16)
            with self.tik_instance.else_scope():
                if half_block_h2 > 0:
                    row_begin = half_block_h1
                    row_end = row_begin + half_block_h2
                    broadcast_li_new_rec_ub = self.tik_ops_utils.broadcast(
                        li_new_rec_ub[row_begin:row_end], (
                            half_block_h2, self.d)
                    )
                    self.tik_instance.h_mul(ub_data[row_begin:row_end, :],
                                            ub_data[row_begin:row_end, :],
                                            broadcast_li_new_rec_ub)
                    cur_o_gm_offset = o_gm_offset + half_block_h1 * self.d
                    self.cont_data_mv_1_bust(dst=self.O_gm[cur_o_gm_offset],
                                             src=ub_data[row_begin:row_end, :],
                                             burst=(block_h - half_block_h1) * self.d // 16)

    def update_Oi(
            self,
            Oi_ub,
            exp_mi_sub_mi_new,
            Pij_Vj_ub,
            exp_mij_sub_mi_new,
            li_new_rec_ub,
            li_ub,
            o_gm_offset,
            block_h
    ):
        """Refer to Algorithm 2 line15"""
        block_h_aligned = self.tik_ops_utils.up_align_to_K0(block_h)
        diag_exp_Oi_ub = self.diag_exp_Oi(
            li_ub, exp_mi_sub_mi_new, Oi_ub, block_h_aligned)
        # exp_mij_sub_mi_new * Pij_Vj_ub
        exp_Pij_Vj_ub = self.exp_Pij_Vj(
            exp_mij_sub_mi_new, Pij_Vj_ub, block_h_aligned)

        # (diag(li)_exp_Oi + exp_P_V)
        sum_diag_exp_Oi_and_exp_Pij_Vj_ub = diag_exp_Oi_ub
        self.tik_instance.h_add(
            sum_diag_exp_Oi_and_exp_Pij_Vj_ub,
            sum_diag_exp_Oi_and_exp_Pij_Vj_ub,
            exp_Pij_Vj_ub
        )
        self.update_o_gm(block_h, li_new_rec_ub, o_gm_offset,
                         sum_diag_exp_Oi_and_exp_Pij_Vj_ub)

    def diag_exp_Oi(self, li_ub, exp_mi_sub_mi_new, Oi_ub, block_h_aligned):
        """Refer to Algorithm 2 line15
        li * exp(mi - mi_new) * Oi
        """
        self.tik_instance.h_mul(exp_mi_sub_mi_new, exp_mi_sub_mi_new, li_ub)
        diag_exp = exp_mi_sub_mi_new
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            broadcast_diag_exp = self.tik_ops_utils.broadcast(
                diag_exp, (block_h_aligned, self.d))
            self.tik_instance.h_mul(Oi_ub, Oi_ub, broadcast_diag_exp)
        return Oi_ub

    def exp_Pij_Vj(self, exp_mij_sub_mi_new, Pij_Vj_ub, block_h_aligned):
        """Refer to Algorithm 2 line15
        exp(mij - mi_new) * Pij * Vj
        """
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            broadcast_exp_mij_sub_mi_new = self.tik_ops_utils.broadcast(exp_mij_sub_mi_new,
                                                                        (block_h_aligned, self.d))
            self.tik_instance.h_mul(
                Pij_Vj_ub, Pij_Vj_ub, broadcast_exp_mij_sub_mi_new)
        return Pij_Vj_ub

    def update_o_m_l(self,
                     Pij_ub,
                     Vj_l1_K1NK0_ed,
                     mij_ub,
                     lij_ub,
                     batch_start,
                     batch_idx,
                     kv_blk_idx,
                     kv_blk_height,
                     q_blk_idx,
                     block_h):
        """Refer to Algorithm 2 line13 and line15 in FlashAttention"""
        vec_gm_offset = (batch_start + batch_idx) * \
            self.Nq + q_blk_idx * self.Br
        o_gm_offset = self.get_gm_offset(
            batch_start, batch_idx, self.Nq, self.d, self.Br, q_blk_idx
        )
        block_h_aligned = self.tik_ops_utils.up_align_to_K0(block_h)
        kv_blk_h_aligned = self.tik_ops_utils.up_align_to_K0(kv_blk_height)
        Pij_l1_K1MK0_ed = self.tik_instance.Tensor(
            FP16, (kv_blk_h_aligned // 16, block_h_aligned, 16), name="Pij_l1", scope=L1
        )
        Pij_l1_K1MK0_ed = self.tik_ops_utils.MK_TO_K1MK0(
            Pij_ub, workspace_tensor=Pij_l1_K1MK0_ed)
        Pij_Vj_matmul_res_ub = self.tik_ops_utils.matmul_compute(Pij_l1_K1MK0_ed, Vj_l1_K1NK0_ed, block_h,
                                                                 kv_blk_height, self.actual_d,
                                                                 N1MN0_to_MN=True)  # Pij*Vj
        with self.tik_instance.if_scope(
                tik.any(kv_blk_idx == 0, kv_blk_idx + self.prev_block_num == q_blk_idx)):
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.l_gm, lij_ub, vec_gm_offset, block_h)
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.m_gm, mij_ub, vec_gm_offset, block_h)
            li_new_rec_ub = self.tik_ops_utils.calc_vec_rec(lij_ub, block_h)
            self.update_o_gm(block_h, li_new_rec_ub,
                             o_gm_offset, Pij_Vj_matmul_res_ub)
        with self.tik_instance.else_scope():
            mi_ub = self.tik_instance.Tensor(
                FP16, (block_h_aligned,), name="mi_old_ub", scope=UB)
            li_ub = self.tik_instance.Tensor(
                FP16, (block_h_aligned,), name="li_ub", scope=UB)
            self.tik_ops_utils.move_vector_from_gm_to_ub(
                mi_ub, self.m_gm, vec_gm_offset, block_h)
            self.tik_ops_utils.move_vector_from_gm_to_ub(
                li_ub, self.l_gm, vec_gm_offset, block_h)

            # 更新 l, m
            mi_new_ub, li_new_ub = self.update_m_l(
                mi_ub, mij_ub, li_ub, lij_ub, block_h)
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.l_gm, li_new_ub, vec_gm_offset, block_h)
            self.tik_ops_utils.move_vector_from_ub_to_gm(
                self.m_gm, mi_new_ub, vec_gm_offset, block_h)

            exp_mi_sub_mi_new = mi_ub
            exp_mij_sub_mi_new = mij_ub
            # 载入Oi 到 UB
            Oi_ub = self.tik_instance.Tensor(
                FP16, (block_h_aligned, self.d), scope=UB, name="Oi_ub")
            self.cont_data_mv_1_bust(dst=Oi_ub, src=self.O_gm[o_gm_offset],
                                     burst=block_h * self.d // 16)

            li_new_rec_ub = self.tik_ops_utils.calc_vec_rec(li_new_ub, block_h)

            self.update_Oi(
                Oi_ub,
                exp_mi_sub_mi_new,
                Pij_Vj_matmul_res_ub,
                exp_mij_sub_mi_new,
                li_new_rec_ub,
                li_ub,
                o_gm_offset,
                block_h
            )

    def compute_in_each_kv_block(self, batch_start, batch_idx, kv_blk_idx, kv_blk_height,
                                 core_idx_to_tr_info, core_idx):
        """The forward computation in each outer loop"""
        kv_blk_height_aligned = self.tik_ops_utils.up_align_to_K0(
            kv_blk_height)
        # load Kj (kv_blk_idx_th block of K_gm), then reorder it for Q*KjT
        Kj_l1 = self.tik_instance.Tensor(
            FP16, (kv_blk_height_aligned, self.d), name="Kj_l1", scope=L1)
        kv_gm_offset = self.get_gm_offset(batch_start, batch_idx, self.N, self.d, self.Bc,
                                          kv_blk_idx)
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            Kj_ub = self.tik_instance.Tensor(
                FP16, (kv_blk_height_aligned, self.d), name="Kj_ub", scope=UB)
            self.cont_data_mv_1_bust(dst=Kj_ub, src=self.K_gm[kv_gm_offset],
                                     burst=kv_blk_height * self.d // 16)
            KjT_l1_K1MK0_ed = self.tik_ops_utils.MK_TO_K1MK0(
                Kj_ub, workspace_tensor=Kj_l1)

        # load Vj (kv_blk_idx_th block of V_gm), then reorder for Pij*Vj
        Vj_l1 = self.tik_instance.Tensor(
            FP16, (kv_blk_height_aligned, self.d), name="Vj_l1", scope=L1)
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            Vj_ub = self.tik_instance.Tensor(
                FP16, (kv_blk_height_aligned, self.d), name="Vj_ub", scope=UB)
            self.cont_data_mv_1_bust(dst=Vj_ub, src=self.V_gm[kv_gm_offset],
                                     burst=kv_blk_height * self.d // 16)
            Vj_l1_K1NK0_ed = self.tik_ops_utils.KN_TO_K1NK0(
                Vj_ub, workspace_tensor=Vj_l1)

        tr_start_s = self.tik_instance.Scalar("int32", name="tr_start_s")
        tr_end_s = self.tik_instance.Scalar("int32", name="tr_end_s")
        tr_start_s.set_as(
            core_idx_to_tr_info[core_idx, batch_start + batch_idx, 0])
        tr_end_s.set_as(
            core_idx_to_tr_info[core_idx, batch_start + batch_idx, 1])
        with self.tik_instance.for_range(tr_start_s, tr_end_s, name="q_blk_idx") as q_blk_idx:
            # 根据atten_mask倒三角特性，过滤无效计算
            with self.tik_instance.if_scope(tik.all(kv_blk_idx - self.next_block_num <= q_blk_idx,
                                                    q_blk_idx <= kv_blk_idx + self.prev_block_num)):
                with self.tik_instance.if_scope(q_blk_idx != self.Tr - 1):
                    self.compute_in_each_q_block(KjT_l1_K1MK0_ed, Vj_l1_K1NK0_ed, batch_idx,
                                                 batch_start,
                                                 kv_blk_height, self.Br, q_blk_idx, kv_blk_idx)
                with self.tik_instance.else_scope():
                    self.compute_in_each_q_block(KjT_l1_K1MK0_ed, Vj_l1_K1NK0_ed, batch_idx,
                                                 batch_start,
                                                 kv_blk_height, self.last_Br, q_blk_idx, kv_blk_idx)

    def compute_in_each_q_block(self, KjT_l1_K1MK0_ed, Vj_l1_K1NK0_ed, batch_idx, batch_start,
                                kv_blk_height, q_blk_height, q_blk_idx, kv_blk_idx):
        """The forward computation in each inner loop"""
        kv_blk_h_aligned = self.tik_ops_utils.up_align_to_K0(kv_blk_height)
        q_blk_h_aligned = self.tik_ops_utils.up_align_to_K0(q_blk_height)
        # load Qi (q_blk_idx_th block of Q_gm), then reorder it fo Qi*KjT
        Qi_l1 = self.tik_instance.Tensor(
            FP16, (q_blk_h_aligned, self.d), scope=L1, name="Qi_l1")
        q_gm_offset = self.get_gm_offset(
            batch_start, batch_idx, self.Nq, self.d, self.Br, q_blk_idx)
        with self.tik_instance.new_stmt_scope(disable_sync=False):
            Qi_ub = self.tik_instance.Tensor(
                FP16, (q_blk_h_aligned, self.d), scope=UB, name="Qi_ub")
            self.cont_data_mv_1_bust(dst=Qi_ub, src=self.Q_gm[q_gm_offset],
                                     burst=q_blk_height * self.d // 16)
            Qi_l1_K1MK0_ed = self.tik_ops_utils.MK_TO_K1MK0(
                Qi_ub, workspace_tensor=Qi_l1)

        lij_ub = self.tik_instance.Tensor(
            self.precision_type, (q_blk_h_aligned,), scope=UB, name="lij_ub")
        mij_ub = self.tik_instance.Tensor(
            FP16, (q_blk_h_aligned,), scope=UB, name="mij_ub")
        # QK^T Q shape: (q_blk_h_aligned, self.d), K^T shape: (self.d, kv_blk_h_aligned)
        Sij_ub_MN_ed = self.tik_ops_utils.matmul_compute(Qi_l1_K1MK0_ed, KjT_l1_K1MK0_ed, m=q_blk_height,
                                                         k=self.actual_d, n=kv_blk_height,
                                                         N1MN0_to_MN=True)  # Qi*KjT
        if self.has_alibi_mask:
            alibi_mask_gm_offset = self.get_alibi_gm_offset(
                batch_start, batch_idx, self.N, self.Bc, kv_blk_idx)
            self.do_alibi_mask(Sij_ub_MN_ed, alibi_mask_gm_offset,
                               q_blk_h_aligned, kv_blk_h_aligned)

        # att_mask
        if self.has_attn_mask:
            attn_mask_gm_offset = self.get_attn_mask_gm_offset(batch_start, batch_idx, self.Nq, self.N,
                                                               self.Br, q_blk_idx, self.Bc, kv_blk_idx)
            self.do_att_mask(Sij_ub_MN_ed, attn_mask_gm_offset, q_blk_height, kv_blk_height,
                             q_blk_h_aligned, kv_blk_h_aligned)

        Pij_ub, mij_ub, lij_ub = self.softmax_compute(
            Sij_ub_MN_ed, mij_ub, lij_ub, q_blk_height, kv_blk_height
        )  # self.high_precision=True, Pij_ub return type fp32
        # dropout_mask
        if self.has_drop_mask:
            dropout_mask_gm_offset = self.get_drop_mask_gm_offset(batch_start, batch_idx, self.Nq,
                                                                  self.N, self.Br, q_blk_idx, self.Bc,
                                                                  kv_blk_idx)
            self.do_dropout_mask(Pij_ub, dropout_mask_gm_offset, kv_blk_h_aligned, kv_blk_height,
                                 q_blk_h_aligned, q_blk_height, precision_type=self.precision_type)
        if self.high_precision:
            self.update_o_m_l_fp32(
                Pij_ub,
                Vj_l1_K1NK0_ed,
                Sij_ub_MN_ed,
                mij_ub,
                lij_ub,
                batch_start,
                batch_idx,
                kv_blk_idx,
                kv_blk_height,
                q_blk_idx,
                q_blk_height
            )
        else:
            self.update_o_m_l(
                Pij_ub,
                Vj_l1_K1NK0_ed,
                mij_ub,
                lij_ub,
                batch_start,
                batch_idx,
                kv_blk_idx,
                kv_blk_height,
                q_blk_idx,
                q_blk_height
            )

    def compute_one_core(self, batch_start_sc, batch_num_sc, core_idx_to_tr_info, core_idx):
        """The computation of FlashAttention forward on each core"""
        with self.tik_instance.for_range(0, batch_num_sc, name="batch_index") as batch_idx:
            with self.tik_instance.for_range(0, self.Tc, name="kv_blk_idx") as kv_blk_idx:
                with self.tik_instance.if_scope(kv_blk_idx != self.Tc - 1):
                    self.compute_in_each_kv_block(batch_start_sc, batch_idx, kv_blk_idx, self.Bc,
                                                  core_idx_to_tr_info, core_idx)
                with self.tik_instance.else_scope():
                    self.compute_in_each_kv_block(batch_start_sc, batch_idx, kv_blk_idx, self.last_Bc,
                                                  core_idx_to_tr_info, core_idx)
            if self.high_precision:
                block_h = 128
                gm_offset = (batch_start_sc + batch_idx) * (self.Nq * self.d)
                temp_ub = self.tik_instance.Tensor(
                    FP32, (block_h, self.d), name="temp_ub", scope=UB)
                temp_ub_fp16 = self.tik_instance.Tensor(
                    FP16, (block_h, self.d), name="temp_ub_fp16", scope=UB)
                try:
                    dtype32_size = DTYPE_SIZE[FP32]
                except KeyError:
                    raise ValueError("The argument 'FP32' is not valid.")
                try:
                    dtype16_size = DTYPE_SIZE[FP16]
                except KeyError:
                    raise ValueError("The argument 'FP16' is not valid.")
                if self.Nq // block_h // 2 > 0:
                    with self.tik_instance.for_range(0, self.Nq // block_h // 2) as i:
                        with self.tik_instance.for_range(0, 2, thread_num=2) as t_idx:
                            index = i * 2 + t_idx
                            gm_offset += index * (block_h * self.d)
                            self.cont_data_mv_1_bust(dst=temp_ub, src=self.O_gm_workspace[gm_offset],
                                                     burst=block_h * self.d * dtype32_size // 32)
                            self.tik_instance.h_cast(
                                temp_ub_fp16, temp_ub, "none")
                            self.cont_data_mv_1_bust(dst=self.O_gm[gm_offset], src=temp_ub_fp16,
                                                     burst=block_h * self.d * dtype16_size // 32)
                if self.Nq % (block_h * 2) > 0:
                    gm_offset = (batch_start_sc + batch_idx) * (self.Nq * self.d) + \
                                (self.Nq // (block_h * 2) * 2) * \
                        (block_h * self.d)
                    last_block_h = self.Nq % (block_h * 2)
                    self.cont_data_mv_1_bust(dst=temp_ub, src=self.O_gm_workspace[gm_offset],
                                             burst=last_block_h * self.d * dtype32_size // 32)
                    self.tik_instance.h_cast(temp_ub_fp16, temp_ub, "none")
                    self.cont_data_mv_1_bust(dst=self.O_gm[gm_offset], src=temp_ub_fp16,
                                             burst=last_block_h * self.d * dtype16_size // 32)

    def collect_inputs(self):
        """collect all input gm tensors into input_gm_list,
        the input list should keep order with the para order in Primitive and init
        """
        input_gm_list = [self.Q_gm, self.K_gm, self.V_gm, self.att_mask_gm]
        if self.has_dim_mask:
            input_gm_list.append(self.dim_mask_gm)
        if self.has_drop_mask:
            input_gm_list.append(self.drop_mask_gm)
        if self.has_alibi_mask:
            input_gm_list.append(self.alibi_mask_gm)

        return input_gm_list

    def collect_outputs(self):
        """collect all output gm tensors into output_gm_list,
        the output list should keep order with the para order in Primitive and init
        """
        return [self.O_gm]


def flash_attention(query, key, value, attn_mask, dim_mask=None, dropout_mask=None, alibi_mask=None,
                    prev_block_num=65536, next_block_num=0, high_precision=False, tiling_stgy_name='xunfei',
                    kernel_name="flash_attention", disable_debug=True):
    """
    algorithm: flash_attention_backward

    Parameters
    ----------
    query : dict. shape and dtype of input, only support float16
    key : dict. shape and dtype of input, only support float16
    value: dict. shape and dtype of input, only support float16
    dim_mask: dict. shape and dtype of input, only support int8
    attn_mask: dict. shape and dtype of input, only support float16
    dropout_mask: dict. shape and dtype of input, only support float16
    alibi_mask: dict. shape and dtype of input, only support float16
    prev_block_num: int. an attribute used to define sparse attention
    next_block_num: int. an attribute used to define sparse attention
    tiling_stgy_name: str. an attribute used to choose the tiling strategy
    kernel_name: str. cce kernel name, default value is real_div
    disable_debug: bool. whether disable debug

    Returns
    -------
    tik_instance
    """
    fa = FlashAttentionFwd(query=query, key=key, value=value, dim_mask=dim_mask, attn_mask=attn_mask,
                           dropout_mask=dropout_mask, alibi_mask=alibi_mask, kernel_name=kernel_name,
                           tiling_stgy=TilingStrategy.from_strategy_name(
                               tiling_stgy_name),
                           prev_block_num=prev_block_num, next_block_num=next_block_num,
                           high_precision=high_precision, disable_debug=disable_debug)
    fa.compute_process()
    return fa.tik_instance
