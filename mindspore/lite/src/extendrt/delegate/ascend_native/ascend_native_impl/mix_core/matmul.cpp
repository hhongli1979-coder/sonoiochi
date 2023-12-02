/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef __CCE_KT_TEST__
#define __mix__[ mix ]
#else
#define __mix__
#endif

#include "extendrt/delegate/ascend_native/ascend_native_impl/utils.h"
#include "kernel_operator.h"
#include "tiling_if.h"
#include "extendrt/delegate/ascend_native/ascend_native_impl/mix_core/matmul.h"
#define CLNTSRV
#include "extendrt/delegate/ascend_native/ascend_native_impl/op_custom_gemm.h"

namespace mindspore::ascend_native {
void PrepareMatmul(void **tile_data_d, void **tile_data_h, int m, int n, int k, bool ta, bool tb, bool bias, bool bmm,
                   void *stream, void *ctx) {
  int tile_size = tiling_size();
  *tile_data_h = malloc(tile_size);
  int row = m;
  int col = n;
  int deep = k;
  int core_num = (bmm) ? 1 : CORE_NUM;
  buildTiling(core_num, row, col, deep, ta, tb, bias, *tile_data_h, tile_size);
  *tile_data_d = ascend_native::MallocCopy(*tile_data_h, tile_size, ctx);
}

void PrepareMatmulExtra(void **tile_data_d, MMExtra *tile_data_h, void *stream, void *ctx, uint32_t bmm_num,
                        uint32_t lda, uint32_t ldb, uint32_t ldc) {
  int tile_size = sizeof(MMExtra);
  buildMMExtra(tile_data_h, bmm_num, lda, ldb, ldc);
  *tile_data_d = ascend_native::MallocCopy(reinterpret_cast<void *>(tile_data_h), tile_size, ctx);
}

__global__ __mix__ void mmfuse_custom(bool ta, bool tb, GM_ADDR mat_a, GM_ADDR mat_b, GM_ADDR mat_c, GM_ADDR bias,
                                      GM_ADDR tiling_data, GM_ADDR ws, GM_ADDR extra) {
  constexpr int pipe = 1;
  if (!ta && !tb)
    kernel_mm_fuse_operator<half, false, false, KernelFuseNone<half, pipe>, pipe>(mat_a, mat_b, mat_c, bias,
                                                                                  tiling_data, ws, extra);
  else if (ta && !tb)
    kernel_mm_fuse_operator<half, true, false, KernelFuseNone<half, pipe>, pipe>(mat_a, mat_b, mat_c, bias, tiling_data,
                                                                                 ws, extra);
  else if (!ta && tb)
    kernel_mm_fuse_operator<half, false, true, KernelFuseNone<half, pipe>, pipe>(mat_a, mat_b, mat_c, bias, tiling_data,
                                                                                 ws, extra);
  else if (ta && tb)
    kernel_mm_fuse_operator<half, true, true, KernelFuseNone<half, pipe>, pipe>(mat_a, mat_b, mat_c, bias, tiling_data,
                                                                                ws, extra);
}

void Matmul(bool ta, bool tb, void *mat_a, void *mat_b, void *mat_c, void *bias, void *tiling_data_d,
            void *tiling_data_h, void *ws, bool bmm, void *extra, void *stream) {
  auto tiling = reinterpret_cast<TCubeTiling *>(tiling_data_h);
  int core_num = (bmm) ? CORE_NUM : tiling->usedCoreNum;
  mmfuse_custom<<<core_num, nullptr, stream>>>(
    ta, tb, reinterpret_cast<GM_ADDR>(mat_a), reinterpret_cast<GM_ADDR>(mat_b), reinterpret_cast<GM_ADDR>(mat_c),
    reinterpret_cast<GM_ADDR>(bias), reinterpret_cast<GM_ADDR>(tiling_data_d), reinterpret_cast<GM_ADDR>(ws),
    reinterpret_cast<GM_ADDR>(extra));
}
}  // namespace mindspore::ascend_native
