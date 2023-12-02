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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_NATIVE_ASCEND_NATIVE_IMPL_MATMUL_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_NATIVE_ASCEND_NATIVE_IMPL_MATMUL_H_
#pragma once

namespace mindspore::ascend_native {
void PrepareMatmul(void **tile_data_d, void **tile_data_h, int m, int n, int k, bool ta, bool tb, bool bias, bool bmm,
                   void *stream, void *ctx);
void PrepareMatmulExtra(void **tile_data_d, MMExtra *tile_data_h, void *stream, void *ctx, uint32_t bmm_num = 1,
                        uint32_t lda = -1, uint32_t ldb = -1, uint32_t ldc = -1);
void Matmul(bool ta, bool tb, void *mat_a, void *mat_b, void *mat_c, void *bias, void *tiling_data_d,
            void *tiling_data_h, void *ws, bool bmm, void *extra, void *stream);
}  // namespace mindspore::ascend_native
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_NATIVE_ASCEND_NATIVE_IMPL_MATMUL_H_
