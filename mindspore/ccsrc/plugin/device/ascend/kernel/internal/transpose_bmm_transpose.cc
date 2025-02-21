/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/internal/transpose_bmm_transpose.h"

#include <memory>
#include "kernel/kernel.h"

namespace mindspore {
namespace kernel {
internal::InternalOpPtr InternalTransposeBMMTranspose::CreateKernel(
  const internal::InputsImmutableInfoList &inputs_ii, const internal::OutputsImmutableInfoList &outputs_ii,
  const std::vector<KernelTensor *> &ms_inputs, const std::vector<KernelTensor *> &ms_outputs) {
  internal::TransposeBMMTransposeParam param;
  param.perm_in = ms_inputs[2]->GetValueWithCheck<std::vector<int64_t>>();
  param.perm_out = ms_inputs[3]->GetValueWithCheck<std::vector<int64_t>>();
  auto shape = ms_inputs[0]->GetShapeVector();
  for (size_t i = 0; i < param.perm_in.size(); ++i) {
    if (param.perm_in[i] < 0) {
      param.perm_in[i] += shape.size();
    }

    if (param.perm_out[i] < 0) {
      param.perm_out[i] += shape.size();
    }
  }
  return internal::CreateTransposeBMMTransposeOp(inputs_ii, outputs_ii, param,
                                                 internal::kInternalTransposeBMMTransposeOpName);
}
MS_INTERNAL_KERNEL_FACTORY_REG(TransposeBMMTranspose, internal::kInternalTransposeBMMTransposeOpName,
                               InternalTransposeBMMTranspose);
REG_MS_TO_INTERNAL_IN_TENSOR_IDX_MAP(TransposeBMMTranspose, INPUT_NUM_2, INDEX_0, INDEX_1);
REG_MS_TO_INTERNAL_OUT_TENSOR_IDX_MAP(TransposeBMMTranspose, OUTPUT_NUM_1, INDEX_0);
}  // namespace kernel
}  // namespace mindspore
