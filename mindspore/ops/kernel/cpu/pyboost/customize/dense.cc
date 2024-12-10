/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/pyboost/customize/dense.h"
#include "kernel/cpu/cpu_kernel.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/cpu/pyboost/auto_generate/transpose.h"
#include "kernel/cpu/pyboost/auto_generate/contiguous.h"
#include "kernel/cpu/pyboost/auto_generate/matmul_ext.h"
#include "kernel/cpu/pyboost/auto_generate/add.h"
#include "kernel/functions/auto_generate/functions.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
ValueTuplePtr GetTransposePerm(const BaseTensorPtr &weight_tensor) {
  const auto &shape = weight_tensor->shape();
  size_t size = shape.size();
  std::vector<ValuePtr> perm(size);
  if (size < kDim2) {
    auto zero = std::make_shared<Int64Imm>(0);
    perm[0] = MakeValue(zero);
    return std::make_shared<ValueTuple>(perm);
  }
  perm[size - kDim1] = MakeValue(static_cast<int64_t>(size - kDim2));
  perm[size - kDim2] = MakeValue(static_cast<int64_t>(size - kDim1));
  for (size_t i = 0; i < size - kDim2; ++i) {
    perm[i] = MakeValue(static_cast<int64_t>(i));
  }
  return std::make_shared<ValueTuple>(perm);
}
}  // namespace

void DenseCPUCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                       const BaseTensorPtr &weight_tensor, const std::optional<BaseTensorPtr> &bias_tensor) {
  MS_LOG(DEBUG) << "Dense Launch start";
  OpRunner::InferOpOutput(op, input_tensor, weight_tensor, bias_tensor);
  auto perm = GetTransposePerm(weight_tensor);
  auto output = matmul_ext(input_tensor, contiguous(transpose(weight_tensor, perm)));
  if (bias_tensor.has_value()) {
    output = add(output, bias_tensor.value());
  }
  op->set_outputs({output});
  MS_LOG(DEBUG) << "Dense Launch end";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
