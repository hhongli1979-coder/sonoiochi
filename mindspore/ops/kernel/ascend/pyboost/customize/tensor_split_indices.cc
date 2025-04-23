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

#include "kernel/ascend/pyboost/customize/tensor_split_indices.h"
#include <cstdint>
#include <memory>
#include <vector>
#include "include/common/utils/utils.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void TensorSplitIndicesAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                       const ValueTuplePtr &indices, const Int64ImmPtr &dim) {
  auto input_shape = input->shape();
  auto indices_val = ConvertValueTupleToVector<int64_t>(indices);
  auto num_indices = SizeToLong(indices_val.size());
  auto dim_val = GetValue<int64_t>(dim);

  auto rank = SizeToLong(input_shape.size());
  if (dim_val < 0) {
    dim_val += rank;
  }
  auto dim_size = SizeToLong(input_shape[dim_val]);
  auto start_idx = 0;
  std::vector<tensor::BaseTensorPtr> res;
  for (auto split_idx = 0; split_idx < num_indices; split_idx++) {
    auto end_idx = indices_val[split_idx];
    auto sub_tensor = slice_ext(input, std::make_shared<Int64Imm>(dim_val), std::make_shared<Int64Imm>(start_idx),
                                std::make_shared<Int64Imm>(end_idx), std::make_shared<Int64Imm>(1));
    res.emplace_back(sub_tensor);
    start_idx = end_idx;
  }
  auto sub_tensor = slice_ext(input, std::make_shared<Int64Imm>(dim_val), std::make_shared<Int64Imm>(start_idx),
                              std::make_shared<Int64Imm>(dim_size), std::make_shared<Int64Imm>(1));
  res.emplace_back(sub_tensor);
  op->set_outputs(res);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
