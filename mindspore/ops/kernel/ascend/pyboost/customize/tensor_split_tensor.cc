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

#include "kernel/ascend/pyboost/customize/tensor_split_tensor.h"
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
void TensorSplitTensorAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                      const BaseTensorPtr &indices_or_sections, const Int64ImmPtr &dim) {
  auto input_shape = input->shape();
  auto dim_val = GetValue<int64_t>(dim);

  auto indices_or_sections_shape = indices_or_sections->shape();
  auto indices_or_sections_rank = SizeToLong(indices_or_sections_shape.size());
  std::vector<int64_t> indices_or_sections_vec;
  size_t elem_num = indices_or_sections->DataSize();
  int64_t *elem_ptr = static_cast<int64_t *>(indices_or_sections->data_c());
  for (size_t i = 0; i < elem_num; i++) {
    indices_or_sections_vec.push_back(elem_ptr[i]);
  }

  auto rank = SizeToLong(input_shape.size());
  if (dim_val < 0) {
    dim_val += rank;
  }

  if (indices_or_sections_rank == 0) {
    auto res = tensor_split_sections(input, std::make_shared<Int64Imm>(indices_or_sections_vec[kIndex0]),
                                     std::make_shared<Int64Imm>(dim_val));
    op->set_outputs(res);
  }
  if (indices_or_sections_rank == 1) {
    std::vector<ValuePtr> value_vector;
    for (auto val : indices_or_sections_vec) {
      value_vector.emplace_back(std::make_shared<Int64Imm>(val));
    }
    auto value_tuple = std::make_shared<ValueTuple>(value_vector);
    auto res = tensor_split_indices(input, value_tuple, std::make_shared<Int64Imm>(dim_val));
    op->set_outputs(res);
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
