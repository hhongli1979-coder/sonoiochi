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

#include "kernel/ascend/pyboost/customize/tensor_split_sections.h"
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
void TensorSplitSectionsAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                        const Int64ImmPtr &sections, const Int64ImmPtr &dim) {
  auto input_shape = input->shape();
  auto sections_val = GetValue<int64_t>(sections);
  auto dim_val = GetValue<int64_t>(dim);

  auto rank = SizeToLong(input_shape.size());
  if (dim_val < 0) {
    dim_val += rank;
  }

  auto dim_size = SizeToLong(input_shape[dim_val]);
  auto min_split_size = dim_size / sections_val;
  auto num_splits_one_extra = dim_size % sections_val;
  auto start_idx = 0;
  std::vector<tensor::BaseTensorPtr> res;
  for (auto split_idx = 0; split_idx < sections_val; split_idx++) {
    auto split_size = (num_splits_one_extra > split_idx) ? (min_split_size + 1) : min_split_size;
    auto sub_tensor = slice_ext(input, std::make_shared<Int64Imm>(dim_val), std::make_shared<Int64Imm>(start_idx),
                                std::make_shared<Int64Imm>(start_idx + split_size), std::make_shared<Int64Imm>(1));
    res.emplace_back(sub_tensor);
    start_idx += split_size;
  }
  op->set_outputs(res);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
