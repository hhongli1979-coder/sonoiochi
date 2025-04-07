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

#include "kernel/ascend/pyboost/customize/dsplit_int.h"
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
void DsplitIntAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                              const Int64ImmPtr &indices_or_sections) {
  auto input_shape = input->shape();
  auto input_rank = SizeToLong(input_shape.size());
  auto sections = GetValue<int64_t>(indices_or_sections);
  if (input_rank <= 2) {
    MS_EXCEPTION(ValueError) << "For [dsplit], the dimension of input cannot be less than 3, but got " << input_rank;
  }
  if (sections <= 0 || (input_shape[2] % sections) != 0) {
    MS_EXCEPTION(ValueError) << "For [dsplit], it attempted to split along dimension 0, but the size of the dimension "
                             << input_shape[2] << " is not divisible by the number of sections " << sections;
  }
  auto res = tensor_split_sections(input, indices_or_sections, std::make_shared<Int64Imm>(2));
  op->set_outputs(res);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
