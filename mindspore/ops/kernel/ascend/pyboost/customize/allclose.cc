/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/allclose.h"
#include "mindspore/ccsrc/pyboost/customize/allclose.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr AllcloseAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input,
                                              const BaseTensorPtr &other, const FP32ImmPtr &rtol,
                                              const FP32ImmPtr &atol, const BoolImmPtr &equal_nan) {
  AllcloseCustomize(op, input, other, rtol, atol, equal_nan);
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
