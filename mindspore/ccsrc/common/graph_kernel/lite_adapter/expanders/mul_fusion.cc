/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include <memory>

#include "common/graph_kernel/expanders/expander_factory.h"
#include "common/graph_kernel/lite_adapter/expanders/utils.h"
#include "mindapi/base/types.h"
#include "ir/dtype.h"

namespace mindspore::graphkernel::expanders {
class MulFusion : public OpDesc {
 public:
  MulFusion() {
    (void)validators_.emplace_back(std::make_unique<CheckAllFormatsSame>());
    std::initializer_list<int64_t> activation_types{ActivationType::NO_ACTIVATION};
    (void)validators_.emplace_back(std::make_unique<CheckActivationType>(activation_types));
  }
  ~MulFusion() = default;

 protected:
  NodePtrList Expand() override {
    const auto &inputs = gb.Get()->inputs();
    const auto &input_x = inputs[0];
    const auto &input_y = inputs[1];
    auto result = gb.Emit("Mul", {input_x, input_y});
    return {result};
  }
};
OP_EXPANDER_REGISTER("MulFusion", MulFusion);
}  // namespace mindspore::graphkernel::expanders
