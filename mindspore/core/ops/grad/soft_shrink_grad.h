/**
* Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_SOFTSHRINK_GRAD_H
#define MINDSPORE_SOFTSHRINK_GRAD_H
#include <map>
#include <memory>
#include <vector>
#include <string>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
namespace mindspore {
namespace ops {
constexpr auto kNameSoftShrinkGrad = "SoftShrinkGrad";
class SoftShrinkGrad: public PrimitiveC {
 public:
  SoftShrinkGrad() : PrimitiveC(kNameSoftShrinkGrad) { InitIOName({"input_grad", "input_x"}, {"output"}); }
  ~SoftShrinkGrad() = default;
  MS_DECLARE_PARENT(SoftShrinkGrad, PrimitiveC);

  void set_lambd(const float lambd);
  float get_lambd() const;
};
AbstractBasePtr SoftShrinkGradInfer(const abstract::AnalysisEnginePtr &,
                                    const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args);
using PrimSoftShrinkGradPtr = std::shared_ptr<SoftShrinkGrad>;
} // namespace ops
} // namespace mindspore
#endif  // MINDSPORE_SOFTSHRINK_GRAD_H
