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

#ifndef MINDSPORE_CORE_OPS_GRAD_RESIZE_GRAD_V2_H_
#define MINDSPORE_CORE_OPS_GRAD_RESIZE_GRAD_V2_H_
#include <vector>
#include <memory>
#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameResizeGradV2 = "ResizeGradV2";
class MIND_API ResizeGradV2 : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(ResizeGradV2);
  ResizeGradV2() : BaseOperator(kNameResizeGradV2) {InitIOName({ "grads", "roi", "scales", "original_size"}, {"y"});}

  void Init(const std::string coordinate_transformation_mode = "align_corners", const float cubic_coeff_a = -0.75, 
                const std::string mode = "nearest", const std::string nearest_mode ="floor");

  void set_coordinate_transformation_mode(const std::string coordinate_transformation_mode);
  std::string get_coordinate_transformation_mode() const;
  void set_mode(const std::string mode);
  std::string get_mode() const;
  void set_nearest_mode(const std::string nearest_mode);
  std::string get_nearest_mode() const;
  void set_cubic_coeff_a(const float cubic_coeff_a);
  float get_cubic_coeff_a() const;
};

abstract::AbstractBasePtr ResizeGradV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_GRAD_RESIZE_GRAD_V2_H_