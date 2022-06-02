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

#ifndef MINDSPORE_CORE_OPS_INTERPOLATE_H_
#define MINDSPORE_CORE_OPS_INTERPOLATE_H_
#include <vector>
#include <string>
#include <memory>
#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameInterpolate = "Interpolate";
/// \brief Resizes a tensor to a certain size using the interpolation method.
/// Refer to Python API @ref mindspore.ops.interpolate for more details.
class MIND_API Interpolate : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(Interpolate);
  /// \brief Constructor.
  Interpolate() : BaseOperator(kNameInterpolate) { InitIOName({"x", "roi", "scales", "sizes"}, {"output"}); }
  void Init(const std::string coordinate_transformation_mode = "align_corners", const float cubic_coeff_a = -0.75,
            const int exclude_outside = 0, const float extrapolation_value = 0.0, const std::string mode = "linear",
            const std::string nearest_mode = "round_prefer_floor");

  void set_coordinate_transformation_mode(const std::string coordinate_transformation_mode);
  std::string get_coordinate_transformation_mode() const;

  void set_cubic_coeff_a(const float cubic_coeff_a);
  float get_cubic_coeff_a() const;

  void set_exclude_outside(const int exclude_outside);
  int get_exclude_outside() const;

  void set_extrapolation_value(const float extrapolation_value);
  float get_extrapolation_value() const;

  void set_mode(const std::string mode);
  std::string get_mode() const;

  void set_nearest_mode(const std::string nearest_mode);
  std::string get_nearest_mode() const;
};
abstract::AbstractBasePtr InterpolateInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<abstract::AbstractBasePtr> &input_args);
using kPrimInterpolatePtr = std::shared_ptr<Interpolate>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_UPSAMPLE_LINEAR_1D_H_
