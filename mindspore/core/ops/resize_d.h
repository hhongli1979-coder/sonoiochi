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

#ifndef MINDSPORE_CORE_OPS_RESIZE_D_H_
#define MINDSPORE_CORE_OPS_RESIZE_D_H_
#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameResizeD = "ResizeD";

class MIND_API ResizeD : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(ResizeD);
  ResizeD() : BaseOperator(kNameResizeD) { InitIOName({"x"}, {"y"}); }
  void Init(const std::vector<int64_t> &sizes, const std::vector<float> &scales, const std::vector<int64_t> &roi,
            const std::string coordinate_transformation_mode = "half_pixel", const float cubic_coeff_a = -0.75,
            const int64_t exclude_outside = 0, const std::string mode = "nearest",
            const std::string nearest_mode = "round_prefer_floor", const float extrapolation_value = 0.0);
  void set_sizes(const std::vector<int64_t> &sizes);
  void set_scales(const std::vector<float> &scales);
  void set_roi(const std::vector<int64_t> &roi);
  void set_coordinate_transformation_mode(const std::string coordinate_transformation_mode);
  std::string get_coordinate_transformation_mode() const;
  void set_mode(const std::string mode);
  std::string get_mode() const;
  void set_nearest_mode(const std::string set_nearest_mode);
  std::string get_nearest_mode() const;
};
abstract::AbstractBasePtr ResizeDInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_RESIZE_D_H_
