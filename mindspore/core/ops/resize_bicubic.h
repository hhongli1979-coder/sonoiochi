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

#ifndef MINDSPORE_CORE_OPS_RESIZE_BICUBIC_H_
#define MINDSPORE_CORE_OPS_RESIZE_BICUBIC_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameResizeBicubic = "ResizeBicubic";
/// \brief Resizes a tensor to a certain size using the bicubic interpolation.
/// Refer to Python API @ref mindspore.ops.ResizeBicubic for more details.
class MS_CORE_API ResizeBicubic : public PrimitiveC {
 public:
  /// \brief Constructor.
  ResizeBicubic() : PrimitiveC(kNameResizeBicubic) { InitIOName({"images", "size"}, {"y"}); }
  ~ResizeBicubic() = default;
  MS_DECLARE_PARENT(ResizeBicubic, PrimitiveC);

  void Init(const bool align_corners = false, const bool half_pixel_centers = false);
  void set_align_corners(const bool align_corners);
  void set_half_pixel_centers(const bool half_pixel_centers);
  bool get_align_corners() const;
  bool get_half_pixel_centers() const;
};
AbstractBasePtr ResizeBicubicInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args);
using PrimResizeBicubic = std::shared_ptr<ResizeBicubic>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_RESIZE_BICUBIC_H_