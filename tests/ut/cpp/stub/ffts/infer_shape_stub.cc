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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/attempt_infer_shape.h"
#include <vector>

namespace mindspore {
namespace opt {
bool AttemptInferShape::UpdateShapeSliceInfoByForwardInfer(size_t cut, const CutPlan &cut_plan,
                                                           std::vector<ShapeSliceInfo> *output_shape_slices,
                                                           std::vector<ShapeSliceInfo> *input_shape_slices) const {
  return false;
}
}  // namespace opt
}  // namespace mindspore
