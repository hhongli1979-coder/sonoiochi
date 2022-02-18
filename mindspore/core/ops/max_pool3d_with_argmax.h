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

#ifndef MINDSPORE_CORE_OPS_MAX_POOL3D_WITH_ARGMAX_H_
#define MINDSPORE_CORE_OPS_MAX_POOL3D_WITH_ARGMAX_H_
#include <set>
#include <map>
#include <string>
#include <vector>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameMaxPool3DWithArgmax = "MaxPool3DWithArgmax";
class MS_CORE_API MaxPool3DWithArgmax : public PrimitiveC {
 public:
  /// \brief Constructor.
  MaxPool3DWithArgmax() : PrimitiveC(kNameMaxPool3DWithArgmax) { InitIOName({"input"}, {"output_y", "output_argmax"}); }
  /// \brief Destructor.
  ~MaxPool3DWithArgmax() = default;
  MS_DECLARE_PARENT(MaxPool3DWithArgmax, PrimitiveC);
};

AbstractBasePtr MaxPool3DWithArgmaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args);
using PrimMaxPool3DWithArgmaxPtr = std::shared_ptr<MaxPool3DWithArgmax>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_SEGMENT_MEAN_H_
