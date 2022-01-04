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

#ifndef MINDSPORE_CORE_OPS_SCALE_AND_TRANSLATE_H_
#define MINDSPORE_CORE_OPS_SCALE_AND_TRANSLATE_H_

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameScaleAndTranslate = "ScaleAndTranslate";
/// \brief ScaleAndTranslate operation on the input images.
/// Refer to Python API @ref mindspore.ops.ScaleAndTranslate for more details.
class ScaleAndTranslate : public PrimitiveC {
 public:
  /// \brief Constructor.
  ScaleAndTranslate() : PrimitiveC(kNameScaleAndTranslate) {
    InitIOName({"images", "size", "scale", "translation"},
               {"resized_images"});
  }

  /// \brief Destructor.
  ~ScaleAndTranslate() = default;

  MS_DECLARE_PARENT(ScaleAndTranslate, PrimitiveC);
};

AbstractBasePtr ScaleAndTranslateInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_SCALE_AND_TRANSLATE_H_