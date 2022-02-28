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

#ifndef MINDSPORE_CORE_OPS_COMBINED_NON_MAX_SUPPRESSION_H_
#define MINDSPORE_CORE_OPS_COMBINED_NON_MAX_SUPPRESSION_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCombinedNonMaxSuppression = "CombinedNonMaxSuppression";
/// \brief Greedily selects a subset of bounding boxes in descending order of score.
/// Refer to Python API @ref mindspore.ops.Igamma for more details.
class CombinedNonMaxSuppression : public PrimitiveC {
 public:
  /// \brief Constructor.
  CombinedNonMaxSuppression() : PrimitiveC(kNameCombinedNonMaxSuppression) {
    InitIOName({"boxes", "scores", "max_output_size_per_class", "max_total_size", "iou_threshold", "score_threshold"},
               {"nmsed_box", "nmsed_scores", "nmsed_classes", "valid_detections"});
  }
  /// \brief Destructor.
  ~CombinedNonMaxSuppression() = default;
  MS_DECLARE_PARENT(CombinedNonMaxSuppression, PrimitiveC);
};
AbstractBasePtr CombinedNonMaxSuppressionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args);

using kPrimCombinedNonMaxSuppressionPtr = std::shared_ptr<CombinedNonMaxSuppression>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_COMBINED_NON_MAX_SUPPRESSION_H_
