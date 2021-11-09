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

#ifndef MINDSPORE_CORE_OPS_NMS_WITH_MASK_H_
#define MINDSPORE_CORE_OPS_NMS_WITH_MASK_H_

#include <map>
#include <memory>
#include <vector>
#include <string>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameNMSWithMask = "NMSWithMask";
class MS_CORE_API NMSWithMask : public PrimitiveC {
 public:
  NMSWithMask() : PrimitiveC(kNameNMSWithMask) {
    InitIOName({"bboxes"}, {"selected_boxes", "selected_idx", "selected_mask"});
  }
  ~NMSWithMask() = default;
  MS_DECLARE_PARENT(NMSWithMask, PrimitiveC);
};

AbstractBasePtr NMSWithMaskInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args);

using kPrimNMSWithMaskPtr = std::shared_ptr<NMSWithMask>;
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_NMS_WITH_MASK_H_
