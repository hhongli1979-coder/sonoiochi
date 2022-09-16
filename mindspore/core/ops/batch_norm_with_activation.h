/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_BATCH_NORMAL_WITH_ACTIVATION_H_
#define MINDSPORE_CORE_OPS_BATCH_NORMAL_WITH_ACTIVATION_H_
#include <map>
#include <vector>
#include <memory>
#include <string>
#include "ops/base_operator.h"
#include "mindapi/base/format.h"
#include "ops/batch_norm.h"

namespace mindspore {
namespace ops {
constexpr auto kNameBatchNormWithActivation = "BatchNormWithActivation";
/// \brief Batch Normalization for input data and updated parameters.
/// Refer to Python API @ref mindspore.ops.BatchNormWithActivation for more details.
class MIND_API BatchNormWithActivation : public BatchNorm {
 public:
  MIND_API_BASE_MEMBER(BatchNormWithActivation);
  /// \brief Constructor.
  BatchNormWithActivation() : BatchNorm(kNameBatchNormWithActivation) {
    InitIOName({"x", "scale", "offset", "mean", "variance"},
               {"y", "batch_mean", "batch_variance", "reserve_space_1", "reserve_space_2"});
  }
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_BATCH_NORM_WITH_ACTIVATION_H_
