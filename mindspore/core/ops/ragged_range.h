/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_RAGGEDRANGE_H_
#define MINDSPORE_CORE_OPS_RAGGEDRANGE_H_
#include <functional>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <set>

namespace mindspore {
namespace ops {
constexpr auto kNameRaggedRange = "RaggedRange";
class RaggedRange : public PrimitiveC {
 public:
  RaggedRange() : PrimitiveC(kNameRaggedRange) { InitIOName({"starts", "limits", "deltas"},
                  {"rt_nested_splits", "rt_dense_values"}); }
  ~RaggedRange() = default;
  MS_DECLARE_PARENT(RaggedRange, PrimitiveC);
  /// \brief Method to init the op.
  void Init() {}
};
AbstractBasePtr RaggedRangeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args);
using PrimRaggedRange = std::shared_ptr<RaggedRange>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_ABS_H_
