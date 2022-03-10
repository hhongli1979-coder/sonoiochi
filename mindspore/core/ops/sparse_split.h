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

#ifndef MINDSPORE_CORE_OPS_SPARSE_SPLIT_H_
#define MINDSPORE_CORE_OPS_SPARSE_SPLIT_H_
#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameSparseSplit = "SparseSplit";
class MS_CORE_API SparseSplit : public PrimitiveC {
 public:
  SparseSplit() : PrimitiveC(kNameSparseSplit) { InitIOName({"split_dim", "indices", "values", "shape"}, {"y_indices","y_values","y_shape"}); }
  ~SparseSplit() = default;
  MS_DECLARE_PARENT(SparseSplit, PrimitiveC);
};
AbstractBasePtr SparseSplitInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args);
using kSparseSplitPtr = std::shared_ptr<SparseSplit>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_DATA_FORMAT_DIM_MAP_INFER_H_
