/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_SPARSE_SLICE_H_
#define MINDSPORE_CORE_OPS_SPARSE_SLICE_H_

#include <vector>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameSparseSlice = "SparseSlice";
/// \brief Slices a SparseTensor based on the "start" and "size".
/// Refer to Python API @ref mindspore.ops.SparseSlice for more details.
class SparseSlice : public PrimitiveC {
 public:
  /// \brief Constructor.
  SparseSlice() : PrimitiveC(kNameSparseSlice) { InitIOName({"indices", "values", "shape", "start", "size"}, {"y_indices", "y_values", "y_shape"}); }
  /// \brief Destructor.
  ~SparseSlice() = default;
  MS_DECLARE_PARENT(SparseSlice, PrimitiveC);
  /// \brief Init.
  /// void Init() {}
};
AbstractBasePtr SparseSliceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_SLICE_H_
