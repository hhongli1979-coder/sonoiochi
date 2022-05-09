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

#ifndef MINDSPORE_CORE_OPS_SPARSE_TO_DENSE_H_
#define MINDSPORE_CORE_OPS_SPARSE_TO_DENSE_H_
#include <vector>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameSparseTensorDenseAdd = "SparseTensorDenseAdd";
/// \brief Converts a sparse representation into a dense tensor.
/// Refer to Python API @ref mindspore.ops.SparseToDense for more details.
class MS_CORE_API SparseTensorDenseAdd : public PrimitiveC {
 public:
  /// \brief Constructor.
  SparseTensorDenseAdd() : PrimitiveC(kNameSparseTensorDenseAdd) { 
    InitIOName({"x1_indices", "x1_values", "x1_shape", "x2"}, {"output"}); 
  }
  /// \brief Destructor.
  ~SparseTensorDenseAdd() = default;
  MS_DECLARE_PARENT(SparseTensorDenseAdd, PrimitiveC);
  /// \brief Init.
  void Init() {}
};
AbstractBasePtr SparseTensorDenseAddInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_TO_DENSE_H_
