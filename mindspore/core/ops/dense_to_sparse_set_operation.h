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

#ifndef MINDSPORE_CORE_OPS_DENSE_TO_SPARSE_SET_OPERATION_H_
#define MINDSPORE_CORE_OPS_DENSE_TO_SPARSE_SET_OPERATION_H_
#include <vector>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameDenseToSparseSetOperation = "DenseToSparseSetOperation";
/// \brief Applies set operation along last dimension of 2 SparseTensor inputs .
/// Refer to Python API @ref mindspore.ops.SparseToDense for more details.
class MIND_API DenseToSparseSetOperation : public BaseOperator {
 public:
  /// \brief Constructor.
  /// DenseToSparseSetOperation() : PrimitiveC(kNameDenseToSparseSetOperation) { InitIOName({"x1", "x2_indices", "x2_values", "x2_shape"}, {"y_indices", "y_values", "y_shape"}); }
  MIND_API_BASE_MEMBER(DenseToSparseSetOperation);
  DenseToSparseSetOperation() : BaseOperator(kNameDenseToSparseSetOperation) { InitIOName({"x1", "x2_indices", "x2_values", "x2_shape"}, {"y_indices", "y_values", "y_shape"}); }
  /// \brief Destructor.
  /// ~DenseToSparseSetOperation() = default;
  /// MS_DECLARE_PARENT(DenseToSparseSetOperation, PrimitiveC);
  /// \brief Init.
  void Init() const {}
};
AbstractBasePtr DenseToSparseSetOperationInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_TO_DENSE_H_
