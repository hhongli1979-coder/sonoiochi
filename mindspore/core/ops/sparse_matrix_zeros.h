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
#ifndef MINDSPORE_CORE_OPS_SPARSE_MATRIX_ZEROS_H_
#define MINDSPORE_CORE_OPS_SPARSE_MATRIX_ZEROS_H_
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameSparseMatrixZeros = "SparseMatrixZeros";
class MIND_API SparseMatrixZeros : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(SparseMatrixZeros);
  /// \brief Constructor.
  SparseMatrixZeros() : BaseOperator(kNameSparseMatrixZeros) { InitIOName({"x_dense_shape"}, {"y_dense_shape"}); }
};

abstract::AbstractBasePtr SparseMatrixZerosInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                 const std::vector<abstract::AbstractBasePtr> &input_args);
using PrimSparseMatrixZerosPtr = std::shared_ptr<SparseMatrixZeros>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_SPARSE_MATRIX_ZEROS_H_
