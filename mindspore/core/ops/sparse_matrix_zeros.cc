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

#include "ops/sparse_matrix_zeros.h"

#include <vector>
#include <string>
#include <algorithm>
#include <memory>
#include <set>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
using mindspore::abstract::AbstractTensor;
using mindspore::abstract::AbstractTuple;
namespace {
inline void CheckSparseMartrixZerosShape(const size_t sparse_shape_size, const size_t expected_dim,
                                         const std::string &arg_name) {
  if (sparse_shape_size != expected_dim) {
    MS_EXCEPTION(mindspore::ValueError) << arg_name << " must be a " << expected_dim
                                        << "-dimensional tensor, but got a " << sparse_shape_size
                                        << "-dimensional tensor.";
  }
}
}  // namespace

AbstractBasePtr SparseMatrixZerosInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string op_name = primitive->name();
  constexpr size_t kInputNum = 1;
  constexpr size_t _dense_shape = 0;
  mindspore::abstract::CheckArgsSize(op_name, input_args, kInputNum);
  auto in_dense_shape = mindspore::abstract::CheckArg<AbstractTensor>(op_name, input_args, _dense_shape);
  MS_EXCEPTION_IF_NULL(in_dense_shape);

  CheckSparseMartrixZerosShape(in_dense_shape->shape()->shape().size(), 1, " dense_shape");

  auto out_dense_shape =
    std::make_shared<AbstractTensor>(in_dense_shape->element()->BuildType(), in_dense_shape->shape()->shape());

  AbstractBasePtrList ret = {out_dense_shape};
  return std::make_shared<AbstractTuple>(ret);
}
MIND_API_OPERATOR_IMPL(SparseMatrixZeros, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(SparseMatrixZeros, prim::kPrimSparseMatrixZeros, SparseMatrixZerosInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
