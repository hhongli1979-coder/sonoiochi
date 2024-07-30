/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ops/ops_func_impl/softmax_ext.h"

#include <memory>
#include <utility>

#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
namespace {
void CheckSoftmaxExtDim(const PrimitivePtr &primitive, const std::vector<int64_t> &x_shape, int64_t dim) {
  auto rank = SizeToLong(x_shape.size());
  MS_CHECK_VALUE(-rank <= dim && dim < rank, CheckAndConvertUtils::FormatCheckInRangeMsg<int64_t>(
                                               "dim", dim, kIncludeLeft, {-rank, rank}, primitive));
}
}  // namespace
BaseShapePtr SoftmaxExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  const auto &x_shape_ptr = input_args.at(kIndex0)->GetShape();
  return x_shape_ptr->Clone();
}

TypePtr SoftmaxExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  auto is_dtype_none = input_args[kIndex2]->GetType()->type_id() == kMetaTypeNone;
  if (is_dtype_none) {
    const auto &x_type = input_args.at(kIndex0)->GetType();
    return x_type;
  } else {
    auto dtype_ptr = GetScalarValue<int64_t>(input_args[kIndex2]->GetValue());
    MS_CHECK_VALUE(dtype_ptr.has_value(), primitive->name() + " error: dtype input should has valid value.");
    auto type = TypeIdToType(static_cast<TypeId>(dtype_ptr.value()));
    return std::make_shared<TensorType>(type);
  }
}

int32_t SoftmaxExtFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  auto dim_opt = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
  auto x_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (MS_UNLIKELY((!dim_opt.has_value()) || IsDynamicRank(x_shape))) {
    return OP_CHECK_RETRY;
  }
  CheckSoftmaxExtDim(primitive, x_shape, dim_opt.value());
  return OP_CHECK_SUCCESS;
}

ShapeArray SoftmaxExtFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  auto x_shape = x_tensor->shape();
  if (input_values[kIndex1] != mindspore::kNone) {
    auto dim = GetValue<int64_t>(input_values[kIndex1]);
    CheckSoftmaxExtDim(primitive, x_shape, dim);
  }
  return {std::move(x_shape)};
}

TypePtrList SoftmaxExtFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  if (input_values[kIndex2] == mindspore::kNone) {
    const auto &x_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
    MS_EXCEPTION_IF_NULL(x_tensor);
    return {x_tensor->Dtype()};
  } else {
    auto dtype_scalar = input_values[kIndex2]->cast<Int64ImmPtr>();
    MS_EXCEPTION_IF_NULL(dtype_scalar);
    auto type = TypeIdToType(static_cast<TypeId>(dtype_scalar->value()));
    return {type};
  }
}

REGISTER_SIMPLE_INFER(kNameSoftmaxExt, SoftmaxExtFuncImpl)
}  // namespace ops
}  // namespace mindspore
