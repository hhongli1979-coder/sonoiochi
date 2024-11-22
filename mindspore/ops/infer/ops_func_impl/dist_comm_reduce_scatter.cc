/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/dist_comm_reduce_scatter.h"
#include <memory>
#include <set>
#include <string>
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
BaseShapePtr DistCommReduceScatterFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto rank_size_opt = GetScalarValue<int64_t>(input_args[kInputIndex2]->GetValue());
  MS_CHECK_VALUE(rank_size_opt.has_value(), primitive->name() + " error: rank_size input should has valid value.");
  auto rank_size = rank_size_opt.value();
  if (rank_size <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input rank_size must > 0, but got: " << rank_size
                             << ".";
  }

  MS_EXCEPTION_IF_NULL(input_args[kIndex1]);
  abstract::AbstractTuple x_list = *(input_args[kIndex1]->cast<abstract::AbstractTuplePtr>());
  auto input_shape = x_list[0]->GetShape()->GetShapeVector();
  for (size_t i = 0; i < x_list.size(); i++) {
    auto output_shape = x_list[i]->GetShape()->GetShapeVector();

    if (input_shape.size() != output_shape.size()) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', list shape must be equal to " << input_shape
                               << ", but got " << output_shape;
    }
    if (!std::equal(output_shape.begin(), output_shape.end(), input_shape.begin())) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', list shape must be equal to " << input_shape
                               << ", but got " << output_shape;
    }
  }
  auto output_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (input_shape.size() != output_shape.size()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', output_tensor shape must be equal to "
                             << input_shape << ", but got " << output_shape;
  }
  if (!std::equal(output_shape.begin(), output_shape.end(), input_shape.begin())) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', output_tensor shape must be equal to "
                             << input_shape << ", but got " << output_shape;
  }

  return std::make_shared<abstract::TensorShape>(input_shape);
}

TypePtr DistCommReduceScatterFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex1]);
  abstract::AbstractTuple x_list = *(input_args[kIndex1]->cast<abstract::AbstractTuplePtr>());
  auto type = x_list[0]->GetType();
  for (size_t i = 1; i < x_list.size(); i++) {
    auto in_type = x_list[i]->GetType();
    if (type->type_id() != in_type->type_id()) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', list type must be equal to " << type
                               << ", but got " << in_type;
    }
  }

  const std::set<TypePtr> default_valid_types = {kInt8, kInt32, kFloat16, kFloat32, kBFloat16, kComplex64};
  const std::set<TypePtr> gpu_valid_types = {kBool,   kInt8,    kInt32,   kUInt32, kInt64,
                                             kUInt64, kFloat16, kFloat32, kFloat64};
  if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) != kAscendDevice) {
    (void)CheckAndConvertUtils::CheckTensorTypeValid("input", type, gpu_valid_types, primitive->name());
  } else {
    (void)CheckAndConvertUtils::CheckTensorTypeValid("input", type, default_valid_types, primitive->name());
  }
  auto out_type = input_args[kIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(out_type);
  if (out_type->cast<TensorTypePtr>()->element()->type_id() != type->cast<TensorTypePtr>()->element()->type_id()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', output_tensor type " << out_type
                             << " must be equal to input_tensor type " << type;
  }
  return type;
}
}  // namespace ops
}  // namespace mindspore
