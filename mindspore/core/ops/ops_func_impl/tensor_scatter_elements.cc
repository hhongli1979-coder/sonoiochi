/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/tensor_scatter_elements.h"

#include <map>
#include <string>

#include "abstract/dshape.h"
#include "ops/auto_generate/gen_enum_def.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
namespace {
static std::map<int64_t, std::string> ReductionToString = {{0, "none"}, {1, "mean"}, {2, "sum"}, {3, "add"}};
}  // namespace
BaseShapePtr TensorScatterElementsFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape_ptr = input_args[kInputIndex0]->GetShape();
  auto x_shape = x_shape_ptr->GetShapeVector();
  auto indices_shape = input_args[kInputIndex1]->GetShape()->GetShapeVector();
  auto updates_shape = input_args[kInputIndex2]->GetShape()->GetShapeVector();
  if (MS_LIKELY(!IsDynamicRank(x_shape))) {
    MS_CHECK_VALUE(x_shape.size() >= 1, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                          "x's rank", SizeToLong(x_shape.size()), kGreaterEqual, 1, primitive));
  }
  if (MS_LIKELY(!IsDynamicRank(indices_shape))) {
    MS_CHECK_VALUE(indices_shape.size() >= 1,
                   CheckAndConvertUtils::FormatCheckIntegerMsg("indices's rank", SizeToLong(indices_shape.size()),
                                                               kGreaterEqual, 1, primitive));
  }
  if (MS_LIKELY(!IsDynamicRank(updates_shape))) {
    MS_CHECK_VALUE(updates_shape.size() >= 1,
                   CheckAndConvertUtils::FormatCheckIntegerMsg("updates's rank", SizeToLong(updates_shape.size()),
                                                               kGreaterEqual, 1, primitive));
  }
  if (MS_LIKELY(!(IsDynamic(indices_shape) || IsDynamic(updates_shape)))) {
    MS_CHECK_VALUE(indices_shape == updates_shape,
                   CheckAndConvertUtils::FormatCheckMsg("shape", indices_shape, kEqual, updates_shape, primitive));
  }
  return x_shape_ptr->Clone();
}

TypePtr TensorScatterElementsFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[kInputIndex0]->GetType();
  return x_type;
}

int32_t TensorScatterElementsFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto reduction_opt = GetScalarValue<int64_t>(input_args[4]->GetValue());
  if (MS_UNLIKELY(!reduction_opt.has_value())) {
    return OP_CHECK_RETRY;
  }
  auto reduction = static_cast<ops::Reduction>(reduction_opt.value());
  if (MS_UNLIKELY(reduction != ops::Reduction::NONE && reduction != ops::Reduction::ADD)) {
    const auto &err_msg = ReductionToString[static_cast<int64_t>(reduction)];
    MS_LOG(EXCEPTION) << "The reduction value " << err_msg << " is invalid, " << primitive->name()
                      << " only support none and add";
  }
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
