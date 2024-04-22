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

#include "ops/ops_func_impl/adaptive_avg_pool2d.h"

#include <set>
#include <string>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kOutputSizeLen2 = 2;
constexpr int64_t kValueNone = -1;
}  // namespace

BaseShapePtr AdaptiveAvgPool2DFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShape())[kShape];
  if (MS_LIKELY(!IsDynamicRank(x_shape))) {
    const int64_t input_num_dims = SizeToLong(x_shape.size());
    CheckAndConvertUtils::CheckInRange("dim of x", input_num_dims, kIncludeBoth, {3, 4}, op_name);
  } else {
    return std::make_shared<abstract::Shape>(x_shape);
  }

  if (MS_LIKELY(!IsDynamicShape(x_shape))) {
    for (size_t i = 0; i < x_shape.size(); i++) {
      MS_CHECK_VALUE(x_shape[i] >= 1,
                     CheckAndConvertUtils::FormatCheckIntegerMsg(std::to_string(i) + "th dimension of x", x_shape[i],
                                                                 kGreaterThan, 1, primitive));
    }
  }

  const auto output_size_opt = GetArrayValue<int64_t>(input_args[kInputIndex1]);
  if (MS_LIKELY(output_size_opt.has_value())) {
    const auto &output_size = output_size_opt.value();
    MS_CHECK_VALUE(
      output_size.size() == kOutputSizeLen2,
      CheckAndConvertUtils::FormatCheckIntegerMsg("rank of output_size", static_cast<int64_t>(output_size.size()),
                                                  kEqual, kOutputSizeLen2, primitive));

    // Update the output shape by output size and input shape.
    auto input_size_iter = x_shape.rbegin();
    for (size_t i = output_size.size() - 1; i >= 0; --i) {
      // If output size is none, the input shape should be used.
      if (!output_size.IsValueUnknown(i)) {
        *input_size_iter = output_size[i];
      }
      ++input_size_iter;
    }
  }
  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr AdaptiveAvgPool2DFuncImpl::InferType(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();
  auto x_dtype = input_args[0]->GetType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, valid_types, op_name);
  return x_dtype;
}
}  // namespace ops
}  // namespace mindspore
