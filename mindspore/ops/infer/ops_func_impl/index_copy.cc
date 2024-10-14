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

#include "infer/ops_func_impl/index_copy.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/helper.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"


namespace mindspore {
namespace ops {
// BaseShapePtr IndexCopyFuncImpl::InferShape(const PrimitivePtr &primitive,
//                                              const std::vector<AbstractBasePtr> &input_args) const {
//   return input_args[kIndex0]->GetShape()->Clone();
// }

BaseShapePtr IndexCopyFuncImpl::InferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();  

  auto x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  auto y_shape = input_args[kInputIndex3]->GetShape()->GetShapeVector();                                        
  auto dim = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
  auto index_y = 0;
  ShapeVector out_shape(y_shape.size() + 1, 1);

  if (IsDynamicRank(x_shape)) {
    if (IsDynamicRank(y_shape))
      return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
    else {
      for (size_t i = 0; i < out_shape.size(); i++) {
        if (i == dim) {
          continue;
        }
        // out_shape[i] = std::max(out_shape[i], y_shape[index_y]);
        out_shape[i] = y_shape[index_y];
        index_y++;
      }
      return std::make_shared<abstract::Shape>(out_shape);
    }
  }

  if (IsDynamicRank(y_shape)) 
      return std::make_shared<abstract::Shape>(x_shape);

  for (size_t i = 0; i < out_shape.size(); i++) {
    if (i == dim) {
      out_shape[i] = x_shape[i];
      continue;;
    }
    // out_shape[i] = std::max(x_shape[i], y_shape[index_y]);
    out_shape[i] = x_shape[i] == -1 ? y_shape[index_y] : x_shape[i];
    index_y++;
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr IndexCopyFuncImpl::InferType(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kIndex0]->GetType();
}

int32_t IndexCopyFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  constexpr int64_t input_num = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);

  const std::set<TypePtr> valid_data_types = common_valid_types_with_complex_and_bool;
  const std::set<TypePtr> valid_dim_types = {kInt32, kInt64};

  // Input 'dim' can be scalar or tensor.
  auto dim_type = input_args[kInputIndex1]->GetType();
  (void)CheckAndConvertUtils::CheckTypeValid("dim", dim_type, valid_dim_types, prim_name);

  // Input 'index' must be a tensor with int32 type.
  auto index_type = input_args[kInputIndex2]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("index", index_type, {kInt32}, prim_name);

  // Input 'input_x' must be a tensor.
  auto x_type = input_args[kInputIndex0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x", x_type, valid_data_types, prim_name);

  // Input 'input_y' must be a tensor.
  auto value_type = input_args[kInputIndex3]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_y", value_type, valid_data_types, prim_name);

  // Input 'input_x' and 'input_y' must have the same types.
  std::map<std::string, TypePtr> args;
  (void)args.emplace("input_x", x_type);
  (void)args.emplace("input_y", x_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_data_types, prim_name);
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
