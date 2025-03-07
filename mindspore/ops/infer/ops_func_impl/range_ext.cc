/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include <memory>
#include <vector>
#include "abstract/dshape.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "infer/ops_func_impl/range_ext.h"

namespace mindspore::ops {

double GetDoubleValue(const InferInfoPtrList &input_infos, int index, bool *is_float) {
  auto dtype = input_infos[index]->GetType();
  double value = 0;
  if (dtype == kNumberTypeInt64) {
    value = static_cast<double>(input_infos[index]->GetScalarValue<int64_t>().value());
  } else if (dtype == kNumberTypeInt32) {
    value = static_cast<double>(input_infos[index]->GetScalarValue<int32_t>().value());
  } else if (dtype == kNumberTypeFloat32) {
    value = static_cast<double>(input_infos[index]->GetScalarValue<float>().value());
    *is_float = true;
  } else {
    value = input_infos[index]->GetScalarValue<double>().value();
    *is_float = true;
  }
  return value;
}

ShapeArray RangeExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  bool is_float = false;
  double start_value = GetDoubleValue(input_infos, kInputIndex0, &is_float);
  double end_value = GetDoubleValue(input_infos, kInputIndex1, &is_float);
  double step_value = GetDoubleValue(input_infos, kInputIndex2, &is_float);

  double size_range = 0;
  if (is_float) {
    size_range = std::floor((end_value - start_value) / step_value);
  } else {
    size_range = std::floor(static_cast<double>(static_cast<int64_t>(end_value) - static_cast<int64_t>(start_value)) /
                            static_cast<int64_t>(step_value));
  }

  ShapeVector out_shape = {};
  out_shape.push_back((static_cast<int64_t>(size_range) + 1));
  return {out_shape};
}

std::vector<TypeId> RangeExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                const InferInfoPtrList &input_infos) const {
  if (input_infos[kIndex3]->IsNone()) {
    auto start_type = input_infos[kInputIndex0]->GetType();
    auto end_type = input_infos[kInputIndex1]->GetType();
    auto step_type = input_infos[kInputIndex2]->GetType();
    if (start_type == kNumberTypeFloat32 || end_type == kNumberTypeFloat32 || step_type == kNumberTypeFloat32) {
      return {kNumberTypeFloat32};
    }
    return {kNumberTypeInt64};
  }
  TypeId out_type = static_cast<TypeId>(input_infos[kIndex3]->GetScalarValue<int64_t>().value());
  return {out_type};
}

}  // namespace mindspore::ops
