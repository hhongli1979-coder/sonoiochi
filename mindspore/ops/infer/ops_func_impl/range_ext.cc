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

bool GetDoubleValue(const InferInfoPtrList &input_infos, int index, bool *is_float, double *value) {
  auto dtype = input_infos[index]->GetType();
  if (dtype == kNumberTypeInt64) {
    auto value_opt = input_infos[index]->GetScalarValue<int64_t>();
    if (!value_opt.has_value()) {
      return false;
    }
    *value = static_cast<double>(value_opt.value());

  } else if (dtype == kNumberTypeInt32) {
    auto value_opt = input_infos[index]->GetScalarValue<int32_t>();
    if (!value_opt.has_value()) {
      return false;
    }
    *value = static_cast<double>(value_opt.value());
  } else if (dtype == kNumberTypeFloat32) {
    auto value_opt = input_infos[index]->GetScalarValue<float>();
    if (!value_opt.has_value()) {
      return false;
    }
    *value = static_cast<double>(value_opt.value());
    *is_float = true;
  } else {
    auto value_opt = input_infos[index]->GetScalarValue<double>();
    if (!value_opt.has_value()) {
      return false;
    }
    *value = value_opt.value();
    *is_float = true;
  }
  return true;
}

ShapeArray RangeExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  bool is_float = false;
  double start_value = 0;
  double end_value = 0;
  double step_value = 0;
  bool start_has_value = GetDoubleValue(input_infos, kInputIndex0, &is_float, &start_value);
  if (!start_has_value) {
    return {{-1}};
  }
  bool end_has_value = GetDoubleValue(input_infos, kInputIndex1, &is_float, &end_value);
  if (!end_has_value) {
    return {{-1}};
  }
  bool step_has_value = GetDoubleValue(input_infos, kInputIndex2, &is_float, &step_value);
  if (!step_has_value) {
    return {{-1}};
  }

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
