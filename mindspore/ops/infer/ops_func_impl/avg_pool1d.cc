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

#include <memory>
#include "infer/ops_func_impl/avg_pool1d.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"

namespace mindspore {
namespace ops {
ShapeArray AvgPool1DFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  const InferInfoPtr &x = input_infos[kInputIndex0];
  const auto &input_shape = x->GetShape();

  if (x->IsDynamicRank()) {
    return {input_shape};
  }

  auto last_dim = input_shape.size() - 1;
  ShapeVector output_shape(input_shape);
  auto kernel_size_opt = input_infos[kInputIndex1]->GetArrayValue<int64_t>();

  std::optional<ArrayValue<int64_t>> stride_opt;
  if (input_infos[kInputIndex2]->IsNone()) {
    stride_opt = kernel_size_opt;
  } else {
    stride_opt = input_infos[kInputIndex2]->GetArrayValue<int64_t>();
  }

  auto padding_opt = input_infos[kInputIndex3]->GetArrayValue<int64_t>();
  auto ceil_mode_opt = input_infos[kInputIndex4]->GetScalarValue<bool>();

  if (!(ceil_mode_opt.has_value() && kernel_size_opt.has_value() && stride_opt.has_value() &&
                 padding_opt.has_value())) {
    output_shape[last_dim] = -1;
    return {output_shape};
  }

  auto kernel_size = kernel_size_opt.value()[0];
  if (!(kernel_size >= 1 && kernel_size <= 255)) {
    MS_EXCEPTION(ValueError) << "Op " << primitive->name()
                             << " has invalid input. kernel_size expected between 1-255 but got " << kernel_size
                             << " instead.";
  }
  auto stride = stride_opt.value()[0];
  if (!(stride >= 1 && stride <= 64)) {
    MS_EXCEPTION(ValueError) << "Op " << primitive->name()
                             << " has invalid input. stride expected between 1-64 but got " << stride << " instead.";
  }

  auto padding = padding_opt.value()[0];
  auto ceil_mode = ceil_mode_opt.value();
  auto last_dim_value = input_shape[last_dim];
  int l_out;
  if (ceil_mode) {
    // ceil: (a+b-1)/b
    l_out = (last_dim_value + 2 * padding - kernel_size + stride - 1) / stride + 1;
  } else {
    l_out = (last_dim_value + 2 * padding - kernel_size) / stride + 1;
  }
  output_shape[last_dim] = l_out;
  return {output_shape};
}

std::vector<TypeId> AvgPool1DFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const InferInfoPtrList &input_infos) const {
  auto input_type = input_infos[kInputIndex0]->GetType();
  return {input_type};
}
}  // namespace ops
}  // namespace mindspore
