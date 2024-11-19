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

#include "infer/ops_func_impl/max_unpool2d.h"
#include <set>
#include <memory>
#include "utils/check_convert_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "infer/ops_func_impl/reduce_arithmetic.h"

namespace mindspore {
namespace ops {

ShapeVector CalOutShape(const InferInfoPtr &ksize_ptr, const InferInfoPtr &strides_ptr, const InferInfoPtr &pads_ptr,
                        ShapeVector out_shape, size_t last_dim, std::vector<int64_t> &strides_out) {
  auto ksize_opt = ksize_ptr->GetArrayValue<int64_t>();
  auto strides_opt = (strides_ptr->IsNone()) ? ksize_opt : strides_ptr->GetArrayValue<int64_t>();
  auto pads_opt = pads_ptr->GetArrayValue<int64_t>();

  if (!(ksize_opt.has_value() && strides_opt.has_value() && pads_opt.has_value())) {
    out_shape[last_dim - 1] = -1;
    out_shape[last_dim] = -1;
    return out_shape;
  }

  auto ksize_val = ksize_opt.value();
  auto strides_val = strides_opt.value();
  auto pads_val = pads_opt.value();

  if (ksize_val.HasUnknownValue() || strides_val.HasUnknownValue() || pads_val.HasUnknownValue()) {
    out_shape[last_dim - 1] = -1;
    out_shape[last_dim] = -1;
    return out_shape;
  }
  auto ksize = ksize_val.ToVector();
  strides_out = strides_val.ToVector();
  auto pads = pads_val.ToVector();

  if (ksize.size() == 1) {
    ksize.push_back(ksize[0]);
  }
  if (strides_out.size() == 1) {
    strides_out.push_back(strides_out[0]);
  }
  if (pads.size() == 1) {
    pads.push_back(pads[0]);
  }

  int64_t out_h, out_w;
  if (out_shape.size() == 3) {
    out_h = static_cast<int64_t>((out_shape[kInputIndex1] - 1) * strides_out[kInputIndex0] -
                                         2 * pads[kInputIndex0] + ksize[kInputIndex0]);
    out_w = static_cast<int64_t>((out_shape[kInputIndex2] - 1) * strides_out[kInputIndex1] -
                                         2 * pads[kInputIndex1] + ksize[kInputIndex1]);
  } else {
    out_h = static_cast<int64_t>((out_shape[kInputIndex2] - 1) * strides_out[kInputIndex0] -
                                         2 * pads[kInputIndex0] + ksize[kInputIndex0]);
    out_w = static_cast<int64_t>((out_shape[kInputIndex3] - 1) * strides_out[kInputIndex1] -
                                         2 * pads[kInputIndex1] + ksize[kInputIndex1]);
  }

  out_shape[last_dim - 1] = out_h;
  out_shape[last_dim] = out_w;
  return out_shape;
}

ShapeArray MaxUnpool2DExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                              const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  auto in_shape = input_infos[kInputIndex0]->GetShape();

  if (input_infos[kInputIndex0]->IsDynamicRank()) {
    return {in_shape};
  }

  auto last_dim = in_shape.size() - 1;
  ShapeVector out_shape{in_shape};

  if (input_infos[kInputIndex5]->IsNone()) {
    if (input_infos[kInputIndex0]->IsDynamic()) {
      out_shape[last_dim - 1] = -1;
      out_shape[last_dim] = -1;
      return {out_shape};
    }
    std::vector<int64_t> strides_out{};
    return {CalOutShape(input_infos[kInputIndex2], input_infos[kInputIndex3], input_infos[kInputIndex4], out_shape,
                        last_dim, strides_out)};
  }
  auto output_shape_opt = input_infos[kInputIndex5]->GetArrayValue<int64_t>();

  if (input_infos[kInputIndex0]->IsDynamic() && input_infos[kInputIndex1]->IsDynamic()) {
    if (output_shape_opt.has_value() && output_shape_opt.value().size() >= 2 &&
        !output_shape_opt.value().HasUnknownValue()) {
      size_t size = output_shape_opt->size();
      auto output_shape_val = output_shape_opt.value();
      out_shape[last_dim - 1] = output_shape_val[size - 2];
      out_shape[last_dim] = output_shape_val[size - 1];
    } else {
      out_shape[last_dim - 1] = -1;
      out_shape[last_dim] = -1;
    }
    return {out_shape};
  }
  if (input_infos[kInputIndex0]->IsDynamic()){
    out_shape = input_infos[kInputIndex1]->GetShape();
  }
  if (output_shape_opt.has_value() && output_shape_opt.value().size() >= 2 &&
      !output_shape_opt.value().HasUnknownValue()) {
    std::vector<int64_t> strides_out{};
    out_shape = CalOutShape(input_infos[kInputIndex2], input_infos[kInputIndex3], input_infos[kInputIndex4], out_shape,
                            last_dim, strides_out);
    auto min_size_h = out_shape[last_dim - 1] - strides_out[kInputIndex0];
    auto max_size_h = out_shape[last_dim - 1] + strides_out[kInputIndex0];
    auto min_size_w = out_shape[last_dim] - strides_out[kInputIndex1];
    auto max_size_w = out_shape[last_dim] + strides_out[kInputIndex1];
    auto attr_output_shape = output_shape_opt.value();
    size_t size = output_shape_opt->size();
    (void)CheckAndConvertUtils::CheckInteger("output_shape[0]", attr_output_shape[kInputIndex0], kEqual,
                                             in_shape[kInputIndex0], op_name);
    if (out_shape.size() == 4) {
      (void)CheckAndConvertUtils::CheckInteger("output_shape[1]", attr_output_shape[kInputIndex1], kEqual,
                                               in_shape[kInputIndex1], op_name);
    }
    if ((min_size_h < attr_output_shape[size - 2] && attr_output_shape[size - 2] < max_size_h) &&
        (min_size_w < attr_output_shape[size - 1] && attr_output_shape[size - 1] < max_size_w)) {
      out_shape = attr_output_shape.ToVector();
    }
  } else {
    out_shape[last_dim - 1] = -1;
    out_shape[last_dim] = -1;
  }
  return {out_shape};
}

std::vector<TypeId> MaxUnpool2DExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                      const InferInfoPtrList &input_infos) const {
  return {input_infos[0]->GetType()};
}
}  // namespace ops
}  // namespace mindspore
