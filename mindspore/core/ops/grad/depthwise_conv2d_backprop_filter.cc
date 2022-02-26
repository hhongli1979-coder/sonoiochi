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

#include <map>
#include <vector>
#include <string>
#include <memory>
#include <set>

#include "ops/grad/depthwise_conv2d_backprop_filter.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr DepthwiseConv2dNativeBackpropFilterInferShape(const PrimitivePtr &primitive,
                                                                 const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto filter_size = input_args[kInputIndex1];
  auto filter_size_v = filter_size->BuildValue();
  MS_EXCEPTION_IF_NULL(filter_size_v);
  std::vector<int64_t> out_shape;
  abstract::ShapePtr ret_shape;
  if (filter_size->isa<abstract::AbstractTensor>()) {
    if (filter_size_v->isa<tensor::Tensor>()) {
      out_shape = CheckAndConvertUtils::CheckTensorIntValue("filter size", filter_size_v, prim_name);
      ret_shape = std::make_shared<abstract::Shape>(out_shape);
    } else {
      auto shape_ptr = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, kInputIndex1);
      MS_EXCEPTION_IF_NULL(shape_ptr);
      auto shape_shape = shape_ptr->shape();
      if (shape_shape.size() != 1) {
        MS_LOG(EXCEPTION) << "The " << prim_name << "'s filter size must be 1-D.";
      }
      auto abstract_tensor = filter_size->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(abstract_tensor);
      auto shape_max_value = abstract_tensor->get_max_value();
      auto shape_min_value = abstract_tensor->get_min_value();
      if (shape_max_value == nullptr || shape_min_value == nullptr) {
        MS_LOG(EXCEPTION) << "Max_value or min value of filter size can not be empty when its value is dynamic.";
      }
      auto shape_max = GetValue<std::vector<int64_t>>(shape_max_value);
      auto shape_min = GetValue<std::vector<int64_t>>(shape_min_value);
      auto filter_size_len = LongToSize(shape_shape[0]);
      if (shape_max.size() != filter_size_len || shape_min.size() != filter_size_len) {
        MS_LOG(EXCEPTION) << "For " << prim_name << ", filter size's min or max value is valid.";
      }
      for (size_t i = 0; i < filter_size_len; i++) {
        if (shape_min[i] == shape_max[i]) {
          out_shape.push_back(shape_min[i]);
        } else {
          out_shape.push_back(abstract::Shape::SHP_ANY);
        }
      }
      ret_shape = std::make_shared<abstract::Shape>(out_shape, shape_min, shape_max);
    }
  } else if (filter_size->isa<abstract::AbstractTuple>()) {
    // check tensor, tuple or int to raise error.
    out_shape = CheckAndConvertUtils::CheckIntOrTupleInt(prim_name, filter_size_v, "filter size");
    ret_shape = std::make_shared<abstract::Shape>(out_shape);
  } else {
    MS_EXCEPTION(TypeError) << "For " << prim_name << ", filter_size must be a tuple or tensor, but got "
                            << filter_size->ToString();
  }
  return ret_shape;
}

TypePtr DepthwiseConv2dNativeBackpropFilterInferType(const PrimitivePtr &prim,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto x_type = input_args[kInputIndex0]->BuildType();
  auto dout_type = input_args[kInputIndex2]->BuildType();
  std::set<TypePtr> valid_type = {kInt8, kInt32, kFloat16, kFloat32};
  std::map<std::string, TypePtr> args;
  (void)args.insert({"x_type", x_type});
  (void)args.insert({"dout_type", dout_type});
  return CheckAndConvertUtils::CheckTensorTypeSame(args, valid_type, prim_name);
}
}  // namespace
AbstractBasePtr DepthwiseConv2dNativeBackpropFilterInfer(const abstract::AnalysisEnginePtr &,
                                                         const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input size", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  return std::make_shared<abstract::AbstractTensor>(
    DepthwiseConv2dNativeBackpropFilterInferType(primitive, input_args),
    DepthwiseConv2dNativeBackpropFilterInferShape(primitive, input_args));
}

REGISTER_PRIMITIVE_EVAL_IMPL(DepthwiseConv2DNativeBackpropFilter, prim::kPrimDepthwiseConv2dNativeBackpropFilter,
                             DepthwiseConv2dNativeBackpropFilterInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
