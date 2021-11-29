/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/slice.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {

// Define the operator output Shape inference function in the anonymous space
abstract::ShapePtr SliceInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  // 1. Check whether the number of input parameters is greater than or equal to 3
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           prim_name);

  // 2. Get the input shapes pointer
  // Convert the input shape_values of to C++ basic type
  auto x_shape = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, 0);
  auto x_shape_v = x_shape->shape();

  auto begin = input_args[1]->cast<abstract::AbstractTuplePtr>();
  auto size = input_args[2]->cast<abstract::AbstractTuplePtr>();

  auto begin_v = GetValue<ShapeVector>(begin->BuildValue());
  auto size_v = GetValue<ShapeVector>(size->BuildValue());

  if (begin_v.empty() || size_v.empty()) {
    ShapeVector output_shape, max_shape, min_shape;
    if (size_v.empty()) {
    } else {
      int64_t size_shp_len = size_v.size();
      for (int64_t i = 0; i < size_shp_len; i++) {
        output_shape.push_back(-1);
      }
      ShapeVector x_max_shape = x_shape->max_shape();
      ShapeVector x_min_shape = x_shape->min_shape();
      if (!x_max_shape.empty()) {
        x_max_shape = x_max_shape;
        x_min_shape = x_min_shape;
      } else {
        x_max_shape = x_shape_v;
        x_min_shape = x_shape_v;
      }
      return std::make_shared<abstract::Shape>(output_shape, min_shape, max_shape);
    }
  }

  // 2. Check whether the entered begin_v and size_v are None, if they are None, an error will be reported
  MS_EXCEPTION_IF_NULL(input_args[1]->BuildValue());
  MS_EXCEPTION_IF_NULL(input_args[2]->BuildValue());

  // 3. Check if the parameter is tuple or list.
  if (!input_args[1]->isa<abstract::AbstractTuple>() && !input_args[1]->isa<abstract::AbstractList>()) {
    MS_EXCEPTION(TypeError) << "For `Slice`, the type of `input begin` should be one of ['tuple', 'list'].";
  }
  if (!input_args[2]->isa<abstract::AbstractTuple>() && !input_args[2]->isa<abstract::AbstractList>()) {
    MS_EXCEPTION(TypeError) << "For `Slice`, the type of `input size` should be one of ['tuple', 'list'].";
  }

  // Convert the input values to C++ basic types
  // ShapeVector begin_v = CheckAndConvertUtils::CheckAttrIntOrTupleInt("begin value",
  // input_args[1]->BuildValue(),prim_name); ShapeVector size_v = CheckAndConvertUtils::CheckAttrIntOrTupleInt("size
  // value", input_args[2]->BuildValue(), prim_name);

  // Get the input lengths
  int64_t x_shp_len = x_shape_v.size();
  int64_t begin_shp_len = begin_v.size();
  int64_t size_shp_len = size_v.size();

  // Check whether the length of `begin` and `size` is equal to `x`
  (void)CheckAndConvertUtils::CheckInteger("the len of begin", begin_shp_len, kEqual, x_shp_len, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("the len of size", size_shp_len, kEqual, x_shp_len, prim_name);

  // 3. Check according to the infershape logic on the python side
  if (x_shape_v.end() == find(x_shape_v.begin(), x_shape_v.end(), -1)) {
    // for (int64_t i = 0; i < x_shp_len; i++) {
    //   std::string index = std::to_string(i);
    //   // If size[i] is -1, all remaining elements in dimension i are included in the slice.
    //   // This is equivalent to setting size[i] = inputx.shape(i)? begin[i].
    //   if (size_v[i] == -1) {
    //     size_v[i] = x_shape_v[i] - begin_v[i];
    //   }
    //   // Check whether each element of size_v is positive
    //   (void)CheckAndConvertUtils::CheckInteger("input size[" + index + "]", size_v[i], kGreaterThan, 0, prim_name);
    //   // Check whether each element of begin_v is a non-negative number
    //   (void)CheckAndConvertUtils::CheckInteger("input begin[" + index + "]", begin_v[i], kGreaterEqual, 0, prim_name);
    //   // The shape sliced from begin cannot be larger than the original shape
    //   if (x_shape_v[i] < begin_v[i] + size_v[i]) {
    //     int64_t y = begin_v[i] + size_v[i];
    //     MS_LOG(ERROR) << "For '" << prim_name << "'the sliced shape can not be greater than origin shape, but got "
    //                   << "sliced shape is " << y << ", and origin shape is [" << x_shape_v << "].";
    //   }
    // }
  }

  // return output shape
  return std::make_shared<abstract::Shape>(size_v);
}

// Define operator output Type inference function in anonymous space
TypePtr SliceInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();

  // 1. Check whether the number of input parameters is greater than or equal to 3
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           prim_name);

  // 2. Get the input type pointer
  auto x_type = input_args[0]->BuildType();
  auto begin_type = input_args[1]->BuildType();
  auto size_type = input_args[2]->BuildType();

  // Return the output type
  return x_type;
}

}  // namespace
// Implement out-of-class operator inference functions
AbstractBasePtr SliceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);

  // 1. inferType
  auto infer_type = SliceInferType(primitive, input_args);
  // 2. inferShape
  auto infer_shape = SliceInferShape(primitive, input_args);

  return abstract::MakeAbstract(infer_shape, infer_type);
}

// REGISTER_PRIMITIVE_C(kNameSlice, Slice);
REGISTER_PRIMITIVE_EVAL_IMPL(Slice, prim::kPrimSlice, SliceInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
