/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include <numeric>
#include <functional>
#include "ops/dynamic_reshape.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
AbstractBasePtr DynamicReshapeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, 2, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  abstract::AbstractTensorPtr output;
  auto x = input_args[0]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(x);
  auto x_shape_ptr = x->shape();
  MS_EXCEPTION_IF_NULL(x);
  auto x_shape = x_shape_ptr->shape();

  auto shape = input_args[1];
  MS_EXCEPTION_IF_NULL(shape);
  if (shape->isa<abstract::AbstractTuple>()) {
    auto tuple_shape = shape->cast<abstract::AbstractTuplePtr>();
    MS_EXCEPTION_IF_NULL(tuple_shape);
    auto shape_v = GetValue<std::vector<int64_t>>(tuple_shape->BuildValue());
    int64_t neg_index = -1;
    int64_t dim_prod = 1;
    for (size_t i = 0; i < shape_v.size(); ++i) {
      if (shape_v[i] == -1) {
        neg_index = SizeToLong(i);
      } else {
        dim_prod *= shape_v[i];
      }
    }

    int64_t arr_prod =
      std::accumulate(x_shape.begin(), x_shape.end(), static_cast<int64_t>(1), std::multiplies<int64_t>());
    if (arr_prod <= 0) {
      ShapeVector x_max_shape = x->shape()->max_shape();
      ShapeVector x_min_shape = x->shape()->min_shape();
      if (x_max_shape.empty()) {
        x_max_shape = x_shape;
      }
      if (x_min_shape.empty()) {
        x_min_shape = x_shape;
      }
      int64_t max_arr_prod =
        std::accumulate(x_max_shape.begin(), x_max_shape.end(), static_cast<int64_t>(1), std::multiplies<int64_t>());
      int64_t min_arr_prod =
        std::accumulate(x_min_shape.begin(), x_min_shape.end(), static_cast<int64_t>(1), std::multiplies<int64_t>());
      ShapeVector max_shape = shape_v;
      ShapeVector min_shape = shape_v;
      if (neg_index != -1) {
        max_shape[LongToSize(neg_index)] = max_arr_prod / dim_prod;
        min_shape[LongToSize(neg_index)] = min_arr_prod / dim_prod;
      } else {
        MS_LOG(EXCEPTION) << "For dynamic shape, DynamicReshape's shape input must have neg index";
      }
      auto out_shape_ptr = std::make_shared<abstract::Shape>(shape_v, min_shape, max_shape)
      output = std::make_shared<abstract::AbstractTensor>(x->element(), out_shape_ptr);
    } else {
      if (dim_prod <= 0 || arr_prod % dim_prod != 0) {
        MS_LOG(EXCEPTION) << "The product of input_x's shape should > 0, and can be divided by product of input_shape, "
                             "but product of input_x's shape is "
                          << arr_prod << ", product of input_shape is" << dim_prod;
      }
      if (neg_index != -1) {
        shape_v[LongToSize(neg_index)] = arr_prod / dim_prod;
        dim_prod *= shape_v[LongToSize(neg_index)];
      }
      if (arr_prod != dim_prod) {
        MS_LOG(EXCEPTION) << "The product of input_x's shape should be equal to product of input_shape, "
                             "but product of input_x's shape is "
                          << arr_prod << ", product of input_shape is" << dim_prod;
      }
      output = std::make_shared<abstract::AbstractTensor>(x->element(), std::make_shared<abstract::Shape>(shape_v));
    }
  } else if (shape->isa<abstract::AbstractTensor>()){
    auto output_type = input_args[0]->BuildType()->cast<TensorTypePtr>()->element();
    MS_LOG(ERROR) << "dynamicreshape shape is a tensor";
    auto abstract_shape = shape->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(abstract_shape);
    auto shape_value = abstract_shape->BuildValue();
    MS_EXCEPTION_IF_NULL(shape_value);
    MS_LOG(ERROR) << "reshape' shape is anyvalue " << shape_value->isa<AnyValue>();
    MS_LOG(ERROR) << "reshape' shape string " << shape_value->ToString();
    std::vector<int64_t> out_shape;
    std::vector<int64_t> out_max_shape;
    std::vector<int64_t> out_min_shape;

    if (shape_value->isa<tensor::Tensor>()) {
      auto shape_tensor = shape_value->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(shape_tensor);
      size_t data_size = LongToSize(shape_tensor->DataSize());
      if (output_type->type_id() == kNumberTypeInt32) {
        auto shape_data = reinterpret_cast<int *>(shape_tensor->data_c());
        MS_EXCEPTION_IF_NULL(shape_data);
        for (size_t i=0; i< data_size; i++) {
          out_shape.push_back(static_cast<int64_t>(*shape_data));
          ++shape_data;
        }
      } else {
       auto shape_data2 = reinterpret_cast<int64_t *>(shape_tensor->data_c());
       out_shape = {shape_data2, shape_data2 + data_size};
      }
      return std::make_shared<abstract::AbstractTensor>(output_type, std::make_shared<abstract::Shape>(out_shape));
    }
    auto shape_ptr = CheckAndConvertUtils::GetTensorInputShape(input_args, 1, prim_name);
    int64_t output_max_size = 1;
    if (x_shape_ptr->IsDynamic()) {
      auto input0_max_shape = x_shape_ptr->max_shape();
      if (input0_max_shape.empty()) {
        MS_LOG(EXCEPTION) << "input0 max shape empty when shape dynamic is not developed";
      }
      output_max_size = *max_element(input0_max_shape.begin(), input0_max_shape.end());
    } else {
      auto input0_out_shape = x_shape_ptr->shape();
      if (!input0_out_shape.empty()) {
        output_max_size = *max_element(input0_out_shape.begin(), input0_out_shape.end());
      }
      // if empty and dim fixed, is not output dynamic.
    }
    auto shape_shape = shape_ptr->shape();
    auto shape_max_value = abstract_shape->get_max_value();
    auto shape_min_value = abstract_shape->get_min_value();
    std::vector<int64_t> shape_max;
    std::vector<int64_t> shape_min;

    bool has_max_value = false;
    if (shape_shape.size() != 1) {
      MS_LOG(EXCEPTION) << "shape size not 1";
    }

    if (shape_max_value != nullptr && shape_min_value != nullptr) {
      shape_max = GetValue<std::vector<int64_t>>(shape_max_value);
      shape_min = GetValue<std::vector<int64_t>>(shape_min_value);
      if (shape_max.empty() || shape_min.empty()) {
        MS_LOG(EXCEPTION) << "shape value min max empty";
      }
      has_max_value = true;
    }
    if (!shape_ptr->IsDynamic()) {
      auto output_dims = LongToSize(shape_shape[0]);
      if (has_max_value && (shape_max.size() != output_dims || shape_min.size() != output_dims)) {
        MS_LOG(EXCEPTION) << " output dims and min/max shape not match.";
      }
      for (size_t i = 0; i < output_dims; i++) {
        out_shape.push_back(-1);
	MS_LOG(ERROR) << "reshape output min and max index " << i << " has value: " << has_max_value;
        if (has_max_value) {
          out_min_shape.push_back(shape_min[i]);
          out_max_shape.push_back(shape_max[i]);
        } else {
          out_min_shape.push_back(1);
          out_max_shape.push_back(output_max_size);
        }
        MS_LOG(ERROR) << "reshape output min and max:";
	MS_LOG(ERROR) << out_min_shape[i] << " " << out_max_shape[i];
      }
      return std::make_shared<abstract::AbstractTensor>(output_type, std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape));
    } else {
      MS_LOG(ERROR) << "Reshape is output dynamic dims.";
      out_shape.push_back(-2);
      output = std::make_shared<abstract::AbstractTensor>(output_type, std::make_shared<abstract::Shape>(out_shape));
    }
  }
  return output;
}
REGISTER_PRIMITIVE_EVAL_IMPL(DynamicReshape, prim::kPrimDynamicReshape, DynamicReshapeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore