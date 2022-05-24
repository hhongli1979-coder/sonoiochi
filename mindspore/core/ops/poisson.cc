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

#include "ops/poisson.h"
#include <algorithm>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr PoissonInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  AbstractBasePtr shape_args = input_args[0];
  auto mean_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  if (shape_args->isa<abstract::AbstractTensor>()) {
    const uint32_t kInpuDims = 1;
    auto max_length_ptr = primitive->GetAttr("max_length");
    MS_EXCEPTION_IF_NULL(max_length_ptr);
    int64_t max_length = GetValue<int64_t>(max_length_ptr);
    auto input_shape = input_args[0]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(input_shape);
    auto input_shape_value_ptr = input_shape->BuildValue();
    MS_EXCEPTION_IF_NULL(input_shape_value_ptr);
    auto input_shape_tensor = input_shape_value_ptr->cast<tensor::TensorPtr>();
    auto input_type = input_args[0]->BuildType();
    MS_EXCEPTION_IF_NULL(input_type);
    auto input_type_id = input_type->cast<TensorTypePtr>();
    MS_EXCEPTION_IF_NULL(input_type_id);
    auto input_type_element = input_type_id->element();
    MS_EXCEPTION_IF_NULL(input_type_element);
    auto shape_ptr = std::make_shared<abstract::Shape>(
      CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape]);
    auto shape_v = shape_ptr->shape();
    if (shape_v.size() != kInpuDims) {
      MS_EXCEPTION(ValueError) << "For Poisson, the input tensor must be a 1-D.";
    }
    std::vector<int64_t> out_shape;
    if (input_type_element->type_id() == kNumberTypeInt32) {
      auto input_shape_ptr = reinterpret_cast<int32_t *>(input_shape_tensor->data_c());
      for (auto i = 0; i < shape_v[0]; ++i) {
        if (input_shape_ptr[i] > 0) {
          out_shape.push_back(input_shape_ptr[i]);
        } else {
          MS_EXCEPTION(ValueError) << "For Poisson, each dimension must be greater than 0.";
        }
      }
    } else if (input_type_element->type_id() == kNumberTypeInt64) {
      auto input_shape_ptr = reinterpret_cast<int64_t *>(input_shape_tensor->data_c());
      for (auto i = 0; i < shape_v[0]; ++i) {
        if (input_shape_ptr[i] > 0) {
          out_shape.push_back(input_shape_ptr[i]);
        } else {
          MS_EXCEPTION(ValueError) << "For Poisson, each dimension must be greater than 0.";
        }
      }
    }
    auto broadcast_shape = CalBroadCastShape(out_shape, mean_shape, prim_name);
    int output_size = broadcast_shape.size();
    if (output_size != 0) {
      const uint32_t input_shapes = static_cast<uint32_t>(std::pow(max_length, 1.0 / output_size));
      ShapeVector shape_min;
      ShapeVector shape_max;
      for (int i = 0; i < output_size; i++) {
        shape_min.push_back(0);
        shape_max.push_back(input_shapes);
      }
      return std::make_shared<abstract::Shape>(broadcast_shape, shape_min, shape_max);
    } else {
      MS_EXCEPTION(ValueError) << "For Poisson, output_size must be nonzero.";
    }
  } else if (shape_args->isa<abstract::AbstractTuple>()) {
    auto shape_value = input_args[0]->BuildValue();
    std::vector<int64_t> shape_vector = CheckAndConvertUtils::CheckTupleInt("input[shape]", shape_value, prim_name);
    (void)CheckAndConvertUtils::CheckPositiveVector("shape", shape_vector, prim_name);
    auto broadcast_shape = CalBroadCastShape(shape_vector, mean_shape, prim_name);
    return std::make_shared<abstract::Shape>(broadcast_shape);
  } else {
    MS_EXCEPTION(TypeError) << "For '" << prim_name << "', input must be a tuple with all Int elements, but got: "
                            << input_args[kInputIndex0]->ToString() << ".";
  }
}

TypePtr PoissonInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("Poisson input numbers", input_args.size(), kEqual, input_num, prim_name);
  const std::set<TypePtr> valid_types = {kFloat32};
  MS_EXCEPTION_IF_NULL(input_args[1]);
  auto mean_type = input_args[1]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("mean", mean_type, valid_types, prim_name);
  return mean_type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(Poisson, BaseOperator);

void Poisson::Init(const int64_t seed, const int64_t seed2) {
  this->set_seed(seed);
  this->set_seed2(seed2);
}

int64_t Poisson::get_seed() const {
  auto value_ptr = this->GetAttr(kSeed);
  return GetValue<int64_t>(value_ptr);
}
void Poisson::set_seed(const int64_t seed) { (void)this->AddAttr(kSeed, api::MakeValue(seed)); }

int64_t Poisson::get_seed2() const {
  auto value_ptr = this->GetAttr(kSeed2);
  return GetValue<int64_t>(value_ptr);
}
void Poisson::set_seed2(const int64_t seed2) { (void)this->AddAttr(kSeed2, api::MakeValue(seed2)); }

AbstractBasePtr PoissonInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto type = PoissonInferType(primitive, input_args);
  auto shape = PoissonInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Poisson, prim::kPrimPoisson, PoissonInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
