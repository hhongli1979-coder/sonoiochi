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

#include "ops/fractional_max_pool_with_fixed_ksize.h"

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();

  auto random_samples_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->GetShapeTrack())[kShape];
  auto random_samples_size = random_samples_shape.size();
  const int64_t random_samples_dim = 3;
  CheckAndConvertUtils::CheckInteger("random_samples dim", random_samples_size, kEqual, random_samples_dim, prim_name);
  const int64_t last_dim_size = 2;
  const int64_t last_dim_index = 2;
  CheckAndConvertUtils::CheckInteger("random_samples's last dim", random_samples_shape[last_dim_index], kEqual,
                                     last_dim_size, prim_name);

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShapeTrack())[kShape];
  auto x_size = x_shape.size();
  const int64_t x_dim = 4;
  CheckAndConvertUtils::CheckInteger("input_x dim", x_size, kEqual, x_dim, prim_name);
  if (x_shape[0] != random_samples_shape[0] || x_shape[1] != random_samples_shape[1]) {
    MS_EXCEPTION(ValueError) << "The first two dimension sizes of primitive[FractionalMaxPoolWithFixedKsize]'s "
                                "two inputs must be the equal, but got input_x_shape[0] = "
                             << x_shape[0] << ", input_x_shape[1] = " << x_shape[1]
                             << " and random_samples_shape[0] = " << random_samples_shape[0]
                             << ", random_samples_shape[1] = " << random_samples_shape[1] << ".";
  }
  auto batch = x_shape[0];
  auto channel = x_shape[1];

  const int64_t attr_size_one = 1;
  const int64_t attr_size_two = 2;
  auto output_shape = GetValue<std::vector<int64_t>>(primitive->GetAttr("output_shape"));
  int64_t output_shape_size = output_shape.size();
  int64_t out_h = 0;
  int64_t out_w = 0;
  if (output_shape_size == attr_size_one) {
    out_h = output_shape[0];
    out_w = output_shape[0];
  } else if (output_shape_size == attr_size_two) {
    out_h = output_shape[0];
    out_w = output_shape[1];
  } else {
    MS_EXCEPTION(ValueError)
      << "The size of primitive[FractionalMaxPoolWithFixedKsize]'s attr output_shape must be 1 or 2.";
  }
  auto ksize = GetValue<std::vector<int64_t>>(primitive->GetAttr("ksize"));
  int64_t ksize_size = ksize.size();
  int ksize_h = 0;
  int ksize_w = 0;
  if (ksize_size == attr_size_one) {
    ksize_h = ksize[0];
    ksize_w = ksize[0];
  } else if (ksize_size == attr_size_two) {
    ksize_h = ksize[0];
    ksize_w = ksize[1];
  } else {
    MS_EXCEPTION(ValueError) << "The size of primitive[FractionalMaxPoolWithFixedKsize]'s attr ksize must be 1 or 2.";
  }
  if (ksize_h + out_h > x_shape[2]) {
    MS_EXCEPTION(ValueError)
      << "FractionalMaxPoolWithFixedKsize ksize height and output_shape height too large relative to input height.";
  }
  if (ksize_w + out_w > x_shape[3]) {
    MS_EXCEPTION(ValueError)
      << "FractionalMaxPoolWithFixedKsize ksize width and output_shape width too large relative to input width.";
  }

  ShapeVector out_shape_vector = {batch, channel, out_h, out_w};
  abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(out_shape_vector);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{out_shape, out_shape});
}

TuplePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();

  const std::set<TypePtr> random_samples_valid_types = {kFloat16, kFloat32, kFloat64};
  auto random_samples_dtype = input_args[1]->BuildType();
  CheckAndConvertUtils::CheckTensorTypeValid("random_samples dtype", random_samples_dtype, random_samples_valid_types,
                                             prim_name);

  const std::set<TypePtr> x_valid_types = {kFloat16, kFloat32, kFloat64, kInt32, kInt64};
  auto x_dtype = input_args[0]->BuildType();
  auto y_dtype = CheckAndConvertUtils::CheckTensorTypeValid("input_x dtype", x_dtype, x_valid_types, prim_name);
  TypePtr argmax_dtype = kInt64;
  return std::make_shared<Tuple>(std::vector<TypePtr>{y_dtype, argmax_dtype});
}
}  // namespace

AbstractBasePtr FractionalMaxPoolWithFixedKsizeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());

  auto types = InferType(primitive, input_args);
  auto shapes = InferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

REGISTER_PRIMITIVE_EVAL_IMPL(FractionalMaxPoolWithFixedKsize, prim::kPrimFractionalMaxPoolWithFixedKsize,
                             FractionalMaxPoolWithFixedKsizeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
