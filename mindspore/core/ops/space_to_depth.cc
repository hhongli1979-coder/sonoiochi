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

#include "ops/space_to_depth.h"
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
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto shapeMap = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto x_shape = shapeMap[kShape];
  auto x_min_shape = shapeMap[kMinShape];
  auto x_max_shape = shapeMap[kMaxShape];
  const int64_t x_rank = 4;
  (void)CheckAndConvertUtils::CheckInteger("x rank", SizeToLong(x_shape.size()), kEqual, x_rank, prim_name);
  std::vector<int64_t> output_shape(x_shape.size());
  std::vector<int64_t> output_min_shape(x_shape.size());
  std::vector<int64_t> output_max_shape(x_shape.size());

  auto block_size = GetValue<int64_t>(primitive->GetAttr("block_size"));
  int64_t data_format = CheckAndConvertUtils::GetAndCheckFormat(primitive->GetAttr("format"));
  if (data_format != Format::NHWC) {
    MS_LOG(EXCEPTION) << "The input tensor's DATA_FORMAT " << prim_name << " should be NHWC";
  }
  const int64_t batchIndex=0;
  const int64_t widthIndex=1;
  const int64_t heightIndex=2;
  const int64_t channelIndex=3;
  (void)CheckAndConvertUtils::CheckInteger("The input tensor's height divided by `block_size` ",
                                           x_shape[heightIndex] % block_size, kEqual, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("The input tensor's width divided by `block_size` ", x_shape[widthIndex] % block_size,
                                           kEqual, 0, prim_name);
  output_shape = {x_shape[batchIndex], x_shape[heightIndex] / block_size, x_shape[widthIndex] / block_size, x_shape[channelIndex] * block_size * block_size};
  output_min_shape = {x_min_shape[batchIndex], x_min_shape[heightIndex] / block_size, x_min_shape[widthIndex] / block_size,
                      x_min_shape[channelIndex] * block_size * block_size};
  output_max_shape = {x_max_shape[batchIndex], x_max_shape[heightIndex] / block_size, x_max_shape[widthIndex] / block_size,
                      x_max_shape[channelIndex] * block_size * block_size};

  return std::make_shared<abstract::Shape>(output_shape, output_min_shape, output_max_shape);
}

TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto input_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  if (!input_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s"
                            << " input must be tensor type but got " << input_type->ToString();
  }
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", input_type, common_valid_types, prim_name);
  return input_type;
}

void SpaceToDepth::set_block_size(const int64_t block_size) {
  CheckAndConvertUtils::Check(kBlockSize, block_size, kGreaterEqual, "", 2, this->name());
  (void)AddAttr(kBlockSize, MakeValue(block_size));
}

int64_t SpaceToDepth::get_block_size() const {
  auto value_ptr = GetAttr(kBlockSize);
  return GetValue<int64_t>(value_ptr);
}

void SpaceToDepth::set_format(const Format &format) {
  int64_t f = format;
  (void)AddAttr(kFormat, MakeValue(f));
}

Format SpaceToDepth::get_format() const {
  auto value_ptr = GetAttr(kFormat);
  return Format(GetValue<int64_t>(value_ptr));
}
void SpaceToDepth::Init(const int64_t block_size, const Format &format) {
  this->set_block_size(block_size);
  this->set_format(format);
}

AbstractBasePtr SpaceToDepthInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(InferShape(primitive, input_args), InferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(SpaceToDepth, prim::kPrimSpaceToDepth, SpaceToDepthInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
