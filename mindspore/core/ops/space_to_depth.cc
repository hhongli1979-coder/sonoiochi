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
  auto min_shape = shapeMap[kMinShape];
  auto max_shape = shapeMap[kMaxShape];
  const int64_t x_rank = 4;
  (void)CheckAndConvertUtils::CheckInteger("x rank", SizeToLong(x_shape.size()), kEqual, x_rank, prim_name);
  auto block_size = GetValue<int64_t>(primitive->GetAttr("block_size"));
  auto format = Format(GetValue<int64_t>(primitive->GetAttr(kFormat)));
  if (format == NHWC) {
    x_shape = {x_shape[0], x_shape[3], x_shape[1], x_shape[2]};
  }
  (void)CheckAndConvertUtils::CheckInteger("x_shape[2] % (block_size*block_size)", x_shape[2] % block_size, kEqual, 0,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("x_shape[3] % (block_size*block_size)", x_shape[3] % block_size, kEqual, 0,
                                           prim_name);
  auto out_shape = x_shape;
  out_shape[1] *= block_size * block_size;
  out_shape[2] /= block_size;
  out_shape[3] /= block_size;
  if (format == NHWC) {
    out_shape = {out_shape[0], out_shape[2], out_shape[3], out_shape[1]};
  }
  if (min_shape.empty() || max_shape.empty()) {
    return std::make_shared<abstract::Shape>(out_shape);
  }
  if (format == NHWC) {
    min_shape = {min_shape[0], min_shape[3], min_shape[1], min_shape[2]};
    max_shape = {max_shape[0], max_shape[3], max_shape[1], max_shape[2]};
  }
  auto out_min_shape = min_shape;
  out_min_shape[1] *= block_size * block_size;
  out_min_shape[2] /= block_size;
  out_min_shape[3] /= block_size;
  auto out_max_shape = max_shape;
  out_max_shape[1] *= block_size * block_size;
  out_max_shape[2] /= block_size;
  out_max_shape[3] /= block_size;

  return std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape);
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

int64_t SpaceToDepth::get_block_size() const { return GetValue<int64_t>(GetAttr(kBlockSize)); }

void SpaceToDepth::set_format(const Format &format) {
  int64_t f = format;
  (void)AddAttr(kFormat, MakeValue(f));
}

Format SpaceToDepth::get_format() const { return Format(GetValue<int64_t>(GetAttr(kFormat))); }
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
