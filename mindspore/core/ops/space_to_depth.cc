/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
namespace {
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
  int64_t format = CheckAndConvertUtils::GetAndCheckFormat(primitive->GetAttr("format"));
  int64_t n_of_nhwc=0;
  int64_t h_of_nhwc=1;
  int64_t w_of_nhwc=2;
  int64_t c_of_nhwc=3;
  int64_t n_of_nchw=0;
  int64_t c_of_nchw=1;
  int64_t h_of_nchw=2;
  int64_t w_of_nchw=3;
  if (format == Format::NHWC) {
    x_shape = {x_shape[n_of_nhwc], x_shape[c_of_nhwc], x_shape[h_of_nhwc], x_shape[w_of_nhwc]};
  }
  (void)CheckAndConvertUtils::CheckInteger("x_shape[2] % (block_size*block_size)", x_shape[h_of_nchw] % block_size, kEqual, 0,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("x_shape[3] % (block_size*block_size)", x_shape[w_of_nchw] % block_size, kEqual, 0,
                                           prim_name);
  auto out_shape = x_shape;
  out_shape[c_of_nchw] *= block_size * block_size;
  out_shape[h_of_nchw] /= block_size;
  out_shape[w_of_nchw] /= block_size;
  if (format == Format::NHWC) {
    out_shape = {out_shape[n_of_nchw], out_shape[h_of_nchw], out_shape[w_of_nchw], out_shape[c_of_nchw]};
  }
  if (min_shape.empty() || max_shape.empty()) {
    return std::make_shared<abstract::Shape>(out_shape);
  }

  if (format == Format::NHWC) {
    min_shape = {min_shape[n_of_nhwc], min_shape[c_of_nhwc], min_shape[h_of_nhwc], min_shape[w_of_nhwc]};
    max_shape = {max_shape[n_of_nhwc], max_shape[c_of_nhwc], max_shape[h_of_nhwc], max_shape[w_of_nhwc]};
  }
  auto out_min_shape = min_shape;
  out_min_shape[c_of_nchw] *= block_size * block_size;
  out_min_shape[h_of_nchw] /= block_size;
  out_min_shape[w_of_nchw] /= block_size;
  auto out_max_shape = max_shape;
  out_max_shape[c_of_nchw] *= block_size * block_size;
  out_max_shape[h_of_nchw] /= block_size;
  out_max_shape[w_of_nchw] /= block_size;
  if (format == Format::NHWC) {
    out_min_shape = {out_min_shape[n_of_nchw], out_min_shape[h_of_nchw], out_min_shape[w_of_nchw], min_shape[c_of_nchw]};
    out_max_shape = {max_shape[n_of_nchw], max_shape[h_of_nchw], max_shape[w_of_nchw], max_shape[c_of_nchw]};
  }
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
}  // namespace

void SpaceToDepth::set_block_size(const int64_t block_size) {
  CheckAndConvertUtils::Check(kBlockSize, block_size, kGreaterEqual, 2, this->name());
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
