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
#include "infer/ops_func_impl/pixel_shuffle.h"
#include <utility>
#include <memory>
#include "infer/ops_func_impl/reduce_arithmetic.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ir/dtype.h"
#include "mindspore/ops/op_def/op_name.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {

ShapeArray PixelShuffleFuncImpl ::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  auto &x_tensor = input_infos[kInputIndex0];
  auto x_shape = x_tensor->GetShape();
  auto dimensions = x_shape.size();
  MS_CHECK_VALUE(dimensions >= 3, CheckAndConvertUtils::FormatCommMsg(
                                    "pixel_sheffle expects input to hace at least 3 dimensions, but got input with ",
                                    dimensions, " dimension(s)."));
  auto &upscale_factor_info_ptr = input_infos[kInputIndex1];
  auto upscale_factor_opt = upscale_factor_info_ptr->GetScalarValue<int64_t>();
  MS_CHECK_VALUE(upscale_factor_opt.has_value(),
                 CheckAndConvertUtils::FormatCommMsg("pixel_shuffle expects a positive upscale_factor, but got empty"));
  auto upscale_factor = upscale_factor_opt.value();
  MS_CHECK_VALUE(upscale_factor > 0, CheckAndConvertUtils::FormatCommMsg(
                                       "pixel_shuffle expects a positive upscale_factor, but got ", upscale_factor));

  int64_t c = x_shape[dimensions - 3];
  int64_t h = x_shape[dimensions - 2];
  int64_t w = x_shape[dimensions - 1];
  const auto NUM_NON_BATCH_DIMS = 3;
  const auto self_sizes_batch_end = x_shape.end() - NUM_NON_BATCH_DIMS;

  int64_t upscale_factor_squared = upscale_factor * upscale_factor;
  MS_CHECK_VALUE(c % upscale_factor_squared == 0,
                 CheckAndConvertUtils::FormatCommMsg(
                   "pixel_shuffle expects its input's 'channel' dimension to be divisible by the square of ",
                   "upscale_factor, but input.size(-3)=", c, " is not divisible by ", upscale_factor_squared));
  int64_t oc = c / upscale_factor_squared;
  int64_t oh = h * upscale_factor;
  int64_t ow = w * upscale_factor;
  ShapeVector output_shape(x_shape.begin(), self_sizes_batch_end);
  output_shape.insert(output_shape.end(), {oc, oh, ow});
  return {output_shape};
}

std::vector<TypeId> PixelShuffleFuncImpl ::InferType(const PrimitivePtr &primitive,
                                                     const InferInfoPtrList &input_infos) const {
  return {input_infos[kInputIndex0]->GetType()};
}
}  // namespace ops
}  // namespace mindspore
