/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/upsample_utils.h"
#include "utils/shape_utils.h"
#include "ops/op_utils.h"
#include "ops/op_name.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kVALUE_2 = 2;
constexpr int64_t kVALUE_3 = 3;
bool CheckSizeScalesAndFetchSignal(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                                   const std::pair<size_t, size_t> &size_scale_idxs) {
  auto size_type = input_args[size_scale_idxs.first()]->GetType();
  MS_EXCEPTION_IF_NULL(size_type);
  auto is_output_size_none = size_type->isa<TypeNone>();

  auto scale_type = input_args[size_scale_idxs.second()]->GetType();
  MS_EXCEPTION_IF_NULL(scale_type);
  auto is_scales_none = scale_type->isa<TypeNone>();

  const auto &prim_name = primitive->name();
  if (is_output_size_none && is_scales_none) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", only one of 'scales' and 'output_size' can be specified."
                             << " But get both empty or None.";
  } else if (!is_output_size_none && !is_scales_none) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", only one of 'scales' and 'output_size' can be specified."
                             << " But get both.";
  }

  return is_scales_none == false;
}

void InferFromSize(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args, const size_t size_idx,
                   std::vector<int64_t> *const out_shape) {
  const auto &input_arg = input_args[size_idx];
  MS_EXCEPTION_IF_NULL(input_arg);
  auto size_value_ptr = input_arg->GetValue();
  MS_EXCEPTION_IF_NULL(size_value_ptr);
  auto output_size = GetShapeValue(primitive, input_arg);

  const auto &prim_name = primitive->name();
  if (IsValueKnown(size_value_ptr)) {
    (void)CheckAndConvertUtils::CheckPositiveVector<int64_t>(kOutputSize, output_size, prim_name);
  }
  if (!IsDynamicRank(output_size)) {
    (void)CheckAndConvertUtils::CheckInteger("elements' number of output_size", SizeToLong(output_size.size()), kEqual,
                                             kVALUE_3, prim_name);
  } else {
    output_size = std::vector<int64_t>(kVALUE_3, abstract::TensorShape::kShapeDimAny);
  }
  (void)out_shape->insert(out_shape->end(), output_size.begin(), output_size.end());
}

void InferFromScales(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                     const size_t scale_idx, const std::vector<int64_t> &ori_shape,
                     std::vector<int64_t> *const out_shape) {
  const auto &input_arg = input_args[scale_idx];
  MS_EXCEPTION_IF_NULL(input_arg);
  auto scales_value_ptr = input_arg->GetValue();
  MS_EXCEPTION_IF_NULL(scales_value_ptr);
  auto scales_opt = GetArrayValue<pyfloat>(scales_value_ptr);

  const auto &prim_name = primitive->name();
  if (scales_opt.has_value() && !scales_opt.value().HasUnknownValue()) {
    const auto &scales = scales_opt.value().ToVector();
    (void)CheckAndConvertUtils::CheckPositiveVector<pyfloat>(kScales, scales, prim_name);
    (void)CheckAndConvertUtils::CheckInteger("elements' number of scales", SizeToLong(scales.size()), kEqual, kVALUE_3,
                                             prim_name);
    for (int64_t idx = 0; idx < kVALUE_3; ++idx) {
      (void)out_shape->emplace_back(
        ori_shape[LongToSize(idx + kVALUE_2)] != abstract::TensorShape::kShapeDimAny
          ? static_cast<int64_t>(floor(ori_shape[LongToSize(idx + kVALUE_2)] * scales[LongToSize(idx)]))
          : abstract::TensorShape::kShapeDimAny);
    }
  } else {
    for (int64_t idx = 0; idx < kVALUE_3; ++idx) {
      (void)out_shape->emplace_back(abstract::TensorShape::kShapeDimAny);
    }
  }
}
}  // namespace

std::vector<int64_t> InferShapeFromSizeOrScales(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args,
                                                const std::pair<size_t, size_t> &size_scale_idxs,
                                                const std::vector<int64_t> &ori_shape) {
  std::vector<int64_t> out_shape;

  // Get N, C dim
  if (IsDynamicRank(ori_shape)) {
    (void)out_shape.emplace_back(abstract::TensorShape::kShapeDimAny);
    (void)out_shape.emplace_back(abstract::TensorShape::kShapeDimAny);
  } else {
    (void)out_shape.emplace_back(ori_shape[kInputIndex0]);
    (void)out_shape.emplace_back(ori_shape[kInputIndex1]);
  }

  // infer D, H, W dim
  bool if_use_scales = CheckSizeScalesAndFetchSignal(primitive, input_args, size_scale_idxs);
  auto [size_idx, scale_idx] = size_scale_idxs;
  if (if_use_scales) {
    InferFromScales(primitive, input_args, scale_idx, ori_shape, &out_shape);
  } else {
    InferFromSize(primitive, input_args, size_idx, &out_shape);
  }

  return out_shape;
}
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_UPSAMPLE_NEAREST_3D_H_
