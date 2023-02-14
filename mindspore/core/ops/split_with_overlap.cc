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

#include "ops/split_with_overlap.h"
#include <cmath>

#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(SplitWithOverlap, BaseOperator);
void SplitWithOverlap::Init(int64_t number_split, const std::vector<int64_t> &ratio,
                            const std::vector<int64_t> &extend_top, const std::vector<int64_t> &extend_bottom,
                            int64_t split_dim, int64_t stride, int64_t pad_top, bool trans_format) {
  this->set_number_split(number_split);
  this->set_ratio(ratio);
  this->set_extend_top(extend_top);
  this->set_extend_bottom(extend_bottom);
  this->set_split_dim(split_dim);
}

void SplitWithOverlap::set_ratio(const std::vector<int64_t> &ratio) {
  (void)this->AddAttr(kRatio, api::MakeValue(ratio));
}

void SplitWithOverlap::set_extend_top(const std::vector<int64_t> &extend_top) {
  (void)this->AddAttr(kExtendTop, api::MakeValue(extend_top));
}

void SplitWithOverlap::set_extend_bottom(const std::vector<int64_t> &extend_bottom) {
  (void)this->AddAttr(kExtendBottom, api::MakeValue(extend_bottom));
}

void SplitWithOverlap::set_number_split(int64_t number_split) {
  (void)this->AddAttr(kNumberSplit, api::MakeValue(number_split));
}

void SplitWithOverlap::set_split_dim(int64_t split_dim) { (void)this->AddAttr(kSplitDim, api::MakeValue(split_dim)); }

std::vector<int64_t> SplitWithOverlap::get_ratio() const {
  auto value_ptr = GetAttr(kRatio);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> SplitWithOverlap::get_extend_top() const {
  auto value_ptr = GetAttr(kExtendTop);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> SplitWithOverlap::get_extend_bottom() const {
  auto value_ptr = GetAttr(kExtendBottom);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

int64_t SplitWithOverlap::get_number_split() const {
  auto value_ptr = GetAttr(kNumberSplit);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<int64_t>(value_ptr);
}

int64_t SplitWithOverlap::get_split_dim() const {
  auto value_ptr = GetAttr(kSplitDim);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<int64_t>(value_ptr);
}

namespace {
abstract::TupleShapePtr SplitWithOverlapInferShape(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto number_split_ptr = primitive->GetAttr(kNumberSplit);
  MS_EXCEPTION_IF_NULL(number_split_ptr);
  auto number_split = GetValue<int64_t>(number_split_ptr);

  auto x_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(primitive->name(), input_args, 0);
  MS_EXCEPTION_IF_NULL(x_shape_ptr);
  auto x_shape = x_shape_ptr->shape();
  if (IsDynamic(x_shape)) {
    auto dynamic_shape_ptr = std::make_shared<abstract::Shape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
    return std::make_shared<abstract::TupleShape>(
      std::vector<abstract::BaseShapePtr>(LongToSize(number_split), x_shape_ptr));
  }

  auto split_dim_ptr = primitive->GetAttr(kSplitDim);
  MS_EXCEPTION_IF_NULL(split_dim_ptr);
  auto split_dim = GetValue<int64_t>(split_dim_ptr);
  auto ratio_ptr = primitive->GetAttr(kRatio);
  MS_EXCEPTION_IF_NULL(ratio_ptr);
  auto ratio = GetValue<std::vector<int64_t>>(ratio_ptr);
  auto extend_bottom_ptr = primitive->GetAttr(kExtendBottom);
  MS_EXCEPTION_IF_NULL(extend_bottom_ptr);
  auto extend_bottom = GetValue<std::vector<int64_t>>(extend_bottom_ptr);
  auto extend_top_ptr = primitive->GetAttr(kExtendTop);
  MS_EXCEPTION_IF_NULL(extend_top_ptr);
  auto extend_top = GetValue<std::vector<int64_t>>(extend_top_ptr);

  auto split_dim_size = x_shape[split_dim];
  int64_t total_block_count = 0;
  for (auto i = 0; i < number_split; i++) {
    total_block_count += ratio[i];
  }
  std::vector<int64_t> borders(number_split);
  borders[0] = 0;
  int64_t visited_block = 0;
  for (auto i = 0; i < number_split - 1; i++) {
    visited_block += ratio[i];
    int cur_border = floor(LongToDouble(split_dim_size) * visited_block / total_block_count);
    borders[i + 1] = cur_border;
  }
  borders[number_split] = split_dim_size;

  std::vector<abstract::BaseShapePtr> output_shapes;
  for (auto i = 0; i < number_split; ++i) {
    auto output_shape = x_shape;
    if (output_shape[split_dim] != abstract::Shape::kShapeDimAny) {
      output_shape[split_dim] = borders[i + 1] - borders[i] + (extend_top[i] + extend_bottom[i]);
    }
    output_shapes.push_back(std::make_shared<abstract::Shape>(output_shape));
  }
  return std::make_shared<abstract::TupleShape>(output_shapes);
}

TuplePtr SplitWithOverlapInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_type = input_args[0]->BuildType();
  auto number_split_ptr = primitive->GetAttr(kNumberSplit);
  MS_EXCEPTION_IF_NULL(number_split_ptr);
  auto number_split = GetValue<int64_t>(number_split_ptr);
  return std::make_shared<Tuple>(std::vector<TypePtr>(LongToSize(number_split), x_type));
}
}  // namespace

class SplitWithOverlapInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return SplitWithOverlapInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return SplitWithOverlapInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(SplitWithOverlap, prim::kPrimSplitWithOverlap, SplitWithOverlapInfer, false);
}  // namespace ops
}  // namespace mindspore
