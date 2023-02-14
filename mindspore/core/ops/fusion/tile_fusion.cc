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

#include "ops/fusion/tile_fusion.h"

#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "ops/base_operator.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "ops/op_utils.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(TileFusion, Tile);
void TileFusion::Init(const std::vector<int64_t> &dims) { this->set_dims(dims); }

void TileFusion::set_dims(const std::vector<int64_t> &dims) { (void)this->AddAttr(kDims, api::MakeValue(dims)); }

std::vector<int64_t> TileFusion::get_dims() const {
  auto value_ptr = GetAttr(kDims);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

namespace {
std::vector<int64_t> GetInferShape(const PrimitivePtr &prim, const std::vector<int64_t> &input_shape,
                                   const std::vector<int64_t> &multiples_v) {
  auto dims = GetValue<std::vector<int64_t>>(prim->GetAttr(kDims));
  if (dims.empty()) {
    for (size_t i = 0; i < multiples_v.size(); ++i) {
      dims.push_back(SizeToLong(i));
    }
  }
  int64_t len_sub = SizeToLong(multiples_v.size() - input_shape.size());
  if (len_sub < 0) {
    MS_EXCEPTION(ValueError)
      << "For '" << prim->name()
      << "', 'multiples' length cannot be smaller than 'input_x' dimension length, but got 'multiples' length:"
      << multiples_v.size() << ", 'input_x' dimension length: " << input_shape.size() << ".";
  }
  std::vector<int64_t> infer_shape = input_shape;
  for (int64_t i = 0; i < len_sub; i++) {
    (void)infer_shape.insert(infer_shape.begin(), 1);
  }
  for (size_t i = 0; i < dims.size(); i++) {
    if (infer_shape[dims[i]] == abstract::Shape::kShapeDimAny) {
      continue;
    }
    infer_shape[dims[i]] *= multiples_v[i];
  }
  return infer_shape;
}

abstract::ShapePtr TileFusionInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, kSize2, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto input_shape = shape_map[kShape];
  std::vector<int64_t> multiples_v;
  auto multiple_value = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(multiple_value);
  if (multiple_value->isa<tensor::Tensor>()) {
    multiples_v = CheckAndConvertUtils::CheckTensorIntValue("multiples", multiple_value, prim_name);
    if (IsDynamicRank(multiples_v)) {
      return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
    }
  } else {
    if (IsValueKnown(multiple_value)) {
      multiples_v = CheckAndConvertUtils::CheckTupleInt("input[multiples]", multiple_value, prim_name);
    } else {
      return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
    }
  }

  for (auto multiple : multiples_v) {
    if (multiple <= 0) {
      MS_LOG(EXCEPTION) << "For '" << prim_name << "', 'multiples' must be an positive integer, but got " << multiples_v
                        << ".";
    }
  }

  auto infer_shape = GetInferShape(primitive, input_shape, multiples_v);
  return std::make_shared<abstract::Shape>(infer_shape);
}

TypePtr TileFusionInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  (void)CheckAndConvertUtils::CheckInteger("infer", SizeToLong(input_args.size()), kEqual, kSize2, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_type = input_args[0]->BuildType();
  auto multiple_type = input_args[1]->BuildType();
  std::set<TypePtr> template_types = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("multiple_type", multiple_type, template_types, prim_name);
  return x_type;
}
}  // namespace

class MIND_API TileFusionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return TileFusionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return TileFusionInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(TileFusion, prim::kPrimTileFusion, TileFusionInfer, false);
}  // namespace ops
}  // namespace mindspore
