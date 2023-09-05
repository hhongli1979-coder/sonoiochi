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

#include "ops/shape_packet.h"

#include <vector>
#include <string>
#include <unordered_set>
#include <algorithm>
#include <memory>
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/hash_set.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/framework_ops.h"

namespace mindspore {
namespace ops {
void ShapePacket::set_symbol_engine(const SymbolEnginePtr &engine) {
  auto prim_ref = api::ToRef<mindspore::Primitive>(impl_);
  if (prim_ref.HasAttr(kAttrSymbolEngine)) {
    prim_ref.EraseAttr(kAttrSymbolEngine);
  }
  prim_ref.AddAttr(kAttrSymbolEngine, engine);
}

SymbolEnginePtr ShapePacket::get_symbol_engine() const {
  auto prim_ref = api::ToRef<mindspore::Primitive>(impl_);
  if (!prim_ref.HasAttr(kAttrSymbolEngine)) {
    return nullptr;
  }
  auto attr = prim_ref.GetAttr(kAttrSymbolEngine);
  MS_EXCEPTION_IF_NULL(attr);
  return attr->cast<SymbolEnginePtr>();
}

FuncGraphPtr ShapePacket::get_func_graph() const {
  auto attr = api::ToRef<mindspore::Primitive>(impl_).GetAttr(kAttrFuncGraph);
  MS_EXCEPTION_IF_NULL(attr);
  return attr->cast<FuncGraphPtr>();
}

class MIND_API ShapePacketInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    auto fg = GetValue<FuncGraphPtr>(primitive->GetAttr(kAttrFuncGraph));
    auto output = fg->output();
    auto shape_mng = GetValue<SymbolEnginePtr>(primitive->GetAttr(kAttrSymbolEngine));
    if (!shape_mng->Propagate(input_args)) {
      return nullptr;
    }
    auto out_shapes = shape_mng->QueryShape(output);
    if (out_shapes.size() == 1) {
      return std::make_shared<abstract::Shape>(out_shapes[0]);
    }

    abstract::BaseShapePtrList shape_list;
    shape_list.reserve(out_shapes.size());
    (void)std::transform(out_shapes.cbegin(), out_shapes.cend(), std::back_insert_iterator(shape_list),
                         [](const ShapeVector &s) { return std::make_shared<abstract::Shape>(s); });
    return std::make_shared<abstract::TupleShape>(shape_list);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    auto fg = GetValue<FuncGraphPtr>(primitive->GetAttr(kAttrFuncGraph));
    auto output = fg->output();
    auto out_abs = output->abstract();
    if (out_abs == nullptr) {
      return nullptr;
    }
    return out_abs->BuildType();
  }

  // need do in call value depend arg indices.
  // std::set<int64_t> GetValueDependArgIndices() const override {
  //   auto value = primitive->GetAttr(kAttrDependIndices);
  //   if (value == nullptr) {
  //     return {};
  //   }
  //   return GetValue<std::set<int64_t>>(value);
  // }
};
MIND_API_OPERATOR_IMPL(ShapePacket, BaseOperator);
REGISTER_PRIMITIVE_OP_INFER_IMPL(ShapePacket, prim::kPrimShapePacket, ShapePacketInfer, false);
}  // namespace ops
}  // namespace mindspore
