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

#include "ops/cast.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
class MIND_API CastInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    const std::string op_name = primitive->name();
    // GPU has 2 inputs while tbe has 1 only. Skip CheckArgsSize.
    auto input_x = abstract::CheckArg<abstract::AbstractTensor>(op_name, input_args, 0);
    MS_EXCEPTION_IF_NULL(input_x);
    return input_x->shape();
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    const std::string op_name = primitive->name();
    auto attr = primitive->GetAttr("dst_type");
    if (attr == nullptr) {
      auto type_abs = abstract::CheckArg<abstract::AbstractType>(op_name, input_args, 1);
      attr = type_abs->BuildValue();
      MS_EXCEPTION_IF_NULL(attr);
      primitive->set_attr("dst_type", attr);
    }
    return attr->cast<TypePtr>();
  }
};

MIND_API_OPERATOR_IMPL(Cast, BaseOperator);
REGISTER_PRIMITIVE_OP_INFER_IMPL(Cast, prim::kPrimCast, CastInfer, false);
}  // namespace ops
}  // namespace mindspore
