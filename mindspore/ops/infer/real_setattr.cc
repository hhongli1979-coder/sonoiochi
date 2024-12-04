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
#include "infer/real_setattr.h"
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/helper.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
class RealSetattrInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return input_args[kTargetValueIndex]->BuildShape();
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return input_args[kTargetValueIndex]->BuildType();
  }

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override{
    MS_EXCEPTION_IF_NULL(primitive);
    auto target_abstract = input_args[kTargetValueIndex];
    if (target_abstract->isa<abstract::AbstractSequence>()) {
      const std::string &sequence_type = target_abstract->isa<abstract::AbstractList>() ? "list" : "tuple";
      primitive->set_attr("sequence_type", MakeValue(sequence_type));
    }
    if (GetPrimitiveFlag(primitive, "force_broaden")) {
      return AbstractBroaden(target_abstract);
    }
    return target_abstract->Clone();
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(RealSetattr, prim::kPrimRealSetattr, RealSetattrInfer, false);
}  // namespace ops
}  // namespace mindspore
