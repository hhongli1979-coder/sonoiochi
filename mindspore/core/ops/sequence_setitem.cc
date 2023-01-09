/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "ops/real_tuple_setitem.h"
#include "ops/real_list_setitem.h"

#include <string>
#include <vector>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "include/common/utils/utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
AbstractBasePtr SequenceSetItemInferInner(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  constexpr size_t input_num = 3;
  constexpr size_t sequence_index = 0;
  constexpr size_t value_index = 1;
  constexpr size_t idx_index = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);
  for (auto arg : input_args) {
    MS_EXCEPTION_IF_NULL(arg);
  }
  auto seq_abs = dyn_cast<abstract::AbstractSequence>(input_args[sequence_index]);
  MS_EXCEPTION_IF_NULL(seq_abs);
  auto value_abs = input_args[value_index];
  auto idx_abs = input_args[idx_index];

  // all of elements is known
  if (!seq_abs->dynamic_len() && !value_abs->BuildValue() && idx_abs->BuildValue() != kAnyValue) {
    int len = seq_abs->elements().size();
    abstract::AbstractBasePtrList abs{};
    abs.push_back(std::make_shared<abstract::AbstractScalar>(len));
    auto ret = std::make_shared<abstract::AbstractTuple>(abs);
    return ret;    
  }

  if (!seq_abs->dynamic_len()) {
    seq_abs = seq_abs->Clone()->cast<abstract::AbstractSequencePtr>();
    seq_abs->CheckAndConvertToDynamicLenSequence();
  }
  auto seq_element = seq_abs->dynamic_len_element_abs();
  auto ret = (seq_abs == input_args[sequence_index]) ? seq_abs->Clone()->cast<abstract::AbstractSequencePtr>()
                                                          : seq_abs;
  // if (seq_element == nullptr) {
  //   ret->set_dynamic_len_element_abs(value_element);
  //   return ret;
  // }
  // const auto precondition_log = "For " + prim_name;
  // const auto standard_abs_description = "element within origin sequence";
  // const auto differ_abs_description = "element within value sequence";
  // CheckAndConvertUtils::CheckAbstractTypeAndShapeSame(std::vector<AbstractBasePtr>{seq_element, value_element},
  //                                                     precondition_log, standard_abs_description,
  //                                                     differ_abs_description);
  return ret;
}
}  // namespace

class SequenceSetItemInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return SequenceSetItemInferInner(primitive, input_args)->BuildShape();
  }

  TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const override {
    return SequenceSetItemInferInner(prim, input_args)->BuildType();
  }

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return SequenceSetItemInferInner(primitive, input_args);
  }
};
MIND_API_OPERATOR_IMPL(RealTupleSetItem, BaseOperator);
MIND_API_OPERATOR_IMPL(RealListSetItem, BaseOperator);
REGISTER_PRIMITIVE_OP_INFER_IMPL(RealTupleSetItem, prim::kPrimRealTupleSetItem, SequenceSetItemInfer,
                                 false);
}  // namespace ops
}  // namespace mindspore
