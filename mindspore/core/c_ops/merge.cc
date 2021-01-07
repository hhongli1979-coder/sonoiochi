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

#include <map>
#include <string>
#include <vector>
#include <memory>

#include "c_ops/merge.h"
#include "c_ops/op_utils.h"

namespace mindspore {

AbstractBasePtr MergeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto Merge_prim = primitive->cast<PrimMergePtr>();
  MS_EXCEPTION_IF_NULL(Merge_prim);
  auto op_name = Merge_prim->name();
  auto inputs = GetValue<std::vector<TypePtr>>(input_args[0]->BuildValue());
  std::map<std::string, TypePtr> args;
  int64_t size = inputs.size();
  for (int64_t i = 0; i != size; i++) {
    args.insert({"input" + std::to_string(i), inputs[i]});
  }
  CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args, {TypeIdToType(kNumberTypeBool)}, op_name);
  auto in_shape = CheckAndConvertUtils::ConvertShapePtrToShape("input_shape", input_args[0]->BuildShape(), op_name);
  std::vector<int64_t> in_shape0 = {in_shape[0]};
  std::vector<int64_t> in_shape1 = {1};

  auto output1 = std::make_shared<abstract::AbstractTensor>(inputs[0], in_shape0);
  auto output2 = std::make_shared<abstract::AbstractTensor>(TypeIdToType(kNumberTypeInt32), in_shape1);
  AbstractBasePtrList output = {output1, output2};
  return std::make_shared<abstract::AbstractTuple>(output);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Merge, prim::kPrimMerge, MergeInfer);
REGISTER_PRIMITIVE_C(kNameMerge, Merge);
}  // namespace mindspore
