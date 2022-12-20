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

#include <map>
#include <set>
#include <string>

#include "ops/npu_get_float_status_v2.h"
#include "ops/op_utils.h"
#include "abstract/param_validator.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kFloatStatusNum = 8;
}
MIND_API_OPERATOR_IMPL(NPUGetFloatStatusV2, BaseOperator);
AbstractBasePtr NPUGetFloatStatusV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  if (input_args.size() != 0) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "' op, input num should be 0, bug gets "
                            << input_args.size();
  }
  ShapeVector output_shape{kFloatStatusNum};
  return abstract::MakeAbstract(std::make_shared<abstract::Shape>(output_shape), std::make_shared<TensorType>(kInt32));
}
REGISTER_PRIMITIVE_EVAL_IMPL(NPUGetFloatStatusV2, prim::kPrimNPUGetFloatStatusV2, NPUGetFloatStatusV2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
