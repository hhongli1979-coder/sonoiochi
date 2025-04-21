/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/bf16_to_fp32.h"
#include <set>
#include <unordered_set>
#include <algorithm>
#include <memory>
#include "abstract/dshape.h"
#include "mindapi/base/types.h"
#include "mindspore/ops/op_def/op_name.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_f.h"

namespace mindspore {
namespace ops {
ShapeArray Bf16ToFp32FuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto input_shape = input_infos[kIndex0]->GetShape();
  return {input_shape};
}

std::vector<TypeId> Bf16ToFp32FuncImpl::InferType(const PrimitivePtr &primitive,
                                                  const InferInfoPtrList &input_infos) const {
  MS_LOG(WARNING) << "liuzihan debug bf16 to fp32 infer type";
  auto input_type = input_infos[kIndex0]->GetType();
  if (input_type != kNumberTypeBFloat16) {
    MS_LOG(EXCEPTION) << "For primitive '" << primitive->name() << "', the input type must be bfloat16, but got " << TypeIdToString(input_type);
  }
  return {kNumberTypeFloat32};
}
}  // namespace ops
}  // namespace mindspore
