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

#include "infer/ops_func_impl/rand_ext.h"
#include <set>
#include <vector>
#include <memory>
#include "infer/ops_func_impl/ones.h"
#include "mindspore/core/ops/ops_func_impl/op_func_impl.h"
#include "ops/base_operator.h"
#include "mindspore/ops/op_def/op_name.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "op_def/auto_generate/gen_ops_name.h"

namespace mindspore {
namespace ops {
TypePtr RandExtFuncImpl ::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  const auto &prim_name = primitive->name();
  auto dtype_type = input_args[dtype_idx_]->GetType();
  if (dtype_type->isa<TypeNone>()) {
    return prim_name == kNameRandInt ? kInt64 : kFloat32;
  }
  auto dtype_ptr = input_args[dtype_idx_]->GetValue();
  if (!dtype_ptr->isa<Int64Imm>()) {
    MS_EXCEPTION(TypeError) << "For '" << prim_name
                            << "', 'dtype' must be a TypeId, but got an invalid type: " << dtype_ptr->ToString()
                            << ".";
  }
  auto val = GetValue<int64_t>(dtype_ptr);
  auto infer_type = TypeIdToType(static_cast<TypeId>(val));
  if (prim_name != kNameRandInt) {
    CheckAndConvertUtils::CheckTypeValid("dtype", infer_type, {kFloat16, kFloat32, kFloat64, kBFloat16},
                                        primitive->name());
  }
  return std::make_shared<TensorType>(infer_type);
}
}  // namespace ops
}  // namespace mindspore
