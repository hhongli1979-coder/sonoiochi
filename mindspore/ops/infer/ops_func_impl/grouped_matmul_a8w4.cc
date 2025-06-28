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
#include "infer/ops_func_impl/grouped_matmul_a8w4.h"

#include <vector>
#include <algorithm>

#include "ops/ops_func_impl/op_func_impl.h"
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/helper.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
TypeIdList GroupedMatmulA8W4FuncImpl::InferType(const PrimitivePtr &primitive,
                                                const InferInfoPtrList &input_infos) const {
  const auto &x_tensors = input_infos[idxes_.x]->GetSequenceElements();
  const auto &w_tensors = input_infos[idxes_.weight]->GetSequenceElements();
  TypeId x_type = x_tensors[0]->GetType();
  TypeId w_type = w_tensors[0]->GetType();
  TypeIdList output_types;
  if (x_type == kNumberTypeInt8 && w_type == kNumberTypeInt4) {
    constexpr size_t kOutDtypeIndex = 16;
    TypeId output_type = kNumberTypeBFloat16;
    if (!input_infos[kOutDtypeIndex]->IsNone()) {
      auto dtype_ptr = input_infos[kOutDtypeIndex]->GetScalarValueWithCheck<int64_t>();
      output_type = static_cast<TypeId>(dtype_ptr);
      static std::set<TypeId> valid_dtype_set = {kNumberTypeFloat16, kNumberTypeBFloat16};
      MS_CHECK_VALUE(valid_dtype_set.find(output_type) != valid_dtype_set.end(),
                     "When the x type is int8 and weight type is int4, the `output_type` must be in [ms.float16, "
                     "ms.bfloat16], but got " +
                       TypeIdToString(output_type));
    }
    std::transform(x_tensors.begin(), x_tensors.end(), std::back_inserter(output_types),
                   [output_type](const InferInfoPtr &info) { return output_type; });
  } else {
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << "', the input x should be int8 and weight should be int4, but got x type: "
                      << TypeIdToType(x_type)->ToString() << ", weight type: " << TypeIdToType(w_type)->ToString();
  }
  return output_types;
}
}  // namespace ops
}  // namespace mindspore
