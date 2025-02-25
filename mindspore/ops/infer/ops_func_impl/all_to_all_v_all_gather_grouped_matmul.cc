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

#include "infer/ops_func_impl/all_to_all_v_all_gather_grouped_matmul.h"

#include <vector>

#include "include/common/utils/utils.h"
#include "ops/ops_func_impl/op_func_impl.h"
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/helper.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {

int32_t AllToAllVAllGatherGroupedMatmulFuncImpl::PrivateCheckValidation(const PrimitivePtr &primitive,
                                                                        const InferInfoPtrList &input_infos,
                                                                        int64_t group_type) const {
  if (group_type == -1) {
    return OP_CHECK_SUCCESS;
  }

  // check the value of group_list
  ShapeVector x_shape;
  if (input_infos[idxes_.x]->IsSequence()) {
    x_shape = input_infos[idxes_.x]->GetSequenceElements().at(kIndex0)->GetShape();
  } else {
    x_shape = input_infos[idxes_.x]->GetShape();
  }

  const auto &group_list_info = input_infos[idxes_.group_list];

  auto group_list_opt = group_list_info->GetArrayValue<int64_t>();
  // TODO(jiaorui): dynamic shape?
  if (MS_UNLIKELY(IsDynamic(x_shape) || !group_list_opt.has_value() || group_list_opt.value().HasUnknownValue())) {
    return OP_CHECK_RETRY;
  }

  auto expect_sum = group_type == 0 ? x_shape.front() : x_shape.back();
  const auto &group_list = group_list_opt.value().ToVector();
  for (size_t i = 0; i < group_list.size(); ++i) {
    if (i == kIndex0) {
      MS_CHECK_VALUE(group_list[i] >= 0, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                           "first element of group_list", group_list[i], kGreaterEqual, 0, primitive));
    } else {
      if (MS_UNLIKELY(group_list[i] < group_list[i - 1])) {
        MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                                 << "', the group_list must be an incrementing sequence, but got " << group_list;
      }
    }
  }
  MS_CHECK_VALUE(group_list.back() == expect_sum,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("group_list's last element ", group_list.back(), kEqual,
                                                             expect_sum, primitive));

  return OP_CHECK_SUCCESS;
}

ShapeArray AllToAllVAllGatherGroupedMatmulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                               const InferInfoPtrList &input_infos) const {
  // TODO(jiaorui): infer shape
  //   infer_alltoallv_allgather(primitive, input_infos);
  return GroupedMatmulFuncImpl::InferShape(primitive, input_infos);
}

bool AllToAllVAllGatherGroupedMatmulFuncImpl::GetTransposeValue(const InferInfoPtrList &input_infos,
                                                                size_t transpose_index) const {
  return false;
}

}  // namespace ops
}  // namespace mindspore
