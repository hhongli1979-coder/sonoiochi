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
#include "pipeline/pynative/dynamic_shape.h"
#include <utility>
#include <algorithm>
#include "pipeline/pynative/pynative_utils.h"
#include "include/common/utils/convert_utils_py.h"

namespace mindspore {
namespace pynative {
const char kSensInfo[] = "SensInfo";

bool DynamicShape::IsTopCellDynamic(const InputArgsInfoPtr &input_args_info) {
  MS_EXCEPTION_IF_NULL(input_args_info);

  const auto &cell_self_id = input_args_info->obj_id;
  const auto grad_executor = PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor();
  size_t grad_order = grad_executor->grad_order();
  std::vector<TopCellInfoPtr> match_top_cell_list;
  std::copy_if(grad_executor->top_cell_list().begin(), grad_executor->top_cell_list().end(),
               std::back_inserter(match_top_cell_list), [&cell_self_id, grad_order](const TopCellInfoPtr &elem) {
                 return elem->cell_self_info() != nullptr && elem->cell_self_info()->cell_self_id == cell_self_id &&
                        grad_order == elem->grad_order();
               });
  for (const auto &it : match_top_cell_list) {
    if (input_args_info->input_arg_type_vec.size() != it->cell_self_info()->args_type.size()) {
      continue;
    }

    bool is_type_all_same = true;
    for (size_t i = 0; i < input_args_info->input_arg_type_vec.size(); i++) {
      if (!common::IsEqual(input_args_info->input_arg_type_vec[i], it->cell_self_info()->args_type[i])) {
        is_type_all_same = false;
        break;
      }
    }

    if (!is_type_all_same) {
      continue;
    }

    if (it->cell_self_info()->args_shape != input_args_info->input_arg_shape_vec) {
      return true;
    }
  }
  return false;
}
}  // namespace pynative
}  // namespace mindspore
