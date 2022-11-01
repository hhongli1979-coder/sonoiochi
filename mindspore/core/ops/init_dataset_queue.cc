/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "ops/init_dataset_queue.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {

MIND_API_OPERATOR_IMPL(InitDataSetQueue, BaseOperator);

std::vector<std::vector<int64_t>> InitDataSetQueue::get_shapes() const {
  auto value_ptr = this->GetAttr("shapes");
  return GetValue<std::vector<std::vector<int64_t>>>(value_ptr);
}

std::vector<TypePtr> InitDataSetQueue::get_types() const {
  auto res = std::dynamic_pointer_cast<PrimitiveC>(impl_);
  MS_EXCEPTION_IF_NULL(res);
  return GetValue<std::vector<TypePtr>>(res->GetAttr(kTypes));
}

REGISTER_PRIMITIVE_C(kInitDataSetQueue, InitDataSetQueue);
}  // namespace ops
}  // namespace mindspore
