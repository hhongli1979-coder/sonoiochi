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

#ifndef MINDSPORE_CORE_OPS_INIT_DATASET_QUEUE_H_
#define MINDSPORE_CORE_OPS_INIT_DATASET_QUEUE_H_
#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
constexpr auto kInitDataSetQueue = "InitDataSetQueue";
class MIND_API InitDataSetQueue : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(InitDataSetQueue);
  InitDataSetQueue() : BaseOperator(kInitDataSetQueue) { InitIOName({"x"}, {"y"}); }

  std::vector<std::vector<int64_t>> get_shapes() const;
  std::vector<TypePtr> get_types() const;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_INIT_DATASET_QUEUE_H_
