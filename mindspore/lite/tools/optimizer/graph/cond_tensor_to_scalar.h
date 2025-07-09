#ifndef COND_TENSOR_TO_SCALAR_H
#define COND_TENSOR_TO_SCALAR_H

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

#include <string>
#include <vector>
#include <unordered_map>
#include <deque>
#include <set>
#include "tools/optimizer/common/gllo_utils.h"
#include "schema/inner/model_generated.h"
#include "include/backend/optimizer/pass.h"

namespace mindspore::opt {
class CondTensorToScalarPass : public Pass {
 public:
  CondTensorToScalarPass() : Pass("cond_tensor_to_scalar_pass") {}
  ~CondTensorToScalarPass() override = default;
  bool Run(const FuncGraphPtr &fg) override;

 private:
  const size_t kCNodePrimIndex = 0;
  const size_t kCNodeFirstInputIndex = 1;
  const size_t kCNodeSecondInputIndex = 2;

  const size_t kGetItemInputSize = 3;
  const size_t kPartialFirstInputSize = 2;

  const size_t kIfMinInputSize = 4;
  const size_t kIfThenIndex = 1;
  const size_t kIfElseIndex = 2;
  const size_t kIfCondIndex = 3;

  std::deque<FuncGraphPtr> to_process_q{};
};
}  // namespace mindspore::opt

#endif  // COND_TENSOR_TO_SCALAR_H
