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
#include "frontend/operator/custom/runner_setter.h"
#include "frontend/operator/custom/utils.h"
#include "utils/log_adapter.h"
#include "ms_extension/common/utils.h"

namespace ms::graph {

bool RunnerHolder::operator==(const mindspore::Value &other) const {
  if (other.isa<RunnerHolder>()) {
    auto &other_prim = static_cast<const RunnerHolder &>(other);
    return this->runner_ == other_prim.runner_;
  } else {
    return false;
  }
}

RunnerSetter &RunnerSetter::GetInstance() {
  static RunnerSetter instance;
  return instance;
}

void RunnerSetter::SetRunner(const GraphRunnerPtr &runner) {
  MS_EXCEPTION_IF_NULL(prim_);
  auto output_num = runner->outputs().size();
  auto runner_value = std::make_shared<RunnerHolder>(runner);
  prim_->AddAttr(mindspore::ops::kCustomGraphRunner, runner_value);
  prim_->AddAttr(mindspore::ops::kCustomOutputNum, mindspore::MakeValue(output_num));
}
}  // namespace ms::graph