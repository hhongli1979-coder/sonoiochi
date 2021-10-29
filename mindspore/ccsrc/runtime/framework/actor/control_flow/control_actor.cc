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

#include <utility>
#include "runtime/framework/actor/control_flow/control_actor.h"

namespace mindspore {
namespace runtime {
void ControlActor::Init() {
  output_data_by_output_index_.resize(formal_parameters_.size());
  for (auto &data_arrow : output_data_arrows_) {
    MS_EXCEPTION_IF_NULL(data_arrow);
    if (IntToSize(data_arrow->from_output_index_) >= formal_parameters_.size()) {
      MS_LOG(EXCEPTION) << "The output index is out of range: " << GetAID();
    }

    auto data = std::make_unique<OpData<DeviceTensor>>(data_arrow->to_op_id_, nullptr, data_arrow->to_input_index_);
    (void)output_data_by_output_index_[data_arrow->from_output_index_].emplace_back(data.get());
    (void)output_data_.emplace_back(std::move(data));
  }
}

size_t ControlActor::FetchNodePosition(const KernelWithIndex &node) const {
  const auto &iter = find(formal_parameters_.begin(), formal_parameters_.end(), node);
  if (iter == formal_parameters_.end()) {
    MS_EXCEPTION_IF_NULL(node.first);
    MS_LOG(EXCEPTION) << "Invalid formal parameter:" << node.first->DebugString() << " for actor:" << GetAID();
  }
  return iter - formal_parameters_.begin();
}

void ControlActor::CollectRealParameter(std::vector<KernelWithIndex> real_parameters, size_t position,
                                        OpContext<DeviceTensor> *const context) {
  MS_EXCEPTION_IF_NULL(context);

  auto &sequential_num = context->sequential_num_;
  input_real_parameters_[sequential_num][position] = real_parameters;
  if (CheckRunningCondition(context)) {
    FetchInputRealParameter(context);
    EraseInput(context);
    SendOutput(context);
  }
}
}  // namespace runtime
}  // namespace mindspore
