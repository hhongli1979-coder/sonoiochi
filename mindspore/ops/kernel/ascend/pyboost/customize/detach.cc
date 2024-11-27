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

#include "kernel/ascend/pyboost/customize/detach.h"
#include "runtime/pipeline/pipeline.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

void DetachAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "Run detach ascend customize";
  auto new_tensor =
    std::make_shared<tensor::Tensor>(input_tensor->data_type(), input_tensor->shape(), input_tensor->data_ptr());
  new_tensor->set_need_pipeline_sync(true);
  new_tensor->set_device_address(input_tensor->device_address());
  new_tensor->set_sync_status(input_tensor->sync_status());
  new_tensor->set_auto_grad_meta_data(nullptr);
  op->set_outputs({new_tensor});
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
