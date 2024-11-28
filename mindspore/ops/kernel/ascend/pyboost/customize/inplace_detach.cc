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

#include "kernel/ascend/pyboost/customize/inplace_detach.h"
#include "runtime/pipeline/pipeline.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

void InplaceDetachAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "Run detach inplace ascend customize";
  if (input_tensor->storage_info() != nullptr) {
    MS_LOG(EXCEPTION) << "Cannot detach view inplace";
  }
  runtime::Pipeline::Get().WaitBprop();
  input_tensor->set_need_pipeline_sync(true);
  input_tensor->set_auto_grad_meta_data(nullptr);
  op->set_outputs({input_tensor});
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
