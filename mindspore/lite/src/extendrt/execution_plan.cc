/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <vector>

#include "extendrt/execution_plan.h"

#include "litert/lite_kernel.h"
#include "litert/kernel_exec_util.h"
#include "executor/sub_graph_kernel.h"

namespace mindspore::lite {
void ExecutionPlan::SyncTensorInfoBetweenLinkInfo(const std::vector<InferTensor *> &src_tensors) {
  for (auto &src_tensor : src_tensors) {
    auto iter = link_info_.find(src_tensor);
    if (iter == link_info_.end()) {
      continue;
    }
    auto dst_tensor = iter->second;
    dst_tensor->set_format(src_tensor->format());
    dst_tensor->set_data_type(src_tensor->data_type());
    dst_tensor->set_shape(src_tensor->shape());
  }
}

Status ExecutionPlan::InferShape() {
  Status infer_ret = kSuccess;
  SyncTensorInfoBetweenLinkInfo(inputs_);
  for (auto kernel : kernels_) {
    auto ret = kernel->InferShape();
    if (ret == RET_INFER_INVALID) {
      infer_ret = kLiteInferInvalid;
    }
    if (ret != RET_OK && ret != RET_INFER_INVALID) {
      return kLiteError;
    }
    SyncTensorInfoBetweenLinkInfo(kernel->out_tensors());
  }
  return infer_ret;
}

ExecutionPlan::~ExecutionPlan() {
  delete input_isolate_map_;
  delete output_isolate_map_;

  for (auto tensor : inputs_) {
    delete tensor;
  }
  for (auto tensor : outputs_) {
    delete tensor;
  }
}

std::vector<InferKernel *> ExecutionPlan::ToKernelList() { return kernels_; }

bool ExecutionPlan::PrepareKernels() {
  for (auto kernel : kernels_) {
    if (kernel == nullptr) {
      MS_LOG(ERROR) << "ExecutionPlan::PrepareKernels get nullptr execution flow.";
      return false;
    }
    auto subgraph_kernel = dynamic_cast<kernel::SubGraphKernel *>(kernel);
    for (auto &node : subgraph_kernel->nodes()) {
      auto ret = node->Prepare();
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "ExecutionPlan::PrepareKernels node: " << node->name()
                      << " prepare failed, type: " << node->type();
        return false;
      }
    }
    auto ret = subgraph_kernel->Prepare();
    if (ret != lite::RET_OK) {
      MS_LOG(ERROR) << "ExecutionPlan::PrepareKernels prepare subgraph failed.";
      return false;
    }
    if (!MallocTensorData(subgraph_kernel)) {
      MS_LOG(ERROR) << "ExecutionPlan::PrepareKernels malloc memory for kernel: " << subgraph_kernel->name()
                    << " failed.";
      return false;
    }
  }
  return true;
}

bool ExecutionPlan::MallocTensorData(InferKernel *subgraph_kernel) {
  auto subgraph = dynamic_cast<kernel::SubGraphKernel *>(subgraph_kernel);
  if (subgraph == nullptr) {
    MS_LOG(ERROR) << "kernel is not sub graph kernel";
    return false;
  }
  auto kernel_list = subgraph->nodes();
  for (auto kernel_ : kernel_list) {
    for (auto tensor : kernel_->in_tensors()) {
      if (tensor->category() == lite::VAR) {
        auto ref_count = tensor->init_ref_count();
        tensor->set_init_ref_count(ref_count + 1);
      }
    }
  }
  return true;
}
}  // namespace mindspore::lite
