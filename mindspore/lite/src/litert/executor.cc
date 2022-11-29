/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/litert/executor.h"
#include <queue>
#include <utility>
#include "include/errorcode.h"
#include "src/common/tensor_util.h"
#include "src/litert/sub_graph_kernel.h"
#include "src/litert/kernel_exec_util.h"
#ifdef ENABLE_FP16
#include "src/litert/kernel/cpu/fp16/fp16_op_handler.h"
#include "nnacl/base/cast_base.h"
#endif

namespace mindspore::lite {
int Executor::Prepare(const std::vector<kernel::KernelExec *> &kernels, const std::vector<Tensor *> &inputs,
                      const std::vector<Tensor *> &outputs, lite::InnerContext *ctx) {
  ctx_ = ctx;
  for (auto kernel : kernels) {
    auto ret = IsolateSubGraphInputs(kernels, kernel, isolate_input_map_, ctx);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Isolate inputs failed for subgraph: " << kernel->name();
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int Executor::TransferGraphOutput() {
  for (auto tensor_map : *isolate_output_map_) {
    auto dst_tensor = tensor_map.second;
    auto src_tensor = tensor_map.first;
    if (dst_tensor->data_type() == kNumberTypeGLUInt && src_tensor->data_type() == kNumberTypeGLUInt) {
      continue;
    }
    dst_tensor->set_shape(src_tensor->shape());
    /* dst tensor free in FreeOutputTensor */
#ifdef ENABLE_FP16
    if (src_tensor->data_type() == kNumberTypeFloat16) {
      auto ret = dst_tensor->MallocData();
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "MallocData failed";
        return ret;
      }
      Fp16ToFloat32(reinterpret_cast<float16_t *>(src_tensor->MutableData()),
                    reinterpret_cast<float *>(dst_tensor->data()), dst_tensor->ElementsNum());
    } else {
#endif
      if (dst_tensor->allocator() != src_tensor->allocator()) {
        dst_tensor->set_allocator(src_tensor->allocator());
      }
      if (src_tensor->allocator() != nullptr) {
        dst_tensor->set_data(src_tensor->data());
        dst_tensor->set_own_data(src_tensor->own_data());
      } else {
        dst_tensor->set_data(src_tensor->data());
        src_tensor->set_data(nullptr);
      }
#ifdef ENABLE_FP16
    }
#endif
    src_tensor->DecRefCount();
  }
  return RET_OK;
}

void Executor::FreeOutputTensor() {
  for (auto tensor_map : *isolate_output_map_) {
    auto src_tensor = tensor_map.first;
    auto dst_tensor = tensor_map.second;
    if (dst_tensor->data_type() == kNumberTypeGLUInt && src_tensor->data_type() == kNumberTypeGLUInt) {
      continue;
    }
    if (dst_tensor->allocator() != nullptr) {
      dst_tensor->FreeData();
    } else {
      if (dst_tensor->data_type() == src_tensor->data_type()) {
        /* user set graph-output-tensor from outside */
        src_tensor->set_data(dst_tensor->data());
        src_tensor->set_own_data(false);
        src_tensor->set_allocator(nullptr);
      }
    }
  }
  return;
}

int Executor::Run(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                  const std::vector<kernel::KernelExec *> &kernels, const KernelCallBack &before,
                  const KernelCallBack &after) {
  // init the max spin count.
  CHECK_NULL_RETURN(ctx_);
  auto thread_pool = ctx_->thread_pool_;
  CHECK_NULL_RETURN(thread_pool);
  thread_pool->SetSpinCountMaxValue();

  // clear ref_count
  for (auto *kernel : kernels) {
    for (auto *tensor : kernel->in_tensors()) {
      tensor->set_ref_count(0);
    }
  }
  FreeOutputTensor();

  for (auto kernel : kernels) {
    // cast input tensor data.
    for (auto in_tensor : kernel->in_tensors()) {
      auto itr = isolate_input_map_->find(in_tensor);
      if (itr != isolate_input_map_->end() && itr->first->data_type() != itr->second->data_type()) {
        CastCommonTensorData(itr->first, itr->second, true);
      }
    }
    int ret = kernel->Execute(before, after);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "run kernel failed, name: " << kernel->name();
      return ret;
    }
  }

  auto ret = TransferGraphOutput();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TransferGraphOutput failed";
    return ret;
  }

  thread_pool->SetSpinCountMinValue();
  return RET_OK;
}

int Executor::Resize(const std::vector<mindspore::lite::Tensor *> &inputs, const std::vector<std::vector<int>> &dims) {
  for (auto pair : *isolate_input_map_) {
    auto dst_tensor = pair.first;
    auto src_tensor = pair.second;
    for (size_t i = 0; i < inputs.size(); i++) {
      if (src_tensor == inputs.at(i)) {
        dst_tensor->FreeData();
        dst_tensor->set_shape(dims.at(i));
      }
    }
  }
  return RET_OK;
}

bool OfflineIsolated(const std::vector<kernel::KernelExec *> &kernels, const kernel::KernelExec &this_kernel,
                     const lite::Tensor &this_input_tensor) {
  if (this_input_tensor.IsGraphInput()) {
    return false;
  }
  for (auto &kernel : kernels) {
    if (kernel == &this_kernel) {
      continue;
    }
    if (std::any_of(kernel->out_tensors().begin(), kernel->out_tensors().end(),
                    [&this_input_tensor](const lite::Tensor *tensor) { return tensor == &this_input_tensor; })) {
      return false;
    }
  }
  return true;
}

TypeId GetSubgraphInTensorDataType(const kernel::KernelExec *kernel, const lite::Tensor *tensor) {
#ifdef ENABLE_LITE_ACL
  if (kernel->subgraph_type() == kernel::kCustomSubGraph) {
    return tensor->data_type();
  }
#endif
  if (kernel->subgraph_type() != kernel::kGpuFp16SubGraph || tensor->IsGraphInput() || tensor->IsGraphOutput()) {
    if (tensor->data_type() == kNumberTypeFloat16 || tensor->data_type() == kNumberTypeFloat32) {
      return kernel->desc().data_type;
    }
  }
  return tensor->data_type();
}

int IsolateSubGraphInputs(const std::vector<kernel::KernelExec *> &all_kernels, kernel::KernelExec *kernel,
                          std::unordered_map<Tensor *, Tensor *> *isolated_inputs, lite::InnerContext *ctx) {
  MS_CHECK_TRUE_MSG(kernel != nullptr, RET_NULL_PTR, "input param kernel is nullptr");
  MS_CHECK_TRUE_MSG(isolated_inputs != nullptr, RET_NULL_PTR, "input param isolated_inputs is nullptr");
  MS_CHECK_TRUE_MSG(ctx != nullptr, RET_NULL_PTR, "input param ctx is nullptr");
  size_t in_tensor_size = kernel->in_tensors().size();
  for (size_t i = 0; i < in_tensor_size; i++) {
    Tensor *old_tensor = kernel->in_tensors()[i];

    if (OfflineIsolated(all_kernels, *kernel, *old_tensor)) {
      if (old_tensor->data_type() == kNumberTypeFloat16 || old_tensor->data_type() == kNumberTypeFloat32) {
        old_tensor->set_data_type(kernel->desc().data_type);
      }
      SetTensorListTensorDataType(kernel->desc().data_type, old_tensor);
      old_tensor->set_allocator(kernel->Context()->allocator);
      continue;
    }

    TypeId new_data_type = GetSubgraphInTensorDataType(kernel, old_tensor);
    Tensor *new_tensor =
      new (std::nothrow) Tensor(new_data_type, old_tensor->shape(), old_tensor->format(), old_tensor->category());
    if (new_tensor == nullptr) {
      MS_LOG(ERROR) << "new Tensor failed.";
      return RET_NULL_PTR;
    }
    new_tensor->set_allocator(old_tensor->allocator());
    if (new_tensor->allocator() == nullptr && kernel->Context() != nullptr &&
        kernel->desc().arch != kernel::kDelegate) {
      new_tensor->set_allocator(kernel->Context()->allocator);
    }

    new_tensor->set_tensor_name(kernel->name() + "_duplicate_" + old_tensor->tensor_name());
    for (LiteQuantParam quant : old_tensor->quant_params()) {
      new_tensor->AddQuantParam(quant);
    }
    isolated_inputs->insert(std::make_pair(new_tensor, old_tensor));
    auto ret = kernel::KernelExecUtil::ReplaceSubGraphNodesInTensor(kernel, old_tensor, new_tensor);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "ReplaceSubGraphNodesInTensor failed.";
      return ret;
    }

    // for case that subgraph input is subgraph output, replace old_tensor with new_tensor
    ctx->ReplaceLinkInfoSenderWithNewOne(new_tensor, old_tensor);

    // keep new link info for isolate input data case.
    ctx->SetLinkInfo(old_tensor, new_tensor);

    /* set subgraph input for copy data */
    kernel->set_in_tensor(new_tensor, i);
  }

  for (auto &item : *isolated_inputs) {
    ctx->ReplaceLinkInfoReceiverWithNewOne(item.first, item.second);
  }

  return RET_OK;
}
}  // namespace mindspore::lite
