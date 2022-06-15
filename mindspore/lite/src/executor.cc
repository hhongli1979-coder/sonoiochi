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

#include "src/executor.h"
#include <queue>
#include <utility>
#include "include/errorcode.h"
#include "src/common/tensor_util.h"
#include "src/sub_graph_kernel.h"
#include "nnacl/base/cast_base.h"
#ifdef ENABLE_FP16
#include "src/runtime/kernel/arm/fp16/fp16_op_handler.h"
#endif

namespace mindspore::lite {
int Executor::Prepare(const std::vector<kernel::LiteKernel *> &kernels, const std::vector<Tensor *> &inputs,
                      const std::vector<Tensor *> &outputs, const lite::InnerContext *ctx) {
  ctx_ = ctx;
  for (auto kernel : kernels) {
    auto ret = IsolateSubGraphInputs(kernels, kernel, &isolate_input_map_);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Isolate inputs failed for subgraph: " << kernel->name();
      return RET_ERROR;
    }
  }
  return RET_OK;
}

void Executor::TransferGraphOutput() {
  for (auto tensor_map : *output_tensor_map_) {
    auto dst_tensor = tensor_map.second;
    auto src_tensor = tensor_map.first;
    dst_tensor->set_shape(src_tensor->shape());
    /* dst tensor free in FreeOutputTensor */
    if (src_tensor->data_type() == kNumberTypeFloat16) {
      dst_tensor->MallocData();
      Fp16ToFloat32(reinterpret_cast<uint16_t *>(src_tensor->MutableData()),
                    reinterpret_cast<float *>(dst_tensor->data()), dst_tensor->ElementsNum());
    } else {
      dst_tensor->set_data(src_tensor->data());
      src_tensor->set_data(nullptr);
    }
    src_tensor->DecRefCount();
  }
  return;
}

void Executor::FreeOutputTensor() {
  for (auto tensor_map : *output_tensor_map_) {
    auto src_tensor = tensor_map.first;
    auto dst_tensor = tensor_map.second;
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
                  const std::vector<kernel::LiteKernel *> &kernels, const KernelCallBack &before,
                  const KernelCallBack &after) {
  // init the max spin count.
  CHECK_NULL_RETURN(ctx_);
  auto thread_pool = ctx_->thread_pool();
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
      auto itr = isolate_input_map_.find(in_tensor);
      if (itr != isolate_input_map_.end() && itr->first->data_type() != itr->second->data_type()) {
        CastTensorInputData(itr->first, itr->second, true);
      }
    }

    int ret = kernel->Execute(before, after);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "run kernel failed, name: " << kernel->name();
      return ret;
    }
  }

  TransferGraphOutput();
  thread_pool->SetSpinCountMinValue();
  return RET_OK;
}

int Executor::Resize(const std::vector<mindspore::tensor::MSTensor *> &inputs,
                     const std::vector<std::vector<int>> &dims) {
  for (auto pair : isolate_input_map_) {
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

bool OfflineIsolated(const std::vector<kernel::LiteKernel *> &kernels, const kernel::LiteKernel &this_kernel,
                     const lite::Tensor &this_input_tensor) {
  if (this_input_tensor.IsGraphInput()) {
    return false;
  }
  for (auto &kernel : kernels) {
    if (kernel == &this_kernel) {
      continue;
    }
    if (std::any_of(kernel->out_tensors().begin(), kernel->out_tensors().end(),
                    [&this_input_tensor](lite::Tensor *tensor) { return tensor == &this_input_tensor; })) {
      return false;
    }
  }
  return true;
}

void ReplaceNodeInTensor(kernel::LiteKernel *kernel, Tensor *old_tensor, Tensor *new_tensor) {
  int ref_count = 0;
#ifndef DELEGATE_CLIP
  /* set op input for calculate */
  if (kernel->desc().arch == kernel::kDelegate) {
    ref_count++;
  } else {
#endif
    for (auto in_node : reinterpret_cast<kernel::SubGraphKernel *>(kernel)->in_nodes()) {
      for (size_t node_in_index = 0; node_in_index < in_node->in_tensors().size(); node_in_index++) {
        if (old_tensor == in_node->in_tensors()[node_in_index]) {
          in_node->set_in_tensor(new_tensor, node_in_index);
          ref_count++;
        }
      }
    }
#ifndef DELEGATE_CLIP
  }
#endif
  new_tensor->set_init_ref_count(ref_count);
}

int IsolateSubGraphInputs(const std::vector<kernel::LiteKernel *> &all_kernels, kernel::LiteKernel *kernel,
                          std::unordered_map<Tensor *, Tensor *> *isolated_inputs) {
  MS_ASSERT(kernel != nullptr && isolated_inputs != nullptr);
  size_t in_tensor_size = kernel->in_tensors().size();
  for (size_t i = 0; i < in_tensor_size; i++) {
    Tensor *old_tensor = kernel->in_tensors()[i];
#ifdef ENABLE_MINDRT
    if (OfflineIsolated(all_kernels, *kernel, *old_tensor)) {
      if (old_tensor->data_type() == kNumberTypeFloat16 || old_tensor->data_type() == kNumberTypeFloat32) {
        old_tensor->set_data_type(kernel->desc().data_type);
      }
#ifndef CONTROLFLOW_TENSORLIST_CLIP
      if (old_tensor->data_type() == kObjectTypeTensorType) {
        auto old_tensorlist = reinterpret_cast<TensorList *>(old_tensor);
        if (old_tensorlist->tensors_data_type() == kNumberTypeFloat16 ||
            old_tensorlist->tensors_data_type() == kNumberTypeFloat32) {
          old_tensorlist->set_tensors_data_type(kernel->desc().data_type);
        }
      }
#endif
      old_tensor->set_allocator(kernel->Context()->allocator);
      continue;
    }
#else
    if (old_tensor->data_type() == kernel->desc().data_type) {
      continue;
    }
#endif

    TypeId new_data_type = old_tensor->data_type();
    if (old_tensor->data_type() == kNumberTypeFloat16 || old_tensor->data_type() == kNumberTypeFloat32) {
      new_data_type = kernel->desc().data_type;
    }

    Tensor *new_tensor = new Tensor(new_data_type, old_tensor->shape(), old_tensor->format(), old_tensor->category());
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
    ReplaceNodeInTensor(kernel, old_tensor, new_tensor);
    /* set subgraph input for copy data */
    kernel->set_in_tensor(new_tensor, i);
  }
  return RET_OK;
}

int CastTensorInputData(Tensor *dst, Tensor *src, bool support_fp16) {
  dst->ReallocData();
  dst->ResetRefCount();
#if defined(ENABLE_ARM) && defined(ENABLE_FP16)
  if (dst->shape() != src->shape()) {
    MS_LOG(ERROR) << "dst tensor: " << dst->tensor_name() << " shape: " << dst->shape() << " vs "
                  << "src tensor: " << src->tensor_name() << " shape: " << src->shape();
    return RET_PARAM_INVALID;
  }
  auto dst_data = dst->MutableData(); /* using MutableData to sync GPU data */
  auto src_data = src->MutableData();
  auto src_nums_size = src->ElementsNum();
  auto dst_data_type = static_cast<int>(dst->data_type());
  auto src_data_type = static_cast<int>(src->data_type());
  if (dst_data_type == kNumberTypeFloat32 && src_data_type == kNumberTypeFloat16) {
    Float16ToFloat32_fp16_handler(src_data, dst_data, src_nums_size, support_fp16);
  } else if (dst_data_type == kNumberTypeFloat16 && src_data_type == kNumberTypeFloat32) {
    Float32ToFloat16_fp16_handler(src_data, dst_data, src_nums_size, support_fp16);
  } else {
    MS_LOG(ERROR) << "not support dst_data_type: " << dst_data_type << " src_data_type: " << src_data_type;
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
#endif
  return RET_ERROR;
}

}  // namespace mindspore::lite
