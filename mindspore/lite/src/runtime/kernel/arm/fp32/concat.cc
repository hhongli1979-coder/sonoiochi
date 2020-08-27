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

#include "src/runtime/kernel/arm/fp32/concat.h"
#include <vector>
#include "nnacl/fp32/concat.h"
#include "src/kernel_registry.h"
#include "schema/model_generated.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Concat;

namespace mindspore::kernel {
int ConcatCPUKernel::Init() {
  auto ret = ConcatBaseCPUKernel::Init();
  if (ret != RET_OK) {
    return ret;
  }
  if (!InferShapeDone()) {
    return RET_OK;
  }

  return ReSize();
}

int ConcatCPUKernel::ReSize() {
  auto ret = ConcatBaseCPUKernel::ReSize();
  if (ret != RET_OK) {
    return ret;
  }
  FreeConstTensor();
  return InitConstTensor();
}

int ConcatCPUKernel::InitConstTensor() {
  const_tensors_.clear();
  for (const auto &tensor : in_tensors_) {
    if (tensor->TensorType() == schema::NodeType_ValueNode && tensor->Data() != nullptr) {
      auto buffer = reinterpret_cast<float *>(malloc(tensor->Size()));
      if (buffer == nullptr) {
        MS_LOG(ERROR) << "malloc memory failed";
        FreeConstTensor();
        return RET_ERROR;
      }
      memcpy(buffer, tensor->Data(), tensor->Size());
      const_tensors_.emplace_back(buffer);
    }
  }
  return RET_OK;
}

void ConcatCPUKernel::FreeConstTensor() {
  for (auto buffer : const_tensors_) {
    if (buffer!= nullptr) {
      free(buffer);
      buffer = nullptr;
    }
  }
  const_tensors_.clear();
}

int ConcatCPUKernel::Run() {
  auto prepare_ret = Prepare();
  if (prepare_ret != RET_OK) {
    MS_LOG(ERROR) << "Prepare fail!ret: " << prepare_ret;
    return prepare_ret;
  }
  auto input_num = in_tensors_.size();
  std::vector<void *> inputs_addr(input_num, nullptr);
  std::vector<int *> inputs_output_shape(input_num + 1, nullptr);

  std::vector<std::vector<int>> shapes;
  int const_tensor_index = 0;
  for (size_t i = 0; i < input_num; ++i) {
    if (in_tensors_[i]->TensorType() == schema::NodeType_ValueNode) {
      inputs_addr[i] = const_tensors_[const_tensor_index];
      const_tensor_index++;
    } else {
      inputs_addr[i] = in_tensors_[i]->Data();
    }
    shapes.push_back(in_tensors_[i]->shape());
    inputs_output_shape[i] = shapes[i].data();
  }
  auto output_shape = out_tensors_.at(0)->shape();
  inputs_output_shape[input_num] = output_shape.data();
  auto output_addr = out_tensors_.at(0)->Data();

  Concat(reinterpret_cast<void **>(inputs_addr.data()), input_num, axis_, inputs_output_shape.data(),
         output_shape.size(), output_addr);
  return RET_OK;
}
}  // namespace mindspore::kernel
