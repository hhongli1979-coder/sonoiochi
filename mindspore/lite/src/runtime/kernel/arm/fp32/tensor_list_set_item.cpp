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

#include <vector>
#include "src/runtime/kernel/arm/fp32/tensor_list_set_item.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Squeeze;

namespace mindspore::kernel {
int TensorListSetItemCPUKernel::Init() { return RET_OK; }

int TensorListSetItemCPUKernel::ReSize() { return RET_OK; }

bool TensorListSetItemCPUKernel::IsCompatibleWith() {
  if (insert_tensor_->shape().size() != inputs[1]->shape_.size()) {
    return false;
  }
  if (insert_tensor_->data_type() != inputs[0][1]) {
    return false;
  }
  for (int i = 0; i < inputs[1]->shape().size(); ++i) {
    const int dim0 = inputs[1][i];
    const int dim1 = insert_tensor_->shape()[i];
    if (dim0 >= 0 && dim1 >= 0 && dim0 != dim1) {
      return false;
    }
  }
  return true;
}

int TensorListSetItemCPUKernel::TensorListSetItemRun() {
  if (!IsCompatibleWith()) {
    return RET_ERROR;
  }
  if (insert_tensor == nullptr) {
    insert_tensor->CopyTensor(inputs[3], true);
  }
  outputs = inputs;
  outputs.insert(outputs.begin() + index_, insert_tensor);
  outputs[0][0] += 1;
}

int TensorListSetItemCPUKernel::Run() {
  mindspore::lite::STATUS ret = RET_ERROR;

  auto ret = ParallelLaunch(this->context_->thread_pool_, TensorListSetItemRun, this, thread_num);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TensorListSetItemRun error error_code[" << ret << "]";
    return ret;
  }
  return RET_OK;
}

kernel::LiteKernel *TensorListSetItemCPUKernelCreator(const std::vector<lite::Tensor *> &inputs,
                                                const std::vector<lite::Tensor *> &outputs, OpParameter *parameter,
                                                const lite::InnerContext *ctx, const kernel::KernelKey &desc,
                                                const mindspore::lite::PrimitiveC *primitive) {
  MS_ASSERT(desc.type == schema::PrimitiveType_SetItem);
  MS_ASSERT(desc != nullptr);
  MS_ASSERT(desc.data_type == kNumberTypeFloat32);
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "desc type is not Squeeze";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) TensorListSetItemCPUKernel(parameter, inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "New kernel fails.";
    free(parameter);
    return nullptr;
  }

//  auto ret = kernel->Init();
//  if (ret != RET_OK) {
//    MS_LOG(ERROR) << "Init kernel failed, name: " << parameter->name_
//                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(parameter->type_));
//    delete kernel;
//    return nullptr;
//  }

  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_SetItem, TensorListSetItemCPUKernelCreator)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_SetItem, TensorListSetItemCPUKernelCreator)
}  // namespace mindspore::kernel