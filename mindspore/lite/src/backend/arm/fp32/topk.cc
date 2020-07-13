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

#include "src/backend/arm/fp32/topk.h"
#include "src/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_TopK;

namespace mindspore::kernel {
int TopKCPUKernel::Init() {
  tensor::Tensor *input = inputs_.at(0);
  topk_parameter_->last_dim_size_ = input->shape()[input->shape().size() - 1];
  topk_parameter_->loop_num_ = 1;
  for (int i = 0; i < input->shape().size() - 1; ++i) {
      topk_parameter_->loop_num_ *= input->shape()[i];
  }
  return 0;
}

int TopKCPUKernel::InferShape() {
  auto &input = inputs_.at(0);
  auto &output0 = outputs_.at(0);
  auto &output1 = outputs_.at(1);
  output0->set_shape(input->shape());
  output0->shape().back() = topk_parameter_->k_;
  output0->set_data_type(input->data_type());
  output1->set_shape(input->shape());
  output1->shape().back() = topk_parameter_->k_;
  output1->set_data_type(input->data_type());
  return 0;
}

int TopKCPUKernel::ReSize() { return 0; }

int TopKCPUKernel::Run() {
  auto input_data = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto output_index = reinterpret_cast<float *>(outputs_.at(1)->Data());

  Node *top_map = (Node *)malloc(sizeof(Node) * topk_parameter_->last_dim_size_);
  MS_EXCEPTION_IF_NULL(top_map);
  topk_parameter_->topk_node_list_ = top_map;
  Topk(input_data, output_data, output_index, topk_parameter_);
  free(top_map);
  topk_parameter_->topk_node_list_ = nullptr;
  return 0;
}

kernel::LiteKernel *CpuTopKFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                     const std::vector<tensor::Tensor *> &outputs, OpParameter *parameter,
                                     const lite::Context *ctx, const KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(parameter);
  MS_ASSERT(desc.type == PrimitiveType_Tile);
  auto *kernel = new (std::nothrow) TopKCPUKernel(parameter, inputs, outputs);
  MS_EXCEPTION_IF_NULL(kernel);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << parameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(parameter->type));
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << parameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(parameter->type));
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_TopK, CpuTopKFp32KernelCreator)
}  // namespace mindspore::kernel
