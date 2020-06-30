/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "src/backend/arm/fp32/reduce.h"
#include "schema/ms_generated.h"
#include "src/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpT_Reduce;
using mindspore::lite::ReduceMode;
using mindspore::lite::ReduceMode_ReduceMean;

namespace mindspore::kernel {
void ReduceCPUKernel::ReduceMean() {
  auto input_data = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto input_size = inputs_.at(0)->Size();
  int input_dims[8] = {0};
  int input_iter[8] = {0};
  auto tmp_dims = inputs_.at(0)->shape();
  memcpy(input_dims, &tmp_dims[0], tmp_dims.size() * sizeof(int));
  int input_num_dims = tmp_dims.size();
  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());
  int output_dims[8] = {0};
  tmp_dims = outputs_.at(0)->shape();
  memcpy(output_dims, &tmp_dims[0], tmp_dims.size() * sizeof(int));
  int output_num_dims = tmp_dims.size();

  if (num_axes_) {
    // reduce selected axes respectively
    ReduceMeanByAxes(input_data, input_iter, input_dims, input_num_dims, axes_, num_axes_, output_data, output_dims,
                     output_num_dims);
  } else {
    // reduce all dimensions if axis is none
    output_data[0] = ReduceMeanAll(input_data, input_size);
  }
}

void ReduceCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) { MS_EXCEPTION_IF_NULL(kernel_node); }

int ReduceCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs, const std::vector<tensor::Tensor *> &outputs) {
  return 0;
}

int ReduceCPUKernel::InferShape() {
  MS_ASSERT(inputs_.size() == KReduceInputNum);
  auto &inTensor = inputs_.at(0);
  MS_ASSERT(inTensor != nullptr);
  auto &outTensor = outputs_.at(0);
  MS_ASSERT(outTensor != nullptr);

  auto inShape = inTensor->shape();
  std::vector<int32_t> outShape;
  for (size_t i = 0; i < inShape.size(); i++) {
    bool is_axis = false;
    for (int idx = 0; idx < num_axes_; ++idx) {
      if (axes_[idx] == i) {
        is_axis = true;
        break;
      }
    }

    if (is_axis) {
      if (keep_dims_) {
        outShape.push_back(1);
      }
    } else {
      outShape.push_back(inShape[i]);
    }
  }
  outTensor->set_data_type(inTensor->data_type());
  outTensor->set_shape(std::move(outShape));
  return 0;
}

int ReduceCPUKernel::ReSize() { return 0; }

int ReduceCPUKernel::Run() {
  if (static_cast<ReduceMode>(mode_) == ReduceMode_ReduceMean) {
    ReduceMean();
  } else {
    MS_LOG(ERROR) << "Reduce mode error!";
  }
  return 0;
}

kernel::LiteKernelMod *CpuReduceFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
                                                  const OpParameter *opParameter, const device::Context *ctx,
                                                  const kernel::KernelDesc &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == lite::OpT_Reduce);
  auto *kernel = new ReduceCPUKernel((ReduceParameter *)opParameter);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << lite::EnumNameOpT(static_cast<lite::OpT>(opParameter->type));
  }

  ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << lite::EnumNameOpT(static_cast<lite::OpT>(opParameter->type));
  }
  return kernel;
}

REG_OP(kCPU, OpT_Reduce, CpuReduceFp32KernelCreator)
}  // namespace mindspore::kernel
