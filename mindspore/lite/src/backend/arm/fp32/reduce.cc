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

#include "src/backend/arm/fp32/reduce.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"

using mindspore::lite::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_Reduce;
using mindspore::schema::ReduceMode;
using mindspore::schema::ReduceMode_ReduceMean;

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

void ReduceCPUKernel::InitKernel(const CNodePtr &kernel_node) { MS_EXCEPTION_IF_NULL(kernel_node); }

int ReduceCPUKernel::Init() { return 0; }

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

kernel::LiteKernel *CpuReduceFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                  OpParameter *opParameter, const lite::Context *ctx,
=======
                                                  const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                  const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Reduce);
  auto *kernel = new ReduceCPUKernel(opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Reduce, CpuReduceFp32KernelCreator)
}  // namespace mindspore::kernel
