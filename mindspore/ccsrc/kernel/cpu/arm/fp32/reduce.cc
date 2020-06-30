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

#include "kernel/cpu/arm/fp32/reduce.h"
#include "tools/lite/schema/ms_generated.h"
#include "tools/lite/schema/op_generated.h"
#include "tools/lite/common/utils.h"
#include "device/cpu/arm/op_registry.h"


using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpT_Reduce;
using mindspore::lite::ReduceMode_ReduceMean;

namespace mindspore::kernel {
void CopyData(float *inputPtr, float *outputPtr, std::vector<int32_t> inputDims) {
  int shapeSize = 1;
  for (int i = 0; i < inputDims.size(); i++) {
    shapeSize *= inputDims[i];
  }

  (void)memcpy(outputPtr, inputPtr, shapeSize * sizeof(float));
  delete[] inputPtr;
  inputPtr = nullptr;
}

tensor::Tensor *ReduceByAxis(float *inputPtr, std::vector<int32_t> &inputDims, int nDim, int axis) {
  auto tmpDims = inputDims;
  for (auto index = 0; index < tmpDims.size(); index++) {
    if (index == axis) {
      tmpDims.at(index) = 1;
    }
  }

  auto tmpOutBuffer = new (std::nothrow) tensor::Tensor(kNumberTypeFloat32, tmpDims);
  tmpOutBuffer->MallocData();
  auto tmpOutBufferPtr = static_cast<float *>(tmpOutBuffer->Data());
  (void)memset(tmpOutBufferPtr, 0, tmpOutBuffer->Size());

  // calculate outer size
  int outerSize = 1;
  for (int i = axis - 1; i >= 0; i--) {
    outerSize *= inputDims.at(i);
  }

  // calculate inner size
  int innerSize = 1;
  for (int i = axis + 1; i < nDim; i++) {
    innerSize *= inputDims.at(i);
  }

  // for loops
  // todo can do parallel
  for (auto j = 0; j < outerSize; j++) {
    for (auto k = 0; k < innerSize; k++) {
      float reduceResult = 0;
      for (auto i = 0; i < inputDims.at(axis); i++) {
        auto inputZ = inputPtr + j * inputDims.at(axis) * innerSize + innerSize * i + k;
        reduceResult += inputZ[0];
      }
      reduceResult /= inputDims.at(axis);
      auto tmpZ = tmpOutBufferPtr + j * innerSize + k;
      tmpZ[0] = reduceResult;
    }
  }

  // Update new input dims
  for (auto index = 0; index < inputDims.size(); index++) {
    if (index == axis) {
      inputDims.at(index) = 1;
    }
  }

  return tmpOutBuffer;
}

float ReduceAll(const float *src, int length) {
  float sum = 0;
  for (int i = 0; i < length; ++i) {
    sum += src[i];
  }
  return sum / length;
}

void ReduceCPUKernel::ReduceMean() {
  auto input_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto input_size = inputs_.at(0)->Size();
  auto inputDims = inputs_.at(0)->shape();
  int nDim = inputDims.size();
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto output_size = outputs_.at(0)->Size();

  if (axes_.empty()) {
    // reduce all dimensions if axis is none
    output_addr[0] = ReduceAll(input_addr, input_size);
  } else {
    // reduce selected axes respectively
    float *tmp_addr = nullptr;
    for (auto axis : axes_) {
      auto tmpOutBuffer = ReduceByAxis(input_addr, inputDims, nDim, axis);
      tmp_addr = static_cast<float *>(tmpOutBuffer->Data());
      tmpOutBuffer->SetData(nullptr);
      delete tmpOutBuffer;
    }  // axes-loop

    // copy final tmp data to output
    CopyData(tmp_addr, output_addr, inputDims);
  }
}
void ReduceCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) { MS_EXCEPTION_IF_NULL(kernel_node); }

int ReduceCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs, const std::vector<tensor::Tensor *> &outputs) {
  for (auto *tensor : inputs) {
    auto *data = tensor->Data();
    if (nullptr != data) {
      auto ret = tensor->MallocData();
      if (0 != ret) {
        MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
        return ret;
      }
      (void)memcpy(tensor->Data(), data, tensor->Size());
      // do not free data, free by tensorDef
    }
    this->inputs_.emplace_back(tensor);
  }
  for (auto *tensor : outputs) {
    this->outputs_.emplace_back(tensor);
  }
  return 0;
}

int ReduceCPUKernel::InferShape() {
  MS_ASSERT(inputs_.size() ，KReduceInputNum);
  auto &inTensor = inputs_.at(0);
  MS_ASSERT(inTensor != nullptr);
  auto &outTensor = outputs_.at(0);
  MS_ASSERT(outTensor != nullptr);

  auto inShape = inTensor->shape();
  std::vector<int32_t> outShape;
  for (size_t i = 0; i < inShape.size(); i++) {
    if (mindspore::lite::IsContain(axes_, (int32_t)i)) {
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
  if (mode_ == ReduceMode_ReduceMean) {
    ReduceMean();
  } else {
    MS_LOG(ERROR) << "Reduce mode error!";
  }
  return 0;
}

kernel::LiteKernelMod *CpuReduceFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
                                                  const lite::OpDef &opDef, const device::Context *ctx,
                                                  const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Reduce);
  auto *param = new ReduceParameter;
  auto reduce = opDef.attr_as_Reduce();
  param->keep_dims_ = reduce->keepDims();
  auto axisVector = reduce->axes();
  for (auto iter = axisVector->begin(); iter != axisVector->end(); iter++) {
    param->axes_.emplace_back(*iter);
  }
  param->mode_ = reduce->mode();
  auto *kernel = new ReduceCPUKernel(param);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  return kernel;
}

REG_OP(kCPU, OpT_Reduce, CpuReduceFp32KernelCreator)
}  // namespace mindspore::kernel
