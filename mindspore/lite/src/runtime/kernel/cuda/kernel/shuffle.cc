/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <map>
#include "src/kernel_registry.h"
#include "src/runtime/gpu/cuda/cuda_utils.h"
#include "src/runtime/kernel/cuda/kernel/shuffle.h"
#include "nnacl/transpose.h"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Reshape;
using mindspore::schema::PrimitiveType_Transpose;
namespace mindspore::kernel {
int ShuffleCudaKernel::CheckSpecs() {
  int inputs_num = in_tensors_.size();
  if (inputs_num != 1 && inputs_num != 2) {
    MS_LOG(ERROR) << "Shuffle only supports 1 or 2 input Tensor but get " << inputs_num;
    return RET_ERROR;
  }
  int outputs_num = out_tensors_.size();
  if (outputs_num != 1) {
    MS_LOG(ERROR) << "Shuffle only supports 1 output Tensor but get " << outputs_num;
    return RET_ERROR;
  }

  return RET_OK;
}

int ShuffleCudaKernel::Prepare() {
  if (Type() == PrimitiveType_Reshape) {
    // Make sure infer shape done!
    reshape_dims_ = lite::cuda::GetCudaDimsByMsShape(out_tensors_[0]->shape());
  } else if (Type() == PrimitiveType_Transpose) {
    auto tranpose_param = reinterpret_cast<TransposeParameter *>(op_parameter_);
    for (int i = 0; i < tranpose_param->num_axes_; i++) {
      transpose_perm_.order[i] = tranpose_param->perm_[i];
    }
  }
  return RET_OK;
}

nvinfer1::ILayer *ShuffleCudaKernel::AddToQueue(nvinfer1::INetworkDefinition *network,
                                                const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) {
  auto pair = tensor_map.find(in_tensors_[0]);
  if (pair == tensor_map.end()) {
    MS_LOG(ERROR) << "Can't find input cuda tensor.";
    return nullptr;
  }
  auto cuda_input = pair->second;
  auto layer = network->addShuffle(*cuda_input);
  if (Type() == PrimitiveType_Reshape) {
    layer->setReshapeDimensions(reshape_dims_);
  } else {
    layer->setFirstTranspose(transpose_perm_);
  }
  output_layer_ = layer;
  layers_.push_back(output_layer_);
  SetLayerName();
  return output_layer_;
}

REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Reshape, CudaKernelCreator<ShuffleCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Reshape, CudaKernelCreator<ShuffleCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_Transpose, CudaKernelCreator<ShuffleCudaKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_Transpose, CudaKernelCreator<ShuffleCudaKernel>)
}  // namespace mindspore::kernel
