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

#include "src/runtime/kernel/cuda/cuda_plugin_kernel.h"
namespace mindspore::kernel {
nvinfer1::ILayer *CudaPluginKernel::AddToQueue(nvinfer1::INetworkDefinition *network,
                                               const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) {
  std::vector<nvinfer1::ITensor *> nv_tensors;
  for (auto in_tensor : in_tensors_) {
    auto pair = tensor_map.find(in_tensor);
    if (pair == tensor_map.end()) {
      MS_LOG(ERROR) << "Can't find input cuda tensor.";
      return nullptr;
    }
    nv_tensors.push_back(pair->second);
  }
  output_layer_ = network->addPluginV2(nv_tensors.data(), nv_tensors.size(), *this);
  return output_layer_;
}

}  // namespace mindspore::kernel
