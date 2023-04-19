/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "src/extendrt/delegate/tensorrt/op/akg_tensorrt.h"
#include <cuda_runtime.h>
#include <numeric>
#include <memory>
#include <vector>
#include <functional>
#include <unordered_map>
#include <algorithm>
#include "src/extendrt/delegate/tensorrt/tensorrt_utils.h"
#include "NvInferRuntimeCommon.h"
#include "ops/attention.h"
#include "src/fastertransformer/kernels/unfused_attention_kernels.h"
#include "src/fastertransformer/kernels/activation_kernels.h"
#include "src/fastertransformer/utils/cuda_utils.h"
#include "src/fastertransformer/utils/allocator.h"

namespace mindspore::lite {
// namespace {
// constexpr std::size_t kTwo = 2;
// constexpr std::size_t kThree = 3;
// std::ostream &operator<<(std::ostream &s, const nvinfer1::ITensor &t) {
//   const auto &dims = t.getDimensions();
//   s << "ndims=" << dims.nbDims << " [";
//   for (int i = 0; i < dims.nbDims; ++i) {
//     s << dims.d[i] << " ";
//   }
//   s << "]";
//   return s;
// }
// }  // namespace

int AkgTensorRT::IsSupport(const BaseOperatorPtr &base_operator, const std::vector<TensorInfo> &in_tensors,
                           const std::vector<TensorInfo> &out_tensors) {
  // if (in_tensors.size() < C7NUM || in_tensors.size() > C9NUM) {
  //   MS_LOG(ERROR) << "Unsupported input tensor size, size is " << in_tensors.size();
  //   return RET_ERROR;
  // }
  return RET_OK;
}

int AkgTensorRT::AddInnerOp(TensorRTContext *ctx) {
  if (ctx == nullptr || ctx->network() == nullptr) {
    MS_LOG(ERROR) << "context or network is invalid";
    return RET_ERROR;
  }
  // auto akg_op = AsOps<ops::AkgOp????>();
  // if (akg_op == nullptr) {
  //   MS_LOG(ERROR) << "op action convert failed";
  //   return RET_ERROR;
  // }
  // int head_number = akg_op->get_head_num();
  // int head_size = akg_op->get_head_size();
  // auto compute_type = runtime_->GetRuntimePrecisionMode();
  // bool is_cross = akg_op->get_cross();
  // bool is_position_bias = akg_op->get_position_bias();
  input_num_ = ? ? ? ;
  nvinfer1::ITensor *input_tensor = input(ctx, 0).trt_tensor_;
  // fastertransformer::encoderParamT params;
  // memset_s(&params, sizeof(params), 0, sizeof(params));
  // params.head_num = head_number;
  // params.head_size = head_size;
  // params.hidden_size = head_number * head_size;
  // params.cublas_handle = GetCublasHandle();
  // params.qkv_bias = !is_position_bias;
  // params.projection_bias = !is_position_bias;
  // params.is_cross = is_cross;
  // params.position_bias = is_position_bias;
  auto plugin = std::make_shared<AkgPlugin>(input_tensor->getName(), device_id_);
  const size_t input_number = inputs().size();
  nvinfer1::ITensor *inputTensors[input_number];
  for (int i = 0; i < input_number; i++) {
    inputTensors[i] = input(ctx, i).trt_tensor_;
  }
  nvinfer1::IPluginV2Layer *akg_layer = ctx->network()->addPluginV2(inputTensors, input_number, *plugin);
  if (akg_layer == nullptr) {
    MS_LOG(ERROR) << "add akg op failed for TensorRT.";
    return RET_ERROR;
  }
  akg_layer->setName((op_name_ + "plugin_akg").c_str());  // should be set as Fused_MatMul_Add_XXX_fusion??
  const size_t output_number = outputs().size();
  for (size_t i = 0; i < output_number; i++) {
    nvinfer1::ITensor *out_tensor = akg_layer->getOutput(i);
    ctx->RegisterTensor(ITensorHelper{out_tensor, Format::DEFAULT_FORMAT, false, true}, out_tensors_[i].Name());
  }
  this->layer_ = akg_layer;
  return RET_OK;
}

//  PLUGIN of Akg Layer
REGISTER_TENSORRT_PLUGIN(AkgPluginCreater);
template class TensorRTPluginCreater<AkgPlugin>;
template <class T>
nvinfer1::PluginFieldCollection TensorRTPluginCreater<T>::field_collection_{};
template <class T>
std::vector<nvinfer1::PluginField> TensorRTPluginCreater<T>::fields_;

int AkgPlugin::enqueue(const nvinfer1::PluginTensorDesc *inputDesc, const nvinfer1::PluginTensorDesc *outputDesc,
                       const void *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream) noexcept {
  akg_kernel_mod_.LaunchTensorRT(inputs, outputs, workspace, stream);
}

bool AkgPlugin::supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc *tensorsDesc, int nbInputs,
                                          int nbOutputs) noexcept {
  return false;
}

nvinfer1::IPluginV2DynamicExt *AkgPlugin::clone() const noexcept {
  auto *plugin = new AkgPlugin(*this);
  if (plugin == nullptr) {
    MS_LOG(ERROR) << "plugin is null";
    return nullptr;
  }
  plugin->setPluginNamespace(name_space_.c_str());
  return plugin;
}

// int AkgPlugin::initialize() noexcept { return 0; }

// void AkgPlugin::terminate() noexcept {}

size_t AkgPlugin::getSerializationSize() const noexcept {
  // return sizeof(int) + sizeof(fastertransformer::encoderParamT);
  return 0;
}

void AkgPlugin::serialize(void *buffer) const noexcept {
  // 传什么参数？？
  // SerializeValue(&buffer, &compute_type_, sizeof(int));
  // SerializeValue(&buffer, &params_, sizeof(fastertransformer::encoderParamT));
}
REGISTER_TENSORRT_CREATOR(ops::kNameAttention, AkgTensorRT)
}  // namespace mindspore::lite
