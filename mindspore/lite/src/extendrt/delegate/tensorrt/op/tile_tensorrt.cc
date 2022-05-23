/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/extendrt/delegate/tensorrt/op/tile_tensorrt.h"
#include <cuda_runtime.h>
#include <numeric>
#include <memory>
#include <functional>
#include "src/extendrt/delegate/tensorrt/tensorrt_utils.h"

namespace mindspore::lite {
REGISTER_TENSORRT_PLUGIN(TilePluginCreater);
template class TensorRTPluginCreater<TilePlugin>;
template <class T>
nvinfer1::PluginFieldCollection TensorRTPluginCreater<T>::field_collection_{};
template <class T>
std::vector<nvinfer1::PluginField> TensorRTPluginCreater<T>::fields_;

int TileTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                            const std::vector<mindspore::MSTensor> &out_tensors) {
  if (!IsShapeKnown()) {
    MS_LOG(ERROR) << "Unsupported input tensor unknown shape: " << op_name_;
    return RET_ERROR;
  }
  if (in_tensors.size() != INPUT_SIZE2) {
    MS_LOG(ERROR) << "invalid input tensor size: " << in_tensors.size();
    return RET_ERROR;
  }
  if (out_tensors.size() != 1) {
    MS_LOG(ERROR) << "invalid output tensor size: " << out_tensors.size();
    return RET_ERROR;
  }
  return RET_OK;
}

int TileTensorRT::AddInnerOp(nvinfer1::INetworkDefinition *network) {
  auto repeats_tensor = in_tensors_[1];
  CHECK_NULL_RETURN(repeats_tensor.Data());
  if (repeats_tensor.ElementNum() != tensorrt_in_tensors_[0].trt_tensor_->getDimensions().nbDims) {
    MS_LOG(ERROR) << op_name_ << " has input dims: " << tensorrt_in_tensors_[0].trt_tensor_->getDimensions().nbDims
                  << ", and invalid repeats cnt: " << repeats_tensor.ElementNum();
    return RET_ERROR;
  }
  int ret = ParseData2Vector(in_tensors_[1], repeats_);
  if (ret != RET_OK || repeats_.size() == 0) {
    MS_LOG(ERROR) << op_name_ << " has invalid repeats tensor";
    return ret;
  }
  ITensorHelper tile_input;

  ret = PreprocessInputs2SameDim(network, tensorrt_in_tensors_[0], &tile_input);

  nvinfer1::ITensor *inputTensors[] = {tile_input.trt_tensor_};

  auto plugin = std::make_shared<TilePlugin>(op_name_, repeats_, device_id_);
  nvinfer1::IPluginV2Layer *tile_layer = network->addPluginV2(inputTensors, 1, *plugin);
  if (tile_layer == nullptr) {
    MS_LOG(ERROR) << "create cast layer failed for: " << op_name_;
    return RET_ERROR;
  }
  nvinfer1::ITensor *tile_out = tile_layer->getOutput(0);
  tile_layer->setName(op_name_.c_str());
  tile_out->setName((op_name_ + "_output").c_str());
  this->AddInnerOutTensors(ITensorHelper{tile_out, tile_input.format_, true});
  this->layer_ = tile_layer;
  return RET_OK;
}

int TilePlugin::enqueue(const nvinfer1::PluginTensorDesc *inputDesc, const nvinfer1::PluginTensorDesc *outputDesc,
                        const void *const *inputs, void *const *outputs, void *workspace,
                        cudaStream_t stream) noexcept {
  // TODO

  return RET_OK;
}

nvinfer1::DimsExprs TilePlugin::getOutputDimensions(int outputIndex, const nvinfer1::DimsExprs *inputs, int nbInputs,
                                                    nvinfer1::IExprBuilder &exprBuilder) noexcept {
  nvinfer1::DimsExprs out_dims{};
  out_dims.nbDims = inputs[0].nbDims;
  for (int i = 0; i < out_dims.nbDims; i++) {
    auto repeat = exprBuilder.constant(repeats_[i]);
    out_dims.d[i] = exprBuilder.operation(nvinfer1::DimensionOperation::kPROD, *inputs[0].d[i], *repeat);
  }
  return out_dims;
}

nvinfer1::IPluginV2DynamicExt *TilePlugin::clone() const noexcept {
  auto *plugin = new TilePlugin(*this);
  plugin->setPluginNamespace(name_space_.c_str());
  return plugin;
}

size_t TilePlugin::getSerializationSize() const noexcept { return sizeof(float) * repeats_.size() + sizeof(size_t); }

void TilePlugin::serialize(void *buffer) const noexcept {
  size_t dims = repeats_.size();
  SerializeValue(&buffer, &dims, sizeof(size_t));
  for (float one_repeat : repeats_) {
    SerializeValue(&buffer, &one_repeat, sizeof(float));
  }
}
REGISTER_TENSORRT_CREATOR(schema::PrimitiveType_TileFusion, TileTensorRT)
}  // namespace mindspore::lite
