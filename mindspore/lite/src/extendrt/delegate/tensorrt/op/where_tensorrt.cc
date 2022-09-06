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

#include <cuda_runtime.h>
#include <memory>
#include <vector>
#include <functional>
#include "src/extendrt/delegate/tensorrt/tensorrt_utils.h"
#include "NvInferRuntimeCommon.h"
#include "src/extendrt/delegate/tensorrt/op/where_tensorrt.h"
#include "src/extendrt/delegate/tensorrt/cuda_impl/where.cuh"

namespace mindspore::lite {
int WhereTensorRT::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                             const std::vector<mindspore::MSTensor> &out_tensors) {
  if (in_tensors.size() != 1 && in_tensors.size() != INPUT_SIZE4) {
    MS_LOG(ERROR) << "Unsupported input tensor size, size is " << in_tensors.size();
    return RET_ERROR;
  }
  if (out_tensors.size() != 1) {
    MS_LOG(ERROR) << "Unsupported output tensor size, size is " << out_tensors.size();
    return RET_ERROR;
  }
  return RET_OK;
}

int WhereTensorRT::AddInnerOp(TensorRTContext *ctx) {
  if (ctx == nullptr || ctx->network() == nullptr) {
    MS_LOG(ERROR) << "network or input tensor is invalid";
    return RET_ERROR;
  }

  if (input(ctx, 1).trt_tensor_->getType() != input(ctx, 2).trt_tensor_->getType()) {
    MS_LOG(ERROR) << "input tensors must in same type";
    return RET_ERROR;
  }
  nvinfer1::ITensor *inputTensors[] = {input(ctx, 0).trt_tensor_, input(ctx, 1).trt_tensor_, input(ctx, 2).trt_tensor_};
  ITensorHelper cond_helper = input(ctx, 0);
  if (cond_helper.trt_tensor_->getType() != nvinfer1::DataType::kINT32) {
    inputTensors[0] =
      TRTTensorCast(ctx, input(ctx, 0).trt_tensor_, nvinfer1::DataType::kFLOAT, op_name_ + "_cast_in");
  }
  auto input_x_dims = input(ctx, 1).trt_tensor_->getDimensions();
  auto input_y_dims = input(ctx, 2).trt_tensor_->getDimensions();
  // broadcast to same shape
  if (!SameDims(input(ctx, 0).trt_tensor_->getDimensions(), ConvertMSShape(input_x_dims)) ||
      !SameDims(input_x_dims, ConvertMSShape(input_y_dims))) {
    auto broadcast_dim = input(ctx, 0).trt_tensor_;
    if (input_x_dims.nbDims > input_y_dims.nbDims) {
      inputTensors[2] = Broadcast(ctx, input(ctx, 2).trt_tensor_, broadcast_dim);
    } else {
      broadcast_dim = input(ctx, 1).trt_tensor_;
      inputTensors[1] = Broadcast(ctx, input(ctx, 1).trt_tensor_, broadcast_dim);
    }
    if (input(ctx, 0).trt_tensor_->getDimensions().nbDims < broadcast_dim->getDimensions().nbDims) {
      inputTensors[0] = Broadcast(ctx, input(ctx, 0).trt_tensor_, broadcast_dim);
    } else {
      broadcast_dim = input(ctx, 0).trt_tensor_;
      inputTensors[2] = Broadcast(ctx, input(ctx, 2).trt_tensor_, broadcast_dim);
      inputTensors[1] = Broadcast(ctx, input(ctx, 1).trt_tensor_, broadcast_dim);
    }
  }

  auto plugin = std::make_shared<WherePlugin>(op_name_, op_primitive_->value_type());
  if (plugin == nullptr) {
    MS_LOG(ERROR) << "create WherePlugin failed for " << op_name_;
    return RET_ERROR;
  }
  nvinfer1::IPluginV2Layer *where_layer = ctx->network()->addPluginV2(inputTensors, 3, *plugin);
  this->layer_ = where_layer;
  nvinfer1::ITensor *op_out_tensor = where_layer->getOutput(0);
  if (op_out_tensor == nullptr) {
    MS_LOG(ERROR) << "where out tensor is nullptr.";
    return RET_ERROR;
  }
  ctx->RegisterTensor(ITensorHelper{op_out_tensor, input(ctx, 0).format_, input(ctx, 0).same_format_},
                      out_tensors_[0].Name());

  return RET_OK;
}

REGISTER_TENSORRT_PLUGIN(WherePluginCreater);
template class TensorRTPluginCreater<WherePlugin>;
template <class T>
nvinfer1::PluginFieldCollection TensorRTPluginCreater<T>::field_collection_{};
template <class T>
std::vector<nvinfer1::PluginField> TensorRTPluginCreater<T>::fields_;

int WherePlugin::enqueue(const nvinfer1::PluginTensorDesc *inputDesc, const nvinfer1::PluginTensorDesc *outputDesc,
                         const void *const *inputs, void *const *outputs, void *workspace,
                         cudaStream_t stream) noexcept {
  return RunCudaWhere(inputDesc, inputs, outputs, stream);
}

int WherePlugin::RunCudaWhere(const nvinfer1::PluginTensorDesc *inputDesc, const void *const *inputs,
                              void *const *outputs, cudaStream_t stream) {
  if (inputDesc[0].type == nvinfer1::DataType::kINT32 && inputDesc[2].type == nvinfer1::DataType::kINT32) {
    Where(static_cast<const int *>(inputs[0]), static_cast<const int *>(inputs[1]), static_cast<const int *>(inputs[2]),
          static_cast<int *>(outputs[0]), GetDimsVolume(inputDesc[0].dims), stream);
  } else if (inputDesc[0].type == nvinfer1::DataType::kINT32 && inputDesc[2].type == nvinfer1::DataType::kFLOAT) {
    Where(static_cast<const int *>(inputs[0]), static_cast<const float *>(inputs[1]),
          static_cast<const float *>(inputs[2]), static_cast<float *>(outputs[0]), GetDimsVolume(inputDesc[0].dims),
          stream);
  } else {
    MS_LOG(ERROR) << "invalid where type: " << static_cast<int>(primitive_type_);
    return RET_ERROR;
  }
  return RET_OK;
}  // namespace mindspore::lite

nvinfer1::IPluginV2DynamicExt *WherePlugin::clone() const noexcept {
  auto *plugin = new WherePlugin(*this);
  plugin->setPluginNamespace(name_space_.c_str());
  return plugin;
}

size_t WherePlugin::getSerializationSize() const noexcept { return sizeof(schema::PrimitiveType); }

void WherePlugin::serialize(void *buffer) const noexcept {
  SerializeValue(&buffer, &primitive_type_, sizeof(schema::PrimitiveType));
}

REGISTER_TENSORRT_CREATOR(schema::PrimitiveType_Where, WhereTensorRT)
}  // namespace mindspore::lite
