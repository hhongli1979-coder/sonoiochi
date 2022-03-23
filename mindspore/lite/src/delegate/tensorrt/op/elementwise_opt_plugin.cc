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

#include "src/delegate/tensorrt/op/elementwise_opt_plugin.h"
#include <cuda_runtime.h>
#include <numeric>
#include <memory>
#include <algorithm>
#include <functional>
#include <unordered_map>
#include "src/delegate/tensorrt/tensorrt_utils.h"
#include "NvInferRuntimeCommon.h"
#include "src/delegate/tensorrt/cuda_impl/cublas_utils.h"

namespace mindspore::lite {
REGISTER_TENSORRT_PLUGIN(ElementwiseOptPluginCreater);

// ElementwiseOptPlugin
int ElementwiseOptPlugin::enqueue(const nvinfer1::PluginTensorDesc *inputDesc,
                                  const nvinfer1::PluginTensorDesc *outputDesc, const void *const *inputs,
                                  void *const *outputs, void *workspace, cudaStream_t stream) noexcept {
  size_t element_cnt1 = GetDimsVolume(inputDesc[0].dims);
  size_t element_cnt2 = GetDimsVolume(inputDesc[1].dims);
  int ret = RET_ERROR;
  if (elementwise_op_ == nvinfer1::ElementWiseOperation::kPROD) {
    switch (elementwise_mode_) {
      case ElementwiseMode_Element: {
        ret = RunElementWiseMul(inputs, outputs, inputDesc, element_cnt1, stream);
        break;
      }
      case ElementwiseMode_Axis: {
        ret = RunBroadcastMul(inputs, outputs, inputDesc, outputDesc, std::max(element_cnt1, element_cnt2), stream);
        break;
      }
      case ElementwiseMode_Scalar: {
        ret = RunScalarMul(inputs, outputs, inputDesc, std::max(element_cnt1, element_cnt2), stream);
        break;
      }
      default:
        MS_LOG(ERROR) << layer_name_ << " more mul op needs check.";
    }
  } else {
    MS_LOG(ERROR) << layer_name_ << " more elementwise op needs check.";
  }
  return ret;
}
int ElementwiseOptPlugin::RunElementWiseMul(const void *const *inputs, void *const *outputs,
                                            const nvinfer1::PluginTensorDesc *inputDesc, size_t elementCnt,
                                            cudaStream_t stream) {
  if (inputDesc[0].type == nvinfer1::DataType::kFLOAT && inputDesc[1].type == nvinfer1::DataType::kFLOAT) {
    const float *input_x = static_cast<const float *>(inputs[0]);
    Mul(input_x, static_cast<const float *>(inputs[1]), static_cast<float *>(outputs[0]), elementCnt, stream);
  } else {
    MS_LOG(ERROR) << layer_name_ << " more data type need to check: " << static_cast<int>(inputDesc[1].type);
    return RET_ERROR;
  }
  return RET_OK;
}

int ElementwiseOptPlugin::RunBroadcastMul(const void *const *inputs, void *const *outputs,
                                          const nvinfer1::PluginTensorDesc *inputDesc,
                                          const nvinfer1::PluginTensorDesc *outputDesc, size_t elementCnt,
                                          cudaStream_t stream) {
  size_t dims_before_axis{1};
  size_t dims_at_axis{1};
  size_t dims_after_axis{1};
  size_t axis = axis_broadcast_params_.broadcast_axis_;
  for (int i = 0; i < outputDesc[0].dims.nbDims; i++) {
    if (i == axis) {
      dims_at_axis = outputDesc[0].dims.d[i];
    } else if (i < axis) {
      dims_before_axis *= outputDesc[0].dims.d[i];
    } else {
      dims_after_axis *= outputDesc[0].dims.d[i];
    }
  }
  MS_LOG(DEBUG) << layer_name_ << " dims_before_axis: " << dims_before_axis << ", dims_at_axis: " << dims_at_axis
                << ", dims_after_axis: " << dims_after_axis
                << ", x dims: " << GetDimsVolume(inputDesc[axis_broadcast_params_.broadcast_x_index_].dims)
                << ", y dims: " << GetDimsVolume(inputDesc[axis_broadcast_params_.broadcast_y_index_].dims);
  if (inputDesc[0].type == nvinfer1::DataType::kFLOAT && inputDesc[1].type == nvinfer1::DataType::kFLOAT) {
    BroadcastMul(static_cast<const float *>(inputs[axis_broadcast_params_.broadcast_x_index_]),
                 static_cast<const float *>(inputs[axis_broadcast_params_.broadcast_y_index_]),
                 static_cast<float *>(outputs[0]), dims_before_axis, dims_at_axis, dims_after_axis, stream);
  } else {
    MS_LOG(ERROR) << layer_name_ << " more data type need to check: " << static_cast<int>(inputDesc[0].type);
    return RET_ERROR;
  }
  return RET_OK;
}
int ElementwiseOptPlugin::RunScalarMul(const void *const *inputs, void *const *outputs,
                                       const nvinfer1::PluginTensorDesc *inputDesc, size_t elementCnt,
                                       cudaStream_t stream) {
  CHECK_NULL_RETURN(scalar_broadcast_params_.handle_);
  CUBLAS_CHECK(cublasSetStream(scalar_broadcast_params_.handle_, stream));
  CublasScalarMul(inputs[scalar_broadcast_params_.broadcast_x_index_],
                  inputs[scalar_broadcast_params_.broadcast_y_index_], outputs[0], elementCnt,
                  ConvertDataType(inputDesc[0].type), scalar_broadcast_params_.handle_, stream);
  return RET_OK;
}

nvinfer1::IPluginV2DynamicExt *ElementwiseOptPlugin::clone() const noexcept {
  auto *plugin = new ElementwiseOptPlugin(*this);
  plugin->setPluginNamespace(name_space_.c_str());
  return plugin;
}

nvinfer1::DimsExprs ElementwiseOptPlugin::getOutputDimensions(int outputIndex, const nvinfer1::DimsExprs *inputs,
                                                              int nbInputs,
                                                              nvinfer1::IExprBuilder &exprBuilder) noexcept {
  return GetDimsVolume(inputs[0]) >= GetDimsVolume(inputs[1]) ? inputs[0] : inputs[1];
}

void ElementwiseOptPlugin::configurePlugin(const nvinfer1::DynamicPluginTensorDesc *in, int nbInputs,
                                           const nvinfer1::DynamicPluginTensorDesc *out, int nbOutputs) noexcept {
  if (elementwise_mode_ != ElementwiseMode_None) {
    return;
  }
  size_t element_cnt1 = GetDimsVolume(in[0].max);
  size_t element_cnt2 = GetDimsVolume(in[1].max);
  if (element_cnt1 == element_cnt2) {
    elementwise_mode_ = ElementwiseMode_Element;
  } else if (element_cnt1 != 1 && element_cnt2 != 1) {
    if (in[0].max.nbDims != in[1].max.nbDims) {
      MS_LOG(ERROR) << layer_name_ << " input tensors are not same dims, needs check. dims " << in[0].max.nbDims
                    << " and " << in[1].max.nbDims;
      return;
    }
    elementwise_mode_ = ElementwiseMode_Axis;
    axis_broadcast_params_.broadcast_x_index_ = element_cnt1 >= element_cnt2 ? 0 : 1;
    axis_broadcast_params_.broadcast_y_index_ = element_cnt1 < element_cnt2 ? 0 : 1;
    for (int i = 0; i < in[0].max.nbDims; i++) {
      if (in[0].max.d[i] != in[1].max.d[i]) {
        if (axis_broadcast_params_.broadcast_axis_ != -1) {
          MS_LOG(ERROR) << layer_name_ << " need broadcast more than one dims, needs check.";
          axis_broadcast_params_.broadcast_axis_ = -1;
        }
        axis_broadcast_params_.broadcast_axis_ = i;
      }
    }
  } else {
    elementwise_mode_ = ElementwiseMode_Scalar;
    scalar_broadcast_params_.broadcast_y_index_ = element_cnt1 == 1 ? 0 : 1;
    scalar_broadcast_params_.broadcast_x_index_ = 1 - scalar_broadcast_params_.broadcast_y_index_;
    if (scalar_broadcast_params_.handle_ == nullptr) {
      CUBLAS_CHECK_VOID(cublasCreate(&scalar_broadcast_params_.handle_));
    }
  }
}

int ElementwiseOptPlugin::initialize() noexcept {
  if (elementwise_mode_ == ElementwiseMode_Axis &&
      (axis_broadcast_params_.broadcast_axis_ == -1 ||
       axis_broadcast_params_.broadcast_x_index_ + axis_broadcast_params_.broadcast_y_index_ != 1)) {
    return RET_ERROR;
  } else if (elementwise_mode_ == ElementwiseMode_Scalar &&
             (scalar_broadcast_params_.handle_ == nullptr ||
              scalar_broadcast_params_.broadcast_x_index_ + scalar_broadcast_params_.broadcast_y_index_ != 1)) {
    return RET_ERROR;
  }
  return RET_OK;
}

size_t ElementwiseOptPlugin::getSerializationSize() const noexcept { return sizeof(nvinfer1::ElementWiseOperation); }

void ElementwiseOptPlugin::serialize(void *buffer) const noexcept {
  SerializeValue(&buffer, &elementwise_op_, sizeof(nvinfer1::ElementWiseOperation));
}

void ElementwiseOptPlugin::terminate() noexcept {
  if (scalar_broadcast_params_.handle_ != nullptr) {
    auto cublas_ret = cublasDestroy(scalar_broadcast_params_.handle_);
    if (cublas_ret != CUBLAS_STATUS_SUCCESS) {
      MS_LOG(ERROR) << "cublasDestroy failed: " << cublas_ret;
    } else {
      scalar_broadcast_params_.handle_ = nullptr;
    }
  }
}

nvinfer1::IPluginV2 *ElementwiseOptPluginCreater::createPlugin(const char *name,
                                                               const nvinfer1::PluginFieldCollection *fc) noexcept {
  const nvinfer1::PluginField *fields = fc->fields;
  nvinfer1::ElementWiseOperation elementwise_op =
    static_cast<const nvinfer1::ElementWiseOperation *>(fields[0].data)[0];
  return new (std::nothrow) ElementwiseOptPlugin(name, elementwise_op);
}

nvinfer1::IPluginV2 *ElementwiseOptPluginCreater::deserializePlugin(const char *name, const void *serialData,
                                                                    size_t serialLength) noexcept {
  nvinfer1::ElementWiseOperation elementwise_op;
  DeserializeValue(&serialData, &serialLength, &elementwise_op, sizeof(nvinfer1::ElementWiseOperation));
  return new (std::nothrow) ElementwiseOptPlugin(name, elementwise_op);
}
}  // namespace mindspore::lite
