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

#include "src/litert/delegate/tensorrt/op/quant_dtype_cast_tensorrt.h"
#include <cuda_runtime.h>
#include <numeric>
#include <memory>
#include <functional>
#include "src/litert/delegate/tensorrt/op/quant_dtype_cast_plugin.h"
#include "src/litert/cxx_api/tensor/tensor_impl.h"
#include "src/tensor.h"

namespace mindspore::lite {
QuantDTypeCastTensorRT::~QuantDTypeCastTensorRT() {
  if (int32_align_ != nullptr) {
    free(int32_align_);
    int32_align_ = nullptr;
  }
  if (scale_device_ptr_ != nullptr) {
    cudaFree(scale_device_ptr_);
    scale_device_ptr_ = nullptr;
  }
  if (zp_device_ptr_ != nullptr) {
    cudaFree(zp_device_ptr_);
    zp_device_ptr_ = nullptr;
  }
}

int QuantDTypeCastTensorRT::IsSupport(const schema::Primitive *primitive,
                                      const std::vector<mindspore::MSTensor> &in_tensors,
                                      const std::vector<mindspore::MSTensor> &out_tensors) {
  if (!IsShapeKnown()) {
    MS_LOG(ERROR) << "Unsupported input tensor unknown shape: " << op_name_;
    return RET_ERROR;
  }
  if (in_tensors.size() != 1) {
    MS_LOG(ERROR) << "invalid input tensor size: " << in_tensors.size();
    return RET_ERROR;
  }
  if (out_tensors.size() != 1) {
    MS_LOG(ERROR) << "invalid output tensor size: " << out_tensors.size();
    return RET_ERROR;
  }
  if (in_tensors.at(0).QuantParams().empty()) {
    MS_LOG(ERROR) << "invalid input tensor quant param size: " << in_tensors.at(0).QuantParams().size();
    return RET_ERROR;
  }
  quant_dtype_cast_ = this->op_primitive_->value_as_QuantDTypeCast();
  if (quant_dtype_cast_ == nullptr) {
    MS_LOG(ERROR) << "op action convert failed";
    return RET_ERROR;
  }
  auto int8_dequant = quant_dtype_cast_->src_t() == kNumberTypeInt8 && quant_dtype_cast_->dst_t() == kNumberTypeFloat32;
  if (!int8_dequant) {
    MS_LOG(ERROR) << "Dont support data type, src type is " << quant_dtype_cast_->src_t() << " and dst type is "
                  << quant_dtype_cast_->dst_t();
    return RET_ERROR;
  }
  return RET_OK;
}

int QuantDTypeCastTensorRT::AddInnerOp(TensorRTContext *ctx) {
  // perlayer dequant
  auto tensor = in_tensors_[0];
  CHECK_NULL_RETURN(tensor.impl());
  auto lite_impl = std::static_pointer_cast<LiteTensorImpl>(tensor.impl());
  CHECK_NULL_RETURN(lite_impl);
  auto lite_tensor = static_cast<mindspore::lite::Tensor *>(lite_impl->lite_tensor());
  CHECK_NULL_RETURN(lite_tensor);

  std::shared_ptr<QuantDTypeCastPlugin> plugin;
  for (auto &quant : lite_tensor->quant_params()) {
    scales_.push_back(quant.scale);
    zps_.push_back(quant.zeroPoint);
  }
  if (lite_tensor->quant_params().size() == 1) {
    plugin = std::make_shared<QuantDTypeCastPlugin>(op_name_, quant_dtype_cast_->axis(), scales_.data(), zps_.data(),
                                                    lite_tensor->quant_params().size(), tensor.Shape());
  } else {
    cudaMalloc(&scale_device_ptr_, scales_.size() * sizeof(float));
    cudaMemcpy(scale_device_ptr_, scales_.data(), scales_.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&zp_device_ptr_, zps_.size() * sizeof(int));
    cudaMemcpy(zp_device_ptr_, zps_.data(), zps_.size() * sizeof(int), cudaMemcpyHostToDevice);
    plugin = std::make_shared<QuantDTypeCastPlugin>(op_name_, quant_dtype_cast_->axis(), scale_device_ptr_,
                                                    zp_device_ptr_, lite_tensor->quant_params().size(), tensor.Shape());
  }

  CHECK_NULL_RETURN(plugin);
  nvinfer1::Dims dims{};
  dims.nbDims = 1;
  dims.d[0] = 1;
  for (size_t i = 0; i < in_tensors_[0].Shape().size(); i++) {
    dims.d[0] *= static_cast<int>(in_tensors_[0].Shape().at(i));
  }

  dims.d[0] = UP_DIV(dims.d[0], sizeof(int32_t));
  int32_align_ = malloc(dims.d[0] * sizeof(int32_t));
  CHECK_MALLOC_RES(int32_align_, RET_ERROR);
  memcpy(int32_align_, in_tensors_[0].MutableData(), in_tensors_[0].DataSize());

  nvinfer1::IConstantLayer *constant_tensor;

  nvinfer1::Weights weights{nvinfer1::DataType::kINT32, int32_align_, dims.d[0]};
  constant_tensor = ctx->network()->addConstant(dims, weights);
  ctx->RegisterLayer(constant_tensor, tensor.Name());
  auto tensor_ptr = constant_tensor->getOutput(0);
  nvinfer1::ITensor *input_tensors[] = {tensor_ptr};
  nvinfer1::IPluginV2Layer *quant_layer = ctx->network()->addPluginV2(input_tensors, 1, *plugin);

  if (quant_layer == nullptr) {
    MS_LOG(ERROR) << "create cast layer failed for: " << op_name_;
    return RET_ERROR;
  }

  quant_layer->setName(op_name_.c_str());
  nvinfer1::ITensor *quant_out = quant_layer->getOutput(0);
  ctx->RegisterTensor(ITensorHelper{quant_out, Format::NHWC, true, true}, out_tensors_[0].Name());
  this->layer_ = quant_layer;
  return RET_OK;
}
REGISTER_TENSORRT_CREATOR(schema::PrimitiveType_QuantDTypeCast, QuantDTypeCastTensorRT)
}  // namespace mindspore::lite
