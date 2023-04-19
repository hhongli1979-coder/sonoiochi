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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_TENSORRT_OP_AKG_TENSORRT_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_TENSORRT_OP_AKG_TENSORRT_H_

#include <string>
#include <vector>
#include "src/extendrt/delegate/tensorrt/op/tensorrt_op.h"
#include "src/extendrt/delegate/tensorrt/op/tensorrt_plugin.h"

namespace mindspore::lite {
class AkgTensorRT : public TensorRTOp {
 public:
  AkgTensorRT(const BaseOperatorPtr &base_operator, const std::vector<TensorInfo> &in_tensors,
              const std::vector<TensorInfo> &out_tensors, std::string name)
      : TensorRTOp(base_operator, in_tensors, out_tensors, name) {}

  ~AkgTensorRT() override = default;

  int AddInnerOp(TensorRTContext *ctx) override;

  int IsSupport(const BaseOperatorPtr &base_operator, const std::vector<TensorInfo> &in_tensors,
                const std::vector<TensorInfo> &out_tensors) override;
};

constexpr auto AKG_PLUGIN_NAME{"AkgPlugin"};
class AkgPlugin : public TensorRTPlugin {
 public:
  AkgPlugin(const std::string name, uint32_t device_id)  // what else do we need?
      : TensorRTPlugin(name, std::string(AKG_PLUGIN_NAME), device_id) {}

  AkgPlugin(const char *name, const nvinfer1::PluginFieldCollection *fc)
      : TensorRTPlugin(std::string(name), std::string(AKG_PLUGIN_NAME)) {
    const nvinfer1::PluginField *fields = fc->fields;
    // compute_type_ = static_cast<const int *>(fields[0].data)[0];
    // params_ = static_cast<const fastertransformer::encoderParamT *>(fields[1].data)[0];
  }

  AkgPlugin(const char *name, const void *serialData, size_t serialLength)
      : TensorRTPlugin(std::string(name), std::string(AKG_PLUGIN_NAME)) {
    // DeserializeValue(&serialData, &serialLength, &compute_type_, sizeof(int));
    // DeserializeValue(&serialData, &serialLength, &params_, sizeof(fastertransformer::encoderParamT));
  }

  AkgPlugin() = delete;

  ~AkgPlugin() override {}

  nvinfer1::IPluginV2DynamicExt *clone() const noexcept override;
  int enqueue(const nvinfer1::PluginTensorDesc *inputDesc, const nvinfer1::PluginTensorDesc *outputDesc,
              const void *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream) noexcept override;
  size_t getSerializationSize() const noexcept override;
  void serialize(void *buffer) const noexcept override;
  // size_t getWorkspaceSize(const nvinfer1::PluginTensorDesc *inputs, int nbInputs,
  //                         const nvinfer1::PluginTensorDesc *outputs, int nbOutputs) const noexcept override;
  // nvinfer1::DimsExprs getOutputDimensions(int index, const nvinfer1::DimsExprs *inputs, int nbInputDims,
  //                                         nvinfer1::IExprBuilder &exprBuilder) noexcept override;
  void configurePlugin(const nvinfer1::DynamicPluginTensorDesc *in, int nbInputs,
                       const nvinfer1::DynamicPluginTensorDesc *out, int nbOutputs) noexcept override;
  bool supportsFormatCombination(int pos, const nvinfer1::PluginTensorDesc *tensorsDesc, int nbInputs,
                                 int nbOutputs) noexcept override;  //  always false?
                                                                    // void terminate() noexcept override;
                                                                    // int initialize() noexcept override;

 private:
  const std::string layer_name_;
  // std::string name_space_;
  int num_of_inputs_;
  int num_of_outputs_;
  AkgGpuKernelMod akg_kernel_mod_;
};
class AkgPluginCreater : public TensorRTPluginCreater<AkgPlugin> {
 public:
  AkgPluginCreater() : TensorRTPluginCreater(std::string(AKG_PLUGIN_NAME)) {}
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_TENSORRT_OP_AKG_TENSORRT_H_
