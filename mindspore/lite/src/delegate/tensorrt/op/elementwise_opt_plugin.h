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
#ifndef MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_ELEMENTWISE_OPT_PLUGIN_H_
#define MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_ELEMENTWISE_OPT_PLUGIN_H_
#include <string>
#include <vector>
#include "src/delegate/tensorrt/op/tensorrt_op.h"
#include "src/delegate/tensorrt/op/tensorrt_plugin.h"
#include "src/delegate/tensorrt/cuda_impl/elementwise.cuh"

namespace mindspore::lite {
constexpr char *ELEMENTWISE_OPT_PLUGIN_NAME{"ElementwiseOptPlugin"};

enum ElementwiseMode : int {
  ElementwiseMode_None,
  ElementwiseMode_Element,
  ElementwiseMode_Axis,
  ElementwiseMode_Scalar
};
struct AxisBroadcastParams {
  int broadcast_axis_{-1};
  int broadcast_x_index_{0};  // no broadcast index
  int broadcast_y_index_{0};  // need broadcast index
};

struct ScalarBroadcastParams {
  cublasHandle_t handle_{nullptr};
  int broadcast_x_index_{0};  // no broadcast index
  int broadcast_y_index_{0};  // need broadcast index
};

class ElementwiseOptPlugin : public TensorRTPlugin {
 public:
  ElementwiseOptPlugin(const std::string name, nvinfer1::ElementWiseOperation elementwise_op)
      : TensorRTPlugin(name, std::string(ELEMENTWISE_OPT_PLUGIN_NAME)), elementwise_op_(elementwise_op) {}

  // It doesn't make sense to make GeluPluginDynamic without arguments, so we delete
  // default constructor.
  ElementwiseOptPlugin() = delete;

  // IPluginV2DynamicExt Methods
  nvinfer1::IPluginV2DynamicExt *clone() const noexcept override;
  nvinfer1::DimsExprs getOutputDimensions(int outputIndex, const nvinfer1::DimsExprs *inputs, int nbInputs,
                                          nvinfer1::IExprBuilder &exprBuilder) noexcept override;
  void configurePlugin(const nvinfer1::DynamicPluginTensorDesc *in, int nbInputs,
                       const nvinfer1::DynamicPluginTensorDesc *out, int nbOutputs) noexcept override;
  int enqueue(const nvinfer1::PluginTensorDesc *inputDesc, const nvinfer1::PluginTensorDesc *outputDesc,
              const void *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream) noexcept override;
  int initialize() noexcept override;
  void terminate() noexcept override;
  size_t getSerializationSize() const noexcept override;
  void serialize(void *buffer) const noexcept override;

 private:
  int RunElementWiseMul(const void *const *inputs, void *const *outputs, const nvinfer1::PluginTensorDesc *inputDesc,
                        size_t elementCnt, cudaStream_t stream);
  int RunBroadcastMul(const void *const *inputs, void *const *outputs, const nvinfer1::PluginTensorDesc *inputDesc,
                      const nvinfer1::PluginTensorDesc *outputDesc, size_t elementCnt, cudaStream_t stream);
  int RunScalarMul(const void *const *inputs, void *const *outputs, const nvinfer1::PluginTensorDesc *inputDesc,
                   size_t elementCnt, cudaStream_t stream);

  nvinfer1::ElementWiseOperation elementwise_op_;
  ElementwiseMode elementwise_mode_{ElementwiseMode_None};
  AxisBroadcastParams axis_broadcast_params_;
  ScalarBroadcastParams scalar_broadcast_params_;
};

class ElementwiseOptPluginCreater : public TensorRTPluginCreater {
 public:
  ElementwiseOptPluginCreater() : TensorRTPluginCreater(std::string(ELEMENTWISE_OPT_PLUGIN_NAME)) {}
  nvinfer1::IPluginV2 *createPlugin(const char *name, const nvinfer1::PluginFieldCollection *fc) noexcept override;

  nvinfer1::IPluginV2 *deserializePlugin(const char *name, const void *serialData,
                                         size_t serialLength) noexcept override;
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_OP_ELEMENTWISE_OPT_PLUGIN_H_
