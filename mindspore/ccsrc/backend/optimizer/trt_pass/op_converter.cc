/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <vector>
#include <string>
#include <NvInfer.h>
#include "backend/optimizer/trt_pass/trt_converter.h"
#include "backend/optimizer/trt_pass/op_factory.h"
#include "backend/kernel_compiler/gpu/trt/trt_utils.h"

namespace mindspore::opt {
using namespace nvinfer1;

MS_TRT_COVERTER_DECLARE(Conv2D) {
  std::vector<LayerInput> inputs;
  bool ret = context->GetLayerInput(node, &inputs);
  if (!ret || inputs.size() != 2 || !inputs[0].IsTensor() || !inputs[1].IsWeight()) {
    MS_LOG(EXCEPTION) << "input num not match: " << inputs.size() << ", with 2 expected.";
    return {false, {}};
  }

  auto data_format = AnfAlgo::GetNodeAttr<std::string>(node, "format");
  if (data_format != "NCHW") {
    MS_LOG(EXCEPTION) << "the format: " << data_format << " not supported.";
    return {false, {}};
  }

  auto kernel_size = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "kernel_size");
  auto out_channel = AnfAlgo::GetNodeAttr<int64_t>(node, "out_channel");
  auto strides = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "stride");
  nvinfer1::Weights bias{DataType::kFLOAT, nullptr, 0};
  IConvolutionLayer *layer = context->network()->addConvolutionNd(
    *(inputs[0].tensor()), LongToInt(out_channel), DimsHW{LongToInt(kernel_size[0]), LongToInt(kernel_size[1])},
    *(inputs[1].weight()), bias);
  MS_EXCEPTION_IF_NULL(layer);
  layer->setStride(DimsHW{LongToInt(strides[2]), LongToInt(strides[3])});

  return {true, {LayerInput(layer->getOutput(0))}};
}
MS_TRT_CONVERTER_FUNC_REG(Conv2D)

MS_TRT_COVERTER_DECLARE(TensorAdd) {
  std::vector<LayerInput> inputs;
  bool ret = context->GetLayerInput(node, &inputs);
  if (!ret || inputs.size() != 2) {
    MS_LOG(ERROR) << "input num not match: " << inputs.size() << ", with 2 expected.";
    return {false, {}};
  }

  auto *layer =
    context->network()->addElementWise(*inputs[0].tensor(), *inputs[1].tensor(), ElementWiseOperation::kSUM);
  MS_EXCEPTION_IF_NULL(layer);
  return {true, {LayerInput(layer->getOutput(0))}};
}
MS_TRT_CONVERTER_FUNC_REG(TensorAdd)

// opname: MaxPool
// input:  x
// output: y
// attr:   strides, padding, data_format
MS_TRT_COVERTER_DECLARE(MaxPool) {
  std::vector<LayerInput> inputs;
  bool ret = context->GetLayerInput(node, &inputs);
  if (!ret || inputs.size() != 1 || !inputs[0].IsTensor()) {
    MS_LOG(ERROR) << "input num not match: " << inputs.size() << ", with 1 expected.";
    return {false, {}};
  }

  auto format = AnfAlgo::GetNodeAttr<std::string>(node, "format");
  if (format != "NCHW") {
    MS_LOG(ERROR) << "the format: " << format << " not supported.";
    return {false, {}};
  }

  auto kernel_size = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "kernel_size");
  auto strides = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(node, "strides");

  auto *layer = context->network()->addPoolingNd(*(inputs[0].tensor()), PoolingType::kMAX,
                                                 DimsHW{LongToInt(kernel_size[0]), LongToInt(kernel_size[1])});
  MS_EXCEPTION_IF_NULL(layer);
  layer->setStride(DimsHW{LongToInt(strides[2]), LongToInt(strides[3])});

  return {true, {LayerInput(layer->getOutput(0))}};
}
MS_TRT_CONVERTER_FUNC_REG(MaxPool)

// opname: ReLU
// input:  x
// output: y
MS_TRT_COVERTER_DECLARE(ReLU) {
  std::vector<LayerInput> inputs;
  bool ret = context->GetLayerInput(node, &inputs);
  if (!ret || inputs.size() != 1 || !inputs[0].IsTensor()) {
    MS_LOG(ERROR) << "input num not match: " << inputs.size() << ", with 1 expected.";
    return {false, {}};
  }

  auto *layer = context->network()->addActivation(*inputs[0].tensor(), ActivationType::kRELU);
  MS_EXCEPTION_IF_NULL(layer);
  return {true, {LayerInput(layer->getOutput(0))}};
}
MS_TRT_CONVERTER_FUNC_REG(ReLU)

// opname: MatMul
// input:  x1, x2
// output: y
// attr:   transpose_a, transpose_b, io_format
MS_TRT_COVERTER_DECLARE(MatMul) {
  std::vector<LayerInput> inputs;
  bool ret = context->GetLayerInput(node, &inputs);
  if (!ret || inputs.size() != 2) {
    MS_LOG(ERROR) << "input num not match: " << inputs.size() << ", with 1 expected.";
    return {false, {}};
  }

  auto transpose_a = AnfAlgo::GetNodeAttr<bool>(node, "transpose_a");
  auto transpose_b = AnfAlgo::GetNodeAttr<bool>(node, "transpose_b");
  if (inputs[0].IsTensor() && inputs[1].IsWeight() && !transpose_a && transpose_b) {
    // reshape x to 3D
    Dims x_dims = inputs[0].tensor()->getDimensions();
    while (x_dims.nbDims < 3) {
      x_dims.d[x_dims.nbDims++] = 1;
    }
    auto x_reshape = context->network()->addShuffle(*inputs[0].tensor());
    x_reshape->setReshapeDimensions(x_dims);

    // addFullyConnected: y = x * w^T + b
    nvinfer1::Weights bias{DataType::kFLOAT, nullptr, 0};
    auto w_shape = AnfAlgo::GetPrevNodeOutputInferShape(node, 1);
    auto *layer =
      context->network()->addFullyConnected(*x_reshape->getOutput(0), w_shape[0], *inputs[1].weight(), bias);
    MS_EXCEPTION_IF_NULL(layer);

    // reshape y to 1D
    Dims y_dims = layer->getOutput(0)->getDimensions();
    y_dims.d[0] =
      std::accumulate(y_dims.d, y_dims.d + y_dims.nbDims, static_cast<int32_t>(1), std::multiplies<int32_t>());
    y_dims.nbDims = 1;
    auto y_reshape = context->network()->addShuffle(*layer->getOutput(0));
    y_reshape->setReshapeDimensions(y_dims);

    return {true, {LayerInput(y_reshape->getOutput(0))}};
  } else {
    // convert weight to tensor and appy addMatrixMultiply
    MS_LOG(ERROR) << "operator not implemented";
    return {false, {}};
  }
}
MS_TRT_CONVERTER_FUNC_REG(MatMul)

// opname: BiasAdd
// input:  x, b
// output: y
// attr:   format
MS_TRT_COVERTER_DECLARE(BiasAdd) {
  std::vector<LayerInput> inputs;
  bool ret = context->GetLayerInput(node, &inputs);
  if (!ret || inputs.size() != 2) {
    MS_LOG(ERROR) << "input num not match: " << inputs.size() << ", with 1 expected.";
    return {false, {}};
  }

  auto x_shape = AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  std::string format = AnfAlgo::GetNodeAttr<std::string>(node, "format");
  string::size_type pos = format.find("C");
  if (pos == std::string::npos || pos >= x_shape.size()) {
    MS_LOG(EXCEPTION) << "format '" << format << "' invalid";
  }

  // convert weight to tensor
  Dims bias_dims = inputs[0].tensor()->getDimensions();
  for (int32_t i = 0; i < bias_dims.nbDims; ++i) {
    // ignore batch dim
    if (i != SizeToInt(pos) - 1) {
      bias_dims.d[i] = 1;
    }
  }
  ITensor *bias = context->network()->addConstant(bias_dims, *inputs[1].weight())->getOutput(0);
  auto *layer = context->network()->addElementWise(*inputs[0].tensor(), *bias, ElementWiseOperation::kSUM);
  MS_EXCEPTION_IF_NULL(layer);

  return {true, {LayerInput(layer->getOutput(0))}};
}
MS_TRT_CONVERTER_FUNC_REG(BiasAdd)

// opname: Reshape
// input:  x
// output: y
// attr:   shape
MS_TRT_COVERTER_DECLARE(Reshape) {
  std::vector<LayerInput> inputs;
  bool ret = context->GetLayerInput(node, &inputs);
  if (!ret || inputs.size() != 1 || !inputs[0].IsTensor()) {
    MS_LOG(ERROR) << "input num not match: " << inputs.size() << ", with 1 expected.";
    return {false, {}};
  }

  auto *layer = context->network()->addShuffle(*inputs[0].tensor());
  MS_EXCEPTION_IF_NULL(layer);

  auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  auto output_shape = AnfAlgo::GetOutputInferShape(node, 0);
  if (input_shape[0] != output_shape[0]) {
    MS_LOG(ERROR) << "Reshape does not support modify batch size. Input batch size: " << input_shape[0]
                  << "Output batch size: " << output_shape[0];
    return {false, {}};
  }

  Dims dims = TrtUtils::GetTrtDims(output_shape, true);
  layer->setReshapeDimensions(dims);

  return {true, {LayerInput(layer->getOutput(0))}};
}
MS_TRT_CONVERTER_FUNC_REG(Reshape)
}  // namespace mindspore::opt