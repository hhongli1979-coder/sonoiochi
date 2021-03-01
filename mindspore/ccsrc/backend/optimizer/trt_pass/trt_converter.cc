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

#include "backend/optimizer/trt_pass/trt_converter.h"
#include "utils/singleton.h"
#include "backend/optimizer/trt_pass/op_factory.h"
#include "backend/kernel_compiler/gpu/trt/trt_utils.h"
#include "utils/convert_utils.h"

namespace mindspore::opt {
bool TrtConverter::Init() {
  builder_ = TrtPtr(nvinfer1::createInferBuilder(Singleton<TrtLogger>::Instance()));
  MS_EXCEPTION_IF_NULL(builder_);

  auto batch_type = 0U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  network_ = TrtPtr(builder_->createNetworkV2(batch_type));
  MS_EXCEPTION_IF_NULL(network_);

  config_ = TrtPtr(builder_->createBuilderConfig());
  MS_EXCEPTION_IF_NULL(config_);
  return true;
}

bool TrtConverter::Parser() {
  InitInputTable();
  InitValueNodeTable();
  std::vector<AnfNodePtr> node_list = TopoSort(func_graph_->get_return());

  auto converter_factory = GpuConverterFactory::GetInstance();
  for (auto node : node_list) {
    if (!node->isa<CNode>()) {
      continue;
    }

    // mark outputs
    std::string op_name = AnfAlgo::GetCNodePrimitive(node)->name();
    if (op_name == "return") {
      std::vector<LayerInput> inputs;
      (void)GetLayerInput(node, &inputs);

      for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i].tensor();
        std::string name = "return_output_" + std::to_string(i);
        input->setName(name.c_str());
        network_->markOutput(*input);
      }
      return true;
    }

    // covert real kernels
    if (!AnfAlgo::IsRealKernel(node)) {
      continue;
    }

    ConvertFunc convert_func = converter_factory.GetConvertFunc(op_name);
    auto result = convert_func(func_graph_, node, this->shared_from_this());
    if (!result.first) {
      MS_LOG(ERROR) << op_name << " converter failed.";
      return false;
    }
    auto ret = RecordLayerOutput(node, result.second);
    if (!ret) {
      MS_LOG(ERROR) << op_name << " converter failed.";
      return false;
    }
  }

  MS_LOG(ERROR) << "graph ended without return node.";
  return false;
}

bool TrtConverter::Serialize(std::string *model) {
  MS_EXCEPTION_IF_NULL(model);

  builder_->setMaxBatchSize(batch_size_);
  config_->setMaxWorkspaceSize(workspace_size_);
  engine_ = TrtPtr(builder_->buildEngineWithConfig(*network_, *config_));
  MS_EXCEPTION_IF_NULL(engine_);

  std::shared_ptr<nvinfer1::IHostMemory> model_data = TrtPtr(engine_->serialize());
  *model = string(static_cast<const char *>(model_data->data()), model_data->size());
  return true;
}

bool TrtConverter::InitInputTable() {
  const std::vector<AnfNodePtr> graph_inputs = func_graph_->parameters();
  for (auto input_node : graph_inputs) {
    if (!input_node->isa<Parameter>()) {
      continue;
    }

    // todo: process tuple
    auto input = input_node->cast<ParameterPtr>();
    if (AnfAlgo::IsParameterWeight(input)) {
      const auto &param_value = input->default_param();
      MS_EXCEPTION_IF_NULL(param_value);
      auto tensor = std::dynamic_pointer_cast<tensor::Tensor>(param_value);
      MS_EXCEPTION_IF_NULL(tensor);

      nvinfer1::Weights weight;
      weight.values = tensor->data_c();
      weight.type = TrtUtils::GetTrtDtype(tensor->data_type());
      weight.count = tensor->DataSize();
      output_map_[input_node][0] = LayerInput(weight);
    } else {
      nvinfer1::DataType trt_dtype = TrtUtils::GetTrtDtype(AnfAlgo::GetOutputInferDataType(input_node, 0));
      nvinfer1::Dims trt_dims = TrtUtils::GetTrtDims(AnfAlgo::GetOutputInferShape(input_node, 0), true);
      nvinfer1::ITensor *tensor = network_->addInput(input->name().c_str(), trt_dtype, trt_dims);
      output_map_[input_node][0] = LayerInput(tensor);
    }
  }
  return true;
}

bool TrtConverter::InitValueNodeTable() {
  auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(func_graph_);
  MS_EXCEPTION_IF_NULL(kernel_graph);

  for (auto &value_node : kernel_graph->graph_value_nodes()) {
    MS_EXCEPTION_IF_NULL(value_node);
    auto &node_value = value_node->value();
    MS_EXCEPTION_IF_NULL(node_value);

    if (node_value->isa<tensor::Tensor>() || node_value->isa<ValueTuple>()) {
      std::vector<tensor::TensorPtr> tensors;
      TensorValueToTensor(node_value, &tensors);
      for (size_t i = 0; i < tensors.size(); i++) {
        const auto &tensor = tensors[i];
        nvinfer1::Weights weight;
        weight.values = tensor->data_c();
        weight.type = TrtUtils::GetTrtDtype(tensor->data_type());
        weight.count = tensor->DataSize();
        output_map_[value_node][i] = LayerInput(weight);
      }
    }
  }
  return true;
}

bool TrtConverter::RecordLayerOutput(const AnfNodePtr &node, const std::vector<LayerInput> &nv_tensors) {
  if (nv_tensors.size() != AnfAlgo::GetOutputTensorNum(node)) {
    MS_LOG(ERROR) << node->DebugString() << " output num not match. expect: " << AnfAlgo::GetOutputTensorNum(node)
                  << ", while got: " << nv_tensors.size();
    return false;
  }

  for (size_t i = 0; i < nv_tensors.size(); ++i) {
    if (nv_tensors[i].tensor() != nullptr) {
      output_map_[node][i] = nv_tensors[i];
    }
  }
  return true;
}

bool TrtConverter::GetLayerInput(const AnfNodePtr &node, std::vector<LayerInput> *inputs) {
  size_t input_num = AnfAlgo::GetInputTensorNum(node);
  for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
    auto kernel_with_index = AnfAlgo::GetPrevNodeOutput(node, input_idx);

    // todo: Get Real Input rather than TupleGetItem/Depend/MakeTuple

    auto node_iter = output_map_.find(kernel_with_index.first);
    if (node_iter == output_map_.end()) {
      MS_LOG(ERROR) << "node: " << node->DebugString() << " not found.";
      return false;
    }

    auto out_iter = node_iter->second.find(kernel_with_index.second);
    if (out_iter == node_iter->second.end()) {
      MS_LOG(ERROR) << "node: " << node->DebugString() << "output index: " << kernel_with_index.second << " not found.";
      return false;
    }

    inputs->push_back(out_iter->second);
  }
  return true;
}

std::vector<AnfNodePtr> TrtConverter::GetGraphInputs() {
  // get anf-graph inputs without weights
  std::map<std::string, AnfNodePtr> graph_inputs;
  for (const auto &input_node : func_graph_->parameters()) {
    if (!input_node->isa<Parameter>()) {
      continue;
    }

    auto input = input_node->cast<ParameterPtr>();
    if (!AnfAlgo::IsParameterWeight(input)) {
      graph_inputs.insert(std::make_pair(input->name(), input_node));
    }
  }

  // get trt-graph inputs by names
  std::vector<AnfNodePtr> trt_inputs;
  for (int32_t i = 0; i < engine_->getNbBindings(); ++i) {
    if (!engine_->bindingIsInput(i)) {
      continue;
    }
      auto iter = graph_inputs.find(engine_->getBindingName(i));
      if (iter == graph_inputs.end()) {
        MS_LOG(EXCEPTION) << "Get graph inputs failed. input name" << engine_->getBindingName(i);
      }
      trt_inputs.push_back(iter->second);
  }
  return trt_inputs;
}
}  // namespace mindspore::opt