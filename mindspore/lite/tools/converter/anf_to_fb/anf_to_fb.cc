/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "tools/converter/anf_to_fb/anf_to_fb.h"
#include "pipeline/static_analysis/abstract_base.h"
#include "anf_node_parser_registry.h"
#include "src/param_value_lite.h"
#include "ir/primitive_base.h"
#include "src/anf_importer/primitive_value.h"
#include "../quantizer/common_utils.h"

namespace mindspore::lite {
schema::MetaGraphT *AnfToFb::Convert(const FuncGraphPtr &funcGraph) {
  auto cnodes = funcGraph->GetOrderedCnodes();
  auto subGraph = std::make_unique<schema::MetaGraphT>();
  for (const auto &cnode : cnodes) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    std::string opType = primitive->name();
    if (opType == "return") {
      // set graph outputs tensors
      auto inputNode = cnode->input(1);
      if (inputNode->isa<CNode>()) {
        std::string inputName = inputNode->fullname_with_scope();
        auto graphOutput = nodeIdMap[inputName];
        subGraph->outputIndex.emplace_back(graphOutput);
      }
      break;
    }

    auto nodeParser = AnfNodeParserRegistry::GetInstance()->GetNodeParser(opType);
    if (nodeParser == nullptr) {
      MS_LOG(ERROR) << "Find op parser failed, opType: " << opType;
      return nullptr;
    }
    auto node = std::make_unique<schema::CNodeT>();
    node->name = cnode->fullname_with_scope();
    node->nodeType = schema::NodeType_CNode;
    std::vector<schema::TensorT *> outputs;
    nodeParser->Parse(cnode, node.get(), &outputs);
    SetOpInputNode(cnode, subGraph.get(), node.get());
    SetOpOutputNode(outputs, subGraph.get(), node.get());
    subGraph->nodes.emplace_back(std::move(node));
  }
  // set graph input tensors
  for (auto node : graphInputNodes) {
    for (auto input : node->inputIndex) {
      auto tensor = subGraph->allTensors[input].get();
      if (tensor->data.empty()) {
        tensor->nodeType = schema::NodeType_ValueNode;
        // tensor->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
        subGraph->inputIndex.emplace_back(input);
      }
    }
  }
  return subGraph.release();
}

schema::MetaGraphT *AnfToFb::Export(const FuncGraphPtr &funcGraph) {
  auto cnodes = funcGraph->GetOrderedCnodes();
  auto subGraph = std::make_unique<schema::MetaGraphT>();
  for (const auto &cnode : cnodes) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive != nullptr && primitive->name() == "return") {
      // set graph outputs tensors
      auto inputNode = cnode->input(1);
      if (inputNode->isa<CNode>()) {
        std::string inputName = inputNode->fullname_with_scope();
        auto graphOutput = nodeIdMap[inputName];
        subGraph->outputIndex.emplace_back(graphOutput);
      }
      break;
    }

    auto primitive_value = GetValueNode<std::shared_ptr<PrimitiveValue>>(cnode->input(0));
    if (primitive_value == nullptr) {
      MS_LOG(ERROR) << "Primitive_value is nullptr";
      return nullptr;
    }
    auto node = std::make_unique<schema::CNodeT>();
    node->name = cnode->fullname_with_scope();
    node->nodeType = schema::NodeType_CNode;
    auto *lite_primitive = primitive_value->GetPrimitive();
    if (lite_primitive == nullptr) {
      MS_LOG(ERROR) << "Primitive in primitive_value is nullptr";
      return nullptr;
    }
    auto *schema_primitive = lite_primitive->Value();
    if (schema_primitive == nullptr) {
      MS_LOG(ERROR) << "Primitive in primitive_value is nullptr";
      return nullptr;
    }
    node->primitive = std::unique_ptr<schema::PrimitiveT>(primitive_value->GetPrimitive()->Value()->UnPack());
    std::vector<schema::TensorT *> outputs;
    SetOpInputNode(cnode, subGraph.get(), node.get());
    SetOpOutputNode(outputs, subGraph.get(), node.get());
    subGraph->nodes.emplace_back(std::move(node));

    // add quant param
    node->quantType = schema::QuantType_QUANT_NONE;
    auto valuePtr = primitive->GetAttr(kQuantType);
    if (valuePtr != nullptr) {
      node->quantType = schema::QuantType(GetValue<int>(valuePtr));
    }
    if (node->quantType == schema::QuantType_PostTraining) {
      MS_LOG(INFO) << "node: " << node->name << " add QuantParam";
      // activation
      auto activate_index = node->inputIndex[0];
      auto tensor_input = subGraph->allTensors[activate_index].get();
      std::unique_ptr<schema::QuantParamT> quantParamInput = std::unique_ptr<schema::QuantParamT>(new schema::QuantParamT);

      auto valueMaxPtr = primitive->GetAttr(kQuantInputMax);
      auto valueMinPtr = primitive->GetAttr(kQuantInputMin);
      auto valueScalePtr = primitive->GetAttr(kQuantInputScale);
      auto valueZeroPointPtr = primitive->GetAttr(kQuantInputZeroPoint);
      auto valueNarrowPtr = primitive->GetAttr(kQuantInputNarrowRange);
      auto valueBitNumPtr = primitive->GetAttr(kQuantInputBitNum);
      if (valueMaxPtr == nullptr || valueMinPtr == nullptr || valueScalePtr == nullptr ||
          valueZeroPointPtr == nullptr || valueNarrowPtr == nullptr || valueBitNumPtr == nullptr) {
        MS_LOG(WARNING) << "null pointer";
        continue;
      }
      quantParamInput->max = GetValue<double>(valueMaxPtr);
      quantParamInput->min = GetValue<double>(valueMinPtr);;
      quantParamInput->narrowRange = GetValue<bool>(valueNarrowPtr);;
      quantParamInput->scale = GetValue<double>(valueScalePtr);
      quantParamInput->zeroPoint = GetValue<uint32_t>(valueZeroPointPtr);
      tensor_input->quantParams.emplace_back(std::move(quantParamInput));
      // output
      auto output_index = node->outputIndex[0];
      auto tensor_output = subGraph->allTensors[output_index].get();
      std::unique_ptr<schema::QuantParamT> quantParamOutput = std::unique_ptr<schema::QuantParamT>(new schema::QuantParamT);

      valueMaxPtr = primitive->GetAttr(kQuantInputMax);
      valueMinPtr = primitive->GetAttr(kQuantInputMin);
      valueScalePtr = primitive->GetAttr(kQuantInputScale);
      valueZeroPointPtr = primitive->GetAttr(kQuantInputZeroPoint);
      valueNarrowPtr = primitive->GetAttr(kQuantInputNarrowRange);
      valueBitNumPtr = primitive->GetAttr(kQuantInputBitNum);
      if (valueMaxPtr == nullptr || valueMinPtr == nullptr || valueScalePtr == nullptr ||
          valueZeroPointPtr == nullptr || valueNarrowPtr == nullptr || valueBitNumPtr == nullptr) {
        MS_LOG(WARNING) << "null pointer";
        continue;
      }
      quantParamOutput->max = GetValue<double>(valueMaxPtr);
      quantParamOutput->min = GetValue<double>(valueMinPtr);;
      quantParamOutput->narrowRange = GetValue<bool>(valueNarrowPtr);;
      quantParamOutput->scale = GetValue<double>(valueScalePtr);
      quantParamOutput->zeroPoint = GetValue<uint32_t>(valueZeroPointPtr);
      tensor_output->quantParams.emplace_back(std::move(quantParamOutput));
//      // TensorType
//      valuePtr = primitive->GetAttr(kInputTensorDataType);
//      if (valuePtr != nullptr) {
//        MS_LOG(INFO) << "node: " << node->name << " input tensor data type: " << GetValue<int>(valuePtr);
//        for (auto input : node->inputIndex) {
//          auto tensor = subGraph->allTensors[input].get();
//          tensor->dataType = kNumberTypeUInt8;
//        }
//      }
    }
  }
  // set graph input tensors
  for (auto node : graphInputNodes) {
    for (auto input : node->inputIndex) {
      auto tensor = subGraph->allTensors[input].get();
      if (tensor->data.empty()) {
        tensor->nodeType = schema::NodeType_ValueNode;
        // tensor->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
        subGraph->inputIndex.emplace_back(input);
      }
    }
  }
  return subGraph.release();
}

void AnfToFb::SetOpInputNode(const CNodePtr &cnode, schema::MetaGraphT *subGraph, schema::CNodeT *fbNode) {
  if (cnode->inputs().size() <= 1) {
    return;
  }
  std::string cnodeName = cnode->fullname_with_scope();
  bool isGraphInput = true;
  for (int i = 1; i < (int)cnode->inputs().size(); i++) {
    auto inputNode = cnode->input(i);
    if (inputNode->isa<CNode>()) {
      isGraphInput = false;
      std::string inputName = inputNode->fullname_with_scope();
      if (nodeIdMap.find(inputName) != nodeIdMap.end()) {
        fbNode->inputIndex.emplace_back(nodeIdMap[inputName]);
      }
    } else if (inputNode->isa<Parameter>()) {
      auto paramNode = inputNode->cast<ParameterPtr>();
      if (paramNode->name().empty()) {
        paramNode->set_name(cnodeName + "_i:" + std::to_string(i - 1));
      }
      if (nodeIdMap.find(paramNode->name()) != nodeIdMap.end()) {
        fbNode->inputIndex.emplace_back(nodeIdMap[paramNode->name()]);
        continue;
      }
      auto paramTensor = std::make_unique<schema::TensorT>();
      auto abstrct_base = paramNode->abstract();
      if (abstrct_base == nullptr) {
        MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << paramNode->name();
        MS_ASSERT(false);
        return;
      }
      paramTensor->dataType = abstrct_base->GetTypeTrack()->type_id();
      if (!utils::isa<abstract::ShapePtr>(abstrct_base->GetShapeTrack())) {
        MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << paramNode->name();
        MS_ASSERT(false);
        return;
      }
      paramTensor->dims = utils::cast<abstract::ShapePtr>(abstrct_base->GetShapeTrack())->shape();
      auto paramValue = std::dynamic_pointer_cast<ParamValueLite>(paramNode->default_param());
      if (paramValue != nullptr) {
        paramTensor->nodeType = schema::NodeType_ValueNode;
        paramTensor->data.resize(paramValue->tensor_size());
        memcpy(paramTensor->data.data(), paramValue->tensor_addr(), paramValue->tensor_size());
      }
      for (auto& ite : paramValue->quant_param()) {
        auto quantPar = std::make_unique<schema::QuantParamT>();
        quantPar->scale       = ite->scale;
        quantPar->zeroPoint   = ite->zeroPoint;
        quantPar->min         = ite->min;
        quantPar->max         = ite->max;
        quantPar->narrowRange = ite->narrowRange;
        quantPar->inited      = ite->inited;
        quantPar->numBits     = ite->numBits;
        paramTensor->quantParams.emplace_back(std::move(quantPar));
      }      
      nodeIdMap[paramNode->fullname_with_scope()] = subGraph->allTensors.size();
      fbNode->inputIndex.emplace_back(subGraph->allTensors.size());
      subGraph->allTensors.emplace_back(std::move(paramTensor));
    }
  }

  if (isGraphInput) {
    graphInputNodes.emplace_back(fbNode);
  }
}

void AnfToFb::SetOpOutputNode(const std::vector<schema::TensorT *> &outputTensors, schema::MetaGraphT *graph,
                              schema::CNodeT *cnode) {
  std::string cnodeName = cnode->name;
  if (!outputTensors.empty()) {
    int i = 0;
    for (auto outputTensor : outputTensors) {
      std::string name = cnodeName + "_o:" + std::to_string(i);
      nodeIdMap[name] = graph->allTensors.size();
      cnode->outputIndex.emplace_back(graph->allTensors.size());
      graph->allTensors.emplace_back(outputTensor);
      i++;
    }
    return;
  }
  auto msTensor = new schema::TensorT();
  cnode->outputIndex.emplace_back(graph->allTensors.size());
  nodeIdMap[cnodeName] = graph->allTensors.size();
  graph->allTensors.emplace_back(msTensor);
}

schema::MetaGraphT *RunAnfToFb(const FuncGraphPtr &funcGraph) {
  AnfToFb anfToFb;
  return anfToFb.Convert(funcGraph);
}

schema::MetaGraphT *Export(const FuncGraphPtr &funcGraph) {
  AnfToFb anfToFb;
  return anfToFb.Export(funcGraph);
}
}  // namespace mindspore::lite
