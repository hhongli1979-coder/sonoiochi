/**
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

#include "mindspore/lite/schema/inner/ms_generated.h"
#include "mindspore/lite/tools/converter/common/graph_util.h"
#include "mindspore/lite/tools/converter/common/tensor_util.h"
#include "mindspore/lite/tools/converter/common/node_util.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/tools/common/utils.h"

#include <stdlib.h>
#include <time.h>

namespace mindspore {
namespace lite {
OpDefCopyer GetSimpleOpCopyer() {
  return [](std::unique_ptr<OpDefT> &inOpDef) -> std::unique_ptr<OpDefT> {
    std::unique_ptr<OpDefT> newOpDef(new (std::nothrow) OpDefT);
    if (newOpDef == nullptr) {
      //MS_LOG(ERROR)("new OpDefT failed");
      return nullptr;
    }
    newOpDef->name = inOpDef->name;
    newOpDef->quantType = inOpDef->quantType;
    newOpDef->fmkType = inOpDef->fmkType;
    newOpDef->attr.type = inOpDef->attr.type;
    newOpDef->quantParam.clear();
    for (size_t i = 0; i < inOpDef->quantParam.size(); i++) {
      auto &quantParam = inOpDef->quantParam.at(i);
      auto quantParamCopy = CopyQuantParamArrayT(quantParam);
      if (quantParamCopy == nullptr) {
        //MS_LOG(ERROR)("CopyQuantParamArray return nullptr, node: %s", inOpDef->name.c_str());
        return nullptr;
      }
      newOpDef->quantParam.emplace_back(std::move(quantParamCopy));
    }
    return std::move(newOpDef);
  };
}

std::vector<size_t> GetInputNodeIdx(const SubGraphDefT &subGraphDefT, const size_t &nodeIdx, const int inputIndexIdx) {
  return GetInputNodeIdx(subGraphDefT, *(subGraphDefT.nodes.at(nodeIdx).get()), inputIndexIdx);
}

std::vector<size_t> GetInputNodeIdx(const SubGraphDefT &subGraphDefT, const OpDefT &node, const int inputIndexIdx) {
  std::vector<uint32_t> inputIndexes;
  if (inputIndexIdx == -1) {
    inputIndexes = node.inputIndex;
  } else {
    MS_ASSERT(node.inputIndex.size() > inputIndexIdx);
    inputIndexes.emplace_back(node.inputIndex.at(inputIndexIdx));
  }
  std::set<size_t> inputNodeIdx;
  for (uint32_t inputIdx : inputIndexes) {
    auto linkedPreIdx = GetLinkedPreIdx(subGraphDefT, inputIdx);
    inputNodeIdx.insert(linkedPreIdx.begin(), linkedPreIdx.end());
  }
  std::vector<size_t> ret;
  ret.insert(ret.end(), inputNodeIdx.begin(), inputNodeIdx.end());
  return ret;
}

std::vector<size_t> GetOutputNodeIdx(const SubGraphDefT &subGraphDefT, const size_t &nodeIdx,
                                     const int outputIndexIdx) {
  return GetOutputNodeIdx(subGraphDefT, *(subGraphDefT.nodes.at(nodeIdx).get()), outputIndexIdx);
}

std::vector<size_t> GetOutputNodeIdx(const SubGraphDefT &subGraphDefT, const OpDefT &node, const int outputIndexIdx) {
  std::vector<uint32_t> outputIndexes;
  if (outputIndexIdx == -1) {
    outputIndexes = node.outputIndex;
  } else {
    MS_ASSERT(node.outputIndex.size() > outputIndexIdx);
    outputIndexes.emplace_back(node.outputIndex.at(outputIndexIdx));
  }
  std::set<size_t> outputNodeIdx;
  for (uint32_t outputIdx : outputIndexes) {
    auto linkedPostIdx = GetLinkedPostIdx(subGraphDefT, outputIdx);
    outputNodeIdx.insert(linkedPostIdx.begin(), linkedPostIdx.end());
  }
  std::vector<size_t> ret;
  ret.insert(ret.end(), outputNodeIdx.begin(), outputNodeIdx.end());
  return ret;
}

std::vector<size_t> GetLinkedPreIdx(const SubGraphDefT &subGraphDefT, const size_t &tensorIdx) {
  std::vector<size_t> preNodeIdx;
  for (size_t i = 0; i < subGraphDefT.nodes.size(); i++) {
    auto &oldNode = subGraphDefT.nodes.at(i);
    if (oldNode == nullptr) {
      continue;
    }
    auto outputIndexes = oldNode->outputIndex;
    if (IsContain<uint32_t>(outputIndexes, tensorIdx)) {
      preNodeIdx.emplace_back(i);
    }
  }
  return std::move(preNodeIdx);
}

std::vector<size_t> GetLinkedPostIdx(const SubGraphDefT &subGraphDefT, const size_t &tensorIdx) {
  std::vector<size_t> postNodeIdx;
  for (size_t i = 0; i < subGraphDefT.nodes.size(); i++) {
    auto &oldNode = subGraphDefT.nodes.at(i);
    if (oldNode == nullptr) {
      continue;
    }
    auto inputIndexes = oldNode->inputIndex;
    if (IsContain<uint32_t>(inputIndexes, tensorIdx)) {
      postNodeIdx.emplace_back(i);
    }
  }
  return std::move(postNodeIdx);
}

STATUS IsolateNode(SubGraphDefT *subGraph, OpDefT *node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  size_t nodeIdx = 0;
  for (size_t i = 0; i < subGraph->nodes.size(); i++) {
    auto &inNode = subGraph->nodes.at(i);
    MS_ASSERT(inNode != nullptr);
    if (inNode->name == node->name) {
      nodeIdx = i;
      break;
    }
  }
  auto inputTensorIdxes = node->inputIndex;
  auto outputTensorIdxes = node->outputIndex;
  auto preNodeIdxes = GetInputNodeIdx(*subGraph, nodeIdx);
  if (inputTensorIdxes.empty()) {
    //MS_LOG(ERROR)("Node %s should has no inputs", node->name.c_str());
    return RET_ERROR;
  }
  if (outputTensorIdxes.size() != 1) {
    //MS_LOG(ERROR)("FakeQuantNode %s should has 1 output, in fact: %zu", node->name.c_str(), outputTensorIdxes.size());
    return RET_ERROR;
  }
  auto inDataTensorIdx = inputTensorIdxes.front();
  auto outDataTensorIdx = outputTensorIdxes.front();

  MS_ASSERT(subGraph->allTensors.size() > inDataTensorIdx);
  auto &inDataTensor = subGraph->allTensors.at(inDataTensorIdx);
  MS_ASSERT(inDataTensor != nullptr);
  auto inDataShape = inDataTensor->dims;
  auto &gOutTensorIdx = subGraph->outputIndex;
  for (auto iter = gOutTensorIdx.begin(); iter != gOutTensorIdx.end(); iter++) {
    if (*iter == outDataTensorIdx) {
      *iter = inDataTensorIdx;
      break;
    }
  }

  // find poseNode
  auto postNodeIdxes = GetOutputNodeIdx(*subGraph, nodeIdx, 0);
  for (auto postNodeIdx : postNodeIdxes) {
    MS_ASSERT(subGraph->nodes.size() > postNodeIdx);
    auto &postNode = subGraph->nodes.at(postNodeIdx);
    MS_ASSERT(postNode != nullptr);
    for (auto iter = postNode->inputIndex.begin(); iter != postNode->inputIndex.end(); iter++) {
      if (*iter == outDataTensorIdx) {
        *iter = inDataTensorIdx;
        break;
      }
    }
  }

  // todo whether need to remove weightInputTensores
  // remove all node's outputTensors
  RemoveTensor(subGraph, outputTensorIdxes);
  node->inputIndex.clear();
  node->outputIndex.clear();

  return RET_OK;
}

STATUS IsolateOneWayNode(GraphDefT *graph, size_t subGraphIdx, size_t nodeIdx, bool removeTensor) {
  MS_ASSERT(graph != nullptr);
  if (graph->subgraphs.size() <= subGraphIdx) {
    //MS_LOG(ERROR)("subGraphIdx out of range: %zu", subGraphIdx);
    return RET_PARAM_INVALID;
  }
  return IsolateOneWayNode(graph->subgraphs.at(subGraphIdx).get(), nodeIdx, removeTensor);
}

STATUS IsolateOneWayNode(SubGraphDefT *subGraph, size_t nodeIdx, bool removeTensor) {
  MS_ASSERT(subGraph != nullptr);
  if (subGraph->nodes.size() <= nodeIdx) {
    //MS_LOG(ERROR)("nodeIdx out of range: %zu", nodeIdx);
    return RET_PARAM_INVALID;
  }

  OpDefT *node = subGraph->nodes.at(nodeIdx).get();
  auto inputTensorIdxes = node->inputIndex;
  auto outputTensorIdxes = node->outputIndex;
  auto preNodeIdxes = GetInputNodeIdx(*subGraph, nodeIdx);
  if (preNodeIdxes.size() > 1 || outputTensorIdxes.size() > 1) {
    //MS_LOG(ERROR)("Only support node who has no more than one input and one output");
    return RET_ERROR;
  }
  if (inputTensorIdxes.empty()) {
    //MS_LOG(ERROR)("Error, %zuth node has no input tensor", nodeIdx);
    return RET_ERROR;
  }
  auto inDataTensorIdx = inputTensorIdxes.front();
  if (!outputTensorIdxes.empty()) {
    auto outDataTensorIdx = outputTensorIdxes.front();
    MS_ASSERT(subGraph->allTensors.size() > inDataTensorIdx);
    MS_ASSERT(subGraph->allTensors.at(inDataTensorIdx) != nullptr);
    auto inDataShape = subGraph->allTensors.at(inDataTensorIdx)->dims;
    auto &gOutTensorIdx = subGraph->outputIndex;
    for (auto iter = gOutTensorIdx.begin(); iter != gOutTensorIdx.end(); iter++) {
      if (*iter == outDataTensorIdx) {
        *iter = inDataTensorIdx;
        break;
      }
    }
    // find poseNode
    auto postNodeIdxes = GetOutputNodeIdx(*subGraph, nodeIdx, 0);
    for (auto postNodeIdx : postNodeIdxes) {
      MS_ASSERT(subGraph->nodes.size() > postNodeIdx);
      auto &postNode = subGraph->nodes.at(postNodeIdx);
      MS_ASSERT(postNode != nullptr);
      for (auto iter = postNode->inputIndex.begin(); iter != postNode->inputIndex.end(); iter++) {
        if (*iter == outDataTensorIdx) {
          *iter = inDataTensorIdx;
          break;
        }
      }
    }
  }

  if (removeTensor) {
    // now all node's outputTensors are useless
    // remove all node's outputTensors
    auto status = RemoveTensor(subGraph, outputTensorIdxes);
    if (status != RET_OK) {
      //MS_LOG(ERROR)("RemoveOutputTensors of node %s failed", node->name.c_str());
      return RET_ERROR;
    }
  }
  node->inputIndex.clear();
  node->outputIndex.clear();
  return RET_OK;
}

STATUS IsolateOneWayNode(SubGraphDefT *subGraph, OpDefT *node, bool removeTensor) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  bool isSubNode = false;
  size_t nodeIdx = 0;
  for (size_t i = 0; i < subGraph->nodes.size(); i++) {
    auto &inNode = subGraph->nodes.at(i);
    if (inNode->name == node->name) {
      isSubNode = true;
      nodeIdx = i;
      break;
    }
  }
  if (!isSubNode) {
    //MS_LOG(ERROR)("Node %s is not in subGraph %s", node->name.c_str(), subGraph->name.c_str());
    return RET_PARAM_INVALID;
  } else {
    return IsolateOneWayNode(subGraph, nodeIdx, removeTensor);
  }
}

STATUS RemoveTensor(SubGraphDefT *subGraph, std::vector<uint32_t> toDeleteTensorIdxes, bool forceDelete) {
  for (auto iter = toDeleteTensorIdxes.begin(); iter != toDeleteTensorIdxes.end();) {
    uint32_t deleteIdx = *iter;
    if (!forceDelete) {
      if (GetRefCount(subGraph, deleteIdx) > 1) {
        iter++;
        continue;
      }
    }
    // update graph input indexes
    for (auto gInIdx = subGraph->inputIndex.begin(); gInIdx != subGraph->inputIndex.end(); gInIdx++) {
      if (*gInIdx > deleteIdx) {
        (*gInIdx)--;
      }
    }
    // update graph output indexes
    for (auto gOutIdx = subGraph->outputIndex.begin(); gOutIdx != subGraph->outputIndex.end(); gOutIdx++) {
      if (*gOutIdx > deleteIdx) {
        (*gOutIdx)--;
      }
    }
    // update nodes indexes
    for (auto nodeIter = subGraph->nodes.begin(); nodeIter != subGraph->nodes.end(); nodeIter++) {
      // update nodes input indexes
      UpdateNodeIndex((*nodeIter).get(), deleteIdx);
    }
    // update deleteTensorIdx
    for (auto selfIt = toDeleteTensorIdxes.begin(); selfIt != toDeleteTensorIdxes.end(); selfIt++) {
      if (*selfIt > deleteIdx) {
        (*selfIt)--;
      }
    }
    subGraph->allTensors.erase(subGraph->allTensors.begin() + deleteIdx);
    iter = toDeleteTensorIdxes.erase(iter);
  }
  return RET_OK;
}

STATUS UpdateNodeIndex(OpDefT *node, uint32_t deleteIdx) {
  for (auto inIdxIt = node->inputIndex.begin(); inIdxIt != node->inputIndex.end();) {
    if (*inIdxIt == deleteIdx) {
      inIdxIt = node->inputIndex.erase(inIdxIt);
    } else {
      if (*inIdxIt > deleteIdx) {
        (*inIdxIt)--;
      }
      inIdxIt++;
    }
  }
  // update nodes output indexes
  for (auto outIdxIt = node->outputIndex.begin(); outIdxIt != node->outputIndex.end();) {
    if (*outIdxIt == deleteIdx) {
      outIdxIt = node->outputIndex.erase(outIdxIt);
    } else {
      if (*outIdxIt > deleteIdx) {
        (*outIdxIt)--;
      }
      outIdxIt++;
    }
  }
  return RET_OK;
}

STATUS AddTensor2Node(SubGraphDefT *subGraph, uint32_t nodeIdx, std::unique_ptr<TensorDefT> tensor, InsertPlace place) {
  if (nodeIdx >= subGraph->nodes.size()) {
    //MS_LOG(ERROR)("nodeIdx out of range: %du", nodeIdx);
    return RET_PARAM_INVALID;
  }
  subGraph->allTensors.emplace_back(std::move(tensor));
  uint32_t newTensorIdx = subGraph->allTensors.size() - 1;
  auto node = subGraph->nodes.at(nodeIdx).get();
  if (place == kBefore) {
    node->inputIndex.emplace_back(newTensorIdx);
  } else {
    node->outputIndex.emplace_back(newTensorIdx);
  }
  return RET_OK;
}

STATUS ReplaceTensorOfNode(SubGraphDefT *subGraph, uint32_t nodeIdx, uint32_t inTensorIdx,
                           std::unique_ptr<TensorDefT> tensor) {
  if (nodeIdx >= subGraph->nodes.size()) {
    //MS_LOG(ERROR)("nodeIdx out of range: %du", nodeIdx);
    return RET_PARAM_INVALID;
  }
  auto node = subGraph->nodes.at(nodeIdx).get();
  if (inTensorIdx >= subGraph->allTensors.size()) {
    //MS_LOG(ERROR)("inTensorIdx out of range: %du", nodeIdx);
    return RET_PARAM_INVALID;
  }
  if (!IsContain(node->inputIndex, inTensorIdx)) {
    //MS_LOG(ERROR)("inTensorIdx(%du) is not a inputIdx of node(%du)", inTensorIdx, nodeIdx);
    return RET_PARAM_INVALID;
  }
  subGraph->allTensors.at(inTensorIdx).swap(tensor);
  return RET_OK;
}

NodeIter InsertNode(std::unique_ptr<SubGraphDefT> &subGraph, uint32_t existNodeIdx, InsertPlace place,
                    size_t inoutIndex, std::unique_ptr<OpDefT> toAddNode, STATUS &errorCode, OpDefCopyer opDefCopyer) {
  if (existNodeIdx >= subGraph->nodes.size()) {
    //MS_LOG(ERROR)("nodeIdx out of range: %du", existNodeIdx);
    return subGraph->nodes.end();
  }
  auto nodeIter = subGraph->nodes.begin() + existNodeIdx;
  MS_ASSERT(nodeIter != subGraph->nodes.begin());
  MS_ASSERT((*nodeIter) != nullptr);
  return InsertNode(subGraph, nodeIter, place, inoutIndex, std::move(toAddNode), errorCode);
}

NodeIter InsertNode(std::unique_ptr<SubGraphDefT> &subGraph, NodeIter existNodeIter, InsertPlace place,
                    size_t inoutIndexIdx, std::unique_ptr<OpDefT> toAddNode, STATUS &errorCode,
                    OpDefCopyer opDefCopyer) {
  if (place == kBefore) {
    return InsertNodeBefore(subGraph, existNodeIter, inoutIndexIdx, std::move(toAddNode), errorCode, opDefCopyer);
  } else if (place == kAfter) {
    return InsertNodeAfter(subGraph, existNodeIter, inoutIndexIdx, std::move(toAddNode), errorCode, opDefCopyer);
  } else {
    //MS_LOG(ERROR)("Invalid InsertPlace : %d", place);
    return subGraph->nodes.end();
  }
}

NodeIter InsertNodeBefore(std::unique_ptr<SubGraphDefT> &subGraph, NodeIter existNodeIter, size_t inputIndexIdx,
                          std::unique_ptr<OpDefT> toAddNodeIn, STATUS &errorCode, OpDefCopyer opDefCopyer) {
  auto &existNode = *existNodeIter;
  MS_ASSERT(existNode != nullptr);
  MS_ASSERT(existNode->inputIndex.size() > inputIndexIdx);
  MS_ASSERT(toAddNodeIn != nullptr);
  auto preTensorIdx = existNode->inputIndex.at(inputIndexIdx);
  MS_ASSERT(subGraph->allTensors.size() > preTensorIdx);

  auto preNodeIdxes = GetInputNodeIdx(*subGraph, *(existNode.get()), inputIndexIdx);
  if (preNodeIdxes.empty()) {
    auto &preTensor = subGraph->allTensors.at(preTensorIdx);
    MS_ASSERT(preTensor != nullptr);
    auto toAddTensor = CopyTensorDefT(preTensor);
    if (toAddTensor == nullptr) {
      //MS_LOG(ERROR)("Copy TensorDefT failed");
      errorCode = RET_NULL_PTR;
      return subGraph->nodes.end();
    }
    preTensor->refCount = 0;
    preTensor->data.clear();
    subGraph->allTensors.emplace_back(std::move(toAddTensor));
    size_t toAddTensorIdx = subGraph->allTensors.size() - 1;
    auto toAddNode = opDefCopyer(toAddNodeIn);
    if (toAddNode == nullptr) {
      //MS_LOG(ERROR)("copy toAddNodeIn failed");
      errorCode = RET_NULL_PTR;
      return subGraph->nodes.end();
    }
    toAddNode->inputIndex.clear();
    toAddNode->inputIndex.push_back(toAddTensorIdx);
    toAddNode->outputIndex.clear();
    toAddNode->outputIndex.push_back(preTensorIdx);
    for (auto iter = subGraph->inputIndex.begin(); iter != subGraph->inputIndex.end(); iter++) {
      if (*iter == preTensorIdx) {
        *iter = toAddTensorIdx;
        break;
      }
    }
    existNodeIter = subGraph->nodes.insert(existNodeIter, std::move(toAddNode));
    existNodeIter++;
  } else {
    std::vector<std::unique_ptr<OpDefT>> toAddNodes;
    int i = 0;
    for (size_t preNodeIdx : preNodeIdxes) {
      MS_ASSERT(subGraph->nodes.size() > preNodeIdx);
      auto &preNode = subGraph->nodes.at(preNodeIdx);
      MS_ASSERT(preNode != nullptr);
      auto &preTensor = subGraph->allTensors.at(preTensorIdx);
      MS_ASSERT(preTensor != nullptr);
      auto toAddTensor = CopyTensorDefT(preTensor);
      if (toAddTensor == nullptr) {
        errorCode = RET_NULL_PTR;
        //MS_LOG(ERROR)("Copy TensorDefT failed");
        return subGraph->nodes.end();
      }
      subGraph->allTensors.emplace_back(std::move(toAddTensor));
      size_t toAddTensorIdx = subGraph->allTensors.size() - 1;
      auto toAddNode = opDefCopyer(toAddNodeIn);
      if (toAddNode == nullptr) {
        //MS_LOG(ERROR)("copy toAddNodeIn failed");
        errorCode = RET_NULL_PTR;
        return subGraph->nodes.end();
      }
      toAddNode->name = toAddNodeIn->name + "_" + std::to_string(i++);
      toAddNode->inputIndex.clear();
      toAddNode->inputIndex.push_back(preTensorIdx);
      toAddNode->outputIndex.clear();
      toAddNode->outputIndex.push_back(toAddTensorIdx);
      for (auto iter = existNode->inputIndex.begin(); iter != existNode->inputIndex.end(); iter++) {
        if (*iter == preTensorIdx) {
          *iter = toAddTensorIdx;
          break;
        }
      }
      toAddNodes.emplace_back(std::move(toAddNode));
    }
    for (auto &toAddNode : toAddNodes) {
      existNodeIter = subGraph->nodes.insert(existNodeIter, std::move(toAddNode));
      existNodeIter++;
    }
  }
  errorCode = RET_OK;
  return existNodeIter;
}

NodeIter InsertNodeAfter(std::unique_ptr<SubGraphDefT> &subGraph, NodeIter existNodeIter, size_t outputIndexIdx,
                         std::unique_ptr<OpDefT> toAddNodeIn, STATUS &errorCode, OpDefCopyer opDefCopyer) {
  auto &existNode = *existNodeIter;
  MS_ASSERT(existNode != nullptr);
  MS_ASSERT(existNode->outputIndex.size() > outputIndexIdx);
  MS_ASSERT(toAddNodeIn != nullptr);
  auto postTensorIdx = existNode->outputIndex.at(outputIndexIdx);
  MS_ASSERT(subGraph->allTensors.size() > postTensorIdx);

  auto postNodeIdxes = GetOutputNodeIdx(*subGraph, *(existNode.get()), outputIndexIdx);
  if (postNodeIdxes.empty()) {
    auto &postTensor = subGraph->allTensors.at(postTensorIdx);
    MS_ASSERT(postTensor != nullptr);
    auto toAddTensor = CopyTensorDefT(postTensor);
    if (toAddTensor == nullptr) {
      //MS_LOG(ERROR)("Copy TensorDefT failed");
      errorCode = RET_NULL_PTR;
      return subGraph->nodes.end();
    }
    subGraph->allTensors.emplace_back(std::move(toAddTensor));
    size_t toAddTensorIdx = subGraph->allTensors.size() - 1;
    auto toAddNode = opDefCopyer(toAddNodeIn);
    if (toAddNode == nullptr) {
      //MS_LOG(ERROR)("copy toAddNodeIn failed");
      errorCode = RET_NULL_PTR;
      return subGraph->nodes.end();
    }
    toAddNode->inputIndex.clear();
    toAddNode->inputIndex.push_back(postTensorIdx);
    toAddNode->outputIndex.clear();
    toAddNode->outputIndex.push_back(toAddTensorIdx);
    for (auto iter = subGraph->outputIndex.begin(); iter != subGraph->outputIndex.end(); iter++) {
      if (*iter == postTensorIdx) {
        *iter = toAddTensorIdx;
        break;
      }
    }
    existNodeIter = subGraph->nodes.insert(existNodeIter, std::move(toAddNode));
    existNodeIter++;
  } else {
    std::vector<std::unique_ptr<OpDefT>> toAddNodes;
    int i = 0;
    for (size_t postNodeIdx : postNodeIdxes) {
      MS_ASSERT(subGraph->nodes.size() > postNodeIdx);
      auto &postNode = subGraph->nodes.at(postNodeIdx);
      MS_ASSERT(postNode != nullptr);
      auto &postTensor = subGraph->allTensors.at(postTensorIdx);
      MS_ASSERT(postTensor != nullptr);
      auto toAddTensor = CopyTensorDefT(postTensor);
      if (toAddTensor == nullptr) {
        //MS_LOG(ERROR)("Copy TensorDefT failed");
        errorCode = RET_NULL_PTR;
        return subGraph->nodes.end();
      }
      subGraph->allTensors.emplace_back(std::move(toAddTensor));
      size_t toAddTensorIdx = subGraph->allTensors.size() - 1;
      auto toAddNode = opDefCopyer(toAddNodeIn);
      if (toAddNode == nullptr) {
        //MS_LOG(ERROR)("copy toAddNodeIn failed");
        errorCode = RET_NULL_PTR;
        return subGraph->nodes.end();
      }
      toAddNode->name = toAddNodeIn->name + "_" + std::to_string(i++);
      toAddNode->inputIndex.clear();
      toAddNode->inputIndex.push_back(postTensorIdx);
      toAddNode->outputIndex.clear();
      toAddNode->outputIndex.push_back(toAddTensorIdx);
      MS_ASSERT(IsContain(postNode->inputIndex, postTensorIdx));
      for (auto iter = postNode->inputIndex.begin(); iter != postNode->inputIndex.end(); iter++) {
        if (*iter == postTensorIdx) {
          *iter = toAddTensorIdx;
          break;
        }
      }
      toAddNodes.emplace_back(std::move(toAddNode));
    }
    for (auto &toAddNode : toAddNodes) {
      existNodeIter = subGraph->nodes.insert(existNodeIter, std::move(toAddNode));
      existNodeIter++;
    }
  }
  errorCode = RET_OK;
  return existNodeIter;
}

STATUS ValidateFileStr(const std::string &modelFile, std::string fileType) {
  if (modelFile.size() > fileType.size()) {
    if (modelFile.substr(modelFile.size() - fileType.size()) == fileType) {
      return RET_OK;
    } else {
      return RET_ERROR;
    }
  } else {
    return RET_ERROR;
  }
}

std::string GetModelName(const std::string &modelFile) {
  std::string modelName = modelFile;
  modelName = modelName.substr(modelName.find_last_of('/') + 1);
  modelName = modelName.substr(0, modelName.find_last_of('.'));

  srand((unsigned)time(NULL));
  modelName = modelName + std::to_string(rand());

  return modelName;
}

// OpGraphT *OpGraphT::Build(const SubGraphDefT *subGraphDef) {
//   if (subGraphDef == nullptr) {
//     //MS_LOG(ERROR)("subGraphDef is nullptr");
//     return nullptr;
//   }
//   auto graph = std::unique_ptr<OpGraphT>(new OpGraphT());
//   if (graph == nullptr) {
//     //MS_LOG(ERROR)("malloc opgraph failed");
//     return nullptr;
//   }

//   auto &opDefs = subGraphDef->nodes;

//   for (auto &opDef : opDefs) {
//     auto ret = graph->AddEdge(opDef.get(), &opDefs);
//     if (ret != RET_OK) {
//       //MS_LOG(ERROR)("%s add edge failed. ret:%d", opDef->name.c_str(), ret);
//       return nullptr;
//     }
//   }

//   return graph.release();
// }

// int OpGraphT::AddEdge(const mindspore::lite::OpDefT *srcNodeDef,
//                       const std::vector<std::unique_ptr<mindspore::lite::OpDefT>> *nodeDefs) {
//   MS_ASSERT(srcNodeDef != nullptr);
//   MS_ASSERT(nodeDefs != nullptr);
//   NODE_ID srcId = std::string(srcNodeDef->name);
//   // for single op condition
//   AddNode(srcId);
//   for (auto index : srcNodeDef->outputIndex) {
//     for (auto &dstNodeDef : *nodeDefs) {
//       bool find = false;
//       auto inputIndex = dstNodeDef->inputIndex;
//       if (std::any_of(inputIndex.begin(), inputIndex.end(), [&index](int i) { return i == index; })) {
//         find = true;
//       }

//       if (!find) {
//         continue;
//       }
//       NODE_ID dstId = std::string(dstNodeDef->name.c_str());
//       auto ret = AddEdge(srcId, dstId);
//       if (ret != RET_OK) {
//         return ret;
//       }
//     }
//   }
//   return RET_OK;
// }

// int OpGraphT::AddEdge(NODE_ID srcId, NODE_ID dstId) {
//   auto srcNode = AddNode(srcId);
//   if (srcNode == nullptr) {
//     //MS_LOG(ERROR)("add srcNode failed");
//     return RET_ERROR;
//   }
//   srcNode->AddOutEdge(dstId);
//   auto dstNode = AddNode(dstId);
//   if (dstNode == nullptr) {
//     //MS_LOG(ERROR)("add dstNode failed");
//     return RET_ERROR;
//   }
//   dstNode->AddInEdge(srcId);
//   return RET_OK;
// }

// OpGraphT::~OpGraphT() {
//   for (auto iter : nodes) {
//     delete iter.second;
//   }
//   nodes.clear();
// }
}  // namespace predict
}  // namespace mindspore
