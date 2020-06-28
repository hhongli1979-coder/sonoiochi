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

#include "tf_format_trans_pass.h"
#include "converter/common/tensor_util.h"
#include <deque>
namespace mindspore {
namespace predict {
TransformAxisRegister *TransformAxisRegister::getInstance() {
  static TransformAxisRegister _instance;
  return &_instance;
}

#define REG_TRANSFORM(clazz, DT) _registerMap[#clazz] = new TransformAxis<clazz##T, DT>();
#define REG_TRANSFORMList(clazz, DT) _registerMap[#clazz] = new TransformAxisList<clazz##T, DT>();
#define REG_TRANSFORMPad() _registerMap["Pad"] = new TransformAxisPadOp();
#define REG_TRANSFORMSlice() _registerMap["Slice"] = new TransformAxisSliceOp();
#define REG_TRANSFORMStridedSlice() _registerMap["StridedSlice"] = new TransformAxisStridedSliceOp();
#define REG_TRANSFORMSplit() _registerMap["Split"] = new TransformAxisStridedSplitOp();
#define REG_TRANSFORMReshape() _registerMap["Reshape"] = new TransformAxisReshapeOp();

TransformAxisRegister::TransformAxisRegister() {
  REG_TRANSFORM(Concat, int32_t);
  REG_TRANSFORM(FullConnection, int32_t);
  REG_TRANSFORM(ArgMax, int32_t);
  REG_TRANSFORM(ArgMin, int32_t);
  REG_TRANSFORM(Stack, int32_t);
  REG_TRANSFORM(CaffeCrop, int64_t);
  REG_TRANSFORM(Gather, int32_t);
  REG_TRANSFORM(Unstack, int32_t);

  REG_TRANSFORMList(SoftMax, int32_t);
  REG_TRANSFORMList(BiasAdd, int32_t);
  REG_TRANSFORMList(Mean, int32_t);
  REG_TRANSFORMList(Squeeze, int32_t);
  REG_TRANSFORMList(Unsqueeze, int32_t);
  REG_TRANSFORMList(L2Norm, int32_t);
  REG_TRANSFORMList(Reverse, int32_t);

  REG_TRANSFORMPad();
  REG_TRANSFORMSlice();
  REG_TRANSFORMStridedSlice();
  REG_TRANSFORMSplit();
  REG_TRANSFORMReshape();
}

TransformAxisRegister::~TransformAxisRegister() {
  for (auto it : _registerMap) {
    delete it.second;
  }
  _registerMap.clear();
}

TransformAxisBase *TransformAxisRegister::GetTransformAxis(const std::string &opType) {
  auto transform = _registerMap[opType];
  if (transform == nullptr) {
    return nullptr;
  }

  return transform;
}

NCHWNode *FindLastNCHWNode::AddNode(const NODE_ID name, OpDefT *opDefT) {
  auto ptr = nodesIndex.find(name);
  if (ptr != nodesIndex.end()) {
    return ptr->second;
  }
  NCHWNode *node = new NCHWNode(name, opDefT);
  nodesIndex[name] = node;
  nodes.push_back(node);
  return node;
}

NCHWNode *FindLastNCHWNode::GetNode(const NODE_ID name) {
  auto ptr = nodesIndex.find(name);
  if (ptr != nodesIndex.end()) {
    return ptr->second;
  }
  return nullptr;
}

void FindLastNCHWNode::AddEdge(const std::string dstName, const std::string srcName) {
  NCHWNode *dst = AddNode(dstName, nullptr);
  NCHWNode *src = AddNode(srcName, nullptr);
  dst->inEdges.insert(src);
  src->outEdges.insert(dst);
}

std::unordered_set<NCHWNode *> FindLastNCHWNode::GetInputNode(std::unique_ptr<SubGraphDefT> &subGraph) {
  MS_ASSERT(subGraph != nullptr);
  std::unordered_set<NCHWNode *> inputNodes;
  auto graphIdxes = subGraph->inputIndex;
  for (const auto &idx : graphIdxes) {
    auto graphInNodeIdxes = GetLinkedPostIdx(*(subGraph.get()), idx);
    for (auto &nodeIdx : graphInNodeIdxes) {
      MS_ASSERT(subGraph->nodes.size() > nodeIdx);
      auto &node = subGraph->nodes.at(nodeIdx);
      MS_ASSERT(node != nullptr);
      auto nchwNode = GetNode(node->name);
      if (nchwNode == nullptr) {
        MS_LOGE("Can not find nchwNode : %s", node->name.c_str());
        inputNodes.clear();
        return inputNodes;
      }
      inputNodes.insert(nchwNode);
    }
  }
  return inputNodes;
}

//  todo
std::unordered_set<NCHWNode *> FindLastNCHWNode::GetOutputNode() {
  std::unordered_set<NCHWNode *> outputNodes;
  for (const auto &iter : nodes) {
    if (iter->outEdges.empty()) {
      outputNodes.insert(iter);
    }
  }
  return outputNodes;
}

bool FindLastNCHWNode::HasPostNchwNode(NCHWNode *node) {
  if (node->hasPostNCHWNode != kNotSet) {
    auto ret = node->hasPostNCHWNode == kHas;
    node->transformFlag = ret;
    return ret;
  }
  auto postNodes = node->outEdges;
  if (postNodes.empty()) {
    if (node->isNCHW) {
      node->hasPostNCHWNode = kHas;
      node->transformFlag = true;
      return true;
    } else {
      node->hasPostNCHWNode = kHasNot;
      node->transformFlag = false;
      return false;
    }
  }

  bool flag = false;
  for (auto postNode : postNodes) {
    flag |= HasPostNchwNode(postNode);
  }
  flag |= node->isNCHW;
  if (flag) {
    node->hasPostNCHWNode = kHas;
    node->transformFlag = true;
  } else {
    node->hasPostNCHWNode = kHasNot;
    node->transformFlag = false;
  }
  return flag;
}

int FindLastNCHWNode::FindLastNCHWNodes(std::unique_ptr<SubGraphDefT> &subGraph) {
  MS_ASSERT(subGraph != nullptr);
  opGraphT = OpGraphT::Build(subGraph.get());
  if (opGraphT == nullptr) {
    MS_LOGE("Build OpGraphT return nullptr");
    return RET_ERROR;
  }

  for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
    auto opNode = opGraphT->GetNode((*iter)->name);
    AddNode((*iter)->name, (*iter).get());
    for (const auto &inAnchor : opNode->GetAllInEdges()) {
      AddEdge((*iter)->name, inAnchor);
    }
  }
  // set hasPostNCHWNode and transformFlag for every node
  for (auto node : GetInputNode(subGraph)) {
    bool hasPostNchw = HasPostNchwNode(node);
    node->hasPostNCHWNode = hasPostNchw ? kHas : kHasNot;
    node->transformFlag = hasPostNchw;
  }

  // transform axis
  for (auto node : nodes) {
    if (node->transformFlag) {
      AxisTransform(subGraph, node->opDefT);
    }
  }
  // insert transposeNode
  for (auto node : nodes) {
    MS_ASSERT(node->hasPostNCHWNode != kNotSet);
    if (node->hasPostNCHWNode == kHas) {
      continue;
    }
    auto preNodes = node->inEdges;
    for (auto preNode : preNodes) {
      MS_ASSERT(preNode->hasPostNCHWNode != kNotSet);
      if (preNode->hasPostNCHWNode == kHas) {
        auto status = AddTranspostNode(subGraph, preNode->opDefT, node->opDefT);
        if (status != RET_OK) {
          MS_LOGE("AddTranspostNode failed: %d", status);
          return status;
        }
      }
    }
  }
  for (auto outputNode : GetOutputNode()) {
    MS_ASSERT(outputNode->hasPostNCHWNode != kNotSet);
    if (outputNode->hasPostNCHWNode == kHas) {
      auto status = AddTranspostNode(subGraph, outputNode->opDefT, nullptr);
      if (status != RET_OK) {
        MS_LOGE("AddTranspostNode failed: %d", status);
        return status;
      }
    }
  }
  for (auto inputNode : GetInputNode(subGraph)) {
    MS_ASSERT(inputNode->hasPostNCHWNode != kNotSet);
    if (inputNode->hasPostNCHWNode == kHasNot) {
      auto status = AddTranspostNode(subGraph, nullptr, inputNode->opDefT);
      if (status != RET_OK) {
        MS_LOGE("AddTranspostNode failed: %d", status);
        return status;
      }
    }
  }
  return RET_OK;
}

std::unique_ptr<OpDefT> FindLastNCHWNode::CreateOpDefT(const std::string &name) {
  auto transNode = std::unique_ptr<OpDefT>(new (std::nothrow) OpDefT);
  if (transNode == nullptr) {
    MS_LOGE("new TransNode failed");
    return nullptr;
  }
  transNode->fmkType = FmkType_TF;
  transNode->name = name;
  transNode->attr.type = OpT_Nchw2Nhwc;
  return transNode;
}

FindLastNCHWNode::~FindLastNCHWNode() {
  for (auto &node : nodesIndex) {
    delete node.second;
  }
  delete opGraphT;
}

void FindLastNCHWNode::AxisTransform(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *opDefT) {
  if (opDefT == nullptr) {
    return;
  }
  if (opDefT->fmkType != FmkType_TF) {
    return;
  }
  auto transform = TransformAxisRegister::getInstance()->GetTransformAxis(GetOpTypeName(*opDefT));
  if (transform != nullptr) {
    transform->Run(subGraph, opDefT);
  }
}

int FindLastNCHWNode::AddTranspostNode(std::unique_ptr<SubGraphDefT> &subGraph, OpDefT *src, OpDefT *dst) {
  std::string nodeName = "";
  if (src != nullptr) {
    nodeName += src->name;
  } else {
    nodeName += "GraphInput";
  }
  nodeName += "_nchw2nhwc_";
  if (dst != nullptr) {
    nodeName += dst->name + "_";
  } else {
    nodeName += "GraphOutput";
  }

  int i = 0;
  if (src == nullptr) {
    if (dst == nullptr) {
      return RET_OK;
    }
    for (size_t j = 0; j < dst->inputIndex.size(); j++) {
      auto preTensorIdx = dst->inputIndex.at(j);
      size_t toAddTensorIdx = subGraph->allTensors.size();
      MS_ASSERT(toAddTensorIdx > preTensorIdx);
      if (!IsContain(subGraph->inputIndex, preTensorIdx)) {
        continue;
      }
      auto &preTensor = subGraph->allTensors.at(preTensorIdx);
      MS_ASSERT(preTensor != nullptr);
      if (preTensor->dims.size() != 4) {
        continue;
      }
      auto toAddTensor = CopyTensorDefT(preTensor);
      if (toAddTensor == nullptr) {
        MS_LOGE("Copy TensorDefT failed");
        return RET_ERROR;
      }
      toAddTensor->refCount = 1;
      subGraph->allTensors.emplace_back(std::move(toAddTensor));

      auto toAddNode = CreateOpDefT(nodeName + std::to_string(i++));
      if (toAddNode == nullptr) {
        MS_LOGE("copy toAddNodeIn failed");
        return RET_ERROR;
      }
      dst->inputIndex.at(j) = uint32_t(toAddTensorIdx);
      toAddNode->inputIndex.clear();
      toAddNode->inputIndex.push_back(preTensorIdx);
      toAddNode->outputIndex.clear();
      toAddNode->outputIndex.push_back(uint32_t(toAddTensorIdx));
      subGraph->nodes.push_back(std::move(toAddNode));
    }
    return RET_OK;
  }
  if (dst == nullptr) {
    for (size_t j = 0; j < src->outputIndex.size(); j++) {
      auto postTensorIdx = src->outputIndex.at(j);
      size_t toAddTensorIdx = subGraph->allTensors.size();
      auto &postTensor = subGraph->allTensors.at(postTensorIdx);
      MS_ASSERT(postTensor != nullptr);
      auto toAddTensor = CopyTensorDefT(postTensor);
      if (toAddTensor == nullptr) {
        MS_LOGE("Copy TensorDefT failed");
        return RET_ERROR;
      }
      subGraph->allTensors.emplace_back(std::move(toAddTensor));

      auto toAddNode = CreateOpDefT(nodeName + std::to_string(i++));
      if (toAddNode == nullptr) {
        MS_LOGE("copy toAddNodeIn failed");
        return RET_ERROR;
      }
      src->outputIndex.at(j) = uint32_t(toAddTensorIdx);
      toAddNode->inputIndex.clear();
      toAddNode->inputIndex.push_back(uint32_t(toAddTensorIdx));
      toAddNode->outputIndex.clear();
      toAddNode->outputIndex.push_back(postTensorIdx);
      subGraph->nodes.push_back(std::move(toAddNode));
    }
    return RET_OK;
  }

  for (auto postTensorIdx : src->outputIndex) {
    bool found = false;
    size_t toAddTensorIdx = subGraph->allTensors.size();
    for (auto iter = dst->inputIndex.begin(); iter != dst->inputIndex.end(); iter++) {
      if (*iter == postTensorIdx) {
        *iter = uint32_t(toAddTensorIdx);
        found = true;
        break;
      }
    }
    if (!found) {
      continue;
    }
    auto &postTensor = subGraph->allTensors.at(postTensorIdx);
    MS_ASSERT(postTensor != nullptr);
    auto toAddTensor = CopyTensorDefT(postTensor);
    if (toAddTensor == nullptr) {
      MS_LOGE("Copy TensorDefT failed");
      return RET_ERROR;
    }
    subGraph->allTensors.emplace_back(std::move(toAddTensor));

    auto toAddNode = CreateOpDefT(nodeName + std::to_string(i++));
    if (toAddNode == nullptr) {
      MS_LOGE("copy toAddNodeIn failed");
      return RET_ERROR;
    }
    toAddNode->inputIndex.clear();
    toAddNode->inputIndex.push_back(postTensorIdx);
    toAddNode->outputIndex.clear();
    toAddNode->outputIndex.push_back(uint32_t(toAddTensorIdx));
    subGraph->nodes.push_back(std::move(toAddNode));
  }
  return RET_OK;
}

STATUS TFFormatTransPass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    FindLastNCHWNode findLastNCHWNode;
    auto status = findLastNCHWNode.FindLastNCHWNodes(subGraph);
    if (status != RET_OK) {
      MS_LOGE("FindLastNCHWNodes failed: %d", status);
      return status;
    }
  }
  auto status = SetInputTensorToNchw(graph);
  if (status != RET_OK) {
    MS_LOGE("SetInputTensorToNchw failed: %d", status);
    return status;
  }
  return RET_OK;
}

STATUS TFFormatTransPass::SetInputTensorToNchw(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto tensorIdx : subGraph->inputIndex) {
      MS_ASSERT(subGraph->allTensors.size() > tensorIdx);
      auto &tensor = subGraph->allTensors.at(tensorIdx);
      MS_ASSERT(tensor != nullptr);
      tensor->format = Format_NCHW;
    }
  }
  return RET_OK;
}

}  // namespace predict
}  // namespace mindspore
