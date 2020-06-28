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

#include "dtype_trans_pass.h"
#include "converter/common/converter_op_utils.h"
#include "converter/common/node_util.h"
#include "utils/log_adapter.h"
#include "common/common.h"
#include "common/utils.h"

namespace mindspore {
namespace predict {
#define kMinInputNum 1
#define kOutputNum 1

STATUS DTypeTransPass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);

  auto status = DoModelInputDTypeTrans(graph);
  if (status != RET_OK) {
    MS_LOGE("DoModelInputDTypeTrans error: %d", status);
    return status;
  }

  status = DoModelOutputDTypeTrans(graph);
  if (status != RET_OK) {
    MS_LOGE("DoModelOutputDTypeTrans error: %d", status);
    return status;
  }

  status = DoNodeInoutDTypeTrans(graph);
  if (status != RET_OK) {
    MS_LOGE("DoNodeInoutDTypeTrans error: %d", status);
    return status;
  }
  return RET_OK;
}

STATUS DTypeTransPass::DoModelInputDTypeTrans(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    // modify inputTensor first
    auto &graphInIdxes = subGraph->inputIndex;
    for (auto graphInIdx : graphInIdxes) {
      MS_ASSERT(subGraph->allTensors.size() > graphInIdx);
      auto &graphInTensor = subGraph->allTensors.at(graphInIdx);
      graphInTensor->dataType = DataType_DT_UINT8;
    }

    if (this->inputDataDType == DataType_DT_UINT8) {
      return RET_OK;
    }
    if (this->inputDataDType != DataType_DT_FLOAT) {
      MS_LOGE("Invalid inputDataType: %d", this->inputDataDType);
      return RET_ERROR;
    }
    // insert fp2uint8 node
    for (auto graphInIdx : graphInIdxes) {
      MS_ASSERT(graphInIdx < subGraph->allTensors.size());
      auto &tensor = subGraph->allTensors.at(graphInIdx);
      if (tensor->dims.size() != kNCHWDimNumber) {
        continue;
      }

      for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
        auto &node = *iter;
        auto nodeName = node->name;
        for (size_t inputIndexIdx = 0; inputIndexIdx < node->inputIndex.size(); inputIndexIdx++) {
          if (node->inputIndex.at(inputIndexIdx) == graphInIdx) {
            STATUS status = RET_OK;
            // insert fp2uint8 node between input tensor and input node
            iter = InsertDTypeTransNode(subGraph, iter, kBefore, inputIndexIdx, kFP32ToUint8, status);
            if (status != RET_OK) {
              MS_LOGE("InsertDTypeTransNode before %s failed", nodeName.c_str());
              return status;
            }
            // change model input tensor dataType to Float
            auto &transNode = *(iter - 1);
            auto transNodeInIdxes = transNode->inputIndex;
            MS_ASSERT(transNodeInIdxes.size() == 1);
            MS_ASSERT(transNodeInIdxes.front() < subGraph->allTensors.size());
            auto &transNodeInTensor = subGraph->allTensors.at(transNodeInIdxes.front());
            transNodeInTensor->dataType = DataType_DT_FLOAT;
            break;
          }
        }
      }
    }
  }
  return RET_OK;
}

STATUS DTypeTransPass::DoModelOutputDTypeTrans(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  if (inputDataDType == DataType_DT_UINT8) {
    return RET_OK;
  }
  MS_ASSERT(inputDataDType == DataType_DT_FLOAT);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    auto &graphOutIdxes = subGraph->outputIndex;
    for (auto graphOutIdx : graphOutIdxes) {
      for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
        auto &node = *iter;
        auto nodeName = node->name;
        MS_ASSERT(node != nullptr);
        for (size_t outputIndexIdx = 0; outputIndexIdx < node->outputIndex.size(); outputIndexIdx++) {
          if (node->outputIndex.at(outputIndexIdx) == graphOutIdx) {
            // insert transNode
            STATUS status = RET_OK;
            iter = InsertDTypeTransNode(subGraph, iter, kAfter, outputIndexIdx, kUint8ToFP32, status);
            if (status != RET_OK) {
              MS_LOGE("InsertDTypeTransNode after %s failed", nodeName.c_str());
              return status;
            }
            break;
          }
        }
      }
    }
  }
  return RET_OK;
}

STATUS DTypeTransPass::DoNodeInoutDTypeTrans(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  // insert transNode before and after existNode
  for (auto &subGraph : graph->subgraphs) {
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      if (IsContain(GetUint8OpList(), GetOpType(**iter)) && (*iter)->quantType == QuantType_AwareTrainning) {
        continue;
      }
      auto &node = *iter;
      if (GetOpType(**iter) == OpT_QuantDTypeCast) {
        continue;
      }
      bool needInsertPre = true;
      bool needInsertPost = true;
      if (GetOpType(**iter) == OpT_Shape) {
        needInsertPost = false;
      }
      auto nodeName = node->name;
      if (node->inputIndex.size() < kMinInputNum) {
        MS_LOGE("Op %s should have %u input tensor at least", nodeName.c_str(), kMinInputNum);
        return RET_ERROR;
      }
      auto &graphInIdxes = subGraph->inputIndex;
      STATUS status;
      if (needInsertPre) {
        for (size_t i = 0; i < (*iter)->inputIndex.size(); i++) {
          MS_ASSERT(subGraph->allTensors.size() > (*iter)->inputIndex.at(i));
          auto &preTensor = subGraph->allTensors.at((*iter)->inputIndex.at(i));
          if (preTensor->refCount == MSCONST_WEIGHT_REFCOUNT && !IsContain(graphInIdxes, (*iter)->inputIndex.at(i))) {
            continue;
          }
          iter = InsertDTypeTransNode(subGraph, iter, kBefore, i, kUint8ToFP32, status);
          if (status != RET_OK) {
            MS_LOGE("InsertUint8ToFloat32Node before %s failed", nodeName.c_str());
            return RET_ERROR;
          }
        }
      }
      if (needInsertPost) {
        for (size_t i = 0; i < (*iter)->outputIndex.size(); i++) {
          iter = InsertDTypeTransNode(subGraph, iter, kAfter, i, kFP32ToUint8, status);
          if (status != RET_OK) {
            MS_LOGE("InsertFloat32ToUint8Node after %s failed", nodeName.c_str());
            return RET_ERROR;
          }
        }
      }
      (*iter)->quantType = QuantType_QUANT_NONE;
    }
  }
  return RET_OK;
}

NodeIter DTypeTransPass::InsertDTypeTransNode(std::unique_ptr<SubGraphDefT> &subGraph, NodeIter existNodeIter,
                                              InsertPlace place, size_t inoutIdx, DTypeTransNodeType nodeType,
                                              STATUS &errorCode) {
  MS_ASSERT((*existNodeIter) != nullptr);
  auto existNodeName = (*existNodeIter)->name;
  FmkType fmkType = (*existNodeIter)->fmkType;
  std::string tileName;
  if (place == kBefore) {
    tileName = existNodeName + "_pre";
  } else {
    tileName = existNodeName + "_post";
  }
  auto transNode = std::unique_ptr<OpDefT>(new (std::nothrow) OpDefT);
  if (transNode == nullptr) {
    MS_LOGE("new TransNode failed");
    errorCode = RET_ERROR;
    return subGraph->nodes.end();
  }
  transNode->fmkType = fmkType;
  auto quantDTypeCastParam = new (std::nothrow) QuantDTypeCastT;
  if (quantDTypeCastParam == nullptr) {
    MS_LOGE("new quantDTypeCastParam failed");
    errorCode = RET_ERROR;
    return subGraph->nodes.end();
  }
  transNode->attr.type = OpT_QuantDTypeCast;
  transNode->quantType = QuantType_AwareTrainning;
  transNode->quantParam.clear();
  auto quantParam = GetQuantParam(subGraph, existNodeIter, place, inoutIdx);
  if (quantParam == nullptr) {
    MS_LOGE("GetQuantParam return nullptr, node: %s, tensor: %s, %zu", existNodeName.c_str(),
            (place == kBefore ? "input" : "output"), inoutIdx);
    errorCode = RET_ERROR;
    return subGraph->nodes.end();
  }
  transNode->quantParam.emplace_back(std::move(CopyQuantParamArrayT(quantParam)));
  transNode->quantParam.emplace_back(std::move(quantParam));
  if (nodeType == kUint8ToFP32) {
    quantDTypeCastParam->srcT = DataType_DT_UINT8;
    quantDTypeCastParam->dstT = DataType_DT_FLOAT;
    transNode->name = "uint8toft32_" + tileName + std::to_string(id++);
  } else {
    quantDTypeCastParam->srcT = DataType_DT_FLOAT;
    quantDTypeCastParam->dstT = DataType_DT_UINT8;
    transNode->name = "ft32touint8_" + tileName + std::to_string(id++);
  }
  transNode->attr.value = quantDTypeCastParam;
  return InsertNode(subGraph, existNodeIter, place, inoutIdx, std::move(transNode), errorCode, castOpCopyer);
}

std::unique_ptr<QuantParamArrayT> DTypeTransPass::GetQuantParam(std::unique_ptr<SubGraphDefT> &subGraph,
                                                                NodeIter existNodeIter, InsertPlace place,
                                                                size_t inoutIdx) {
  MS_ASSERT(*existNodeIter != nullptr);
  if ((*existNodeIter)->quantType == QuantType_AwareTrainning) {
    auto &quantParamArrays = (*existNodeIter)->quantParam;
    size_t inTensorSize = (*existNodeIter)->inputIndex.size();
    size_t outTensorSize = (*existNodeIter)->outputIndex.size();
    MS_ASSERT(quantParamArrays.size() == inTensorSize + outTensorSize);
    MS_ASSERT(quantParamArrays.size() > inoutIdx);
    if (place == kBefore) {
      return std::move(CopyQuantParamArrayT(quantParamArrays.at(inoutIdx)));
    } else {
      return std::move(CopyQuantParamArrayT(quantParamArrays.at(inTensorSize + inoutIdx)));
    }
  } else {
    if (place == kBefore) {
      MS_ASSERT((*existNodeIter)->inputIndex.size() > inoutIdx);
      auto preQuantParamArray =
        GetInTensorQuantParamArray(*(subGraph.get()), (*existNodeIter)->inputIndex.at(inoutIdx));
      if (preQuantParamArray == nullptr) {
        MS_LOGE("Can not find valid quantParam for PreQuantDTypeCastNode, current node: %s",
                (*existNodeIter)->name.c_str());
        return nullptr;
      }
      return std::move(preQuantParamArray);
    } else {
      MS_ASSERT((*existNodeIter)->outputIndex.size() > inoutIdx);
      auto postQuantParamArray =
        GetOutTensorQuantParamArray(*(subGraph.get()), (*existNodeIter)->outputIndex.at(inoutIdx));
      if (postQuantParamArray == nullptr) {
        MS_LOGE("Can not find valid quantParam for PostQuantDTypeCastNode, current node: %s",
                (*existNodeIter)->name.c_str());
        return nullptr;
      }
      return std::move(postQuantParamArray);
    }
  }
}

void DTypeTransPass::SetInputDataDType(DataType dataType) { this->inputDataDType = dataType; }
}  // namespace predict
}  // namespace mindspore
