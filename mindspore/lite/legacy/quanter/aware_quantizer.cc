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

#include <fstream>
#include <cmath>
#include <float.h>
#include "aware_quantizer.h"
#include "common/mslog.h"
#include "securec/include/securec.h"
#include "converter/common/graph_util.h"
#include "converter/common/tensor_util.h"
#include "converter/common/node_util.h"
#include "converter/common/converter_op_utils.h"
#include "quantize_util.h"
#include "common/utils.h"
#include "converter/quantizer/param_infer/calc_quant_param.h"

using std::string;
using std::vector;

namespace mindspore {
namespace predict {
inline namespace quant {
InputArray::InputArray(float mean, float stdDev) {
  const float qmin = narrowRange ? 1.0 : 0.0;
  const float qmax = (1 << (unsigned int)numBits) - 1;
  mMin = (qmin - mean) / stdDev;
  mMax = (qmax - mean) / stdDev;
}

STATUS InputArray::InitQuantParam() {
  this->quantParam = std::unique_ptr<QuantParamT>(new QuantParamT());
  auto status = CalQuantizationParams(quantParam, mMin, mMax, narrowRange, numBits);
  if (status != RET_OK) {
    MS_LOGE("CalQuantizationParams failed: %d", status);
    return status;
  }
  return RET_OK;
}

STATUS InputArray::SetInputArrayQP(std::unique_ptr<SubGraphDefT> &subGraph, size_t inputTensorIdx) {
  MS_ASSERT(subGraph != nullptr);
  if (subGraph->allTensors.size() <= inputTensorIdx) {
    MS_LOGE("inputTensorIdx out of range of graph alltensors");
    return RET_PARAM_INVALID;
  }
  auto &tensor = subGraph->allTensors.at(inputTensorIdx);
  MS_ASSERT(tensor != nullptr);
  if (!tensor->quantParams.empty()) {
    auto quantParam = GetTensorQuantParams(tensor);
    if (quantParam != nullptr && quantParam->inited) {
      MS_LOGD("tensor(index: %zu) already has quantParams", inputTensorIdx);
      return RET_OK;
    }
    tensor->quantParams.clear();
  }

  std::unique_ptr<QuantParamT> quantParam(new QuantParamT());
  MS_ASSERT(this->quantParam != nullptr && this->quantParam->inited);
  quantParam->inited = this->quantParam->inited;
  quantParam->scale = this->quantParam->scale;
  quantParam->zeroPoint = this->quantParam->zeroPoint;
  quantParam->min = this->quantParam->min;
  quantParam->max = this->quantParam->max;
  tensor->quantParams.push_back(std::move(quantParam));
  return RET_OK;
}

AwareQuantizer::AwareQuantizer(GraphDefT *graph) : Quantizer(graph) { MS_ASSERT(graph != nullptr); }

STATUS AwareQuantizer::Init(std::string stdValues, std::string meanValues) {
  string::size_type sz;
  const float stdValue = std::stof(stdValues, &sz);
  sz = 0;
  const float mean = std::stof(meanValues, &sz);
  mInputArray.reset(new InputArray(mean, stdValue));
  auto status = mInputArray->InitQuantParam();
  if (status != RET_OK) {
    MS_LOGE("InitQuantParam for InputArray failed: %d", status);
    return status;
  }
  return RET_OK;
}

STATUS AwareQuantizer::RemoveFakeQuant() {
  for (auto &subGraph : graphDefT->subgraphs) {
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      auto *node = (*iter).get();
      if (GetOpType(*node) != OpT_FakeQuantWithMinMaxVars && GetOpType(*node) != OpT_FakeQuantWithMinMax) {
        continue;
      }
      auto inputIndexes = node->inputIndex;
      if (inputIndexes.size() != 3) {
        MS_LOGE("invalid fakequant node's input tensors count!");
        return RET_ERROR;
      }
      if (node->outputIndex.size() != 1) {
        MS_LOGE("invalid fakequant node's output tensors count!");
        return RET_ERROR;
      }
      bool narrorRange = false;
      int numBits = 0;
      if (GetOpType(*node) == OpT_FakeQuantWithMinMaxVars) {
        if (node->attr.AsFakeQuantWithMinMaxVars() == nullptr) {
          return RET_NULL_PTR;
        }
        narrorRange = node->attr.AsFakeQuantWithMinMaxVars()->narrowRange;
        numBits = node->attr.AsFakeQuantWithMinMaxVars()->numBits;
      } else if (GetOpType(*node) == OpT_FakeQuantWithMinMax) {
        narrorRange = false;
        numBits = 8;
      } else {
        MS_ASSERT(false);
      }
      auto &tensor0 = subGraph->allTensors.at(inputIndexes[0]);
      TensorDefT *tensor1 = subGraph->allTensors.at(inputIndexes[1]).get();
      TensorDefT *tensor2 = subGraph->allTensors.at(inputIndexes[2]).get();
      auto outTensor = subGraph->allTensors.at(node->outputIndex[0]).get();

      if (tensor0 == nullptr || tensor1 == nullptr || tensor2 == nullptr || outTensor == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }
      // calculate quant param
      MS_ASSERT(tensor1->dataType == DataType_DT_FLOAT);
      MS_ASSERT(tensor2->dataType == DataType_DT_FLOAT);
      auto *minData = reinterpret_cast<const float *>(tensor1->data.data());
      auto *maxData = reinterpret_cast<const float *>(tensor2->data.data());

      if (minData == nullptr || maxData == nullptr) {
        MS_LOGE("null pointer dereferencing.");
        return RET_NULL_PTR;
      }

      std::unique_ptr<QuantParamT> quantParam(new (std::nothrow) QuantParamT());
      if (quantParam == nullptr) {
        MS_LOGE("new quantParam failed");
        return RET_ERROR;
      }
      auto realMin = (double)minData[0];
      auto realMax = (double)maxData[0];
      auto status = CalQuantizationParams(quantParam, realMin, realMax, narrorRange, numBits);
      if (status != RET_OK) {
        MS_LOGE("in aware quantization run CalQuantizationParams failed, node: %s", node->name.c_str());
        return RET_ERROR;
      }
      tensor0->quantParams.clear();
      tensor0->quantParams.emplace_back(std::move(CopyQuantParamT(quantParam)));
      outTensor->quantParams.clear();
      outTensor->quantParams.emplace_back(std::move(quantParam));
      tensor0->format = outTensor->format;
      tensor0->dataType = outTensor->dataType;

      // save post node index for SetAttrToConvolution
      auto postNodeIdxes = GetOutputNodeIdx(*subGraph, *node);
      // remove fakequantwithminmax node
      status = IsolateNode(subGraph.get(), node);
      if (status != RET_OK) {
        MS_LOGE("in aware quant IsolateNode failed!");
        return RET_ERROR;
      }
      // set filter param to node
      if (tensor0->refCount == MSCONST_WEIGHT_REFCOUNT && !postNodeIdxes.empty()) {
        auto postNode = subGraph->nodes.at(postNodeIdxes.front()).get();
        if (GetOpType(*postNode) == OpT_Conv2D || GetOpType(*postNode) == OpT_DepthwiseConv2D ||
            GetOpType(*postNode) == OpT_DeConv2D || GetOpType(*postNode) == OpT_DeDepthwiseConv2D) {
          auto status = SetAttrToConvolution(subGraph.get(), postNode);
          if (status != RET_OK) {
            MS_LOGE("in aware quant SetAttrToConvolution failed!");
            return RET_ERROR;
          }
        }
      }
    }

    // remove IsolatedNode
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end();) {
      if ((*iter)->inputIndex.empty() && (*iter)->outputIndex.empty()) {
        iter = subGraph->nodes.erase(iter);
      } else {
        iter++;
      }
    }
  }
  return RET_OK;
}

STATUS AwareQuantizer::GenerateDefaultQuantParam(const SubGraphDefT *subGraph) {
  MS_ASSERT(subGraph != nullptr);
  for (auto iter = subGraph->allTensors.begin(); iter != subGraph->allTensors.end(); iter++) {
    auto &tensor = *iter;
    if (!tensor->quantParams.empty()) {
      continue;
    }
    std::unique_ptr<QuantParamT> defaultQuantParam(new QuantParamT());
    tensor->quantParams.emplace_back(std::move(defaultQuantParam));
  }
  return RET_OK;
}

STATUS AwareQuantizer::SetAttrToConvolution(const SubGraphDefT *subGraph, OpDefT *node) {
  if (subGraph == nullptr || node == nullptr) {
    MS_LOGE("null pointer dereferencing.");
    return RET_NULL_PTR;
  }
  auto inputIndexes = node->inputIndex;
  MS_ASSERT(GetOpType(*node) == OpT_Conv2D || GetOpType(*node) == OpT_DepthwiseConv2D ||
            GetOpType(*node) == OpT_DeConv2D || GetOpType(*node) == OpT_DeDepthwiseConv2D);
  if (inputIndexes.size() < 2) {
    MS_LOGE("in aware quant %s node's input tensors is invalid(%zu)!", node->name.c_str(), inputIndexes.size());
    return RET_ERROR;
  }
  TensorDefT *filterTensor = subGraph->allTensors.at(inputIndexes[1]).get();
  if (filterTensor == nullptr) {
    return RET_NULL_PTR;
  }
  auto filterDims = filterTensor->dims;
  MS_ASSERT(filterDims.size() == 4);
  if (GetOpType(*node) == OpT_Conv2D) {
    if (node->attr.AsConv2D() == nullptr) {
      MS_LOGE("null pointer dereferencing.");
      return RET_NULL_PTR;
    }
    if (node->fmkType == FmkType_MS) {
      node->attr.AsConv2D()->channelOut = (int32_t)filterDims[0];
      node->attr.AsConv2D()->channelIn = (int32_t)filterDims[1];
      node->attr.AsConv2D()->kernelH = (int32_t)filterDims[2];
      node->attr.AsConv2D()->kernelW = (int32_t)filterDims[3];
    } else if (node->fmkType == FmkType_TF) {
      node->attr.AsConv2D()->kernelH = (int32_t)filterDims[0];
      node->attr.AsConv2D()->kernelW = (int32_t)filterDims[1];
      node->attr.AsConv2D()->channelIn = (int32_t)filterDims[2];
      node->attr.AsConv2D()->channelOut = (int32_t)filterDims[3];
    } else {
      MS_LOGE("Unsupport");
    }
  }
  if (GetOpType(*node) == OpT_DepthwiseConv2D) {
    if (node->fmkType == FmkType_MS) {
      if (node->attr.AsDepthwiseConv2D() != nullptr) {
        node->attr.AsDepthwiseConv2D()->channelIn = (int32_t)filterDims[0];
        node->attr.AsDepthwiseConv2D()->channelMultiplier = (int32_t)filterDims[1];
        node->attr.AsDepthwiseConv2D()->kernelH = (int32_t)filterDims[2];
        node->attr.AsDepthwiseConv2D()->kernelW = (int32_t)filterDims[3];
      }
    } else if (node->fmkType == FmkType_TF) {
      if (node->attr.AsDepthwiseConv2D() != nullptr) {
        node->attr.AsDepthwiseConv2D()->kernelH = (int32_t)filterDims[0];
        node->attr.AsDepthwiseConv2D()->kernelW = (int32_t)filterDims[1];
        node->attr.AsDepthwiseConv2D()->channelIn = (int32_t)filterDims[2];
        node->attr.AsDepthwiseConv2D()->channelMultiplier = (int32_t)filterDims[3];
      }
    } else {
      MS_LOGE("Unsupport");
    }
  }
  if (GetOpType(*node) == OpT_DeConv2D) {
    MS_ASSERT(false);
  }
  if (GetOpType(*node) == OpT_DeDepthwiseConv2D) {
    MS_ASSERT(false);
  }
  return RET_OK;
}

STATUS AwareQuantizer::GenerateQuantParam() {
  for (auto &subGraph : graphDefT->subgraphs) {
    // set graphInputNode inputTensor quantParams
    MS_ASSERT(subGraph->inputIndex.size() == 1);
    for (auto graphInputIndex : subGraph->inputIndex) {
      auto status = mInputArray->SetInputArrayQP(subGraph, graphInputIndex);
      if (status != RET_OK) {
        MS_LOGE("SetInputArrayQP failed: %d", status);
        return status;
      }
    }
    // generate default quantParam(not inited)
    auto status = GenerateDefaultQuantParam(subGraph.get());
    if (status != RET_OK) {
      MS_LOGE("GenerateDefaultQuantParam failed: %d", status);
      return RET_ERROR;
    }
    auto *quantParamRegister = QuantParamCalcRegister::GetInstance();
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      auto &node = *iter;
      MS_ASSERT(node != nullptr);
      if (GetOpType(*node) == OpT_FakeQuantWithMinMaxVars || GetOpType(*node) == OpT_FakeQuantWithMinMax) {
        MS_ASSERT(false);
      }
      auto *quantParamCalcer = quantParamRegister->GetQuantParamCalcer(GetOpType(*node));
      if (quantParamCalcer == nullptr) {
        MS_LOGW("Can not find QuantParamCalcer for %s, type: %s, set node to QuantNone and skip", node->name.c_str(),
                GetOpTypeName(*node).c_str());
        node->quantType = QuantType_QUANT_NONE;
      } else {
        status = quantParamCalcer->Calc(subGraph, node);
        if (status != RET_OK) {
          MS_LOGW("quantParamCalcer failed: %d, node: %s", status, node->name.c_str());
          node->quantType = QuantType_QUANT_NONE;
        } else {
          node->quantType = QuantType_AwareTraining;
        }
      }
    }
  }
  return RET_OK;
}

STATUS AwareQuantizer::DetermineNodeQuantType() {
  for (auto &subGraph : graphDefT->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto &node : subGraph->nodes) {
      MS_ASSERT(node != nullptr);
      bool canQuant = true;
      for (auto &inTensorIdx : node->inputIndex) {
        MS_ASSERT(subGraph->allTensors.size() > inTensorIdx);
        auto &inTensor = subGraph->allTensors.at(inTensorIdx);
        MS_ASSERT(inTensor != nullptr);
        if (inTensor->quantParams.empty() || inTensor->quantParams.front() == nullptr ||
            !inTensor->quantParams.front()->inited) {
          canQuant = false;
          break;
        }
      }
      if (canQuant) {
        for (auto &outTensorIdx : node->outputIndex) {
          MS_ASSERT(subGraph->allTensors.size() > outTensorIdx);
          auto &outTensor = subGraph->allTensors.at(outTensorIdx);
          MS_ASSERT(outTensor != nullptr);
          if (outTensor->quantParams.empty() || outTensor->quantParams.front() == nullptr ||
              !outTensor->quantParams.front()->inited) {
            canQuant = false;
            break;
          }
        }
      }
      if (canQuant && IsContain(GetUint8OpList(), node->attr.type)) {
        node->quantType = QuantType_AwareTraining;
      } else {
        node->quantType = QuantType_QUANT_NONE;
      }
    }
  }
  return RET_OK;
}

STATUS AwareQuantizer::DoQuantize() {
  for (auto &subGraph : graphDefT->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      auto &node = *iter;
      if (node->quantType != QuantType_AwareTraining || !IsContain(GetUint8OpList(), GetOpType(*node))) {
        continue;
      }
      if (GetOpType(*node) == OpT_Conv2D || GetOpType(*node) == OpT_DepthwiseConv2D) {
        auto inputIndexes = node->inputIndex;
        MS_ASSERT(inputIndexes.size() >= 2);
        // quant weight
        auto status = QuantConvWeight(subGraph, node);
        if (status != RET_OK) {
          MS_LOGE("QuantConvWeight failed!");
          return RET_ERROR;
        }
        // quant bias
        if (inputIndexes.size() == 3) {
          auto status = QuantConvBias(subGraph, node);
          if (status != RET_OK) {
            MS_LOGE("QuantConvBias failed!");
            return RET_ERROR;
          }
        }
      } else if (GetOpType(*node) == OpT_Add) {
        auto status = QuantAddConstTensor(subGraph, node);
        if (status != RET_OK) {
          MS_LOGE("QuantAddConstTensor failed!");
          return RET_ERROR;
        }
      } else if (GetOpType(*node) == OpT_DetectionPostProcess) {
        auto status = QuantDetectionPostProcessConstTensor(subGraph, node);
        if (status != RET_OK) {
          MS_LOGE("QuantDetectionPostProcessConstTensor failed!");
          return RET_ERROR;
        }
      }
    }
  }
  return RET_OK;
}

STATUS AwareQuantizer::QuantDetectionPostProcessConstTensor(std::unique_ptr<SubGraphDefT> &subGraph,
                                                            std::unique_ptr<OpDefT> &node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  MS_ASSERT(node->inputIndex.size() == 3);
  auto constTensorIdx = node->inputIndex.at(2);
  MS_ASSERT(subGraph->allTensors.size() > constTensorIdx);
  auto &constTensor = subGraph->allTensors.at(constTensorIdx);
  MS_ASSERT(constTensor != nullptr);
  if (constTensor->refCount == MSCONST_WEIGHT_REFCOUNT && constTensor->dataType == DataType_DT_FLOAT) {
    CalFakeNode(constTensor);
    auto quantParam = GetTensorQuantParams(constTensor);
    if (quantParam == nullptr || !quantParam->inited) {
      MS_LOGE("Const input tensor DetectionPostProcessOp(%s) should init quantParam already", node->name.c_str());
      return RET_ERROR;
    }
    auto constTensorShapeSize = GetShapeSize(*(constTensor.get()));
    vector<uint8_t> qDatas(constTensorShapeSize);
    void *inData = constTensor->data.data();
    auto *castedInData = static_cast<float *>(inData);
    for (size_t j = 0; j < constTensorShapeSize; j++) {
      qDatas[j] = QuantizeData<uint8_t>(castedInData[j], quantParam.get());
    }
    constTensor->data = std::move(qDatas);
    constTensor->dataType = DataType_DT_UINT8;
  }
  if (constTensor->dataType != DataType_DT_UINT8) {
    MS_LOGE("Unsupported dataType cast from %s to DataType_DT_UINT8 for constTensor of node: %s",
            EnumNameDataType(constTensor->dataType), node->name.c_str());
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS AwareQuantizer::QuantAddConstTensor(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  for (size_t i = 0; i < node->inputIndex.size(); i++) {
    auto inTensorIdx = node->inputIndex.at(i);
    MS_ASSERT(subGraph->allTensors.size() > inTensorIdx);
    auto &inTensor = subGraph->allTensors.at(inTensorIdx);
    MS_ASSERT(inTensor != nullptr);
    if (inTensor->refCount != MSCONST_WEIGHT_REFCOUNT) {
      continue;
    }
    if (inTensor->dataType == DataType_DT_FLOAT) {
      CalFakeNode(inTensor);
      auto quantParam = GetTensorQuantParams(inTensor);
      if (quantParam == nullptr || !quantParam->inited) {
        MS_LOGE("Const input tensor AddOp should init quantParam already");
        return RET_ERROR;
      }
      auto constTensorShapeSize = GetShapeSize(*(inTensor.get()));
      vector<uint8_t> qDatas(constTensorShapeSize);
      void *inData = inTensor->data.data();
      auto *castedInData = static_cast<float *>(inData);
      for (size_t j = 0; j < constTensorShapeSize; j++) {
        qDatas[j] = QuantizeData<uint8_t>(castedInData[j], quantParam.get());
      }
      inTensor->data = std::move(qDatas);
      inTensor->dataType = DataType_DT_UINT8;
    }
    if (inTensor->dataType != DataType_DT_UINT8) {
      MS_LOGE("Unsupported dataType cast from %s to DataType_DT_UINT8 for constTensor of node: %s",
              EnumNameDataType(inTensor->dataType), node->name.c_str());
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS AwareQuantizer::QuantConvBias(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  auto inputIndexes = node->inputIndex;
  MS_ASSERT(inputIndexes.size() == 3);
  MS_ASSERT(subGraph->allTensors.size() > inputIndexes.at(0));
  MS_ASSERT(subGraph->allTensors.size() > inputIndexes.at(1));
  MS_ASSERT(subGraph->allTensors.size() > inputIndexes.at(2));
  auto &biasTensor = subGraph->allTensors.at(inputIndexes.at(2));
  MS_ASSERT(biasTensor != nullptr);
  MS_ASSERT(biasTensor->refCount == MSCONST_WEIGHT_REFCOUNT);
  if (biasTensor->dataType == DataType_DT_FLOAT) {
    MS_ASSERT(subGraph->allTensors.size() > inputIndexes.at(0));
    MS_ASSERT(subGraph->allTensors.size() > inputIndexes.at(1));
    auto &inputTensor = subGraph->allTensors.at(inputIndexes.at(0));
    auto &weightTensor = subGraph->allTensors.at(inputIndexes.at(1));
    MS_ASSERT(inputTensor != nullptr);
    MS_ASSERT(weightTensor != nullptr);
    MS_ASSERT(weightTensor->refCount == MSCONST_WEIGHT_REFCOUNT);
    auto inputQuantParam = GetTensorQuantParams(inputTensor);
    auto weightQuantParam = GetTensorQuantParams(weightTensor);
    if (inputQuantParam == nullptr || !inputQuantParam->inited || weightQuantParam == nullptr ||
        !weightQuantParam->inited) {
      MS_LOGE("inputTensor and weightTensor should init quantParam already, node: %s", node->name.c_str());
      return RET_ERROR;
    }
    auto scale = (inputQuantParam->scale) * (weightQuantParam->scale);
    auto biasQuantParam = GetTensorQuantParams(biasTensor);
    MS_ASSERT(biasQuantParam != nullptr);  // because GenerateDefaultQuantParam is called before
    biasQuantParam->inited = true;
    biasQuantParam->scale = scale;
    biasQuantParam->zeroPoint = 0;
    // follow quantParam set to default value for compress size of modelFile(.ms)
    biasQuantParam->numBits = 8;
    biasQuantParam->narrowRange = false;
    biasQuantParam->min = 0.0;
    biasQuantParam->max = 0.0;
    biasTensor->quantParams.front() = std::move(biasQuantParam);
    // quant bias data
    CalFakeNode(biasTensor);
    auto bShapeSize = GetShapeSize(*(biasTensor.get()));
    auto *qDatas = new int32_t[bShapeSize];
    void *biasData = biasTensor->data.data();
    auto *rawDatas = static_cast<float *>(biasData);
    for (size_t i = 0; i < bShapeSize; ++i) {
      qDatas[i] = (int32_t)std::round(rawDatas[i] / scale);
    }
    biasTensor->dataType = DataType_DT_INT32;
    biasTensor->data.clear();
    biasTensor->data.resize(bShapeSize * sizeof(int32_t));
    auto ret = memcpy_s(biasTensor->data.data(), bShapeSize * sizeof(int32_t), qDatas, bShapeSize * sizeof(int32_t));
    if (ret != EOK) {
      MS_LOGE("memcpy_s failed: %d", ret);
      delete[] qDatas;
      return RET_ERROR;
    }
    delete[] qDatas;
  }
  if (biasTensor->dataType != DataType_DT_INT32) {
    MS_LOGE("Unsupported dataType cast from %s to DataType_DT_INT32 for biasTensor of node: %s",
            EnumNameDataType(biasTensor->dataType), node->name.c_str());
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS AwareQuantizer::QuantConvWeight(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) {
  MS_ASSERT(subGraph != nullptr);
  MS_ASSERT(node != nullptr);
  auto inputIndexes = node->inputIndex;
  MS_ASSERT(inputIndexes.size() >= 2);
  MS_ASSERT(subGraph->allTensors.size() > inputIndexes.at(1));
  auto &weightTensor = subGraph->allTensors.at(inputIndexes.at(1));
  MS_ASSERT(weightTensor != nullptr);
  MS_ASSERT(weightTensor->refCount == MSCONST_WEIGHT_REFCOUNT);
  if (weightTensor->dataType == DataType_DT_UINT8) {
    return RET_OK;
  }
  if (weightTensor->dataType == DataType_DT_FLOAT || weightTensor->dataType == DataType_DT_INT8) {
    auto weightQuantParam = GetTensorQuantParams(weightTensor);
    if (weightQuantParam == nullptr || !weightQuantParam->inited) {
      MS_LOGE("weightTensor should init quantParam already, node: %s", node->name.c_str());
      return RET_ERROR;
    }
    size_t wShapeSize = GetShapeSize(*(weightTensor.get()));
    void *oriWeightData = weightTensor->data.data();
    vector<uint8_t> qDatas(wShapeSize);
    if (weightTensor->dataType == DataType_DT_FLOAT) {
      CalFakeNode(weightTensor);
      auto *weightData = static_cast<float *>(oriWeightData);
      for (size_t j = 0; j < wShapeSize; j++) {
        qDatas[j] = QuantizeData<uint8_t>(weightData[j], weightQuantParam.get());
      }
    } else {
      auto zp = weightQuantParam->zeroPoint;
      for (size_t j = 0; j < wShapeSize; j++) {
        auto *weightData = static_cast<int8_t *>(oriWeightData);
        qDatas[j] = static_cast<uint8_t>(weightData[j] + zp);
      }
    }
    weightTensor->data.clear();
    weightTensor->data = std::move(qDatas);
    weightTensor->dataType = DataType_DT_UINT8;
    return RET_OK;
  }
  MS_LOGE("Unsupported dataType cast from %s to DataType_DT_UINT8 for weightTensor of node: %s",
          EnumNameDataType(weightTensor->dataType), node->name.c_str());
  return RET_ERROR;
}
}  // namespace quant
}  // namespace predict
}  // namespace mindspore
