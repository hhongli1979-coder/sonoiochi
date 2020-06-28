/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: mslite
 * Author: mslite
 * Create: 2019-12-13
 */

#include <cfloat>
#include "conv_scale_bias_fusion_pass.h"
#include "securec/include/securec.h"
#include "utils/log_adapter.h"
#include "converter/common/graph_util.h"
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"
#include "converter/common/graph_util.h"
#include "common/op_utils.h"

namespace mindspore {
namespace predict {
using namespace std;

#define CONV_SCALE_BIAS_MATCH_PATH_LEN 2

// 1. generate biasTensor according to BN weightTensor
// 2. change attr of conv
// 3. delete BN node
STATUS ConvScaleBiasFusionPass::DoFusion(GraphDefT *graph, std::string patternName,
                                         std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) {
  MS_ASSERT(graph != nullptr);
  if (matchedPath.size() != CONV_SCALE_BIAS_MATCH_PATH_LEN) {
    MS_LOGE("Conv-Scale-Bias-Fusion should have two NodeIndex in matchedPair");
    return RET_PARAM_INVALID;
  }

  auto convPath = matchedPath[kConvName];
  MS_ASSERT(convPath != nullptr);
  auto dstPath = matchedPath[DST_NAME];
  MS_ASSERT(dstPath != nullptr);
  auto subGraph = graph->subgraphs.at(convPath->subGraphIdx).get();
  MS_ASSERT(subGraph != nullptr);
  auto &convNode = subGraph->nodes.at(convPath->nodeIdx);
  MS_ASSERT(convNode != nullptr);
  auto &dstNode = subGraph->nodes.at(dstPath->nodeIdx);
  MS_ASSERT(dstNode != nullptr);

  // 1. generate new weightTensor and biasTensor for conv
  auto status = GenConvWeightTensors(graph, convPath, dstPath);
  if (RET_OK != status) {
    MS_LOGE("GenConvWeightTensors failed, %d", status);
    return status;
  }
  if (convNode->inputIndex.size() == CONV_OP_HAS_BIAS_INPUT_NUM) {
    status = ReplaceTensorOfNode(subGraph, convPath->nodeIdx, convNode->inputIndex.at(CONV_OP_FILTER_INDEX_IN_INPUT),
                                 std::move(this->newWeightTensor));
    this->newWeightTensor = nullptr;
    if (status != RET_OK) {
      MS_LOGE("ReplaceTensorOfNode failed, subGraph: %zu, node: %zu, tensor %zu, error: %d", convPath->subGraphIdx,
              convPath->nodeIdx, convNode->inputIndex.at(CONV_OP_FILTER_INDEX_IN_INPUT), status);
      return status;
    }
    status = ReplaceTensorOfNode(subGraph, convPath->nodeIdx, convNode->inputIndex.at(CONV_OP_BIAS_INDEX_IN_INPUT),
                                 std::move(this->newBiasTensor));
    this->newBiasTensor = nullptr;
    if (status != RET_OK) {
      MS_LOGE("ReplaceTensorOfNode failed, subGraph: %zu, node: %zu, tensor %zu, error: %d", convPath->subGraphIdx,
              convPath->nodeIdx, convNode->inputIndex.at(CONV_OP_BIAS_INDEX_IN_INPUT), status);
      return status;
    }
  } else if (convNode->inputIndex.size() == CONV_OP_NO_BIAS_INPUT_NUM) {
    status = ReplaceTensorOfNode(subGraph, convPath->nodeIdx, convNode->inputIndex.at(CONV_OP_FILTER_INDEX_IN_INPUT),
                                 std::move(this->newWeightTensor));
    this->newWeightTensor = nullptr;
    if (status != RET_OK) {
      MS_LOGE("ReplaceTensorOfNode failed, subGraph: %zu, node: %zu, tensor %zu, error: %d", convPath->subGraphIdx,
              convPath->nodeIdx, convNode->inputIndex.at(CONV_OP_FILTER_INDEX_IN_INPUT), status);
      return status;
    }
    status = AddTensor2Node(subGraph, convPath->nodeIdx, std::move(this->newBiasTensor));
    this->newBiasTensor = nullptr;
    if (status != RET_OK) {
      MS_LOGE("AddTensor2Node failed, subGraph: %zu, node: %zu, error: %d", convPath->subGraphIdx, convPath->nodeIdx,
              status);
      return status;
    }
    if (convNode->name == "Conv_461") {
      int a = 1;
    }
    // add bias quantParam
    if (convNode->quantParam.size() == convNode->inputIndex.size() + convNode->outputIndex.size() - 1) {
      std::unique_ptr<QuantParamArrayT> quantParamArray(new QuantParamArrayT());
      if (quantParamArray == nullptr) {
        MS_LOGE("new QuantParamArrayT failed");
        return RET_ERROR;
      }
      std::unique_ptr<QuantParamT> quantParam(new QuantParamT());
      if (quantParam == nullptr) {
        MS_LOGE("new QuantParamT failed");
        return RET_ERROR;
      }
      quantParam->numBits = -1;
      quantParam->scale = FLT_MAX;
      quantParam->zeroPoint = 0;
      quantParam->narrowRange = true;
      quantParam->min = FLT_MAX;
      quantParam->max = FLT_MAX;
      quantParamArray->param.emplace_back(quantParam.release());
      convNode->quantParam.emplace_back(quantParamArray.release());
    }
  } else {
    MS_LOGE("Conv node should has 2 or 3 weight tensors rather than %zu", convNode->inputIndex.size());
    return RET_ERROR;
  }

  // 2. change attr of conv
  if (GetOpType(*convNode) == OpT_Conv2D) {
    convNode->attr.AsConv2D()->hasBias = true;
  } else if (GetOpType(*convNode) == OpT_DepthwiseConv2D) {
    convNode->attr.AsDepthwiseConv2D()->hasBias = true;
  } else {
    MS_LOGE("Unsupported opType, %d", GetOpType(*convNode));
    return RET_ERROR;
  }

  // 3. delete DST node
  MergeNodeAttrFromPost(convNode, dstNode);
  status = IsolateOneWayNode(subGraph, dstPath->nodeIdx);
  if (status != RET_OK) {
    MS_LOGE("IsolateOneWayNode failed, subGraph: %zu, node: %zu, error: %d", dstPath->subGraphIdx, dstPath->nodeIdx,
            status);
    return status;
  }

  return RET_OK;
}

STATUS ConvScaleBiasFusionPass::GenConvWeightTensors(GraphDefT *graph, std::shared_ptr<Path> convPath,
                                                     std::shared_ptr<Path> dstPath) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(convPath != nullptr);
  MS_ASSERT(dstPath != nullptr);
  auto &subGraph = graph->subgraphs.at(convPath->subGraphIdx);
  MS_ASSERT(subGraph != nullptr);
  auto &convNode = subGraph->nodes.at(convPath->nodeIdx);
  MS_ASSERT(convNode != nullptr);
  int32_t kernelNum;
  if (GetOpType(*(convNode.get())) == OpT_Conv2D) {
    kernelNum = convNode->attr.AsConv2D()->channelOut;
  } else if (GetOpType(*(convNode.get())) == OpT_DepthwiseConv2D) {
    kernelNum = convNode->attr.AsDepthwiseConv2D()->channelMultiplier * convNode->attr.AsDepthwiseConv2D()->channelIn;
  } else {
    MS_LOGE("Unsupported opType, %d", GetOpType(*(convNode.get())));
    return RET_ERROR;
  }
  if (kernelNum <= 0) {
    MS_LOGE("KernelNum should be positive, %d", kernelNum);
    return RET_ERROR;
  }

  this->transScale = new (std::nothrow) float[kernelNum];
  this->transBias = new (std::nothrow) float[kernelNum];

  if (transScale == nullptr) {
    MS_LOGE("new transScale failed");
    return RET_ERROR;
  }

  if (transBias == nullptr) {
    MS_LOGE("new transBias failed");
    return RET_ERROR;
  }

  if (0 != memset_s(transScale, kernelNum * sizeof(float), 0, kernelNum * sizeof(float))) {
    MS_LOGE("memset transScale failed");
    return RET_ERROR;
  }

  if (0 != memset_s(transBias, kernelNum * sizeof(float), 0, kernelNum * sizeof(float))) {
    MS_LOGE("memset transBias failed");
    return RET_ERROR;
  }

  auto status = GetTransParam(graph, dstPath, kernelNum);
  if (RET_OK != status) {
    MS_LOGE("GetTransParam failed, %d", status);
    return status;
  }

  status = CalConvWeightTensors(graph, convPath, kernelNum);
  if (RET_OK != status) {
    MS_LOGE("GenConvWeightTensors failed, %d", status);
    return status;
  }
  return RET_OK;
}

STATUS ConvScaleBiasFusionPass::CalNewWeightTensor(TensorDefT *oldWeightTensor, const int32_t kernelNum,
                                                   const size_t kernelSize) {
  MS_ASSERT(oldWeightTensor != nullptr);
  auto weightData = reinterpret_cast<float *>(oldWeightTensor->data.data());
  size_t kernelDataCount = kernelNum * kernelSize;
  if (kernelDataCount <= 0) {
    MS_LOGE("KernelDataCount should be positive, %zu", kernelDataCount);
    return RET_ERROR;
  }
  this->newWeightData = new (std::nothrow) float[kernelDataCount];
  if (newWeightData == nullptr) {
    MS_LOGE("new newWeightData failed");
    return RET_ERROR;
  }

  if (0 != memset_s(newWeightData, kernelDataCount * sizeof(float), 0, kernelDataCount * sizeof(float))) {
    MS_LOGE("memset newWeightData failed");
    return RET_ERROR;
  }

  for (size_t i = 0; i < kernelNum; i++) {
    for (size_t j = 0; j < kernelSize; j++) {
      newWeightData[i * kernelSize + j] = weightData[i * kernelSize + j] * transScale[i];
    }
  }
  auto newCharWeightData = reinterpret_cast<uint8_t *>(newWeightData);
  std::vector<uint8_t> tmpWeightVec(newCharWeightData,
                                    newCharWeightData + kernelDataCount * sizeof(float) / sizeof(uint8_t));

  this->newWeightTensor = std::unique_ptr<TensorDefT>(new (std::nothrow) TensorDefT);
  if (this->newWeightTensor == nullptr) {
    MS_LOGE("new newWeightTensor failed");
    return RET_ERROR;
  }
  this->newWeightTensor->dims.insert(this->newWeightTensor->dims.begin(), oldWeightTensor->dims.begin(),
                                     oldWeightTensor->dims.end());
  this->newWeightTensor->dataType = oldWeightTensor->dataType;
  this->newWeightTensor->format = oldWeightTensor->format;
  this->newWeightTensor->refCount = oldWeightTensor->refCount;
  this->newWeightTensor->data.swap(tmpWeightVec);
  delete (this->newWeightData);
  newWeightData = nullptr;

  return RET_OK;
}

STATUS ConvScaleBiasFusionPass::CalNewBiasTensor(TensorDefT *oldWeightTensor, TensorDefT *oldBiasTensor,
                                                 const int32_t kernelNum) {
  MS_ASSERT(oldWeightTensor != nullptr);
  this->newBiasData = new (std::nothrow) float[kernelNum];
  if (newBiasData == nullptr) {
    MS_LOGE("new newBiasData failed");
    return RET_ERROR;
  }
  if (0 != memset_s(newBiasData, kernelNum * sizeof(float), 0, kernelNum * sizeof(float))) {
    MS_LOGE("memset newBiasData failed");
    return RET_ERROR;
  }

  if (oldBiasTensor != nullptr) {
    auto *biasData = reinterpret_cast<float *>(oldBiasTensor->data.data());

    for (size_t i = 0; i < kernelNum; i++) {
      this->newBiasData[i] = biasData[i] * transScale[i] + transBias[i];
    }
  } else {
    if (0 != memcpy_s(newBiasData, kernelNum * sizeof(float), transBias, kernelNum * sizeof(float))) {
      MS_LOGE("memcpy_s newBiasData failed");
      return RET_ERROR;
    }
  }
  auto *newCharBiasData = reinterpret_cast<uint8_t *>(newBiasData);
  std::vector<uint8_t> tmpBiasVec(newCharBiasData, newCharBiasData + kernelNum * sizeof(float) / sizeof(uint8_t));

  this->newBiasTensor = std::unique_ptr<TensorDefT>(new (std::nothrow) TensorDefT);
  if (this->newBiasTensor == nullptr) {
    MS_LOGE("new newBiasTensor failed");
    return RET_ERROR;
  }
  // TODO biasShape
  this->newBiasTensor->dims = {kernelNum};
  this->newBiasTensor->dataType = oldWeightTensor->dataType;
  this->newBiasTensor->format = oldWeightTensor->format;
  this->newBiasTensor->refCount = oldWeightTensor->refCount;
  this->newBiasTensor->data.swap(tmpBiasVec);
  delete (this->newBiasData);
  newCharBiasData = nullptr;
  newBiasData = nullptr;
  return RET_OK;
}

STATUS ConvScaleBiasFusionPass::CalConvWeightTensors(GraphDefT *graph, std::shared_ptr<Path> convPath,
                                                     int32_t kernelNum) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(convPath != nullptr);

  auto subGraph = graph->subgraphs.at(convPath->subGraphIdx).get();
  MS_ASSERT(subGraph != nullptr);
  auto convNode = subGraph->nodes.at(convPath->nodeIdx).get();
  MS_ASSERT(convNode != nullptr);
  auto convWeightTensorIdxes = convNode->inputIndex;
  convWeightTensorIdxes.erase(convWeightTensorIdxes.begin());

  TensorDefT *weightTensor = nullptr;
  TensorDefT *biasTensor = nullptr;
  if (convWeightTensorIdxes.size() == CONV_OP_NO_BIAS_WEIGHT_NUM) {
    weightTensor = subGraph->allTensors.at(convWeightTensorIdxes[CONV_OP_FILTER_INDEX_IN_WEIGHT]).get();
  } else if (convWeightTensorIdxes.size() == CONV_OP_HAS_BIAS_WEIGHT_NUM) {
    weightTensor = subGraph->allTensors.at(convWeightTensorIdxes[CONV_OP_FILTER_INDEX_IN_WEIGHT]).get();
    biasTensor = subGraph->allTensors.at(convWeightTensorIdxes[CONV_OP_BIAS_INDEX_IN_WEIGHT]).get();
  } else {
    MS_LOGE("Conv2D should has %d or %d weight tensors, current number of weight tensors %zu",
            CONV_OP_NO_BIAS_WEIGHT_NUM, CONV_OP_HAS_BIAS_WEIGHT_NUM, convWeightTensorIdxes.size());
    return RET_ERROR;
  }
  if (weightTensor == nullptr) {
    MS_LOGE("Conv2D's weight tensor is nullptr");
    return RET_ERROR;
  }

  auto weightShape = weightTensor->dims;
  if (weightShape.size() != CONV_FILTER_SHAPE_SIZE) {
    MS_LOGE("Size of dims of weight tensor should be %d rather than %zu", CONV_FILTER_SHAPE_SIZE, weightShape.size());
    return RET_ERROR;
  }
  size_t kernelSize = 1;
  for (size_t i = 1; i < weightShape.size(); i++) {
    kernelSize *= weightShape.at(i);
  }

  // cal new weightData
  auto status = CalNewWeightTensor(weightTensor, kernelNum, kernelSize);
  if (status != RET_OK) {
    MS_LOGE("CalNewWeightTensor error %d", status);
    return status;
  }
  // cal new biasData
  status = CalNewBiasTensor(weightTensor, biasTensor, kernelNum);
  if (status != RET_OK) {
    MS_LOGE("CalNewBiasTensor error %d", status);
    return status;
  }
  return RET_OK;
}

STATUS ConvScaleBiasFusionPass::Run(GraphDefT *graph) { return FusionPass::Run(graph); }

ConvScaleBiasFusionPass::~ConvScaleBiasFusionPass() {
  if (this->transScale != nullptr) {
    delete (this->transScale);
  }
  if (this->transBias != nullptr) {
    delete (this->transBias);
  }
  if (this->newWeightData != nullptr) {
    delete (this->newWeightData);
  }
  if (this->newBiasData != nullptr) {
    delete (this->newBiasData);
  }
}

}  // namespace predict
}  // namespace mindspore
