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

#include <cmath>
#include "conv_bn_fusion_pass.h"
#include "securec/include/securec.h"
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace predict {
#define CAFFE_BATCHNORM_OP_WEIGHT_NUM 2
#define TF_BATCHNORM_OP_WEIGHT_NUM 4
#define CAFFE_BATCHNORM_MEAN_INDEX 0
#define CAFFE_BATCHNORM_VARIANCE_INDEX 1
#define TF_BATCHNORM_SCALE_INDEX 0
#define TF_BATCHNORM_BIAS_INDEX 1
#define TF_BATCHNORM_MEAN_INDEX 2
#define TF_BATCHNORM_VARIANCE_INDEX 3

constexpr const float EPS = 1e-8;
constexpr const float EPS_DEFAULT_FLOAT = 1e-5;
constexpr const float POW_NUM = 0.5;

STATUS ConvBNFusionPass::DoFusion(GraphDefT *graph, std::string patternName,
                                  std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) {
  return ConvScaleBiasFusionPass::DoFusion(graph, patternName, matchedPath);
}

STATUS ConvBNFusionPass::DefinePattern() {
  auto convOp = std::make_shared<PatternOp>();
  convOp->id = kConvName;
  convOp->types = {OpT_Conv2D, OpT_DepthwiseConv2D};
  auto bnOp = std::make_shared<PatternOp>();
  bnOp->id = DST_NAME;
  bnOp->types = {OpT_FusedBatchNorm, OpT_CaffeBatchNorm};
  bnOp->left = convOp;

  std::unique_ptr<FusionPattern> fusionPattern(new (std::nothrow) FusionPattern("ConvBatchNormFusion"));
  if (fusionPattern == nullptr) {
    MS_LOGE("new fusionPattern failed");
    return RET_ERROR;
  }
  fusionPattern->AddPatternOp(convOp);
  fusionPattern->AddPatternOp(bnOp);
  fusionPattern->Finish();

  this->patterns.emplace_back(fusionPattern.release());

  return RET_OK;
}

STATUS ConvBNFusionPass::Run(GraphDefT *graph) { return ConvScaleBiasFusionPass::Run(graph); }

STATUS ConvBNFusionPass::GetTransParam(GraphDefT *graph, std::shared_ptr<Path> bnPath, int32_t kernelNum) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(bnPath != nullptr);

  BNWeightTensors bnWeightTensors;

  auto status = GetBnWeightTensors(graph, bnPath, kernelNum, bnWeightTensors);
  if (status != RET_OK) {
    MS_LOGE("GetBnWeightTensors error %d", status);
    return status;
  }
  TensorDefT *meanTensor = bnWeightTensors.meanTensor;
  TensorDefT *varianceTensor = bnWeightTensors.varianceTensor;
  TensorDefT *scaleTensor = bnWeightTensors.scaleTensor;
  TensorDefT *biasTensor = bnWeightTensors.biasTensor;

  auto *meanData = reinterpret_cast<float *>(meanTensor->data.data());
  auto *varianceData = reinterpret_cast<float *>(varianceTensor->data.data());

  float eps = EPS_DEFAULT_FLOAT;
  status = GetBnEpsilon(graph, bnPath, eps);
  if (status != RET_OK) {
    MS_LOGE("GetBnEpsilon failed %d", status);
    return status;
  }

  // cal transScale, tf : scale/sqrt(variance + eps); caffe : 1/sqrt(variance + eps)
  if (memcpy_s(transScale, kernelNum * sizeof(float), varianceData, kernelNum * sizeof(float)) != 0) {
    MS_LOGE("memcpy_s transScale error");
    return RET_ERROR;
  }
  // 1/sqrt(variance + eps)
  for (int32_t i = 0; i < kernelNum; i++) {
    float tmp = transScale[i] + eps;
    tmp = pow(tmp, POW_NUM);
    transScale[i] = 1 / tmp;
  }

  if (scaleTensor != nullptr) {
    auto *scaleData = reinterpret_cast<float *>(scaleTensor->data.data());
    // scale/sqrt(variance + eps)
    for (int32_t i = 0; i < kernelNum; i++) {
      transScale[i] *= scaleData[i];
    }
  }

  // cal transBias, tf : -scale*mean/sqrt(variance + eps) + bias; caffe : -mean/sqrt(variance + eps)
  //-mean/sqrt(variance + eps)
  for (int32_t i = 0; i < kernelNum; i++) {
    transBias[i] = -meanData[i] * transScale[i];
  }

  if (biasTensor != nullptr) {
    auto *biasData = reinterpret_cast<float *>(biasTensor->data.data());
    //-scale*mean/sqrt(variance + eps) + bias
    for (int32_t i = 0; i < kernelNum; i++) {
      transBias[i] += biasData[i];
    }
  }

  return RET_OK;
}

// BatchNorm weight Tensor definition:
// caffe
//   estimated_mean  --0
//   estimated_variance  --1
// tensorflow
//   scale    -- 0
//   bias        --1
//   estimated_mean  --2
//   estimated_variance  --3
STATUS ConvBNFusionPass::GetBnWeightTensors(GraphDefT *graph, std::shared_ptr<Path> bnPath, int32_t kernelNum,
                                            BNWeightTensors &bnWeightTensors) {
  MS_ASSERT(graph != nullptr);
  MS_ASSERT(bnPath != nullptr);
  auto subGraph = graph->subgraphs.at(bnPath->subGraphIdx).get();
  auto bnNode = subGraph->nodes.at(bnPath->nodeIdx).get();
  auto bnWeightTensorIdxes = bnNode->inputIndex;
  bnWeightTensorIdxes.erase(bnWeightTensorIdxes.begin());
  if (bnWeightTensorIdxes.size() == CAFFE_BATCHNORM_OP_WEIGHT_NUM) {
    bnWeightTensors.meanTensor = subGraph->allTensors.at(bnWeightTensorIdxes[CAFFE_BATCHNORM_MEAN_INDEX]).get();
    bnWeightTensors.varianceTensor = subGraph->allTensors.at(bnWeightTensorIdxes[CAFFE_BATCHNORM_VARIANCE_INDEX]).get();
  } else if (bnWeightTensorIdxes.size() == TF_BATCHNORM_OP_WEIGHT_NUM) {
    bnWeightTensors.scaleTensor = subGraph->allTensors.at(bnWeightTensorIdxes[TF_BATCHNORM_SCALE_INDEX]).get();
    bnWeightTensors.biasTensor = subGraph->allTensors.at(bnWeightTensorIdxes[TF_BATCHNORM_BIAS_INDEX]).get();
    bnWeightTensors.meanTensor = subGraph->allTensors.at(bnWeightTensorIdxes[TF_BATCHNORM_MEAN_INDEX]).get();
    bnWeightTensors.varianceTensor = subGraph->allTensors.at(bnWeightTensorIdxes[TF_BATCHNORM_VARIANCE_INDEX]).get();
  } else {
    MS_LOGE("BatchNorm should has %d or %d weight tensors, current number of weight tensors %zu",
            CAFFE_BATCHNORM_OP_WEIGHT_NUM, TF_BATCHNORM_OP_WEIGHT_NUM, bnWeightTensorIdxes.size());
    return RET_ERROR;
  }

  if (bnWeightTensors.meanTensor == nullptr) {
    MS_LOGE("BatchNorm's mean tensor is nullptr");
    return RET_ERROR;
  }

  if (bnWeightTensors.varianceTensor == nullptr) {
    MS_LOGE("BatchNorm's variance tensor is nullptr");
    return RET_ERROR;
  }

  if (kernelNum != bnWeightTensors.meanTensor->data.size() * sizeof(uint8_t) / sizeof(float)) {
    MS_LOGE("conv kernel num %u is expected to be equal to mean size(%lu)", kernelNum,
            bnWeightTensors.meanTensor->data.size() * sizeof(uint8_t) / sizeof(float));
    return RET_ERROR;
  }

  if (kernelNum != bnWeightTensors.varianceTensor->data.size() * sizeof(uint8_t) / sizeof(float)) {
    MS_LOGE("conv kernel num %u is expected to be equal to variance size(%lu)", kernelNum,
            bnWeightTensors.varianceTensor->data.size() * sizeof(uint8_t) / sizeof(float));
    return RET_ERROR;
  }

  if (bnWeightTensors.scaleTensor != nullptr) {
    if (kernelNum != bnWeightTensors.scaleTensor->data.size() * sizeof(uint8_t) / sizeof(float)) {
      MS_LOGE("conv kernel num %u is expected to be equal to scale size(%lu)", kernelNum,
              bnWeightTensors.scaleTensor->data.size() * sizeof(uint8_t) / sizeof(float));
      return RET_ERROR;
    }
  }

  if (bnWeightTensors.biasTensor != nullptr) {
    if (kernelNum != bnWeightTensors.biasTensor->data.size() * sizeof(uint8_t) / sizeof(float)) {
      MS_LOGE("conv kernel num %u is expected to be equal to bias size(%lu)", kernelNum,
              bnWeightTensors.biasTensor->data.size() * sizeof(uint8_t) / sizeof(float));
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS ConvBNFusionPass::GetBnEpsilon(GraphDefT *graph, std::shared_ptr<Path> bnPath, float &eps) {
  MS_ASSERT(graph != nullptr);
  auto bnNode = graph->subgraphs.at(bnPath->subGraphIdx)->nodes.at(bnPath->nodeIdx).get();
  MS_ASSERT(bnNode != nullptr);
  if (bnNode->attr.type == OpT_FusedBatchNorm) {
    eps = bnNode->attr.AsFusedBatchNorm()->epsilon;
  } else if (bnNode->attr.type == OpT_CaffeBatchNorm) {
    eps = bnNode->attr.AsCaffeBatchNorm()->epsilon;
  } else {
    MS_LOGE("match pattern has error, %s not BatchNorm node", bnNode->name.c_str());
    return RET_ERROR;
  }

  if (eps < EPS) {
    eps = EPS_DEFAULT_FLOAT;
  }
  return RET_OK;
}
}  // namespace predict
}  // namespace mindspore