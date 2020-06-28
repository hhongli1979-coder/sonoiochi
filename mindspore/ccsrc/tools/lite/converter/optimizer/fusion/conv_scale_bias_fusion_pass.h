/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: mslite
 * Author: mslite
 * Create: 2019-12-13
 */

#ifndef MINDSPORE_PREDICT_CONV_SCALE_BIAS_FUSION_PASS_H
#define MINDSPORE_PREDICT_CONV_SCALE_BIAS_FUSION_PASS_H

#include "fusion_pass.h"

namespace mindspore {
namespace predict {
struct BNWeightTensors {
  TensorDefT *meanTensor = nullptr;
  TensorDefT *varianceTensor = nullptr;
  TensorDefT *scaleTensor = nullptr;
  TensorDefT *biasTensor = nullptr;
};

class ConvScaleBiasFusionPass : public FusionPass {
 public:
  ConvScaleBiasFusionPass() = default;

  ~ConvScaleBiasFusionPass() override;

  STATUS DefinePattern() override = 0;

  // 1. generate biasTensor according to BN weightTensor
  // 2. change attr of conv
  // 3. delete BN node
  STATUS DoFusion(GraphDefT *graph, std::string patternName,
                  std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) override;

  STATUS Run(GraphDefT *graph) override;

 protected:
  // call GetTransParam() and CalConvWeightTensors()
  STATUS GenConvWeightTensors(GraphDefT *graph, std::shared_ptr<Path> convPath, std::shared_ptr<Path> dstPath);

  // fill this->transScale and this->transBias
  virtual STATUS GetTransParam(GraphDefT *graph, std::shared_ptr<Path> dstPath, int32_t kernelNum) = 0;

  // fill this->newWeightTensor and this->newBiasTensor according to this->transScale and this->transBias
  STATUS CalConvWeightTensors(GraphDefT *graph, std::shared_ptr<Path> convPath, int32_t kernelNum);

  STATUS CalNewWeightTensor(TensorDefT *oldWeightTensor, const int32_t kernelNum, const size_t kernelSize);

  STATUS CalNewBiasTensor(TensorDefT *oldWeightTensor, TensorDefT *oldBiasTensor, const int32_t kernelNum);

 protected:
  float *transScale = nullptr;
  float *transBias = nullptr;
  float *newWeightData = nullptr;
  float *newBiasData = nullptr;
  std::unique_ptr<TensorDefT> newWeightTensor = nullptr;
  std::unique_ptr<TensorDefT> newBiasTensor = nullptr;
};
}  // namespace predict
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_CONV_SCALE_BIAS_FUSION_PASS_H
