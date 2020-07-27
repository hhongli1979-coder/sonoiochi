/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: mslite
 * Author: mslite
 * Create: 2019-12-13
 */

#ifndef MINDSPORE_PREDICT_CONV_SCALE_BIAS_FUSION_PASS_H
#define MINDSPORE_PREDICT_CONV_SCALE_BIAS_FUSION_PASS_H

#include "tools/converter/optimizer/fusion/fusion_pass.h"
#include <string>
#include <unordered_map>
#include <memory>

namespace mindspore {
namespace lite {
struct BNWeightTensors {
  TensorT *meanTensor = nullptr;
  TensorT *varianceTensor = nullptr;
  TensorT *scaleTensor = nullptr;
  TensorT *biasTensor = nullptr;
};

class ConvScaleBiasFusionPass : public FusionPass {
 public:
  ConvScaleBiasFusionPass() = default;

  ~ConvScaleBiasFusionPass() override;

  STATUS DefinePattern() override = 0;

  // 1. generate biasTensor according to BN weightTensor
  // 2. change attr of conv
  // 3. delete BN node
  STATUS DoFusion(MetaGraphT *graph,const std::string &patternName,
                  std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) override;

  STATUS Run(MetaGraphT *graph) override;

 protected:
  // call GetTransParam() and CalConvWeightTensors()
  STATUS GenConvWeightTensors(MetaGraphT *graph, const std::shared_ptr<Path>& convPath, std::shared_ptr<Path> dstPath);

  // fill this->transScale and this->transBias
  virtual STATUS GetTransParam(MetaGraphT *graph, std::shared_ptr<Path> dstPath, int32_t kernelNum) = 0;

  // fill this->newWeightTensor and this->newBiasTensor according to this->transScale and this->transBias
  STATUS CalConvWeightTensors(MetaGraphT *graph, const std::shared_ptr<Path>& convPath, int32_t kernelNum);

  STATUS CalNewWeightTensor(TensorT *oldWeightTensor, int32_t kernelNum, size_t kernelSize);

  STATUS CalNewBiasTensor(TensorT *oldWeightTensor, TensorT *oldBiasTensor, int32_t kernelNum);

 protected:
  float *transScale = nullptr;
  float *transBias = nullptr;
  float *newWeightData = nullptr;
  float *newBiasData = nullptr;
  std::unique_ptr<TensorT> newWeightTensor = nullptr;
  std::unique_ptr<TensorT> newBiasTensor = nullptr;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_CONV_SCALE_BIAS_FUSION_PASS_H
