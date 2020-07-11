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

#ifndef MS_AWARE_QUANTIZER_H
#define MS_AWARE_QUANTIZER_H

#include <array>
#include "quantizer.h"
#include "common/op_utils.h"

namespace mindspore {
namespace predict {
inline namespace quant {
struct InputArray {
 public:
  std::unique_ptr<QuantParamT> quantParam;
  float mMin = 0.0f;
  float mMax = 0.0f;
  // todo assume this
  bool narrowRange = false;
  // todo assume this
  int numBits = 8;

  InputArray(float mean, float stdDev);

  ~InputArray() = default;

  STATUS InitQuantParam();

  STATUS SetInputArrayQP(std::unique_ptr<SubGraphDefT> &subGraph, size_t inputTensorIdx);
};

class AwareQuantizer : public Quantizer {
 public:
  explicit AwareQuantizer(GraphDefT *graph);

  STATUS Init(std::string stdValues, std::string meanValues);

  ~AwareQuantizer() = default;

  STATUS RemoveFakeQuant() override;

  STATUS GenerateQuantParam() override;

  STATUS DetermineNodeQuantType();

  STATUS DoQuantize() override;

 private:
  // RemoveFakeQuant
  STATUS SetAttrToConvolution(const SubGraphDefT *subGraph, OpDefT *node);

  STATUS GenerateDefaultQuantParam(const SubGraphDefT *subGraph);

  STATUS QuantAddConstTensor(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node);

  STATUS QuantDetectionPostProcessConstTensor(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node);

  STATUS QuantConvBias(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node);

  STATUS QuantConvWeight(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node);

  float inputScale = 0.0f;

  std::unique_ptr<InputArray> mInputArray;

  //  const static std::array<OpT, 7> propagatedOps;
};
}  // namespace quant
}  // namespace predict
}  // namespace mindspore
#endif
