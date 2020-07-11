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

#ifndef CALC_QUANT_PARAM_H
#define CALC_QUANT_PARAM_H

#include <unordered_map>
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"

namespace mindspore {
namespace predict {
class QuantParamCalcer {
 public:
  virtual ~QuantParamCalcer() = default;
  virtual int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node);

 protected:
  STATUS ComputeConstQuantParam(std::unique_ptr<TensorDefT> &tensor, std::unique_ptr<QuantParamT> &quantParam);

 protected:
  size_t inputParamDone = 0;
  size_t outputParamDone = 0;
};

class CommonCalcer : public QuantParamCalcer {
 public:
  CommonCalcer() = default;
  ~CommonCalcer() override = default;
  int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) override;
};

class LinearCalcer : public QuantParamCalcer {
 public:
  LinearCalcer() = default;
  ~LinearCalcer() override = default;
  int Calc(std::unique_ptr<SubGraphDefT> &subGraph, std::unique_ptr<OpDefT> &node) override;
};

class QuantParamCalcRegister {
 public:
  ~QuantParamCalcRegister();
  QuantParamCalcer *GetQuantParamCalcer(OpT opType);
  static QuantParamCalcRegister *GetInstance();

 private:
  QuantParamCalcRegister();
  std::unordered_map<int, QuantParamCalcer *> _registerMap;
};
}  // namespace predict
}  // namespace mindspore

#endif
