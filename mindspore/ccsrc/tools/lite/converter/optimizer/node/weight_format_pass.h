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

#ifndef MINDSPORE_PREDICT_WEIGHT_FORMAT_PASS_H
#define MINDSPORE_PREDICT_WEIGHT_FORMAT_PASS_H

#include "tools/lite/converter/optimizer.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace predict {
class WeightFormatPass : public NodePass {
 public:
  WeightFormatPass() = default;

  ~WeightFormatPass() override = default;

  void SetQuantType(QuantType quantType);

  void SetFmkType(FmkType fmkType);

  STATUS Run(GraphNode *graphNode) override;

 private:
  // correct weightTensor->Format
  STATUS ShapeFormatTrans(GraphNode *graphNode);

  // transform weightTensor data and format
  // if quant : conv transform dataFormat to NHWC, weight format to HWCK
  // if quant : depth transform dataFormat to NCHW, weight format to CKHW
  STATUS QuantDataFormatTrans(GraphNode *graphNode);

  // if no quant : transform dataFormat to NCHW, weight format to KCHW/CKHW
  STATUS NonQuantDataFormatTrans(GraphNode *graphNode);

 private:
  QuantType quantType = QuantType_QUANT_NONE;
  FmkType fmkType = FmkType_TF;
};
}  // namespace predict
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_WEIGHT_FORMAT_PASS_H
