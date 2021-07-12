/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_WEIGHT_FORMAT_TO_CAFFE_PASS_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_WEIGHT_FORMAT_TO_CAFFE_PASS_H_

#include "pass.h"
#include "common/utils.h"

namespace mindspore::opt {
class ConvWeightToCaffe : public Pass {
 public:
  ConvWeightToCaffe() : Pass("conv_weight_to_caffe_pass") {}
  ~ConvWeightToCaffe() override = default;
  void init(nnie::FmkType fmk_type) { fmk_type_ = fmk_type; }
  bool Run(const FuncGraphPtr &graph) override;
  bool RunReset(const FuncGraphPtr &graph);

 private:
  lite::STATUS ConvWeightFormatTrans(const FuncGraphPtr &graph, bool is_reset);

 private:
  nnie::FmkType fmk_type_ = nnie::FmkType_CAFFE;
};
}  // namespace mindspore::opt
#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_WEIGHT_FORMAT_TO_CAFFE_PASS_H_
