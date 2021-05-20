/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_PASS_FUSION_BATCHNORM_CONVERT_SCALE_PASS_H
#define MINDSPORE_LITE_SRC_PASS_FUSION_BATCHNORM_CONVERT_SCALE_PASS_H

#include "schema/inner/model_generated.h"
#include "backend/optimizer/common/pass.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/converter_flags.h"
#include "tools/common/tensor_util.h"

using mindspore::lite::converter::FmkType;
namespace mindspore::opt {
class BatchNormConvertScalePass : public Pass {
 public:
  BatchNormConvertScalePass() : Pass("BatchNormConvertScalePass") {}
  ~BatchNormConvertScalePass() override = default;
  bool Run(const FuncGraphPtr &graph) override;

 private:
  void CalTransale(const AnfNodePtr &bn_scale_node, const AnfNodePtr &bn_var_node, float *trans_scale, float eps,
                   int kernel_num);
  void CalTransBias(const AnfNodePtr &bn_mean_node, const AnfNodePtr &bn_bias_node, const float *trans_scale,
                    float *trans_bias, int kernel_num);
  CNodePtr NewScaleNode(const FuncGraphPtr &func_graph, const AnfNodePtr input_node, const AnfNodePtr scale_node,
                        const AnfNodePtr bias_node, int axis);
  int GetChannel(const CNodePtr &cnode);
  STATUS CalEstimatedData(const AnfNodePtr &origin_node, const AnfNodePtr &scale_factor_node);
  int InitFusedBatchNormNode(const CNodePtr &cnode);
  int InItBatchNormNode(const CNodePtr &cnode);
  bool InitAxis(const CNodePtr &cnode);
  int InitTransWeight(const FuncGraphPtr &func_graph, float *trans_bias);
  int InitTransBias(const FuncGraphPtr &func_graph, float *trans_bias);

 private:
  AnfNodePtr bn_mean_node_ = nullptr;
  AnfNodePtr bn_variance_node_ = nullptr;
  AnfNodePtr bn_scale_node_ = nullptr;
  AnfNodePtr bn_bias_node_ = nullptr;
  ParameterPtr bias_parameter_ = nullptr;
  ParameterPtr weight_parameter_ = nullptr;
  float epsi_ = 0;
  int axis_ = -1;
  int kernel_nums_;
};
}  // namespace mindspore::opt
#endif  // MINDSPORE_LITE_SRC_PASS_FUSION_BATCHNORM_CONVERT_SCALE_PASS_H
