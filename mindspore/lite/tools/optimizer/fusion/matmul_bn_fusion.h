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

#ifndef MINDSPORE_LITE_SRC_PASS_FUSION_FC_BN_FUSION_H_
#define MINDSPORE_LITE_SRC_PASS_FUSION_FC_BN_FUSION_H_

#include "tools/optimizer/fusion/conv_transform_fusion.h"

namespace mindspore::opt {
class MatmulBatchNormFusion : public MultiplePatternProcessPass {
 public:
  explicit MatmulBatchNormFusion(FmkType fmk_type = converter::kFmkTypeMs, bool multigraph = true)
      : ConvTransformFusion(multigraph, "MatmulBatchNormFusion") {
    fmk_type_ = fmk_type;
  }
  ~MatmulBatchNormFusion() override = default;

 private:
 std::unordered_map<std::string, VectorRef> DefinePatterns() const override;
  VectorRef DefinePadConvPattern() const;
  VectorRef DefinePadTransposeConvPattern() const;
  const BaseRef DefinePattern() const override;
  void InitTransParam(const CNodePtr &, int, float *, float *) const override;

  private:
  std::vector<int> bn_scale_shape_;
  std::vector<int64_t> bn_in_shape_;
  std::vector<int> pre_weight_shape_;
};
}  // namespace mindspore::opt
#endif  // MINDSPORE_LITE_SRC_PASS_FUSION_CONV_BN_FUSION_H_