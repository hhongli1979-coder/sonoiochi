/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_MUL_ADD_FUSION_DYBAMIC_H
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_MUL_ADD_FUSION_DYBAMIC_H

#include "ir/anf.h"
#include "backend/common/optimizer/pass.h"
#include "mindapi/base/types.h"
#include "tools/optimizer/graph/preprocess_dynamic_shape.h"

namespace mindspore {
namespace opt {
class MulAddFusionDynamic : public Pass {
 public:
  explicit MulAddFusionDynamic(int quant_type) : Pass("MulAddFusionDynamic"), quant_type_(quant_type) {}
  ~MulAddFusionDynamic() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 private:
  int DoFusion(const FuncGraphPtr &func_graph, const CNodePtr &add);
  bool CheckCanBeFused(const FuncGraphPtr &func_graph, const CNodePtr &add);
  bool CheckInputs(const FuncGraphPtr &func_graph, const CNodePtr &add, const CNodePtr &mul, size_t bias_index);
  bool CheckShapes(const ShapeVector &src_shape, const ShapeVector &scale_shape, const ShapeVector &offset_shape);
  int quant_type_{0};
  DynamicShapePreprocessor preprocessor_;
  AnfNodePtr src_{nullptr};
  AnfNodePtr scale_{nullptr};
  AnfNodePtr offset_{nullptr};
  bool exchange_{false};
  int axis_{0};
  ActivationType scale_act_type_{NO_ACTIVATION};
  ShapeVector update_offset_shape_;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_FUSION_MUL_ADD_FUSION_DYBAMIC_H
