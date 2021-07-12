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

#ifndef MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_UNIFY_FORMAT_TO_CAFFE_PASS_H_
#define MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_UNIFY_FORMAT_TO_CAFFE_PASS_H_

#include "pass.h"
#include "common/utils.h"

using mindspore::lite::STATUS;
namespace mindspore {
namespace opt {
class UnifyFormatToCaffe : public Pass {
 public:
  UnifyFormatToCaffe() : Pass("unify_format_to_caffe") {}
  ~UnifyFormatToCaffe() override = default;
  void Init(nnie::FmkType fmk_type, bool train_flag = false) {
    fmk_type_ = fmk_type;
    train_flag_ = train_flag;
  }
  bool Run(const FuncGraphPtr &func_graph) override;
  bool RunReset(const FuncGraphPtr &func_graph);

 private:
  STATUS TransTransFusion(const FuncGraphPtr &func_graph);
  STATUS HandleGraphNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);
  STATUS HandleDependFormatNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);
  STATUS InsertPreTranspose(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t index, bool depend);
  STATUS HandleDisdependFormatNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);
  STATUS HandleResetGraphNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);
  STATUS HandleResetShapeChangedNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);
  STATUS HandleResetShapebUnchangedNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);
  nnie::FmkType fmk_type_{nnie::FmkType_CAFFE};
  bool train_flag_{false};
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_OPTIMIZER_GRAPH_UNIFY_FORMAT_TO_CAFFE_PASS_H_
