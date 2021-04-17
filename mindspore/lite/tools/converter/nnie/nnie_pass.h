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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_PASS_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_PASS_H

#include <vector>
#include <string>
#include <utility>
#include <memory>
#include <map>
#include "backend/optimizer/common/pass.h"
#include "include/errorcode.h"
#include "tools/converter/converter_flags.h"

using mindspore::lite::STATUS;
using mindspore::lite::converter::Flags;
using mindspore::lite::converter::FmkType;

namespace mindspore {
namespace opt {
struct SubgraphC {
  int32_t id_;
  bool flag_;
  AnfNodePtr custom_;
  AnfNodePtrList nodes_;
  AnfNodePtrList inputs_;
  AnfNodePtrList outputs_;
  std::vector<std::vector<int64_t>> outputs_dims_;

  SubgraphC(int32_t id, bool flag, const AnfNodePtrList &nodes);
  ~SubgraphC();
};

class NniePass : public Pass {
 public:
  NniePass() : Pass("nnie") {}
  ~NniePass() override = default;

  void SetConfigFile(const Flags *config, std::string config_file) {
    config_file_ = std::move(config_file);
    config_ = config;
  }
  void SetFmkType(FmkType fmk_type) { fmk_type_ = fmk_type; }
  bool Run(const FuncGraphPtr &func_graph) override;

 protected:
  static STATUS MarkNodes(const FuncGraphPtr &func_graph);
  AnfNodePtrList GetSubgraphNodes(const AnfNodePtrList &cnode_list, int left_id, int right_id, int graph_count);
  STATUS SplitSubgraphs(const FuncGraphPtr &func_graph);
  STATUS FindSubgraphIONodes();
  STATUS CreateCustomNode(const FuncGraphPtr &func_graph);
  STATUS SetCustomAttr(const FuncGraphPtr &func_graph);
  STATUS GenerCustomOutput(const FuncGraphPtr &func_graph, const std::vector<std::vector<std::string>> &custom_names);
  STATUS ReplaceSubgraphWithCustom(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager, bool flag);
  STATUS RestoreGraphsFromWk(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager);

  STATUS CreateWKTensor(const FuncGraphPtr &func_graph, const std::shared_ptr<std::vector<char>> &data);
  STATUS GetWKData(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager);
  STATUS AddWKDataToCustomNode();
  STATUS ModifyGraphInputs(const FuncGraphPtr &func_graph);

 private:
  std::string config_file_;
  const Flags *config_;
  FmkType fmk_type_ = FmkType::FmkType_CAFFE;
  ParameterPtr wk_parameter_;
  std::vector<SubgraphC> subgraphs_;
  std::vector<std::vector<std::string>> custom_names_;
  std::map<AnfNodePtr, int32_t> node_subgraph_map_;
  std::map<AnfNodePtr, AnfNodePtr> cnode_map_;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_PASS_H
