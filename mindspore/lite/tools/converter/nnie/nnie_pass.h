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
#include "pass.h"
#include "include/errorcode.h"

using mindspore::lite::STATUS;

namespace mindspore {
namespace opt {
struct SubgraphC {
  int32_t id_;
  bool flag_;
  AnfNodePtr custom_;
  AnfNodePtrList nodes_;
  AnfNodePtrList inputs_nodes_;
  std::vector<std::vector<int64_t>> inputs_dims_;
  std::vector<std::string> inputs_names_;
  AnfNodePtrList outputs_nodes_;
  std::vector<std::vector<int64_t>> outputs_dims_;
  std::vector<std::string> outputs_names_;

  bool has_roipooling_;
  std::string roipooling_input_name;

  explicit SubgraphC(int32_t id);
  ~SubgraphC();
};

class NniePass : public Pass {
 public:
  NniePass() : Pass("nnie") {}
  ~NniePass() override = default;

  bool Run(const FuncGraphPtr &func_graph) override;

 protected:
  static STATUS ReplaceUnSupportedNodes(const FuncGraphPtr &func_graph);
  static STATUS MarkNodes(const FuncGraphPtr &func_graph);
  AnfNodePtrList GetSubgraphNodes(const AnfNodePtrList &cnode_list, int left_id, int right_id, int graph_count);
  STATUS SplitSubgraphs(const FuncGraphPtr &func_graph);
  STATUS FindSubgraphInputNodes();
  STATUS GetSubgraphOutputShapes();
  STATUS FindSubgraphOutputNodes();
  STATUS RemoveLastUnsupportedSubgraph(const FuncGraphPtr &func_graph);
  STATUS BuildCustomOutputs(const FuncGraphPtr &func_graph, SubgraphC *subgraph, CNodePtr *cnode);
  STATUS CreateUnsupportedCustom(const FuncGraphPtr &func_graph);
  STATUS RestoreGraph(const FuncGraphPtr &func_graph);
  STATUS GetWKData(const FuncGraphPtr &func_graph);

  int FindLastSupportedSubGraphId();

  STATUS GetCustomNodeOutputIndex(const FuncGraphPtr &func_graph, const CNodePtr &cnode, std::vector<int> *index);
  STATUS GenerateCustomOutput(const FuncGraphPtr &func_graph);

  STATUS ParseWKData(const FuncGraphPtr &func_graph);
  STATUS MapNodeIOInfo(const FuncGraphPtr &func_graph);
  AnfNodePtr FindNodeByName(const FuncGraphPtr &func_graph, const std::string &node_name);
  STATUS FindSubgraphIOInfo(const FuncGraphPtr &func_graph);
  static STATUS SetCustomAttrs(const SubgraphC &subgraph, int32_t id,
                               std::map<std::string, std::vector<uint8_t>> *custom_attrs);
  static STATUS SetCustomOutputs(const FuncGraphPtr &func_graph, SubgraphC *subgraph, const CNodePtr &new_cnode);
  STATUS CreateCustom(const FuncGraphPtr &func_graph);
  STATUS PrepareGraph(const FuncGraphPtr &func_graph);

  STATUS ModifyGraphInputs(const FuncGraphPtr &func_graph);

 private:
  std::string config_file_;
  FuncGraphManagerPtr manager_;
  std::shared_ptr<std::vector<char>> wk_data_;
  ParameterPtr wk_parameter_;
  std::vector<SubgraphC> subgraphs_;
  std::map<AnfNodePtr, int32_t> node_subgraph_map_;
  std::map<AnfNodePtr, AnfNodePtr> replaced_node_map_;
  std::map<std::string, AnfNodePtr> outname_node_map_;
};

class NnieDumpGraph : public Pass {
 public:
  NnieDumpGraph() : Pass("NnieDumpGraph") {}
  ~NnieDumpGraph() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_NNIE_PASS_H
