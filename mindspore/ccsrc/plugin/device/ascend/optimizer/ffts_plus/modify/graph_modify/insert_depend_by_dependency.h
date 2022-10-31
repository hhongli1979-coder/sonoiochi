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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INSERT_DEPEND_BY_DEPENDENCY_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INSERT_DEPEND_BY_DEPENDENCY_H_

#include <vector>
#include <string>
#include <utility>
#include "backend/common/optimizer/optimizer.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"

namespace mindspore {
namespace opt {
class InsertDependByDependency : public PatternProcessPass {
 public:
  explicit InsertDependByDependency(const FFTSKnowledgeLibPtr &knowledge_lib,
                                    const HashMap<AnfNodePtr, NodeSliceInfoPtr> &node_slice_info_map,
                                    bool multigraph = true)
      : PatternProcessPass("insert_depend_by_dependency", multigraph),
        knowledge_lib_(knowledge_lib),
        node_slice_info_map_(node_slice_info_map) {}
  ~InsertDependByDependency() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const override;

 private:
  std::vector<std::pair<std::string, size_t>> MakeDependency(
    const FuncGraphPtr &graph, const AnfNodePtr &node,
    const std::vector<std::pair<std::string, size_t>> &dependency) const;
  bool InsertDepend(const FuncGraphPtr &graph, const AnfNodePtr &depend_from_node,
                    const AnfNodePtr &depend_to_node) const;
  FFTSKnowledgeLibPtr knowledge_lib_;
  HashMap<AnfNodePtr, NodeSliceInfoPtr> node_slice_info_map_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INSERT_DEPEND_BY_DEPENDENCY_H_
