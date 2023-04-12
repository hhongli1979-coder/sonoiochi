/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FORMAT_TYPE_INSERT_TRANS_DATA_V2_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FORMAT_TYPE_INSERT_TRANS_DATA_V2_H_
#include <vector>
#include <string>
#include <utility>
#include <memory>
#include "ir/anf.h"
#include "include/backend/optimizer/pass.h"
#include "include/backend/optimizer/optimizer.h"
#include "include/backend/optimizer/helper.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
namespace mindspore {
namespace opt {
class InsertTransDataV2 : public Pass {
 public:
  explicit InsertTransDataV2() : Pass("insert_tran_data_v2"), kernel_select_(std::make_shared<KernelSelect>()) {}
  ~InsertTransDataV2() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 private:
  KernelSelectPtr kernel_select_;
  AnfNodePtr CreateTransData(const AnfNodePtr &input_node, const AnfNodePtr &orig_node, const FuncGraphPtr &func_graph,
                             const std::string &src_format, const std::string &dst_format, size_t idx,
                             bool is_output = false, int64_t groups = 1);
  CNodePtr CreateNewCNode(const std::vector<AnfNodePtr> &new_inputs, const CNodePtr &orig_node,
                          const FuncGraphPtr &func_graph);
  std::vector<AnfNodePtr> TryInsertTransOp(const CNodePtr &orig_node, const FuncGraphPtr &func_graph);

  void InsertTransDataForNetOutput(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &mg);
  void DealOutput(const FuncGraphPtr &graph, const FuncGraphManagerPtr &mg, const AnfNodePtr &node);
  void InsertTransDataForOutput(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &mg, const AnfNodePtr &node);
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FORMAT_TYPE_INSERT_TRANS_DATA_V2_H_
