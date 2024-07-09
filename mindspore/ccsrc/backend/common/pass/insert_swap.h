/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_PASS_INSERT_SWAP_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_PASS_INSERT_SWAP_H_

#include "include/backend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
// Insert SwapIn and SwapOut node according to attr
class BACKEND_EXPORT InsertSwap : public Pass {
  struct ParameterUser {
    CNodePtr user_node_;
    size_t input_index_;
    size_t execution_order_;
    size_t param_size_;
    bool side_effect_;
  };
public:
  InsertSwap() : Pass("insert_swap") {}
  ~InsertSwap() override = default;
  bool Run(const FuncGraphPtr &graph) override;

private:
  void Init(const FuncGraphPtr &graph);

  bool HandleParameter();
  void CollectOffloadedParameter();
  bool ParamNeedOffload(const ParameterPtr &parameter, size_t *param_size);
  CNodePtr InsertParamSwapIn(const ParameterPtr &parameter, const ParameterUser &user, int64_t swap_key);
  void InsertParamSwapOut(const ParameterUser &user, const CNodePtr &swap_in, int64_t swap_key);

  bool HandleActivation();

  std::map<ParameterPtr, std::vector<ParameterUser>> offloaded_parameters_;
  FuncGraphPtr func_graph_{nullptr};
  KernelGraphPtr kernel_graph_{nullptr};
  size_t load_lead_ = 1;
};
}  // namespace opt
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_PASS_INSERT_SWAP_H_
