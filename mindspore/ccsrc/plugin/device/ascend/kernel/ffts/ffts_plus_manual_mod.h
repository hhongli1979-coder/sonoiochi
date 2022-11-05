/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef _MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FFTS_FFTS_PLUS_MANUAL_MOD_H_
#define _MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FFTS_FFTS_PLUS_MANUAL_MOD_H_

#include <memory>
#include <string>
#include <vector>
#include <set>
#include <map>
#include <utility>
#include "plugin/device/ascend/kernel/ffts/ffts_plus_kernel_mod.h"

namespace mindspore {
namespace kernel {
class FftsPlusManualMod : public FftsPlusKernelMod {
 public:
  FftsPlusManualMod() : FftsPlusKernelMod() {}
  explicit FftsPlusManualMod(const AnfNodePtr &anf_node_ptr) : FftsPlusKernelMod(anf_node_ptr) {}
  ~FftsPlusManualMod() override = default;

  std::vector<TaskInfoPtr> GenTask(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspaces,
                                   const std::vector<AddressPtr> &outputs, uint32_t stream_id) override;

 protected:
  void DumpFftsGraph(const KernelGraphPtr &ffts_subgraph) const;
  void GenTstCtxIds(const KernelGraphPtr &ffts_graph, std::vector<CNodePtr> *thread_subtask_nods);
  void GetPredecessors(const KernelGraphPtr &ffts_subgraph, const std::vector<CNodePtr> &thread_subtask_nods,
                       std::map<AnfNodePtr, std::set<AnfNodePtr>> *preds_map);
  void GetSuccessors(std::map<AnfNodePtr, std::set<size_t>> *succ_ctxs);
  void GenTstCtxs(const std::vector<CNodePtr> &thread_subtask_nods,
                  std::vector<ge::model_runner::FftsPlusTaskInfo::CtxPtr> *ctxs);
  void GenDataCtxs(const KernelGraphPtr &ffts_kg, const std::vector<CNodePtr> &thread_subtask_nods,
                   std::vector<ge::model_runner::FftsPlusTaskInfo::CtxPtr> *ctxs);
  void GenDataCtxsForNode(const AnfNodePtr &node, bool is_output, size_t *data_ctx_idx,
                          std::vector<ge::model_runner::FftsPlusTaskInfo::CtxPtr> *ctxs,
                          std::map<const void *, size_t> *addr_to_ctx);
  ge::model_runner::FftsPlusTaskInfo::CtxPtr GenAicAivCtx(const CNodePtr &node, size_t ctx_idx);
  ge::model_runner::FftsPlusTaskInfo::CtxPtr GenDataCtx(rtFftsPlusContextType_t context_type, const void *data_addr,
                                                        const AnfNodePtr &node, bool is_output, size_t index);
  void UpdateAicAivCtx(const AnfNodePtr &node, const std::vector<size_t> &src_slot,
                       const std::vector<size_t> &data_ctx_succ_list,
                       ge::model_runner::FftsPlusTaskInfo::CtxPtr *rt_ctx);
  void UpdateDataCtx(size_t ctx_id, std::vector<ge::model_runner::FftsPlusTaskInfo::CtxPtr> *ctxs);
  std::map<AnfNodePtr, size_t> node_ctx_map_;
  std::map<AnfNodePtr, std::set<AnfNodePtr>> pred_nodes_;
  std::map<AnfNodePtr, std::set<size_t>> succ_ctxs_;
};

using FftsPlusManualModPtr = std::shared_ptr<FftsPlusManualMod>;
}  // namespace kernel
}  // namespace mindspore
#endif  // _MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FFTS_FFTS_PLUS_MANUAL_MOD_H_
