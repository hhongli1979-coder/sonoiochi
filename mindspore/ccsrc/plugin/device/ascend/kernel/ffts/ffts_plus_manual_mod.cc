/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/ffts/ffts_plus_manual_mod.h"

#include <algorithm>
#include "runtime/rt.h"
#include "utils/ms_context.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/debug/dump_proto.h"
#include "plugin/device/ascend/hal/device/ge_runtime/task_info.h"
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_mod.h"
#include "plugin/device/ascend/kernel/ffts/ffts_plus_utils.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace kernel {
using FftsPlusTaskInfo = ge::model_runner::FftsPlusTaskInfo;
using FftsPlusTaskInfoPtr = std::shared_ptr<FftsPlusTaskInfo>;
using AddressPtrList = std::vector<mindspore::kernel::AddressPtr>;

std::vector<TaskInfoPtr> FftsPlusManualMod::GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                                    const std::vector<AddressPtr> &, uint32_t stream_id) {
  auto anf_node = anf_node_.lock();
  MS_EXCEPTION_IF_NULL(anf_node);
  MS_LOG(INFO) << "ffts plus node: " << anf_node->fullname_with_scope() << " ("
               << common::AnfAlgo::GetCNodePrimitive(anf_node)->name() << ")";

  KernelGraphPtr ffts_graph = common::AnfAlgo::GetNodeAttr<KernelGraphPtr>(anf_node, kAttrFftsGraph);
  MS_EXCEPTION_IF_NULL(ffts_graph);
  DumpFftsGraph(ffts_graph);

  std::vector<CNodePtr> thread_subtask_nods;
  GenTstCtxIds(ffts_graph, thread_subtask_nods);

  GetPredecessors(ffts_graph, pred_nodes_);
  GetSuccessors(succ_ctxs_);

  std::vector<FftsPlusTaskInfo::CtxPtr> ctxs;
  GenTstCtxs(thread_subtask_nods, ctxs);

  size_t ready_ctx_num = 0;
  for (const auto &pred : pred_nodes_) {
    if (pred.second.empty()) {
      ++ready_ctx_num;
    }
  }

  rtFftsPlusSqe_t sqe;
  (void)memset_s(&sqe, sizeof(rtFftsPlusSqe_t), 0, sizeof(rtFftsPlusSqe_t));
  sqe.totalContextNum = ctxs.size();
  sqe.readyContextNum = ready_ctx_num;
  sqe.preloadContextNum = ctxs.size();
  sqe.fftsType = RT_FFTS_PLUS_TYPE;

  FftsPlusTaskInfoPtr task_info_ptr =
    std::make_shared<FftsPlusTaskInfo>(unique_name_, stream_id, sqe, ctxs, NeedDump());
  MS_EXCEPTION_IF_NULL(task_info_ptr);
  DumpFftsPlusTaskInfo(*task_info_ptr);

  return {task_info_ptr};
}

void FftsPlusManualMod::DumpFftsGraph(const KernelGraphPtr &ffts_graph) const {
#ifdef ENABLE_DUMP_IR
  MS_LOG(DEBUG) << "ffts plus graph: " << ffts_graph->ToString();

  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (save_graphs) {
    std::string file_name = "ffts_plus_graph_" + std::to_string(ffts_graph->graph_id());
    DumpIR(file_name + ".ir", ffts_graph);
    DumpIRProto(ffts_graph, file_name);
  }
#endif
}

void FftsPlusManualMod::GenTstCtxIds(const KernelGraphPtr &ffts_graph, vector<CNodePtr> &thread_subtask_nods) {
  auto &exec_nodes = ffts_graph->execution_order();
  for (size_t node_idx = 0; node_idx < exec_nodes.size(); ++node_idx) {
    auto &node = exec_nodes[node_idx];
    MS_EXCEPTION_IF_NULL(node);
    if (!common::AnfAlgo::IsNonTaskOp(node)) {
      thread_subtask_nods.emplace_back(node);
      node_ctx_map_[node] = node_idx;
      MS_LOG(DEBUG) << "ffts plus thread subtask " << node_idx << ": " << node->fullname_with_scope();
    }
  }
}

void FftsPlusManualMod::GetPredecessors(const KernelGraphPtr &ffts_graph,
                                        std::map<AnfNodePtr, std::set<AnfNodePtr>> &preds_map) {
  auto all_nodes = TopoSort(ffts_graph->get_return());
  for (auto &node : all_nodes) {
    if (!node->isa<CNode>()) {
      continue;
    }

    auto node_name = node->fullname_with_scope();
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);

    MS_LOG(DEBUG) << "node in ffts plus graph: " << node->fullname_with_scope() << " ("
                  << common::AnfAlgo::GetCNodePrimitive(node)->name() << ")";
    std::string inputs_str;
    for (const auto &input : cnode->inputs()) {
      inputs_str += " " + input->fullname_with_scope();
    }
    MS_LOG(DEBUG) << "inputs of " << node_name << ":" << inputs_str;

    std::set<AnfNodePtr> pred_nodes;
    size_t input_num = cnode->size() - 1;
    for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
      AnfNodePtr pred_node = common::AnfAlgo::GetInputNode(cnode, input_idx);
      MS_EXCEPTION_IF_NULL(pred_node);

      if (node_ctx_map_.find(pred_node) != node_ctx_map_.end()) {
        pred_nodes.emplace(pred_node);
      } else {
        pred_nodes.insert(preds_map[pred_node].begin(), preds_map[pred_node].end());
      }
    }

    std::string pred_str = "";
    for (const auto &pred_node : pred_nodes) {
      pred_str += " " + pred_node->fullname_with_scope();
    }
    MS_LOG(DEBUG) << "preds of " << node_name << ":" << pred_str;

    std::set<AnfNodePtr> pred_preds;
    for (auto &pred : pred_nodes) {
      pred_preds.insert(preds_map[pred].begin(), preds_map[pred].end());
    }
    std::set<AnfNodePtr> new_preds;
    std::set_difference(pred_nodes.begin(), pred_nodes.end(), pred_preds.begin(), pred_preds.end(),
                        std::inserter(new_preds, new_preds.end()));

    std::string new_pred_str = "";
    for (const auto &pred_node : new_preds) {
      new_pred_str += " " + pred_node->fullname_with_scope();
    }
    MS_LOG(DEBUG) << "new preds of " << node_name << ":" << new_pred_str;

    preds_map[node] = new_preds;
  }
}

void FftsPlusManualMod::GetSuccessors(std::map<AnfNodePtr, std::set<size_t>> &succ_ctxs) {
  for (const auto &[node, pred_nodes] : pred_nodes_) {
    if (node_ctx_map_.find(node) == node_ctx_map_.end()) {
      continue;
    }

    for (const auto &pred_node : pred_nodes) {
      succ_ctxs[pred_node].emplace(node_ctx_map_.at(node));
    }
  }
}

void FftsPlusManualMod::GenTstCtxs(const vector<CNodePtr> &thread_subtask_nods,
                                   vector<FftsPlusTaskInfo::CtxPtr> &ctxs) {
  for (size_t node_idx = 0; node_idx < thread_subtask_nods.size(); ++node_idx) {
    auto &node = thread_subtask_nods[node_idx];
    auto aic_aiv_ctx = GenAicAivCtx(node, node_idx);
    ctxs.emplace_back(aic_aiv_ctx);
  }
}

FftsPlusTaskInfo::CtxPtr FftsPlusManualMod::GenAicAivCtx(const CNodePtr &node, size_t ctx_id) {
  auto aic_aiv_ctx = std::make_shared<FftsPlusTaskInfo::AicAivCtx>();
  MS_EXCEPTION_IF_NULL(node);

  auto kernel_mod = AnfAlgo::GetKernelMod(node);
  MS_EXCEPTION_IF_NULL(kernel_mod);

  auto ascend_kernel_mod = dynamic_cast<AscendKernelMod *>(kernel_mod);
  MS_EXCEPTION_IF_NULL(ascend_kernel_mod);
  std::vector<TaskInfoPtr> task_info_ptrs = ascend_kernel_mod->GenTask(
    kernel_mod->GetInputsAddr(), kernel_mod->GetWorkSpacesAddr(), kernel_mod->GetOutputsAddr(), 0);
  MS_ASSERT(task_info_ptrs.size() == 1);
  auto tbe_task_info = std::dynamic_pointer_cast<ge::model_runner::TbeTaskInfo>(task_info_ptrs[0]);
  MS_EXCEPTION_IF_NULL(tbe_task_info);
  aic_aiv_ctx->id = ctx_id;
  aic_aiv_ctx->stub_func = tbe_task_info->stub_func();
  aic_aiv_ctx->input_addrs = tbe_task_info->input_data_addrs();
  aic_aiv_ctx->output_addrs = tbe_task_info->output_data_addrs();
  aic_aiv_ctx->workspace_addrs = tbe_task_info->workspace_addrs();

  aic_aiv_ctx->task_param_count =
    aic_aiv_ctx->input_addrs.size() + aic_aiv_ctx->output_addrs.size() + aic_aiv_ctx->workspace_addrs.size();

  rtFftsPlusAicAivCtx_t &rt_ctx = aic_aiv_ctx->rt_ctx;
  (void)memset_s(&rt_ctx, sizeof(rtFftsPlusAicAivCtx_t), 0, sizeof(rtFftsPlusAicAivCtx_t));

  // TODO: delete
  auto tbe_kernel_mod = dynamic_cast<TbeKernelMod *>(kernel_mod);
  auto magic = tbe_kernel_mod->Magic();
  MS_LOG(INFO) << "magic of node " << node->fullname_with_scope() << ": " << magic;
  if (magic == "RT_DEV_BINARY_MAGIC_ELF_AIVEC") {
    rt_ctx.contextType = RT_CTX_TYPE_AIV;
  } else if (magic == "RT_DEV_BINARY_MAGIC_ELF_AICUBE") {
    rt_ctx.contextType = RT_CTX_TYPE_AICORE;
  } else if (magic == "RT_DEV_BINARY_MAGIC_ELF") {
    MS_LOG(WARNING) << "not support 1980";
    rt_ctx.contextType = RT_CTX_TYPE_AICORE;
  } else {
    MS_LOG(EXCEPTION) << "not supported kernel magic: " << magic << ", node: " << node->fullname_with_scope();
  }

  rt_ctx.predCntInit = pred_nodes_[node].size();
  rt_ctx.predCnt = rt_ctx.predCntInit;

  const auto &succ_ctx_ids = succ_ctxs_[node];
  rt_ctx.successorNum = succ_ctx_ids.size();
  if (rt_ctx.successorNum > RT_CTX_SUCCESSOR_NUM) {
    MS_LOG(EXCEPTION) << "The number of successor nodes of node " << node->fullname_with_scope()
                      << " should not be greater than " << RT_CTX_SUCCESSOR_NUM << ".";
  }
  size_t succ_index = 0;
  for (auto succ_ctx_id : succ_ctx_ids) {
    rt_ctx.successorList[succ_index++] = succ_ctx_id;
  }

  rt_ctx.aten = 0;  // manual thread mode
  rt_ctx.schem = 0;
  rt_ctx.icachePrefetchCnt = 0;
  rt_ctx.atm = 0;  // manual thread mode
  rt_ctx.threadId = 0;
  rt_ctx.threadDim = 1;
  rt_ctx.nonTailBlockdim = tbe_task_info->block_dim();
  rt_ctx.tailBlockdim = rt_ctx.nonTailBlockdim;

  rt_ctx.pmg = 0;
  rt_ctx.ns = 0;
  rt_ctx.partId = 0;
  rt_ctx.qos = 0;

  vector<uint16_t> src_slot;
  for (size_t i = 0; i < src_slot.size(); ++i) {
    rt_ctx.srcSlot[i] = src_slot[i];
    rt_ctx.prefetchEnableBitmap |= (0x1 << i);
    rt_ctx.prefetchOnceBitmap |= (0x1 << i);
  }

  return aic_aiv_ctx;
}
}  // namespace kernel
}  // namespace mindspore
