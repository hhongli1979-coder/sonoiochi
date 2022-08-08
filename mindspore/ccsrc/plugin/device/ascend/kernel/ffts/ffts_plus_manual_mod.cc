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
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kNumInnerIndex = 0;
constexpr size_t kLenInnerIndex = 1;
constexpr size_t kStrideInnerIndex = 2;
constexpr size_t kNumOutterIndex = 3;
constexpr size_t kStrideOutterIndex = 4;
using FftsPlusTaskInfo = ge::model_runner::FftsPlusTaskInfo;
using FftsPlusTaskInfoPtr = std::shared_ptr<FftsPlusTaskInfo>;
using AddressPtrList = std::vector<mindspore::kernel::AddressPtr>;
using AicAivCtxPtr = std::shared_ptr<FftsPlusTaskInfo::AicAivCtx>;
using DataCtxPtr = std::shared_ptr<FftsPlusTaskInfo::DataCtx>;

std::vector<int64_t> GetParamsFromShape(const std::vector<int64_t> &orig_shape,
                                        const std::vector<int64_t> &slice_shape) {
  std::vector<int64_t> dma_params(5, 1);
  size_t dim = orig_shape.size();
  if (dim == 0) {
    return std::move(dma_params);
  }
  dma_params[kLenInnerIndex] = slice_shape[dim - 1];    // slice_shape[N]
  dma_params[kStrideInnerIndex] = orig_shape[dim - 1];  // orig_shape[N]
  if (dim == 1) {
    return std::move(dma_params);
  }
  dma_params[kNumInnerIndex] = slice_shape[dim - 2];                           // slice_shape[N-1]
  dma_params[kStrideOutterIndex] = orig_shape[dim - 2] * orig_shape[dim - 1];  // orig_shape[N] * orig_shape[N-1]
  if (dim == 2) {
    return std::move(dma_params);
  }
  dma_params[kNumOutterIndex] = slice_shape[dim - 3];  // slice_shape[N-2]
  return std::move(dma_params);
}

// Calculate dma param from origin shape and slice shape.
std::vector<int64_t> GetDmaParams(const AnfNodePtr &node, bool is_output, size_t index) {
  opt::ThreadSliceInfo thread_slice_info;
  std::vector<int64_t> orig_shape;
  std::vector<int64_t> slice_shape;
  if (!opt::GetThreadSliceInfoFromNode(node, &thread_slice_info)) {
    MS_LOG(INFO) << "Get thread slice info form node:" << node->DebugString() << " failed.";
    if (is_output) {
      orig_shape = common::AnfAlgo::GetOutputInferShape(node, index);
    } else {
      orig_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, index);
    }
    return GetParamsFromShape(orig_shape, orig_shape);
  }
  MS_LOG(INFO) << "Get thread slice info form node:" << node->DebugString() << " successfully.";
  if (is_output) {
    slice_shape = thread_slice_info.output_shapes[0][index];
    orig_shape = thread_slice_info.orig_output_shapes[index];
  } else {
    slice_shape = thread_slice_info.input_shapes[0][index];
    orig_shape = thread_slice_info.orig_input_shapes[index];
  }

  size_t slice_dim = slice_shape.size();
  if (slice_dim < 3) {
    MS_LOG(EXCEPTION) << "Rank of node: " << node->DebugString() << " slice shape must be biger than 3 but got "
                      << slice_dim;
  }
  return GetParamsFromShape(orig_shape, slice_shape);
}
}  // namespace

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
  GenTstCtxIds(ffts_graph, &thread_subtask_nods);

  GetPredecessors(ffts_graph, thread_subtask_nods, &pred_nodes_);
  GetSuccessors(&succ_ctxs_);

  std::vector<FftsPlusTaskInfo::CtxPtr> ctxs;
  GenTstCtxs(thread_subtask_nods, &ctxs);

  if (common::GetEnv("MS_DISABLE_FFTS_CACHE") != "1") {
    GenDataCtxs(ffts_graph, thread_subtask_nods, &ctxs);
  }

  size_t ready_ctx_num = 0;
  ready_ctx_num +=
    std::count_if(pred_nodes_.begin(), pred_nodes_.end(), [](const auto &pred) { return pred.second.empty(); });
  ready_ctx_num +=
    std::count_if(ctxs.begin(), ctxs.end(), [](const auto &ctx) { return ctx->type == RT_CTX_TYPE_FLUSH_DATA; });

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

void FftsPlusManualMod::GenTstCtxIds(const KernelGraphPtr &ffts_graph, vector<CNodePtr> *thread_subtask_nods) {
  auto &exec_nodes = ffts_graph->execution_order();
  size_t ctx_index = 0;
  for (size_t node_idx = 0; node_idx < exec_nodes.size(); ++node_idx) {
    auto &node = exec_nodes[node_idx];
    MS_EXCEPTION_IF_NULL(node);
    if (!common::AnfAlgo::IsNonTaskOp(node)) {
      (*thread_subtask_nods).emplace_back(node);
      node_ctx_map_[node] = ctx_index++;
      MS_LOG(DEBUG) << "ffts plus thread subtask " << node_idx << ": " << node->fullname_with_scope();
    }
  }
}

void FftsPlusManualMod::GetPredecessors(const KernelGraphPtr &ffts_graph,
                                        const std::vector<CNodePtr> &thread_subtask_nods,
                                        std::map<AnfNodePtr, std::set<AnfNodePtr>> *preds_map) {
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
    std::string inputs_str = "";
    inputs_str = std::accumulate(
      cnode->inputs().begin(), cnode->inputs().end(), inputs_str,
      [](std::string a, const AnfNodePtr &node) { return std::move(a) + " " + node->fullname_with_scope(); });
    MS_LOG(DEBUG) << "inputs of " << node_name << ":" << inputs_str;

    std::set<AnfNodePtr> pred_nodes;
    size_t input_num = cnode->size() - 1;
    for (size_t input_idx = 0; input_idx < input_num; ++input_idx) {
      AnfNodePtr pred_node = common::AnfAlgo::GetInputNode(cnode, input_idx);
      MS_EXCEPTION_IF_NULL(pred_node);

      if (node_ctx_map_.find(pred_node) != node_ctx_map_.end()) {
        pred_nodes.emplace(pred_node);
      } else {
        pred_nodes.insert((*preds_map)[pred_node].begin(), (*preds_map)[pred_node].end());
      }
    }

    std::string pred_str = "";
    pred_str = std::accumulate(
      pred_nodes.begin(), pred_nodes.end(), pred_str,
      [](std::string a, const auto &pred_node) { return std::move(a) + " " + pred_node->fullname_with_scope(); });
    MS_LOG(DEBUG) << "preds of " << node_name << ":" << pred_str;

    std::set<AnfNodePtr> pred_preds;
    for (auto &pred : pred_nodes) {
      pred_preds.insert((*preds_map)[pred].begin(), (*preds_map)[pred].end());
    }
    std::set<AnfNodePtr> new_preds;
    std::set_difference(pred_nodes.begin(), pred_nodes.end(), pred_preds.begin(), pred_preds.end(),
                        std::inserter(new_preds, new_preds.end()));

    std::string new_pred_str = "";
    new_pred_str = std::accumulate(
      new_preds.begin(), new_preds.end(), new_pred_str,
      [](std::string a, const auto &pred_node) { return std::move(a) + " " + pred_node->fullname_with_scope(); });
    MS_LOG(DEBUG) << "new preds of " << node_name << ":" << new_pred_str;

    (*preds_map)[node] = new_preds;
  }
  for (auto &node : thread_subtask_nods) {
    if (common::AnfAlgo::GetCNodeName(node) == kAtomicAddrCleanOpName) {
      MS_LOG(INFO) << "There is atomic clean op in ffts subgraph. node: " << node->DebugString();
      auto output_node = node->input(kRealInputIndexInDepend);
      auto &pred = (*preds_map)[output_node];
      (*preds_map)[node] = pred;
      pred.insert(node);
    }
  }
}

void FftsPlusManualMod::GetSuccessors(std::map<AnfNodePtr, std::set<size_t>> *succ_ctxs) {
  for (const auto &[node, pred_nodes] : pred_nodes_) {
    if (node_ctx_map_.find(node) == node_ctx_map_.end()) {
      continue;
    }

    for (const auto &pred_node : pred_nodes) {
      (*succ_ctxs)[pred_node].emplace(node_ctx_map_.at(node));
    }
  }
}

void FftsPlusManualMod::GenTstCtxs(const vector<CNodePtr> &thread_subtask_nods,
                                   vector<FftsPlusTaskInfo::CtxPtr> *ctxs) {
  for (size_t node_idx = 0; node_idx < thread_subtask_nods.size(); ++node_idx) {
    auto &node = thread_subtask_nods[node_idx];
    auto aic_aiv_ctx = GenAicAivCtx(node, node_idx);
    (*ctxs).emplace_back(aic_aiv_ctx);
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

  // TODO(liangzelang): delete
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
  return aic_aiv_ctx;
}

void FftsPlusManualMod::GenDataCtxsForNode(const AnfNodePtr &node, bool is_output, size_t *data_ctx_idx,
                                           std::vector<FftsPlusTaskInfo::CtxPtr> *ctxs,
                                           std::map<const void *, size_t> *addr_to_ctx) {
  MS_EXCEPTION_IF_NULL(data_ctx_idx);
  MS_EXCEPTION_IF_NULL(ctxs);
  MS_EXCEPTION_IF_NULL(addr_to_ctx);
  size_t aicaiv_ctx_idx = node_ctx_map_[node];
  vector<size_t> src_slot;
  vector<size_t> successor_list;
  bool is_phony_concat = false;
  if (common::AnfAlgo::CheckPrimitiveType(node, prim::kPrimPhonyConcat)) {
    is_phony_concat = true;
  }
  // Input
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  size_t input_nums = common::AnfAlgo::GetInputNum(cnode);
  for (size_t i = 0; !is_phony_concat && (i < input_nums); ++i) {
    auto kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(common::AnfAlgo::GetInputNode(cnode, i), 0);
    auto input_node = kernel_with_index.first;
    MS_EXCEPTION_IF_NULL(input_node);
    if (common::AnfAlgo::CheckPrimitiveType(input_node, prim::kPrimPhonySplit)) {
      auto slice_idx = kernel_with_index.second;
      auto phony_split = input_node->cast<CNodePtr>();
      const size_t kRealInputIndex = 1;
      kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(phony_split->input(kRealInputIndex), 0);
      input_node = kernel_with_index.first;
      if (common::AnfAlgo::CheckPrimitiveType(input_node, prim::kPrimPhonyConcat)) {
        // TODO(ycj): delete after pass refactor
        auto phony_concat = input_node->cast<CNodePtr>();
        if (phony_concat->size() > slice_idx + 1) {
          kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(phony_concat->input(slice_idx + 1), 0);
          input_node = kernel_with_index.first;
        }
      }
    }
    auto input_addr = AnfAlgo::GetOutputAddr(input_node, kernel_with_index.second);
    MS_EXCEPTION_IF_NULL(input_addr);
    // param || valuenode || fftsop input
    if (input_node->isa<Parameter>() || input_node->isa<ValueNode>() ||
        common::AnfAlgo::CheckPrimitiveType(input_node, prim::kPrimSubGraphInput)) {
      // 1. Add prefetch ctx or update prefetch ctx preCnt, and aic_aiv ctx srcSlot\prefetchEnableBitmap etc.
      // Prefetch ctx is exist for input_addr.
      if (addr_to_ctx->count(input_addr->GetPtr()) != 0) {
        UpdateDataCtx((*addr_to_ctx)[input_addr->GetPtr()], ctxs);
        src_slot.emplace_back((*addr_to_ctx)[input_addr->GetPtr()]);
        continue;
      }
      // Prefetch ctx is not exist for input_addr.
      auto prefetch_ctx = GenDataCtx(RT_CTX_TYPE_FLUSH_DATA, input_addr->GetPtr(), node, false, i);
      prefetch_ctx->id = *data_ctx_idx;
      src_slot.emplace_back(*data_ctx_idx);
      ctxs->emplace_back(std::move(prefetch_ctx));
      (*addr_to_ctx)[input_addr->GetPtr()] = *data_ctx_idx;
      (*data_ctx_idx)++;
    } else if (input_node->isa<CNode>()) {
      // 2. Add invalidate ctx when input node is a cnode which is real node and has ctx_id.
      if (common::AnfAlgo::IsNonTaskOp(input_node->cast<CNodePtr>()) || node_ctx_map_.count(input_node) == 0) {
        MS_LOG(EXCEPTION) << "Node: " << node->DebugString() << " input" << i << ": " << input_node->DebugString()
                          << " is nontask op and has no aic_aiv ctx.";
      }
      // Invalidate ctx is exist for input_addr.
      if (addr_to_ctx->count(input_addr->GetPtr()) != 0) {
        UpdateDataCtx((*addr_to_ctx)[input_addr->GetPtr()], ctxs);
        successor_list.emplace_back((*addr_to_ctx)[input_addr->GetPtr()]);
        continue;
      }
      // Invalidate ctx is not exist for input_addr.
      auto invalidate_ctx = GenDataCtx(RT_CTX_TYPE_INVALIDATE_DATA, input_addr->GetPtr(), node, false, i);
      invalidate_ctx->id = *data_ctx_idx;
      successor_list.emplace_back(*data_ctx_idx);
      ctxs->emplace_back(std::move(invalidate_ctx));
      (*addr_to_ctx)[input_addr->GetPtr()] = *data_ctx_idx;
      (*data_ctx_idx)++;
    } else {
      MS_LOG(EXCEPTION) << "Node: " << node->DebugString() << " input" << i << ": " << input_node->DebugString();
    }
  }
  // Output
  auto output_nums = AnfAlgo::GetOutputAddressNum(node);
  for (size_t i = 0; is_output && i < output_nums; ++i) {
    // 3. Add writeback ctx
    auto output_addr = AnfAlgo::GetOutputAddr(node, i);
    MS_EXCEPTION_IF_NULL(output_addr);
    auto writeback_ctx = GenDataCtx(RT_CTX_TYPE_WRITEBACK_DATA, output_addr->GetPtr(), node, true, i);
    writeback_ctx->id = *data_ctx_idx;
    successor_list.push_back(*data_ctx_idx);
    ctxs->emplace_back(std::move(writeback_ctx));
    (*data_ctx_idx)++;
  }
  // 4. updata aic_aiv ctx srcSlot/prefetchEnableBitmap or successorLists.
  UpdateAicAivCtx(node, src_slot, successor_list, &((*ctxs)[aicaiv_ctx_idx]));
}

void FftsPlusManualMod::GenDataCtxs(const KernelGraphPtr &ffts_kg, const std::vector<CNodePtr> &thread_subtask_nods,
                                    std::vector<FftsPlusTaskInfo::CtxPtr> *ctxs) {
  MS_EXCEPTION_IF_NULL(ffts_kg);
  MS_EXCEPTION_IF_NULL(ctxs);
  bool is_output{false};
  std::map<const void *, size_t> addr_to_ctx;
  auto output_nodes = ffts_kg->outputs();
  size_t aic_aiv_ctxs_nums = ctxs->size();
  size_t data_ctx_idx = aic_aiv_ctxs_nums;
  for (size_t node_idx = 0; node_idx < thread_subtask_nods.size(); ++node_idx) {
    auto &node = thread_subtask_nods[node_idx];
    MS_EXCEPTION_IF_NULL(node);
    if (aic_aiv_ctxs_nums <= node_ctx_map_[node]) {
      MS_LOG(EXCEPTION) << "Node: " << node->DebugString() << " ctx_id: " << node_ctx_map_[node]
                        << " should within [0, " << aic_aiv_ctxs_nums << "]";
    }
    if (std::find(output_nodes.begin(), output_nodes.end(), node) != output_nodes.end()) {
      is_output = true;
    }
    GenDataCtxsForNode(node, is_output, &data_ctx_idx, ctxs, &addr_to_ctx);
  }
}

void FftsPlusManualMod::UpdateAicAivCtx(const AnfNodePtr &node, const std::vector<size_t> &src_slot,
                                        const std::vector<size_t> &data_ctx_succ_list, FftsPlusTaskInfo::CtxPtr *ctx) {
  MS_EXCEPTION_IF_NULL(ctx);
  AicAivCtxPtr aic_aiv_ctx = std::dynamic_pointer_cast<FftsPlusTaskInfo::AicAivCtx>(*ctx);
  rtFftsPlusAicAivCtx_t &rt_ctx = aic_aiv_ctx->rt_ctx;
  for (size_t i = 0; i < src_slot.size(); ++i) {
    rt_ctx.srcSlot[i] = src_slot[i];
    rt_ctx.prefetchEnableBitmap |= (0x1 << i);
    rt_ctx.prefetchOnceBitmap |= (0x1 << i);
  }
  const auto &aic_aiv_succ_list = succ_ctxs_[node];
  rt_ctx.successorNum = aic_aiv_succ_list.size() + data_ctx_succ_list.size();
  if (rt_ctx.successorNum > RT_CTX_SUCCESSOR_NUM) {
    MS_LOG(EXCEPTION) << "The number of successor nodes of node " << node->fullname_with_scope()
                      << " should not be greater than " << RT_CTX_SUCCESSOR_NUM << ".";
  }
  size_t succ_index = 0;
  for (auto aic_aiv_ctx_id : aic_aiv_succ_list) {
    rt_ctx.successorList[succ_index++] = aic_aiv_ctx_id;
  }
  for (auto data_ctx_id : data_ctx_succ_list) {
    rt_ctx.successorList[succ_index++] = data_ctx_id;
  }
}

void FftsPlusManualMod::UpdateDataCtx(size_t ctx_id, std::vector<FftsPlusTaskInfo::CtxPtr> *ctxs) {
  MS_EXCEPTION_IF_NULL(ctxs);
  if (ctx_id >= ctxs->size()) {
    MS_LOG(EXCEPTION) << "data_ctx_id: " << ctx_id << " should be within [0, " << ctxs->size() << "].";
  }
  DataCtxPtr data_ctx = std::dynamic_pointer_cast<FftsPlusTaskInfo::DataCtx>((*ctxs)[ctx_id]);
  rtFftsPlusDataCtx_t &rt_ctx = data_ctx->rt_ctx;
  rt_ctx.cntInit++;
  rt_ctx.cnt++;
  rt_ctx.origConsumerCounter++;
  rt_ctx.runConsumerCounter++;
}

FftsPlusTaskInfo::CtxPtr FftsPlusManualMod::GenDataCtx(rtFftsPlusContextType_t context_type, const void *data_addr,
                                                       const AnfNodePtr &node, bool is_output, size_t index) {
  MS_EXCEPTION_IF_NULL(data_addr);
  auto data_ctx = std::make_shared<FftsPlusTaskInfo::DataCtx>();
  data_ctx->type = context_type;
  rtFftsPlusDataCtx_t &rt_ctx = data_ctx->rt_ctx;
  rt_ctx.contextType = context_type;
  rt_ctx.successorNum = 0;
  rt_ctx.successorList[0] = 0;
  rt_ctx.aten = 1;     // Auto mode: 0, manual mode: 1
  rt_ctx.cntInit = 1;  // Same as cnt
  rt_ctx.cnt = 1;      // Prefetch/invalidate: data consumer nums; write_back: data creator
  rt_ctx.atm = 0;      // No need
  rt_ctx.pmg = 0;
  rt_ctx.ns = 0;
  rt_ctx.partId = 0;
  rt_ctx.qos = 0;
  rt_ctx.threadId = 0;             // Manual mode no need, auto mode need this param
  rt_ctx.threadDim = 0;            // Manual mode no need, auto mode need this param
  rt_ctx.origConsumerCounter = 1;  // Same as cnt
  rt_ctx.runConsumerCounter = 1;   // Same as cnt
  rt_ctx.addressBaseL = (uintptr_t)data_addr & 0xffffffff;
  rt_ctx.addressBaseH = ((uintptr_t)data_addr >> 32) & 0xffffffff;
  rt_ctx.addressOffset = 0;  // Manual mode no need
                             // Auto mode：same as data_size
  auto dma_params = GetDmaParams(node, is_output, index);
  rt_ctx.nonTailNumOutter = dma_params[kNumOutterIndex];
  rt_ctx.nonTailNumInner = dma_params[kNumInnerIndex];
  rt_ctx.nonTailLengthInner = dma_params[kLenInnerIndex];
  rt_ctx.nonTailStrideOutter = dma_params[kStrideOutterIndex];
  rt_ctx.nonTailStrideInner = dma_params[kStrideInnerIndex];
  rt_ctx.tailNumOutter = dma_params[kNumOutterIndex];  // Manual mode: same as nonTailxx param
  rt_ctx.tailNumInner = dma_params[kNumInnerIndex];
  rt_ctx.tailLengthInner = dma_params[kLenInnerIndex];
  rt_ctx.tailStrideOutter = dma_params[kStrideOutterIndex];
  rt_ctx.tailStrideInner = dma_params[kStrideInnerIndex];
  return data_ctx;
}
}  // namespace kernel
}  // namespace mindspore
