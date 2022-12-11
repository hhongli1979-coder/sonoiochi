#include "recomputev2.h"
#include <queue>
#include <bitset>
#include <ctime>
#include <iostream>
#include <fstream>
#include "include/common/utils/utils.h"
#include "mindspore/core/utils/ms_context.h"
#include "mindspore/ccsrc/backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ir/dtype/type.h"
#include "mindspore/core/ir/dtype.h"
#include "backend/common/optimizer/helper.h"
#include "mindspore/core/ir/anf.h"
#include "mindspore/core/ir/manager.h"
#include "include/common/debug/anf_ir_dump.h"

namespace mindspore {
namespace auto_recompute {
constexpr auto kGradientsFlag = "Gradients";
const int64_t fusion_id_increasement_size = 2000;
bool RecomputeV2::CanNotRecomputed(const CNodePtr &node) {
  static mindspore::HashSet<PrimitivePtr> not_recomputed_op_list{prim::kPrimLoad, prim::kPrimTupleGetItem,
                                                                 prim::kPrimSend, prim::kPrimReceive};

  return std::any_of(not_recomputed_op_list.begin(), not_recomputed_op_list.end(),
                     [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
}

bool RecomputeV2::CanNotRecomputedWithMemory(const CNodePtr &node) {
  static mindspore::HashSet<PrimitivePtr> not_recomputed_with_memory_op_list{prim::kPrimDropoutGenMask};

  return std::any_of(not_recomputed_with_memory_op_list.begin(), not_recomputed_with_memory_op_list.end(),
                     [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
}

ValuePtr RecomputeV2::GetRecomputeCNodeAttr(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  if (cnode == nullptr) {
    return nullptr;
  }
  return cnode->GetAttr(kAttrRecompute);
}

bool RecomputeV2::IsSetNoRecomputeCNodeAttr(const AnfNodePtr &node) {
  auto cnode_recompute_val = GetRecomputeCNodeAttr(node);
  return cnode_recompute_val != nullptr && cnode_recompute_val->isa<BoolImm>() && !GetValue<bool>(cnode_recompute_val);
}

// bool recompute::IsSetRecomputeCNodeAttr(const AnfNodePtr &node) {
//  auto cnode_recompute_val = GetRecomputeCNodeAttr(node);
//  return cnode_recompute_val != nullptr && cnode_recompute_val->isa<BoolImm>() && GetValue<bool>(cnode_recompute_val);
//}

bool RecomputeV2::IsBpropNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  return node->fullname_with_scope().find(kGradientsFlag) == 0;
}

bool RecomputeV2::HasForwardOutput(const FuncGraphManagerPtr &mng, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(mng);
  const auto &node_users = mng->node_users();
  auto output_set_iter = node_users.find(node);
  if (output_set_iter == node_users.end()) {
    return false;
  }

  return std::any_of(output_set_iter->second.begin(), output_set_iter->second.end(),
                     [this](const auto &node_index_set) { return !IsBpropNode(node_index_set.first); });
}

// Filter the function graph to obtain specific node
bool RecomputeV2::IsFilteredCNode(const FuncGraphManagerPtr &mng, const CNodePtr &node) {
  return IsBpropNode(node) || IsSetNoRecomputeCNodeAttr(node) || CanNotRecomputed(node) ||
         !HasForwardOutput(mng, node) || IsPrimitiveCNode(node, prim::kPrimUpdateState) ||
         IsPrimitiveCNode(node, prim::kPrimDepend) || IsPrimitiveCNode(node, prim::kPrimApplyMomentum) ||
         IsPrimitiveCNode(node, prim::kPrimPartial);
}

bool RecomputeV2::Run(const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);

  std::string file_name = "Auto_recompute_before_graph_" + std::to_string(kernel_graph->graph_id()) + ".ir";
  DumpIR(file_name, kernel_graph, true);
  MS_LOG(WARNING) << "Execution order before recompute";

  MS_LOG(WARNING) << "Start Auto-RecomputeV2 algorithm";

  //  MS_LOG(WARNING) << "Obtain reorder execution list";
  //  std::vector<CNodePtr> exe_order = kernel_graph->execution_order();
  //  common::AnfAlgo::ReorderExecList(NOT_NULL(&exe_order));

  clock_t start;

  // Extract simple graph from execution order
  InitBasicInfo(kernel_graph.get());
  GetAvaliableMemory(kernel_graph);

  std::cout << "print cnode_list_" << std::endl;
  for (const auto &cnode : cnode_list_) {
    std::cout << "**********" << std::endl;
    std::cout << "NodeID " << cnode->GetID() << std::endl;
    std::cout << "Node " << cnode->origin_cnode_->DebugString() << std::endl;
    std::cout << cnode->scope_full_name_ << std::endl;
    std::cout << "Memory size: " << cnode->workspace_memory_ + cnode->output_memory_ << std::endl;
    std::cout << "Input Node ID: ";
    for (const auto &id : cnode->input_node_id_) std::cout << id << " ";

    std::cout << "output Node ID: ";
    for (const auto &id : cnode->output_node_id_) std::cout << id << " ";
    std::cout << std::endl;
    std::cout << "IsBP Node " << cnode->IsBPNode << std::endl;
  }
  std::cout << "print cnode_list_ done" << std::endl;
  MarkNotRecomputeNode();
  MS_LOG(WARNING) << "Start matching graph";
  MatchGraph();
  EvalPartionMem();
  if (num_forward_ < 100) return true;

  // ComputeRequiredStatistics();

  std::cout << "Finish dp " << std::endl;
  // Solve the DP algorithm

  start = std::clock();
  // bool feasible = SolveDP();
  bool feasible = SolveDPV2();
  if (!feasible) return false;

  std::cout << "Time Solve DP: " << (std::clock() - start) / (double)(CLOCKS_PER_SEC / 1000) << " ms" << std::endl;

  std::cout << "Finished solve dp ! " << std::endl;

  std::cout << "Mark recompute node" << std::endl;
  MarkRecomputeNode();

  std::cout << "Output topology sort" << std::endl;
  InsertRecomputedNodes(kernel_graph);

  file_name = "Auto_recompute_graph_" + std::to_string(kernel_graph->graph_id()) + ".ir";
  DumpIR(file_name, kernel_graph, true);

  kernel_graph->SetExecOrderByDefault();
  MS_LOG(WARNING) << "Finish insert copy op";
  return true;
}

void RecomputeV2::InitBasicInfo(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  InitARNode(graph);
  InitARTensor(graph);
  InitARInputTensor(graph);
  InitNodeDependency();

  MS_LOG(WARNING) << "Update memory and runtime info ";
  for (auto &cnode : cnode_list_) cnode->UpdateMemory();
  for (auto &cnode : cnode_list_) cnode->runtime_cost = 1.0;
}

void RecomputeV2::InitARNode(const session::KernelGraph *graph) {
  MS_LOG(WARNING) << "Auto RecomputeV2 InitARNode";
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t node_index = 0;

  // TODO: Consider subgraph multiple call case
  bool boundary = false;
  for (const auto &cnode : kernel_cnodes) {
    MS_EXCEPTION_IF_NULL(cnode);
    // Filter cnode in the backward pass
    //    if (IsBpropNode(cnode) || IsPrimitiveCNode(cnode, prim::kPrimUpdateState)
    //        || IsPrimitiveCNode(cnode, prim::kPrimApplyMomentum)) continue;

    // Extract Node from kernel graph
    NodeType type = kCommonNode;
    if (common::AnfAlgo::IsCommunicationOp(cnode)) type = kCommunicationNode;

    auto node = std::make_shared<ARNode>(cnode, cnode->fullname_with_scope(), node_index, type);
    MS_EXCEPTION_IF_NULL(node);
    // boundary could be more precise
    if (boundary || IsBpropNode(cnode) || IsPrimitiveCNode(cnode, prim::kPrimApplyMomentum)) {
      node->IsBPNode = true;
      boundary = true;
    }
    cnode_list_.push_back(node);
    nodes_map_[cnode.get()].push_back(node);
    node_index++;
  }
}

void RecomputeV2::InitARTensor(const session::KernelGraph *graph) {
  MS_LOG(WARNING) << "Auto RecomputeV2 InitARTensor";
  MS_EXCEPTION_IF_NULL(graph);
  size_t tensor_index = 0;
  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel : kernel_cnodes) {
    auto nodes = nodes_map_[kernel.get()];
    auto node = nodes[0];
    MS_EXCEPTION_IF_NULL(node);

    auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
    MS_EXCEPTION_IF_NULL(kernel_mod);

    auto output_sizes = kernel_mod->GetOutputSizeList();
    auto index = 0;
    for (const auto &size : output_sizes) {
      auto output_tensor_index = tensor_index;
      tensor_index++;
      auto tensor = std::make_shared<ARTensor>(output_tensor_index, node->GetID(), size);
      MS_EXCEPTION_IF_NULL(tensor);
      tensor->lifetime_.start_ = node->GetID();
      tensor->lifetime_.end_ = (nodes.size() > 1) ? nodes.back()->GetID() : node->GetID();
      tensor->type_ = kOutputOnly;
      if (AnfAlgo::OutputAddrExist(kernel, IntToSize(index))) {
        tensor->aligned_size_ = 0;
      }
      if (!node->IsBPNode) {
        tensor_list_.push_back(tensor);
      }

      tensors_map_[output_tensor_index] = tensor;
      std::for_each(nodes.begin(), nodes.end(), [tensor](auto &node) {
        MS_EXCEPTION_IF_NULL(node);
        node->tensors_.insert(tensor);
        node->output_tensors_.push_back(tensor);
      });
      index++;
    }

    // WorkSpace Tensor
    auto workspace_sizes = kernel_mod->GetWorkspaceSizeList();
    index = 0;
    for (const auto &size : workspace_sizes) {
      auto workspace_tensor_index = tensor_index;
      tensor_index++;
      auto tensor = std::make_shared<ARTensor>(workspace_tensor_index, node->GetID(), size);
      MS_EXCEPTION_IF_NULL(tensor);
      tensor->lifetime_.start_ = node->GetID();
      tensor->lifetime_.end_ = (nodes.size() > 1) ? nodes.back()->GetID() : node->GetID();
      tensor->type_ = kWorkspace;

      if (AnfAlgo::WorkspaceAddrExist(kernel, IntToSize(index))) {
        tensor->aligned_size_ = 0;
      }
      if (!node->IsBPNode) {
        tensor_list_.push_back(tensor);
      }
      tensors_map_[workspace_tensor_index] = tensor;
      std::for_each(nodes.begin(), nodes.end(), [tensor](auto &node) {
        MS_EXCEPTION_IF_NULL(node);
        node->tensors_.insert(tensor);
        node->workspace_tensors_.push_back(tensor);
      });
      index++;
    }
  }
}

void RecomputeV2::InitARInputTensor(const session::KernelGraph *graph) {
  MS_LOG(WARNING) << "Somas InitARInputTensors start...";
  MS_EXCEPTION_IF_NULL(graph);
  bool is_all_nop_node = opt::IsAllNopNode(graph);
  static const auto enable_fusion_clear = (common::GetEnv("ENV_FUSION_CLEAR") == "1");
  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel : kernel_cnodes) {
    if (common::AnfAlgo::GetCNodeName(kernel) != kAtomicAddrCleanOpName) {
      InitCommonNodeInputs(is_all_nop_node, kernel);
    } else {
      InitAtomicCleanInputs(enable_fusion_clear, kernel);
    }
  }
}

void RecomputeV2::InitCommonNodeInputs(bool is_all_nop_node, const CNodePtr &kernel) {
  auto nodes = nodes_map_[kernel.get()];
  auto node = nodes[0];
  MS_EXCEPTION_IF_NULL(node);

  // Extract input tensor
  auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
  size_t real_input_index = 0;
  for (size_t i = 0; i < input_tensor_num; i++) {
    auto input_node = kernel->input(i + 1);
    MS_EXCEPTION_IF_NULL(input_node);
    // TODO: Check the real meaning
    session::KernelWithIndex prenode_index;
    if (is_all_nop_node) {
      prenode_index = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, false);
    } else {
      prenode_index = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, true);
    }
    if (common::AnfAlgo::CheckPrimitiveType(prenode_index.first, prim::kPrimMakeTuple)) {
      MS_LOG(EXCEPTION) << "Input node [" << input_node->DebugString() << "]'s input " << i << " is MakeTuple";
    }

    MS_EXCEPTION_IF_NULL(prenode_index.first);
    if (!AnfUtils::IsRealCNodeKernel(prenode_index.first)) {
      auto op_name = common::AnfAlgo::GetCNodeName(kernel);
      TypeId input_origin_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(kernel, i);
      if ((op_name == kDynamicRNNOpName || op_name == kDynamicGRUV2OpName) && input_origin_type == kMetaTypeNone) {
        continue;
      }
      auto parameter = GetARParam(prenode_index.first, prenode_index.second);
      node->input_parameters_map_[real_input_index] = parameter;
      real_input_index++;
      MS_LOG(WARNING) << "Input  [" << prenode_index.first->fullname_with_scope() << "] is not a real cnode kernel.";
      continue;
    }

    auto iter = nodes_map_.find(prenode_index.first.get());
    if (iter == nodes_map_.end()) {
      MS_LOG(EXCEPTION) << "Kernel[" << kernel->fullname_with_scope() << "]'s input " << i << " ["
                        << prenode_index.first->fullname_with_scope() << "] is not init.";
    }
    auto pre_somas_node = iter->second.at(0);
    if (prenode_index.second > pre_somas_node->output_tensors_.size()) {
      MS_LOG(EXCEPTION) << "Output index " << prenode_index.second << " exceed input node ["
                        << prenode_index.first->fullname_with_scope() << "]'s outputs size "
                        << pre_somas_node->output_tensors_.size();
    }
    auto input_somas_tensor = pre_somas_node->output_tensors_[prenode_index.second];
    MS_EXCEPTION_IF_NULL(input_somas_tensor);
    std::for_each(nodes.begin(), nodes.end(),
                  [input_somas_tensor](auto &node) { node->input_tensors_.push_back(input_somas_tensor); });
    real_input_index++;
    if (input_somas_tensor->type_ == kOutputOnly) {
      input_somas_tensor->type_ = kCommon;
    }

    for (auto &repeat_node : nodes) {
      input_somas_tensor->destination_nodes_.insert(repeat_node->GetID());
      if (input_somas_tensor->lifetime_.end_ < repeat_node->GetID()) {
        input_somas_tensor->lifetime_.end_ = repeat_node->GetID();
      }
    }
  }
}

void RecomputeV2::InitAtomicCleanInputs(bool enable_fusion_clear, const CNodePtr &kernel) {
  auto node = nodes_map_[kernel.get()].at(0);
  MS_EXCEPTION_IF_NULL(node);
  auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
  for (size_t i = 0; i < input_tensor_num; i++) {
    MS_EXCEPTION_IF_NULL(kernel->inputs()[i + 1]);
    auto pre_node = kernel->input(i + 1)->cast<CNodePtr>();
    auto iter = nodes_map_.find(pre_node.get());
    if (iter == nodes_map_.end()) {
      MS_LOG(EXCEPTION) << "Kernel[" << kernel->fullname_with_scope() << "]'s input ["
                        << pre_node->fullname_with_scope() << "] is not init.";
    }
    auto pre_somas_node = iter->second.at(0);
    MS_EXCEPTION_IF_NULL(pre_somas_node);

    if (common::AnfAlgo::HasNodeAttr(kAttrAtomicOutputIndexs, pre_node)) {
      auto clean_output_indexs = common::AnfAlgo::GetNodeAttr<std::vector<size_t>>(pre_node, kAttrAtomicOutputIndexs);
      for (auto index : clean_output_indexs) {
        if (index > pre_somas_node->output_tensors_.size()) {
          MS_LOG(EXCEPTION) << "Output index " << index << " exceed input node [" << pre_node->fullname_with_scope()
                            << "]'s outputs size " << pre_somas_node->output_tensors_.size();
        }
        auto input_somas_tensor = pre_somas_node->output_tensors_[index];
        MS_EXCEPTION_IF_NULL(input_somas_tensor);
        node->input_tensors_.push_back(input_somas_tensor);
      }
    }

    if (common::AnfAlgo::HasNodeAttr(kAttrAtomicWorkspaceIndexs, pre_node)) {
      auto clean_workspace_indexs =
        common::AnfAlgo::GetNodeAttr<std::vector<size_t>>(pre_node, kAttrAtomicWorkspaceIndexs);
      for (const auto &index : clean_workspace_indexs) {
        if (index > pre_somas_node->output_tensors_.size()) {
          MS_LOG(EXCEPTION) << "Workspace index " << index << " exceed input node [" << pre_node->fullname_with_scope()
                            << "]'s Workspace size " << pre_somas_node->workspace_tensors_.size();
        }
        auto input_somas_tensor = pre_somas_node->workspace_tensors_[index];
        MS_EXCEPTION_IF_NULL(input_somas_tensor);
        node->input_tensors_.push_back(input_somas_tensor);
      }
    }
  }
}

void RecomputeV2::InitNodeDependency() {
  for (auto &node : cnode_list_) {
    // Insert input tensor source id
    for (const auto &input_tensor : node->input_tensors_) {
      // skip cast operator from network weight
      //      if (cnode_list_[input_tensor->GetSourceNodeId()]->input_node_id_.empty() &&
      //      input_tensor->GetSourceNodeId() > 1) continue;
      node->input_node_id_.insert(input_tensor->GetSourceNodeId());
    }

    // Insert output tensor destination id
    //    if (node->input_node_id_.empty() && node->GetID() > 1) continue;
    for (const auto &output_tensor : node->output_tensors_) {
      node->output_node_id_.insert(output_tensor->destination_nodes_.begin(), output_tensor->destination_nodes_.end());
    }
  }
}

void RecomputeV2::GetAvaliableMemory(const KernelGraphPtr &kernel_graph) {
  // ********* Get parameters memory size and set memory budget **********
  //  size_t total_param_size = 0;
  //  auto paramterset = kernel_graph->parameters();
  //  for (const auto &parameter : paramterset) {
  //    auto parameterValue = parameter->cast<ParameterPtr>()->default_param();
  //    auto parameterTensor = parameterValue->cast<tensor::TensorPtr>();
  //    MS_EXCEPTION_IF_NULL(parameterTensor);
  //    total_param_size += parameterTensor->Size();
  //  }
  //  std::cout << "Total parameter size is " << static_cast<double>(total_param_size) / 1024 / 1024 << " MB" <<
  //  std::endl;

  size_t total_param_size = 0;
  for (const auto &param : parameter_list_) {
    total_param_size += param->size_;
  }
  std::cout << "Total parameter size is " << static_cast<double>(total_param_size) / 1024 / 1024 << " MB" << std::endl;

  auto ms_context = MsContext::GetInstance();
  auto total_memory_str = ms_context->get_param<std::string>(MS_CTX_VARIABLE_MEMORY_MAX_SIZE);
  auto degree = ms_context->get_param<size_t>(MS_CTX_AUTO_RECOMPUTE_DEGREE);
  std::cout << "total memory " << total_memory_str << std::endl;
  auto total_memory_GB = static_cast<size_t>(std::stoll(total_memory_str, nullptr, 10));
  size_t total_memory_bytes = total_memory_GB * 1024 * 1024 * 1024;
  std::cout << "total memory in bytes " << total_memory_bytes << std::endl;
  std::cout << "recompute degree " << degree << std::endl;
  memory_budget_ = (total_memory_bytes - total_param_size * 0.75) * degree;
  std::cout << "Total avaliable memory is " << static_cast<double>(memory_budget_) / 1024 / 1024 << " MB" << std::endl;
}

void RecomputeV2::MarkNotRecomputeNode() {
  // there are some forward nodes who depend on backward node
  // we need to eliminate this dependency
  for (auto &cnode : cnode_list_) {
    if (cnode->IsBPNode || cnode->cannot_recompute) continue;

    // if nodes have bp input, we mark it as bp node
    for (auto &input_id : cnode->input_node_id_) {
      if (cnode_list_[input_id]->IsBPNode) {
        cnode->IsBPNode = true;
        std::cout << "Further Mark node id " << cnode->GetID()
                  << " as BP: " << cnode->origin_cnode_->fullname_with_scope() << std::endl;
        break;
      }
    }
  }
}

void RecomputeV2::MatchGraph() {
  graph_size_ = cnode_list_.size();
  // compute the number of forward nodes in the graph
  size_t num_forward = 0;
  for (size_t i = 0; i < graph_size_; i++) {
    if (!cnode_list_[i]->IsBPNode && !cnode_list_[i]->cannot_recompute) num_forward++;
  }
  num_forward_ = num_forward;
}

bool RecomputeV2::SolveDPV2() {
  std::map<std::pair<size_t, size_t>, size_t> opt;  //{(L t), m}: L = Li, t = T ({L1 ≺ . . . ≺ Li}), and m = M(Ui).
  std::map<std::pair<size_t, size_t>, std::pair<size_t, size_t>> optarg;
  size_t num = num_forward_;
  Subgraph final_partition;
  for (size_t i = 0; i < num; ++i) {
    final_partition[i] = true;
  }
  for (size_t i = 0; i < num; ++i) {
    for (size_t j = 0; j < num; ++j) opt[{i, j}] = std::numeric_limits<size_t>::infinity() - 1;
  }

  opt[{0, 0}] = 0;
  Subgraph vi;
  for (size_t i = 0; i < num; ++i) {
    vi[i] = true;
    Subgraph vj(vi);
    for (size_t j = i + 1; j < num; ++j) {
      vj[j] = true;
      size_t t = i;  // because time for every node is 1 now;
      auto peak_memoryj = GetMemoryForPartition(i, j, vi, vj) + opt[{i, t}];
      if (peak_memoryj > memory_budget_) continue;
      auto boundry_vj_i = GetLowerSet(final_partition ^ vj) & (vj ^ vi);
      auto time = GetPartitionRuntimeCost((vj ^ vi) ^ boundry_vj_i);
      size_t tj = t + time;
      size_t mj = opt[{i, t}] + GetPartitionMemory(boundry_vj_i);
      if (opt[{j, tj}] > mj) {
        opt[{j, tj}] = mj;
        optarg[{j, tj}] = {i, t};
      }
    }
  }  //

  // find min t from opt[l,t] != inf
  size_t t_min = std::numeric_limits<size_t>::infinity() - 1;
  for (auto &kv : opt) {
    if (kv.first.first != num - 1) {
      continue;
    }
    if (kv.second < std::numeric_limits<size_t>::infinity() - 1 && kv.second < t_min) {
      t_min = kv.second;
    }
  }
  if (t_min == std::numeric_limits<size_t>::infinity() - 1) {
    MS_LOG(ERROR) << "recompute not feasible";
    return false;
  }
  auto solu_step = optarg.find({num - 1, t_min});
  while (true) {
    if (solu_step == optarg.end()) {
      MS_LOG(ERROR) << "worng dp algrithm";
      return false;
    }
    solution.push_back(solu_step->second.first);
    if (solu_step->second.first == 0) break;
    solu_step = optarg.find(solu_step->second);
  }
  std::cout << "solution track " << std::endl;
  for (auto i : solution) {
    std::cout << i << " ";
  }
  std::cout << std::endl;
  return true;
}

size_t RecomputeV2::GetPartitionMemory(const Subgraph &subgraph) {
  size_t memory = 0;
  for (size_t i = 0; i < graph_size_; i++) {
    if (subgraph[i]) memory += cnode_list_[i]->output_memory_;
    //                               cnode_list_[i]->workspace_memory_;
  }

  return memory;
}

double RecomputeV2::GetPartitionRuntimeCost(const Subgraph &subgraph) {
  double cost = 0.0;
  for (size_t i = 0; i < graph_size_; i++) {
    if (subgraph[i]) cost += cnode_list_[i]->runtime_cost;
  }

  return cost;
}

//标亮输入
RecomputeV2::Subgraph RecomputeV2::GetLowerSet(const Subgraph &subgraph) {
  Subgraph lower_set;
  for (size_t i = 0; i < graph_size_; i++) {
    if (!subgraph[i]) continue;
    for (auto id : cnode_list_[i]->input_node_id_) {
      lower_set[id] = true;
    }
  }

  return lower_set;
}

//标亮输出
RecomputeV2::Subgraph RecomputeV2::GetUpperSet(const Subgraph &subgraph) {
  Subgraph upper_set;
  for (size_t i = 0; i < graph_size_; i++) {
    if (!subgraph[i]) continue;
    //前向节点
    for (auto id : cnode_list_[i]->output_node_id_) {
      //如果输出是前向节点
      if (cnode_list_[id]->IsBPNode || cnode_list_[id]->cannot_recompute) continue;
      upper_set[id] = true;
    }
  }

  return upper_set;
}

void RecomputeV2::EvalPartionMem() {
  partition_memory_.resize(num_forward_);
  for (auto tensor : tensor_list_) {
    for (size_t t = tensor->lifetime_.start_; t <= tensor->lifetime_.end_; ++t) {
      if (t < num_forward_) {
        partition_memory_[t] += tensor->aligned_size_;
      }
    }
  }
}

size_t RecomputeV2::GetMemoryForPartition(size_t i, size_t j, Subgraph vi, Subgraph vj) {
  size_t mem1 = 0.0;
  mem1 += (partition_memory_[j] - partition_memory_[i]);
  auto upper_set = GetUpperSet(vj);

  auto partA = upper_set ^ (upper_set & vj);  // graph_partition的输出节点，不含graph_partition部分

  auto partB = GetLowerSet(upper_set) ^ (GetLowerSet(upper_set) & vj);
  mem1 += (GetPartitionMemory(partA) + GetPartitionMemory(partB));
  return mem1;
}

bool RecomputeV2::SolveDP() {
  std::vector<std::map<double, size_t>> dp;  // vector of (runtime cost, memory cost)
  dp.resize(graph_partitions_.size());

  std::vector<std::map<double, std::pair<size_t, double>>> solution_track;
  solution_track.resize(graph_partitions_.size());

  Subgraph final_graph;
  for (size_t i = 0; i < graph_size_; i++) {
    if (cnode_list_[i]->IsBPNode || cnode_list_[i]->cannot_recompute) continue;
    final_graph[i] = true;
  }
  size_t final_graph_id = static_cast<size_t>(partition_id_[final_graph]);

  dp[0][0] = 0;
  //  clock_t start = std::clock();
  for (size_t i = 0; i < graph_partitions_.size(); i++) {
    //    std::cout << "******** Partition " << i << " ********" << std::endl;
    for (std::pair<double, size_t> p : dp[i]) {
      //      std::cout << "Current dp Time: " << p.first << " Memo: " << p.second << std::endl;
      std::pair<size_t, double> pre = std::pair<size_t, double>(i, p.first);
      // Loop the next id list to get the next partition information
      for (size_t j = 0; j < dp_to_[i].size(); j++) {
        size_t next_id = dp_to_[i][j];
        //        std::cout << "***Target stage***" << next_id << std::endl;
        //        std::cout << "Peak memory " << peak_[i][j] << std::endl;
        // The memory budget is valid or not
        if (p.second + peak_[i][j] <= memory_budget_) {
          double new_runtime_cost = p.first + dp_time_[i][j];
          size_t new_memory_cost = p.second + dp_memory_[i][j];

          //          std::cout << "Runtime cost " << new_runtime_cost << std::endl;
          //          std::cout << "Memory cost " << new_memory_cost << std::endl;
          //          auto iter = dp[next_id].lower_bound(new_runtime_cost);
          //          if (iter != dp[next_id].end() && iter->second <= new_memory_cost) continue;
          //          if (iter != dp[next_id].begin()) {
          //            if (iter == dp[next_id].end() || iter->first != new_runtime_cost) --iter;
          //            while (iter->second >= new_memory_cost) {
          //              if (iter == dp[next_id].begin()) {
          //                dp[next_id].erase(iter);
          //                break;
          //              } else {
          //                dp[next_id].erase(iter--);
          //              }
          //            }
          //          }

          dp[next_id][new_runtime_cost] = new_memory_cost;
          solution_track[next_id][new_runtime_cost] = pre;

          //          if (next_id == final_graph_id) {
          //            std::cout << "Found final solution!" << std::endl;
          //            goto solution;
          //          }
        } else {
          //          std::cout << "Partition " << i << " to " << next_id << std::endl;
          //          std::cout << "Does not satisfy memory constrain" << std::endl;
          break;
        }
      }
    }
  }

  // solution:
  std::cout << "Final graph id " << final_graph_id << std::endl;
  for (const auto &elem : dp[final_graph_id]) {
    std::cout << "**************" << std::endl;
    std::cout << "Runtime cost " << elem.first << std::endl;
    std::cout << "Memory  cost " << elem.second << std::endl;
  }

  std::cout << "Extract final solution " << std::endl;

  if (dp[final_graph_id].empty()) return false;

  auto solu_step = std::pair<size_t, double>(final_graph_id, dp[final_graph_id].begin()->first);
  while (true) {
    solution.push_back(solu_step.first);
    if (solu_step.first == 0) break;
    solu_step = solution_track[solu_step.first][solu_step.second];
  }

  return true;
}

void RecomputeV2::MarkRecomputeNode() {
  Subgraph final_graph;
  for (size_t i = 0; i < graph_size_; i++) {
    if (cnode_list_[i]->IsBPNode || cnode_list_[i]->cannot_recompute) continue;
    final_graph[i] = true;
  }

  std::cout << "Mark the following node as recomputing" << std::endl;
  for (size_t i = 0; i + 1 < solution.size(); i++) {
    //    std::cout << "***** Partition " << solution[i] << "*****" << std::endl;
    auto partitionA = graph_partitions_[solution[i]];
    auto partitionB = graph_partitions_[solution[i + 1]];
    auto interval = partitionA ^ partitionB;
    auto boundary = partitionA & GetLowerSet(final_graph ^ partitionA);
    boundary = boundary ^ (boundary & partitionB);
    //    auto boundary = interval & GetLowerSet(partitionA ^ final_graph);
    //    for (size_t j = 0; j < graph_size_; j++) {
    //      if (interval[j]) {
    //        std::cout << "interval node " << cnode_list_[j]->scope_full_name_ << std::endl;
    //      }
    //    }

    //    for (size_t j = 0; j < graph_size_; j++) {
    //      if (boundary[j]) {
    //        std::cout << "boundary node " << cnode_list_[j]->scope_full_name_ << std::endl;
    //      }
    //    }

    auto recompute_nodes = interval ^ boundary;
    for (size_t j = 0; j < graph_size_; j++) {
      if (recompute_nodes[j]) {
        cnode_list_[j]->recompute = true;
        std::cout << "set recompute node " << cnode_list_[j]->scope_full_name_ << std::endl;
      }
    }
  }
}

ARParamPtr RecomputeV2::GetARParam(const AnfNodePtr &node, size_t index) {
  auto key = node.get();
  auto iter = parameters_map_.find(key);
  if (iter != parameters_map_.end()) {
    auto it = std::find_if(iter->second.begin(), iter->second.end(),
                           [index](const ARParamPtr &param) -> bool { return index == param->output_index_; });
    if (it != iter->second.end()) {
      return *it;
    } else {
      auto new_param = CreateARParam(node, index);
      iter->second.push_back(new_param);
      return new_param;
    }
  } else {
    auto param = CreateARParam(node, index);
    parameters_map_[key].push_back(param);
    return param;
  }
}

ARParamPtr RecomputeV2::CreateARParam(const AnfNodePtr &node, size_t index) {
  MS_EXCEPTION_IF_NULL(node);
  auto id = parameter_list_.size();
  const void *addr = nullptr;
  size_t dev_size = AnfAlgo::GetOutputTensorMemSize(node, index);
  ;
  //  if (AnfAlgo::OutputAddrExist(node, index)) {
  //    auto device_addr = AnfAlgo::GetOutputAddr(node, index);
  //    if (device_addr == nullptr) {
  //      MS_LOG(EXCEPTION) << "Node " << node->fullname_with_scope() << " has no device address before Somas.";
  //    }
  //    addr = device_addr->GetPtr();
  //    dev_size = device_addr->GetSize();
  //  }

  auto param = std::make_shared<ARParam>(id, node->fullname_with_scope(), index, addr, dev_size);
  parameter_list_.push_back(param);
  return param;
}

void RecomputeV2::SetRecomputedAttr(const FuncGraphManagerPtr &mng) {
  MS_EXCEPTION_IF_NULL(mng);
  // Set recompute attribute for real execution cnodes
  for (const auto &cnode : cnode_list_) {
    if (!cnode->recompute) continue;

    auto origin_cnode = cnode->origin_cnode_;
    if (IsPrimitiveCNode(origin_cnode, prim::kPrimTransData)) continue;
    origin_cnode->AddAttr(kAttrRecompute, MakeValue(true));
    // Set attr for the tuple_getitem outputs.
    std::vector<AnfNodePtr> tuple_getitem_output_nodes;
    GetTupleGetItemOutputNodes(mng, origin_cnode, &tuple_getitem_output_nodes);
    for (const auto &output_node : tuple_getitem_output_nodes) {
      auto output_cnode = output_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(output_cnode);
      output_cnode->AddAttr(kAttrRecompute, MakeValue(true));
    }
  }

  // set recompute attribute for virtual cnodes
  for (const auto &cnode : cnode_list_) {
    if (!cnode->recompute) continue;

    auto origin_cnode = cnode->origin_cnode_;
    std::cout << "***** Current node is " << cnode->scope_full_name_ << std::endl;
    SetDependencyRecomputedAttr(origin_cnode);
    //    for (const auto& input : origin_cnode->inputs()) {
    //      MS_EXCEPTION_IF_NULL(input);
    //      if (input->isa<CNode>()) {
    //        auto input_node = input->cast<CNodePtr>();
    //        // this input has already been labeled
    //        if (IsSetRecomputeCNodeAttr(input_node)) continue;
    //
    //        // deal with depend and updateState op, check their inputs
    //        // if their inputs need to be recomputed, then we also label
    //        // depend and updateState op as recompute
    //        if (IsPrimitiveCNode(input_node, prim::kPrimDepend) ||
    //            IsPrimitiveCNode(input_node, prim::kPrimUpdateState)) {
    //          SetDependencyRecomputedAttr(input_node);
    //        }
    //      }
    //    }
  }
}

bool RecomputeV2::SetDependencyRecomputedAttr(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  bool recompute = false;
  // TODO: Check the first input type (primitive or real input)
  for (const auto &input : node->inputs()) {
    if (input->isa<CNode>()) {
      auto input_cnode = input->cast<CNodePtr>();

      // one of input node is labeled as recompute
      if (IsSetRecomputeCNodeAttr(input_cnode)) {
        recompute = true;
        //        std::cout << "Already recompute *****" << std::endl;
        //        std::cout << input_cnode->DebugString() << std::endl;
        continue;
      }

      // recursively check the input nodes, if their inputs need to be
      // recomputed, then we also label depend and updateState op as recompute
      if (IsPrimitiveCNode(input_cnode, prim::kPrimDepend) || IsPrimitiveCNode(input_cnode, prim::kPrimUpdateState)) {
        auto dependency_recompute = SetDependencyRecomputedAttr(input_cnode);
        if (dependency_recompute) {
          //          std::cout << "The node will be recomputed" << std::endl;
          //          std::cout << input_cnode->fullname_with_scope() << std::endl;
          input_cnode->AddAttr(kAttrRecompute, MakeValue(true));
        }
        recompute |= dependency_recompute;
      }
    }
  }

  return recompute;
}

bool RecomputeV2::IsSetRecomputeCNodeAttr(const AnfNodePtr &node) {
  auto cnode_recompute_val = GetRecomputeCNodeAttr(node);
  return cnode_recompute_val != nullptr && cnode_recompute_val->isa<BoolImm>() && GetValue<bool>(cnode_recompute_val);
}

bool RecomputeV2::IsCandidateRecomputedNode(const CNodePtr &node) {
  return (!IsBpropNode(node) || IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) && IsSetRecomputeCNodeAttr(node);
}

void RecomputeV2::GetTupleGetItemOutputNodes(const FuncGraphManagerPtr &mng, const AnfNodePtr &node,
                                             std::vector<AnfNodePtr> *tuple_getitem_output_nodes) {
  MS_EXCEPTION_IF_NULL(mng);
  MS_EXCEPTION_IF_NULL(tuple_getitem_output_nodes);
  const auto &node_users = mng->node_users();
  auto output_set_iter = node_users.find(node);
  if (output_set_iter == node_users.end()) {
    return;
  }
  for (const auto &node_index_set : output_set_iter->second) {
    if (IsPrimitiveCNode(node_index_set.first, prim::kPrimTupleGetItem)) {
      (void)tuple_getitem_output_nodes->emplace_back(node_index_set.first);
    }
  }
}

void RecomputeV2::InsertRecomputedNodes(const KernelGraphPtr &kernel_graph) {
  //  Manage(kernel_graph_ptr);
  auto manager_ptr = MakeManager(std::vector<FuncGraphPtr>{kernel_graph});
  auto mng = kernel_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);

  std::list<CNodePtr> orders = kernel_graph->GetOrderedCnodes();
  std::vector<CNodePtr> origin_nodes_topological(orders.begin(), orders.end());
  // Set recompute attribute according to the DP algorithm output
  // and also set the recompute attribute for virtual cnode
  SetRecomputedAttr(mng);
  std::cout << "***** In topology sort *****" << std::endl;
  for (const auto &cnode : origin_nodes_topological) {
    if (!IsCandidateRecomputedNode(cnode)) continue;
    std::cout << cnode->fullname_with_scope() << std::endl;
  }
  std::vector<CNodePtr> candidate_recomputed_nodes = FindCandidateRecomputedNodes(mng, origin_nodes_topological);
  mindspore::HashSet<CNodePtr> visited_nodes;
  //  std::cout << "***** Origin cnode *****" << std::endl;
  //  for (const auto &cnode : cnode_list_) {
  //    if (!cnode->recompute) continue;
  //    std::cout << cnode->scope_full_name_ << std::endl;
  //  }

  std::cout << "***** Filtered cnode *****" << std::endl;
  for (const auto &cnode : candidate_recomputed_nodes) {
    std::cout << cnode->fullname_with_scope() << std::endl;
  }

  for (const auto &candidate_recomputed_node : candidate_recomputed_nodes) {
    if (visited_nodes.find(candidate_recomputed_node) != visited_nodes.end()) continue;

    //    MS_LOG(WARNING) << "Candidate node " << candidate_recomputed_node->fullname_with_scope();
    mindspore::HashSet<CNodePtr> max_recomputed_sub_graph = {candidate_recomputed_node};
    // Get max continuous recomputed sub-graph.
    GetMaxSubGraph(mng, &max_recomputed_sub_graph, true, true);
    //    MS_LOG(WARNING) << " Finish getting max subgraph ";
    visited_nodes.insert(max_recomputed_sub_graph.begin(), max_recomputed_sub_graph.end());
    // Get the origin recomputed nodes which directly output to the grad nodes.
    mindspore::HashSet<CNodePtr> origin_recomputed_nodes;
    mindspore::HashSet<CNodePtr> target_nodes;
    GetOriginRecomputeAndTargetNodes(mng, max_recomputed_sub_graph, &origin_recomputed_nodes, &target_nodes);
    //    MS_LOG(WARNING) << "Finish Origin recompute and target nodes";
    // Also get the inputs of origin recomputed nodes which eventually output to the grad nodes.
    GetMaxSubGraph(mng, &origin_recomputed_nodes, true, false);

    //    MS_LOG(WARNING) << "**** Max sub graph ****";
    //    for (const auto& cnode : max_recomputed_sub_graph) {
    //      MS_LOG(WARNING) << cnode->fullname_with_scope();
    //    }
    //
    //    MS_LOG(WARNING) << "**** origin recompute nodes ****";
    //    for (const auto& cnode : origin_recomputed_nodes) {
    //      MS_LOG(WARNING) << cnode->fullname_with_scope();
    //    }

    //    std::cout << "**** origin recompute node ****" << std::endl;
    //    for (const auto& cnode : origin_recomputed_nodes) {
    //      std::cout << cnode->fullname_with_scope() << std::endl;
    //    }

    std::vector<AnfNodePtr> first_target_inputs =
      GetFirstTargetInputs(origin_nodes_topological, origin_recomputed_nodes, target_nodes);
    MS_LOG(WARNING) << "Finish first target inputs ";
    mindspore::HashMap<CNodePtr, CNodePtr> origin_to_recomputed_nodes;
    // Begin duplicate origin recomputed nodes with each target node.

    //    std::cout << "**** First target inputs ****" << std::endl;
    //    for (const auto& cnode : first_target_inputs) {
    //      std::cout << cnode->fullname_with_scope() << std::endl;
    //    }
    //
    //    std::cout << "**** Target Node ****" << std::endl;
    //    for (const auto& cnode : target_nodes) {
    //      std::cout << cnode->fullname_with_scope() << std::endl;
    //    }
    DuplicateRecomputedNodes(kernel_graph, target_nodes, origin_recomputed_nodes, first_target_inputs,
                             &origin_to_recomputed_nodes);
    MS_LOG(WARNING) << "Finish duplicating node";
  }
  MS_LOG(WARNING) << "Exit function";
}

std::vector<CNodePtr> RecomputeV2::FindCandidateRecomputedNodes(const FuncGraphManagerPtr &mng,
                                                                const std::vector<CNodePtr> &cnodes) {
  MS_EXCEPTION_IF_NULL(mng);
  std::vector<CNodePtr> candidate_recomputed_nodes;
  for (const auto &cnode : cnodes) {
    MS_EXCEPTION_IF_NULL(cnode);
    if (!IsCandidateRecomputedNode(cnode)) {
      continue;
    }
    // 输入有反向和输出没反向都continue;
    const auto &inputs = cnode->inputs();
    if (std::any_of(inputs.begin(), inputs.end(), [this](const AnfNodePtr &node) { return IsBpropNode(node); })) {
      continue;
    }
    // Check outputs.
    const auto &node_users = mng->node_users();
    auto output_set_iter = node_users.find(cnode);
    if (output_set_iter == node_users.end()) {
      continue;
    }
    const auto &node_index_set = output_set_iter->second;
    if (!std::any_of(node_index_set.begin(), node_index_set.end(),
                     [this](const auto &node_index) { return IsBpropNode(node_index.first); })) {
      continue;
    }

    (void)candidate_recomputed_nodes.emplace_back(cnode);
  }
  return candidate_recomputed_nodes;
}

void RecomputeV2::GetMaxSubGraph(const FuncGraphManagerPtr &mng, mindspore::HashSet<CNodePtr> *recomputed_nodes,
                                 bool get_inputs, bool get_outputs) {
  MS_EXCEPTION_IF_NULL(mng);
  MS_EXCEPTION_IF_NULL(recomputed_nodes);
  std::queue<CNodePtr> nodes_to_visit;
  for (const auto &node : *recomputed_nodes) {
    nodes_to_visit.push(node);
  }
  recomputed_nodes->clear();
  while (!nodes_to_visit.empty()) {
    auto current_node = nodes_to_visit.front();
    MS_EXCEPTION_IF_NULL(current_node);
    nodes_to_visit.pop();
    recomputed_nodes->insert(current_node);
    // No need to find nodes through side-effect dependency.
    if (IsPrimitiveCNode(current_node, prim::kPrimUpdateState)) {
      continue;
    }
    if (get_inputs) {
      for (const auto &input : current_node->inputs()) {
        MS_EXCEPTION_IF_NULL(input);
        if (input->isa<CNode>()) {
          auto input_cnode = input->cast<CNodePtr>();
          if (recomputed_nodes->find(input_cnode) == recomputed_nodes->end() &&
              IsCandidateRecomputedNode(input_cnode)) {
            nodes_to_visit.push(input_cnode);
          }
        }
      }
    }

    if (get_outputs) {
      const auto &node_users = mng->node_users();
      auto output_set_iter = node_users.find(current_node);
      if (output_set_iter == node_users.end()) {
        continue;
      }
      for (const auto &node_index_set : output_set_iter->second) {
        auto output_node = node_index_set.first;
        MS_EXCEPTION_IF_NULL(output_node);
        if (output_node->isa<CNode>()) {
          auto output_cnode = output_node->cast<CNodePtr>();
          if (recomputed_nodes->find(output_cnode) == recomputed_nodes->end() &&
              IsCandidateRecomputedNode(output_cnode)) {
            nodes_to_visit.push(output_cnode);
          }
        }
      }
    }
  }
}

void RecomputeV2::GetOriginRecomputeAndTargetNodes(const FuncGraphManagerPtr &mng,
                                                   const mindspore::HashSet<CNodePtr> &max_recomputed_sub_graph,
                                                   mindspore::HashSet<CNodePtr> *recompute_nodes,
                                                   mindspore::HashSet<CNodePtr> *target_nodes) {
  MS_EXCEPTION_IF_NULL(mng);
  MS_EXCEPTION_IF_NULL(recompute_nodes);
  MS_EXCEPTION_IF_NULL(target_nodes);
  const auto &node_users = mng->node_users();
  for (const auto &node : max_recomputed_sub_graph) {
    bool inserted = false;
    auto output_set_iter = node_users.find(node);
    if (output_set_iter == node_users.end()) {
      continue;
    }
    for (const auto &node_index_set : output_set_iter->second) {
      auto output_node = node_index_set.first;
      MS_EXCEPTION_IF_NULL(output_node);
      // The tuple_getitem to be recomputed can be in the bprop function.
      if (!IsBpropNode(output_node) || IsPrimitiveCNode(output_node, prim::kPrimTupleGetItem)) {
        continue;
      }
      target_nodes->insert(output_node->cast<CNodePtr>());
      if (!inserted) {
        recompute_nodes->insert(node);
        inserted = true;
      }
    }
  }
}

std::vector<AnfNodePtr> RecomputeV2::GetFirstTargetInputs(const std::vector<CNodePtr> &origin_nodes_topological,
                                                          const mindspore::HashSet<CNodePtr> &recomputed_origin_nodes,
                                                          const mindspore::HashSet<CNodePtr> &target_nodes) {
  std::vector<AnfNodePtr> first_target_inputs;
  for (const auto &node : origin_nodes_topological) {
    MS_EXCEPTION_IF_NULL(node);
    if (target_nodes.find(node) != target_nodes.end()) {
      std::cout << "**** Target Node ****" << node->fullname_with_scope() << std::endl;
      std::cout << node->DebugString() << std::endl;
      for (size_t i = 1; i < node->size(); ++i) {
        auto input = node->input(i);
        MS_EXCEPTION_IF_NULL(input);
        std::cout << "Input Node " << input->fullname_with_scope() << std::endl;
        if (!input->isa<CNode>()) {
          std::cout << "Not a cnode" << std::endl;
          continue;
        }
        if (recomputed_origin_nodes.find(input->cast<CNodePtr>()) != recomputed_origin_nodes.end()) {
          std::cout << "RecomputeV2 node" << std::endl;
          continue;
        }
        (void)first_target_inputs.emplace_back(input);
      }
      break;
    }
  }
  return first_target_inputs;
}

void RecomputeV2::DuplicateRecomputedNodes(const FuncGraphPtr &graph, const mindspore::HashSet<CNodePtr> &target_nodes,
                                           const mindspore::HashSet<CNodePtr> &origin_recomputed_nodes,
                                           const std::vector<AnfNodePtr> &first_target_inputs,
                                           mindspore::HashMap<CNodePtr, CNodePtr> *origin_to_recomputed_nodes) {
  MS_EXCEPTION_IF_NULL(graph);
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  for (const auto &target_node : target_nodes) {
    MS_EXCEPTION_IF_NULL(target_node);
    std::cout << "**** Rebuild a new target_node ****" << std::endl;
    std::cout << target_node->fullname_with_scope() << std::endl;
    MS_LOG(WARNING) << "Rebuild a new target_node " << target_node->DebugString() << " with the new recomputed input";
    auto target_cnode = target_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(target_cnode);
    std::vector<AnfNodePtr> new_target_inputs;
    for (const auto &input : target_cnode->inputs()) {
      MS_EXCEPTION_IF_NULL(input);
      if (!input->isa<CNode>()) {
        (void)new_target_inputs.emplace_back(input);
      } else {
        auto input_cnode = input->cast<CNodePtr>();
        if (origin_recomputed_nodes.find(input_cnode) != origin_recomputed_nodes.end()) {
          std::cout << "Create new recompute node " << std::endl;
          std::cout << input_cnode->fullname_with_scope() << std::endl;
          (void)new_target_inputs.emplace_back(NewRecomputedNode(graph, input_cnode, first_target_inputs,
                                                                 origin_recomputed_nodes, origin_to_recomputed_nodes));
          std::cout << "Finish creating new recompute node " << std::endl;
        } else {
          (void)new_target_inputs.emplace_back(input_cnode);
        }
      }
    }
    auto new_target_node = graph->NewCNode(new_target_inputs);
    new_target_node->CloneCNodeInfo(target_node);
    new_target_node->AddAttr("target_grad", MakeValue(true));
    new_target_node->set_scope(target_node->scope());
    auto kernel_info = dynamic_cast<device::KernelInfo *>(target_node->kernel_info());
    MS_EXCEPTION_IF_NULL(kernel_info);
    auto kernel_mod = kernel_info->kernel_mod_ptr();
    session::AnfRuntimeAlgorithm::SetKernelMod(kernel_mod, new_target_node.get());
    mng->Replace(target_node, new_target_node);
    //    auto kernel_info_ptr = session::AnfRuntimeAlgorithm::GetSelectKernelBuildInfo(target_node);
    //    session::AnfRuntimeAlgorithm::SetSelectKernelBuildInfo(kernel_info_ptr, new_target_node.get());
  }
}

CNodePtr RecomputeV2::NewRecomputedNode(const FuncGraphPtr &graph, const CNodePtr &origin_node,
                                        const std::vector<AnfNodePtr> &first_target_inputs,
                                        const mindspore::HashSet<CNodePtr> &recomputed_origin_nodes,
                                        mindspore::HashMap<CNodePtr, CNodePtr> *origin_to_recomputed_nodes) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(origin_node);
  MS_EXCEPTION_IF_NULL(origin_to_recomputed_nodes);
  auto iter = origin_to_recomputed_nodes->find(origin_node);
  if (iter != origin_to_recomputed_nodes->end()) {
    return iter->second;
  }
  MS_LOG(WARNING) << "Begin to Duplicating origin recomputed node: " << origin_node->DebugString();
  MS_LOG(WARNING) << "Duplicate origin cnode " << origin_node->fullname_with_scope();
  std::vector<AnfNodePtr> new_inputs;
  bool has_recomputed_inputs = false;
  for (size_t i = 0; i < origin_node->size(); ++i) {
    auto input = origin_node->input(i);
    if (i == 0 && IsPrimitive(input, prim::kPrimAllGather)) {
      auto prim = GetValueNode<PrimitivePtr>(input);
      auto instance_name = prim->instance_name();
      bool is_from_parallel_optimizer = instance_name.find("parallel_optimizer") != std::string::npos;
      int64_t fusion_id = prim->HasAttr(kAttrFusion) ? GetValue<int64_t>(prim->GetAttr(kAttrFusion)) : 0;
      if (is_from_parallel_optimizer && fusion_id > 0) {
        auto new_prim = std::make_shared<Primitive>(prim::kPrimAllGather->name());
        (void)new_prim->SetAttrs(prim->attrs());
        new_prim->set_attr(kAttrFusion, MakeValue(fusion_id + fusion_id_increasement_size));
        new_prim->set_prim_type(prim->prim_type());
        new_prim->set_instance_name(instance_name);
        auto value_node = NewValueNode(new_prim);
        (void)new_inputs.emplace_back(value_node);
        continue;
      }
    }
    MS_EXCEPTION_IF_NULL(input);
    if (!input->isa<CNode>()) {
      (void)new_inputs.emplace_back(input);
      continue;
    }
    auto input_cnode = input->cast<CNodePtr>();
    if (recomputed_origin_nodes.find(input_cnode) == recomputed_origin_nodes.end()) {
      if (IsPrimitiveCNode(input_cnode, prim::kPrimUpdateState)) {
        auto u = NewValueNode(kUMonad);
        u->set_abstract(kUMonad->ToAbstract());
        (void)new_inputs.emplace_back(u);
      } else {
        (void)new_inputs.emplace_back(input);
      }
    } else {
      has_recomputed_inputs = true;
      (void)new_inputs.emplace_back(NewRecomputedNode(graph, input_cnode, first_target_inputs, recomputed_origin_nodes,
                                                      origin_to_recomputed_nodes));
    }
  }
  // Add the execution dependency.
  if (!has_recomputed_inputs && new_inputs.size() > 1) {
    std::vector<AnfNodePtr> make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
    std::copy(first_target_inputs.begin(), first_target_inputs.end(), std::back_inserter(make_tuple_inputs));
    auto first_input = new_inputs[1];
    MS_EXCEPTION_IF_NULL(first_input);
    std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimDepend), first_input,
                                          graph->NewCNode(make_tuple_inputs)};
    auto depend_node = graph->NewCNode(depend_inputs);
    MS_EXCEPTION_IF_NULL(depend_node);
    depend_node->set_abstract(first_input->abstract());
    depend_node->AddAttr("recompute_depend", MakeValue(true));
    new_inputs[1] = depend_node;
  }
  auto recomputed_node = CreateNewRecomputedNode(graph, origin_node, new_inputs);
  (void)origin_to_recomputed_nodes->emplace(origin_node, recomputed_node);
  return recomputed_node;
}

CNodePtr RecomputeV2::CreateNewRecomputedNode(const FuncGraphPtr &graph, const CNodePtr &origin_node,
                                              const std::vector<AnfNodePtr> &new_inputs) {
  auto recomputed_node = graph->NewCNode(new_inputs);
  MS_EXCEPTION_IF_NULL(recomputed_node);
  recomputed_node->AddAttr("duplicated", MakeValue(true));
  // TODO: Check if I need to make this label
  recomputed_node->AddAttr(kAttrNeedCseAfterRecompute, MakeValue(true));
  recomputed_node->set_abstract(origin_node->abstract());
  recomputed_node->set_scope(origin_node->scope());
  if (origin_node->HasPrimalAttr(kAttrMicro)) {
    recomputed_node->AddPrimalAttr(kAttrMicro, origin_node->GetPrimalAttr(kAttrMicro));
  }

  // copy kernel info
  auto kernel_info_ptr = session::AnfRuntimeAlgorithm::GetSelectKernelBuildInfo(origin_node);
  session::AnfRuntimeAlgorithm::SetSelectKernelBuildInfo(kernel_info_ptr, recomputed_node.get());
  auto kernel_info = dynamic_cast<device::KernelInfo *>(origin_node->kernel_info());
  MS_EXCEPTION_IF_NULL(kernel_info);
  auto kernel_mod = kernel_info->kernel_mod_ptr();
  session::AnfRuntimeAlgorithm::SetKernelMod(kernel_mod, recomputed_node.get());
  return recomputed_node;
}
}  // namespace auto_recompute
}  // namespace mindspore