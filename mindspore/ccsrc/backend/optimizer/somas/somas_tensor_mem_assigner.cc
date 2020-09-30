/**
 * Copyright 2020 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#include <algorithm>
#include <sstream>
#include <fstream>
#include <cstdio>

#include "somas_node.h"
#include "somas_tensor.h"
#include "somas_stream.h"
#include "somas_solver.h"
#include "somas_tensor_mem_assigner.h"
#ifdef ENABLE_D
#include "runtime/device/ascend/ascend_stream_assign.h"
#endif
#include "utils/ms_context.h"
#include "backend/optimizer/common/helper.h"

namespace mindspore {
namespace somas {

bool SomasTensorMemAssigner::GetSomasTensorsFromGraph(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  // Read input file and keep info
  MS_LOG(INFO) << "Start reading input";
  std::vector<std::vector<size_t>> contiguous_tensors_input_;
  std::vector<std::vector<size_t>> contiguous_tensors_output_;
  InitBasicInfo(graph);
  GetNextOutputProcess(graph);
  SummaryInputProcess(graph);
  RefNodeProcess(graph);
  UnReuseNodeProcess(graph);
  for (auto &node : nodes_list_) {
    if (node->GetType() != kCommunicationNode) {
      continue;
    }
    std::vector<size_t> inputs;
    for (auto &input_tensor : node->input_tensors) {
      inputs.push_back(input_tensor->GetId());
    }
    contiguous_tensors_input_.push_back(inputs);

    std::vector<size_t> outputs;
    for (auto &output_tensor : node->output_tensors) {
      outputs.push_back(output_tensor->GetId());
    }
    contiguous_tensors_output_.push_back(outputs);
  }

  // Read file
  std::string file_path = "./somas_model_info.ir";
  DumpSomasModelIR(file_path);
  MS_LOG(INFO) << "End reading input";

  if (tensors_list_.empty()) {
    MS_LOG(INFO) << "Tensors list is empty from graph " << graph->graph_id();
    return true;
  }

  // Compute Lifetime Lower Bound
  size_t *lifetime_lb = nullptr, MaxEnd = 0;

  for (auto tensor : tensors_list_) {
    if (tensor->lifetime_.end_ > MaxEnd) {
      MaxEnd = tensor->lifetime_.end_;
    }
  }

  lifetime_lb = new size_t[MaxEnd + 1];
  for (size_t time = 0; time <= MaxEnd; time++) lifetime_lb[time] = 0;

  size_t lower, upper;
  for (auto tensor : tensors_list_) {
    if (tensor->lifelong_ == true) {
      // if (false){  //to ignore lifelong
      lower = 0;
      upper = MaxEnd;
    } else {
      lower = tensor->lifetime_.start_;
      upper = tensor->lifetime_.end_;
    }

    for (size_t time = lower; time <= upper; time++) lifetime_lb[time] += tensor->GetSize();
  }
  size_t max_lifetime = 0;
  for (size_t time = 0; time <= MaxEnd; time++)
    if (max_lifetime < lifetime_lb[time]) max_lifetime = lifetime_lb[time];
  MS_LOG(INFO) << "Lifetime Lower Bound: " << max_lifetime << " (" << max_lifetime / 1024.0 / 1024.0 / 1024.0 << " GB)";
  free(lifetime_lb);

  // Prepare contiguous list
  size_t tensor_id_temp = tensors_list_.size();

  // Loop for input lists
  for (auto input_list : contiguous_tensors_input_) {
    contiguous_tensors_list_.emplace_back();
    SomasTensorPtr gap_tensor = nullptr;

    // Add 512 gap tensor before contiguous list
    gap_tensor = std::make_shared<SomasTensor>(
      tensor_id_temp++, nullptr, nullptr, 512, 1, false,
      false);  // real_size_ = 512, lifelong_value_ = 1 meaning lifelong_ = true (same for all gaps)
    gap_tensor->gap_ = true;
    tensors_map_[gap_tensor->GetId()] = gap_tensor;
    tensors_list_.push_back(gap_tensor);
    contiguous_tensors_list_.back().push_back(gap_tensor->GetId());

    // Loop tensors
    for (size_t tid : input_list) {
      contiguous_tensors_list_.back().push_back(tid);
    }

    // Add 512 gap after contiguous list
    gap_tensor = std::make_shared<SomasTensor>(tensor_id_temp++, nullptr, nullptr, 512, 1, false, false);
    gap_tensor->gap_ = true;
    tensors_map_[gap_tensor->GetId()] = gap_tensor;
    tensors_list_.push_back(gap_tensor);
    contiguous_tensors_list_.back().push_back(gap_tensor->GetId());
  }

  // Loop for output lists
  for (auto output_list : contiguous_tensors_output_) {
    contiguous_tensors_list_.emplace_back();
    SomasTensorPtr gap_tensor = nullptr;

    // Add 512 gap tensor before contiguous list
    gap_tensor = std::make_shared<SomasTensor>(tensor_id_temp++, nullptr, nullptr, 512, 1, false, false);
    gap_tensor->gap_ = true;
    tensors_map_[gap_tensor->GetId()] = gap_tensor;
    tensors_list_.push_back(gap_tensor);
    contiguous_tensors_list_.back().push_back(gap_tensor->GetId());

    // Loop tensors (and set as semi_lifelong_start_ for contiguous output)
    for (size_t tid : output_list) {
      SomasTensorPtr tensor = tensors_map_[tid];
      tensor->semi_lifelong_start_ = true;
      contiguous_tensors_list_.back().push_back(tid);
    }

    // Add 512 gap after contiguous list
    gap_tensor = std::make_shared<SomasTensor>(tensor_id_temp++, nullptr, nullptr, 512, 1, false, false);
    gap_tensor->gap_ = true;
    tensors_map_[gap_tensor->GetId()] = gap_tensor;
    tensors_list_.push_back(gap_tensor);
    contiguous_tensors_list_.back().push_back(gap_tensor->GetId());
  }

  MS_LOG(INFO) << "Created " << streams_list_.size() << " streams (" << streams_groups_.size() << " groups), "
               << nodes_list_.size() << " nodes, " << tensors_list_.size() << " tensors, and "
               << contiguous_tensors_list_.size() << " contiguous lists";

  if (save_graphs_) {
    std::string offline_file_path = save_graphs_path_ + "/" + "somas_offline_log.ir";
    DumpOfflineIR(offline_file_path);
  }

  // Solver info
  /*
  MS_LOG(INFO) << "Start Loop to create solver info";
  for (SomasTensorPtr tensor : tensors_list_) {
    if (nullptr != tensor->GetSolverTensorDesc()) {
      SomasSolverTensorDesc *pSolverTensor = tensor->GetSolverTensorDesc();
      solver_tensor_desc_list_.insert(std::pair<size_t, SomasSolverTensorDesc*>(pSolverTensor->index_, pSolverTensor));
    }
  }
  MS_LOG(INFO) << "End Loop to create solver info";
  */

  // Computing Conflict pairs
  MS_LOG(INFO) << "Start Computing Conflict Pairs";
  ComputeConflictPairs();
  MS_LOG(INFO) << "End Computing Conflict Pairs";

  return SUCCESS;
}

bool SomasTensorMemAssigner::InitBasicInfo(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  streams_list_ = vector<SomasStreamPtr>();
  nodes_list_ = vector<SomasNodePtr>();
  tensors_list_ = vector<SomasTensorPtr>();
  streams_groups_ = device::ascend::AscendStreamAssign::GetInstance().get_stream_group();
  std::map<CNodePtr, CNodePtr> send_recv_map;
  send_recv_map = device::ascend::AscendStreamAssign::GetInstance().get_event_map();
  bool is_all_nop_node = opt::IsAllNopNode(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t node_index = 0;
  size_t tensor_index = 0;
  for (auto &kernel : kernel_cnodes) {
    // Stream
    SomasStreamPtr stream;
    auto stream_id = AnfAlgo::GetStreamId(kernel);
    auto it = find_if(streams_list_.begin(), streams_list_.end(),
                      [stream_id](SomasStreamPtr &s) { return s->GetId() == stream_id; });
    if (it == streams_list_.end()) {
      stream = std::make_shared<SomasStream>(stream_id);
      streams_list_.push_back(stream);
    } else {
      stream = *it;
    }

    // Node
    NodeType type = kCommonNode;
    if (AnfAlgo::IsCommunicationOp(kernel)) {
      type = kCommunicationNode;
    }
    SomasNodePtr node = std::make_shared<SomasNode>(node_index, type, stream, true);
    //    SomasNodePtrnode = new SomasNode(node_index, type, stream, true);
    node->scope_full_name_ = kernel->fullname_with_scope();
    nodes_list_.push_back(node);
    auto key = kernel.get();
    nodes_map_[key] = node;
    node_index++;

    // Output Tensor
    auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
    if (kernel_mod == nullptr) {
      MS_LOG(WARNING) << "Kernel mode is NULL Of " << kernel->fullname_with_scope();
    }
    auto output_sizes = kernel_mod->GetOutputSizeList();
    for (auto &size : output_sizes) {
      auto output_tensor_index = tensor_index;
      tensor_index++;
      node->output_ = false;
      // Set all output tensor lifelong to true.
      SomasTensorPtr tensor = std::make_shared<SomasTensor>(output_tensor_index, node, stream, size, 0, false, true);
      tensor->lifetime_.start_ = node->GetId();
      tensor->lifetime_.end_ = node->GetId();
      tensor->type_ = kCommonOutput;
      tensors_list_.push_back(tensor);
      tensors_map_[output_tensor_index] = tensor;
      stream->tensors_.push_back(tensor);
      node->tensors_.insert(tensor);
      node->output_tensors.push_back(tensor);
    }

    // WorkSpace Tensor
    auto workspace_sizes = kernel_mod->GetWorkspaceSizeList();
    for (auto &size : workspace_sizes) {
      auto workspace_tensor_index = tensor_index;
      tensor_index++;
      node->output_ = false;
      SomasTensorPtr tensor = std::make_shared<SomasTensor>(workspace_tensor_index, node, stream, size, 0, true, true);
      tensor->type_ = kWorkspace;
      tensors_list_.push_back(tensor);
      tensors_map_[workspace_tensor_index] = tensor;
      stream->tensors_.push_back(tensor);
      node->tensors_.insert(tensor);
      node->workspace_tensors.push_back(tensor);
    }

    // Input Tensor
    if (AnfAlgo::GetCNodeName(kernel) == kAtomicAddrCleanOpName) {
      // AtomicAddrClean's input will be process later
      continue;
    }

    auto input_tensor_num = AnfAlgo::GetInputTensorNum(kernel);
    for (size_t i = 0; i < input_tensor_num; i++) {
      auto input_node = kernel->input(i + 1);
      session::KernelWithIndex prenode_index;
      if (is_all_nop_node) {
        prenode_index = AnfAlgo::VisitKernelWithReturnType(input_node, 0, false);
      } else {
        prenode_index = AnfAlgo::VisitKernelWithReturnType(input_node, 0, true);
      }
      if (AnfAlgo::CheckPrimitiveType(prenode_index.first, prim::kPrimMakeTuple)) {
        MS_LOG(EXCEPTION) << "Input node [" << input_node->DebugString() << "]'s input " << i << " is MakeTuple";
      }

      if (!AnfAlgo::IsRealCNodeKernel(prenode_index.first)) {
        MS_LOG(INFO) << "Input  [" << prenode_index.first->fullname_with_scope() << "] is not a real cnode kernel.";
        continue;
      }

      auto iter = nodes_map_.find(prenode_index.first.get());
      if (iter == nodes_map_.end()) {
        MS_LOG(EXCEPTION) << "Kernel[" << kernel->fullname_with_scope() << "]'s input " << i << " ["
                          << prenode_index.first->fullname_with_scope() << "] is not init.";
      }
      auto pre_somas_node = iter->second;
      if (prenode_index.second > pre_somas_node->output_tensors.size()) {
        MS_LOG(EXCEPTION) << "Output index " << prenode_index.second << " exceed input node ["
                          << prenode_index.first->fullname_with_scope() << "]'s outputs size "
                          << pre_somas_node->output_tensors.size();
      }
      auto input_somas_tensor = pre_somas_node->output_tensors[prenode_index.second];
      node->input_tensors.push_back(input_somas_tensor);
      input_somas_tensor->output_ = false;
      input_somas_tensor->destinations_.insert(node);
      input_somas_tensor->destinationStreams_.insert(stream);
      if (input_somas_tensor->lifetime_.end_ < node->GetId()) {
        input_somas_tensor->lifetime_.end_ = node->GetId();
      }

      if (node != pre_somas_node) {
        node->ancestor_nodes_.insert(pre_somas_node);
      }
      auto input_tensor_stream = input_somas_tensor->GetSourceStream();
      if (input_tensor_stream != stream) {
        stream->ancestor_streams_.insert(input_tensor_stream);
        input_somas_tensor->between_streams_ = true;
      }
    }
  }

  // process AtomicAddrClean op's input
  for (auto &kernel : kernel_cnodes) {
    // Input Tensor
    if (AnfAlgo::GetCNodeName(kernel) != kAtomicAddrCleanOpName) {
      // TODO: todo further check
      continue;
    }

    auto node = nodes_map_[kernel.get()];
    auto stream = node->GetStream();
    auto input_tensor_num = AnfAlgo::GetInputTensorNum(kernel);
    for (size_t i = 0; i < input_tensor_num; i++) {
      auto input_node = kernel->input(i + 1);
      session::KernelWithIndex prenode_index;
      if (is_all_nop_node) {
        prenode_index = AnfAlgo::VisitKernelWithReturnType(input_node, 0, false);
      } else {
        prenode_index = AnfAlgo::VisitKernelWithReturnType(input_node, 0, true);
      }
      if (AnfAlgo::CheckPrimitiveType(prenode_index.first, prim::kPrimMakeTuple)) {
        MS_LOG(EXCEPTION) << "Input node [" << input_node->DebugString() << "]'s input " << i << " is MakeTuple";
      }

      if (!AnfAlgo::IsRealCNodeKernel(prenode_index.first)) {
        MS_LOG(INFO) << "Input  [" << prenode_index.first->fullname_with_scope() << "] is not a real cnode kernel.";
        continue;
      }

      auto iter = nodes_map_.find(prenode_index.first.get());
      if (iter == nodes_map_.end()) {
        MS_LOG(EXCEPTION) << "Kernel[" << kernel->fullname_with_scope() << "]'s input " << i << " ["
                          << prenode_index.first->fullname_with_scope() << "] is not init.";
      }
      auto pre_somas_node = iter->second;
      if (prenode_index.second > pre_somas_node->output_tensors.size()) {
        MS_LOG(EXCEPTION) << "Output index " << prenode_index.second << " exceed input node ["
                          << prenode_index.first->fullname_with_scope() << "]'s outputs size "
                          << pre_somas_node->output_tensors.size();
      }
      auto input_somas_tensor = pre_somas_node->output_tensors[prenode_index.second];
      node->input_tensors.push_back(input_somas_tensor);
      input_somas_tensor->output_ = false;
      input_somas_tensor->type_ = kAtomicAddrCleanInput;
      input_somas_tensor->destinations_.insert(node);
      input_somas_tensor->destinationStreams_.insert(stream);
      if (input_somas_tensor->lifetime_.end_ < node->GetId()) {
        input_somas_tensor->lifetime_.end_ = node->GetId();
      }

      if (input_somas_tensor->lifetime_.start_ > node->GetId()) {
        input_somas_tensor->lifetime_.start_ = node->GetId();
      }

      if (node != pre_somas_node) {
        node->ancestor_nodes_.insert(pre_somas_node);
      }
      auto input_tensor_stream = input_somas_tensor->GetSourceStream();
      if (input_tensor_stream != stream) {
        stream->ancestor_streams_.insert(input_tensor_stream);
        input_somas_tensor->between_streams_ = true;
      }
    }
  }

  // process event infos
  for (auto &send_recv : send_recv_map) {
    size_t event_id = AnfAlgo::GetNodeAttr<uint32_t>(send_recv.first, kAttrEventId);
    std::vector<CNodePtr> send_recv_list = {send_recv.first, send_recv.second};
    event_map_[event_id] = send_recv_list;
  }

  for (auto &event : event_map_) {
    std::vector<CNodePtr> send_recv_list = event.second;
    if (send_recv_list.size() < 2) {
      MS_LOG(ERROR) << "Event map error, event id:" << event.first << " list size  " << send_recv_list.size();
      continue;
    }
    auto &src_somas_node = nodes_map_[send_recv_list[0].get()];
    auto &dst_somas_node = nodes_map_[send_recv_list[1].get()];
    auto output_tensor_index = tensor_index;
    tensor_index++;
    SomasTensorPtr tensor = std::make_shared<SomasTensor>(output_tensor_index, src_somas_node,
                                                          src_somas_node->GetStream(), 0, 0, false, true);
    tensor->lifetime_.start_ = src_somas_node->GetId();
    tensor->lifetime_.end_ = dst_somas_node->GetId();
    tensor->type_ = kEventVirtualOutput;
    tensor->output_ = false;
    tensor->destinations_.insert(dst_somas_node);
    tensor->destinationStreams_.insert(dst_somas_node->GetStream());
    src_somas_node->tensors_.insert(tensor);
    src_somas_node->output_tensors.push_back(tensor);
    dst_somas_node->input_tensors.push_back(tensor);
    dst_somas_node->ancestor_nodes_.insert(src_somas_node);
    tensors_list_.push_back(tensor);
    tensors_map_[output_tensor_index] = tensor;
  }

  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  save_graphs_ = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  save_graphs_path_ = context_ptr->get_param<std::string>(MS_CTX_SAVE_GRAPHS_PATH);
  if (save_graphs_path_.empty()) {
    save_graphs_path_ = ".";
  }
  if (save_graphs_) {
    std::string file_path = save_graphs_path_ + "/" + "somas_basic_info.ir";
    DumpSomasBasicIR(file_path);
  }
  return true;
}

bool SomasTensorMemAssigner::GetNextOutputProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t total_size = 0;
  for (auto &kernel : kernel_cnodes) {
    if (AnfAlgo::GetCNodeName(kernel) != kGetNextOpName) {
      continue;
    }
    auto iter = nodes_map_.find(kernel.get());
    if (iter != nodes_map_.end()) {
      auto getnext_output_tensors = iter->second->output_tensors;
      for (auto &tensor : getnext_output_tensors) {
        total_size += tensor->GetSize();
        //        tensor->lifelong_ = true;
        tensor->size_ = 0;
        tensor->type_ = kGetNextOutput;
      }
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: GetNext Output " << total_size;

  if (save_graphs_) {
    std::string file_path = save_graphs_path_ + "/" + "somas_getnext_process.ir";
    DumpSomasBasicIR(file_path);
  }
  return true;
}

bool SomasTensorMemAssigner::SummaryInputProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  bool summary_exist = graph->summary_node_exist();
  if (!summary_exist) {
    return true;
  }

  auto summary_nodes = graph->summary_nodes();
  if (summary_nodes.empty()) {
    return true;
  }

  size_t total_summary_size = 0;
  for (auto &node_item : summary_nodes) {
    auto node = node_item.second.first;
    size_t index = IntToSize(node_item.second.second);
    auto iter = nodes_map_.find(node.get());
    if (iter != nodes_map_.end()) {
      auto input_node = iter->second;
      if (index < input_node->output_tensors.size()) {
        auto tensor = iter->second->output_tensors[index];
        tensor->lifelong_ = true;
        tensor->type_ = kSummaryInput;
        total_summary_size += tensor->GetSize();
        MS_LOG(INFO) << "Set summary node input tensor's lifelong, node: " << node->fullname_with_scope()
                     << " index: " << index;
      } else {
        MS_LOG(WARNING) << "Index exceed size, node " << node->fullname_with_scope() << " index: " << index
                        << " size: " << input_node->output_tensors.size();
      }
    } else {
      MS_LOG(WARNING) << "Can't find summary input node " << node->fullname_with_scope() << " index: " << index;
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: SummaryNodes: " << total_summary_size;

  if (save_graphs_) {
    std::string file_path = save_graphs_path_ + "/" + "somas_summary_process.ir";
    DumpSomasBasicIR(file_path);
  }
  return true;
}

bool SomasTensorMemAssigner::RefNodeProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t total_output_size = 0;
  size_t total_input_size = 0;
  for (auto &kernel : kernel_cnodes) {
    auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
    if (kernel_mod == nullptr) {
      MS_LOG(WARNING) << "Kernel mode is NULL Of " << kernel->fullname_with_scope();
    }
    auto output_sizes = kernel_mod->GetOutputSizeList();
    size_t output_index = 0;
    for (auto &size : output_sizes) {
      auto out_index = output_index;
      output_index++;
      session::AnfWithOutIndex out_pair(kernel, out_index);
      if (graph->IsInRefOutputMap(out_pair)) {
        auto origin_pair = graph->GetRefCorrespondOutput(out_pair);
        MS_EXCEPTION_IF_NULL(origin_pair.first);
        auto output_tensor = nodes_map_[kernel.get()]->output_tensors[out_index];
        MS_EXCEPTION_IF_NULL(output_tensor);
        output_tensor->type_ = kRefNodeOutput;
        total_output_size += size;

        if (AnfAlgo::IsRealCNodeKernel(origin_pair.first)) {
          auto ori_node = origin_pair.first->cast<CNodePtr>();
          auto ori_index = origin_pair.second;
          auto input_tensor = nodes_map_[ori_node.get()]->output_tensors[ori_index];
          MS_EXCEPTION_IF_NULL(input_tensor);
          input_tensor->type_ = kRefNodeInput;
          total_input_size += input_tensor->size_;
          std::vector<size_t> refnode_input_output;
          refnode_input_output.push_back(input_tensor->GetId());
          refnode_input_output.push_back(output_tensor->GetId());
          ref_node_constraints_.push_back(refnode_input_output);
          MS_LOG(INFO) << "RefNode: input " << input_tensor->GetId() << " output " << output_tensor->GetId();
        }
      }
    }
  }

  MS_LOG(INFO) << "Special Tensor total size: RefNode: input " << total_input_size << " output " << total_output_size;

  if (save_graphs_) {
    std::string file_path = save_graphs_path_ + "/" + "somas_refnode_process.ir";
    DumpSomasBasicIR(file_path);
  }
  return true;
}

bool SomasTensorMemAssigner::UnReuseNodeProcess(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  //  vector<string> full_name_list = {"Default/AllReduce-op6318", "Default/AllReduce-op6723"};  --- Pass
  //  vector<string> full_name_list = {"Default/AllReduce-op6723"}; --- Failed
  //  vector<string> full_name_list = {"Default/AllReduce-op6318"};  --- Pass
  // vector<string> full_name_list = {"Default/AllReduce-op6318"};
  vector<string> full_name_list = {};
  /*
    for(auto t : tensors_list_) {
      t->lifelong_value_ = 1;
      t->lifelong_ = true;
    }
  */

  bool input_not_reuse = false;
  bool output_not_reuse = false;
  bool workspace_not_reuse = false;

  for (auto &kernel : kernel_cnodes) {
    auto full_name = kernel->fullname_with_scope();
    auto iter = std::find(full_name_list.begin(), full_name_list.end(), full_name);
    if (iter != full_name_list.end()) {
      MS_LOG(INFO) << "Set UnReuse Node in somas, Node:" << full_name << " input: " << input_not_reuse
                   << " output: " << output_not_reuse << " workspace: " << workspace_not_reuse;
      auto key = kernel.get();
      auto somas_node = nodes_map_[key];
      if (input_not_reuse) {
        auto inputs = somas_node->input_tensors;
        for (auto &input : inputs) {
          input->lifelong_ = true;
        }
      }

      if (output_not_reuse) {
        auto outputs = somas_node->output_tensors;
        MS_LOG(INFO) << "Output size of " << kernel->fullname_with_scope() << " is  " << outputs.size();
        size_t start = 0;
        size_t end = 83;
        size_t index = 0;
        MS_LOG(INFO) << "Set lifelong to " << kernel->fullname_with_scope() << "'s output " << index
                     << " start: " << start << " end: " << end;
        for (auto &output : outputs) {
          if (index >= start && index < end) {
            output->semi_lifelong_start_ = true;
            //            MS_LOG(INFO) << "Set lifelong to " << kernel->fullname_with_scope() << "'s output " << index
            //                         << " start: " << start << " end: " << end;
          }
          //          if (index == 1) {
          //            auto src_node = nodes_list_[0];
          //            output->lifetime_.start_ = src_node->GetId();
          //            output->GetSourceNode() = src_node;
          //            output->source_stream_ = src_node->GetStream();
          //            src_node->tensors_.insert(output);
          //            src_node->output_tensors.push_back(output);
          //
          //            auto dst_node = nodes_list_[output->lifetime_.end_];
          //            output->lifetime_.end_ = dst_node->GetId();
          //            output->destinations_.insert(dst_node);
          //            output->destinationStreams_.insert(dst_node->GetStream());
          //            dst_node->input_tensors.push_back(output);
          //            dst_node->ancestor_nodes_.insert(src_node);
          //            MS_LOG(INFO) << "Set lifelong to " << kernel->fullname_with_scope() << "'s output " << index
          //                         << " lifetime_ start: " << output->lifetime_.start_ << " lifetime_ end: " <<
          //                         output->lifetime_.end_;
          //          }
          index++;
        }
      }

      if (workspace_not_reuse) {
        auto workspaces = somas_node->workspace_tensors;
        for (auto &workspace : workspaces) {
          workspace->lifelong_ = true;
        }
      }
    }
  }

  if (save_graphs_) {
    std::string file_path = save_graphs_path_ + "/" + "somas_unreuse_node_process.ir";
    DumpSomasBasicIR(file_path);
  }
  return true;
}

bool SomasTensorMemAssigner::Assign() {
  // Ref Node Preprocessing
  MS_LOG(INFO) << "Start Solving Preprocessing for Ref Node";

  for (auto ref_node_list : ref_node_constraints_) {
    // Keep all constraints for first tensor in list
    size_t tid_0 = ref_node_list[0];
    for (SomasTensorPtr tensor : tensors_list_) {
      if ((*cannot_reuse_)(tid_0, tensor->GetId()) == 1) continue;
      for (size_t tid : ref_node_list) {
        if ((*cannot_reuse_)(tid, tensor->GetId()) == 1) {
          (*cannot_reuse_)(tid_0, tensor->GetId()) = 1;
          (*cannot_reuse_)(tensor->GetId(), tid_0) = 1;
          break;
        }
      }
    }

    // Set rest to size 0, so that solver ignores them
    for (size_t i = 1; i < ref_node_list.size(); ++i) {
      tensors_map_[ref_node_list[i]]->size_ = 0;
    }
  }

  MS_LOG(INFO) << "End Solving Preprocessing for Ref Node";

  // Ref Overlap Preprocessing
  MS_LOG(INFO) << "Start Solving Preprocessing for Ref Overlap";

  // In ConflictComputing(), by use of ref_overlap_ flag, each tensor in a ref_overlap_list has all entries 1 in
  // cannot_reuse_ array Here, we allow reuse only among tensors in same list

  for (auto ref_overlap_list : ref_overlap_constraints_) {
    for (size_t tid_1 : ref_overlap_list) {
      for (size_t tid_2 : ref_overlap_list) {
        (*cannot_reuse_)(tid_1, tid_2) = 0;
        (*cannot_reuse_)(tid_2, tid_1) = 0;
      }
    }
  }

  MS_LOG(INFO) << "End Solving Preprocessing for Ref Overlap";

  // Compute number of constraints for each tensor
  for (SomasTensorPtr tensor1 : tensors_list_) {
    size_t count_constraints = 0;
    for (SomasTensorPtr tensor2 : tensors_list_) {
      if ((*cannot_reuse_)(tensor1->GetId(), tensor2->GetId()) == 1) {
        count_constraints++;
      }
    }
    tensor1->num_constraints_ = count_constraints;
  }

  // Solver info -- moved here because we set sizes to zero in ref node preprocessing (was before in GetSomasTensors())
  MS_LOG(INFO) << "Start Loop to create solver info";
  for (SomasTensorPtr tensor : tensors_list_) {
    if (nullptr != tensor->GetSolverTensorDesc()) {
      SomasSolverTensorDesc *pSolverTensor = tensor->GetSolverTensorDesc();
      solver_tensor_desc_list_.insert(std::pair<size_t, SomasSolverTensorDesc *>(pSolverTensor->index_, pSolverTensor));
    }
  }
  MS_LOG(INFO) << "End Loop to create solver info";

  MS_LOG(INFO) << "\nStart Solving";
  if (solver_tensor_desc_list_.empty()) {
    MS_LOG(INFO) << "solver_tensor_desc_list is empty.";
    return true;
  }

  somas_solver_ = std::make_shared<SomasSolver>();
  bool bVerifySolution = false;
  somas_solver_->Solving(NULL, &solver_tensor_desc_list_, cannot_reuse_, contiguous_tensors_list_, bVerifySolution);

  MS_LOG(INFO) << "\nEnd Solving";

  // Update solver_tensor_desc offset to tensors list
  for (auto &tensor : tensors_list_) {
    tensor->SetOffset();
  }

  // Ref Node Postprocessing
  MS_LOG(INFO) << "\nStart Solving Postprocessing for Ref Node";

  // Set offset for rest of ref node list (ignored by solver due to ref node preprocessing)
  for (auto ref_node_list : ref_node_constraints_) {
    for (size_t i = 1; i < ref_node_list.size(); ++i) {
      tensors_map_[ref_node_list[i]]->offset_ = tensors_map_[ref_node_list[0]]->offset_;
    }
  }

  MS_LOG(INFO) << "\nEnd Solving Postprocessing for Ref Node";

  // Set mem_offset_ value by solver result
  mem_offset_ = static_cast<size_t>(somas_solver_->GetMaxOffset());

  // Release objects used in solving
  cannot_reuse_->~Array();

  return SUCCESS;
}

void SomasTensorMemAssigner::PreprocessingConflicts() {
  // Compute ancestor streams
  for (SomasStreamPtr stream : streams_list_) stream->ComputeAncestorStreams();

  // Preset ancestor streams for node
  for (SomasNodePtr node : nodes_list_) node->PresetAncestorStreams(streams_list_);

  // Compute ancestor nodes : needs to be executed in topological order
  std::sort(nodes_list_.begin(), nodes_list_.end(), this->NodeSort);
  for (SomasNodePtr node : nodes_list_) node->ComputeAncestorNodes();

  // Compute MaxDestinationId for between-stream tensors
  for (SomasTensorPtr tensor : tensors_list_)
    if (tensor->IsBetweenStreams()) tensor->ComputeMaxDestinationId();

  // Preprocessing for stream groups
  for (auto group : streams_groups_) {
    vector<SomasStreamPtr> previous_streams;
    for (int64_t stream_id : group) {
      auto it = std::find_if(streams_list_.begin(), streams_list_.end(),
                             [stream_id](SomasStreamPtr &stream) { return stream->GetId() == stream_id; });
      if (it != streams_list_.end()) {
        for (SomasStreamPtr stream : previous_streams) {
          (*it)->ancestor_streams_group_.insert(stream);
        }
        previous_streams.push_back(*it);
      }
    }
  }

  // Atomic: fix any issues on saved lifetimes of tensors
  for (SomasTensorPtr tensor : tensors_list_) {
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->IsGap()) continue;
    for (SomasNodePtr node : tensor->destinations_) {
      MS_EXCEPTION_IF_NULL(node);
      MS_EXCEPTION_IF_NULL(tensor->GetSourceNode());
      if (tensor->GetSourceNode()->GetId() > node->GetId()) {
        tensor->lifetime_.start_ = node->GetId();
      }
    }
    MS_EXCEPTION_IF_NULL(tensor->GetSourceNode());
    if (tensor->GetSourceNode()->GetId() > tensor->lifetime_.end_) {
      tensor->lifetime_.end_ = tensor->GetSourceNode()->GetId();
    }
  }
}

bool SomasTensorMemAssigner::NodeSort(SomasNodePtr node1, SomasNodePtr node2) {
  return (node1->GetId() < node2->GetId());
}

static bool lifetime_overlap(lifetime_t lifetime1, lifetime_t lifetime2) {
  size_t start1 = std::min(lifetime1.start_, lifetime1.end_);
  size_t end1 = std::max(lifetime1.start_, lifetime1.end_);
  size_t start2 = std::min(lifetime2.start_, lifetime2.end_);
  size_t end2 = std::max(lifetime2.start_, lifetime2.end_);
  return (std::max(end1, end2) - std::min(start1, start2) <= end2 - start2 + end1 - start1);
}

static bool subset(std::set<SomasStreamPtr> stream_set_1, std::set<SomasStreamPtr> stream_set_2) {
  for (SomasStreamPtr stream : stream_set_1)
    if (stream_set_2.count(stream) == 0) return false;
  return true;
}

static void erase_set(std::set<SomasStreamPtr> *stream_set, std::set<SomasStreamPtr> remove_streams_set) {
  for (SomasStreamPtr stream : remove_streams_set) {
    stream_set->erase(stream);
  }
}

static bool valid_subset(std::set<SomasStreamPtr> dest_streams, std::set<SomasStreamPtr> ancestors_and_self,
                         SomasTensorPtr ancestor_tensor, SomasTensorPtr tensor) {
  for (SomasStreamPtr stream : dest_streams) {
    if (ancestors_and_self.count(stream) == 0) {
      return false;
    }
    if (stream != tensor->GetSourceStream()) {
      if (tensor->GetSourceStream()->ancestor_streams_group_.count(stream) == 0 &&
          ancestor_tensor->max_destination_id_[stream] >
            tensor->GetSourceNode()->anc_stream_max_order_[stream->GetId()]) {
        return false;
      }
    } else {  // stream == tensor->GetSourceStream()
      if (ancestor_tensor->max_destination_id_[stream] >= tensor->lifetime_.start_) {
        return false;
      }
    }
  }
  return true;
}

void SomasTensorMemAssigner::ComputeConflictPairs() {
  MS_LOG(INFO) << "Start Preprocessing Conflicts";
  PreprocessingConflicts();
  MS_LOG(INFO) << "End Preprocessing Conflicts";

  MS_LOG(INFO) << "Start Array Initialization";
  cannot_reuse_ = new Array(tensors_list_.back()->GetId() + 1,
                            tensors_list_.back()->GetId() + 1);  // array size is (max_id + 1) x (max_id + 1)
  MS_LOG(INFO) << "End Array Initialization";

  MS_LOG(INFO) << "Start Conflict Computing";

  size_t count_reuse = 0;

  // Loop for ancestor stream groups reuse
  for (SomasStreamPtr stream : streams_list_) {
    std::set<SomasStreamPtr> ancestors = stream->ancestor_streams_group_;

    std::set<SomasStreamPtr> ancestors_and_self = ancestors;
    ancestors_and_self.insert(stream);

    for (SomasStreamPtr ancestor_stream : ancestors) {
      for (SomasTensorPtr ancestor_tensor : ancestor_stream->tensors_) {
        if (ancestor_tensor->GetSize() == 0) continue;
        if (ancestor_tensor->IsLifelong()) continue;
        if (ancestor_tensor->IsSemiLifelongEnd()) continue;
        if (ancestor_tensor->IsRefOverlap()) continue;

        if (!ancestor_tensor->IsBetweenStreams() || subset(ancestor_tensor->destinationStreams_, ancestors)) {
          for (SomasTensorPtr tensor : stream->tensors_) {
            if (tensor->IsGap()) continue;
            if (tensor->GetSize() == 0) continue;
            if (tensor->IsLifelong()) continue;
            if (tensor->IsSemiLifelongStart()) continue;
            if (tensor->IsRefOverlap()) continue;

            (*cannot_reuse_)(ancestor_tensor->GetId(), tensor->GetId()) = 0;
            (*cannot_reuse_)(tensor->GetId(), ancestor_tensor->GetId()) = 0;
            count_reuse++;
          }
        } else {
          for (SomasTensorPtr tensor : stream->tensors_) {
            if (subset(ancestor_tensor->destinationStreams_, ancestors_and_self) &&
                ancestor_tensor->max_destination_id_[tensor->GetSourceStream()] < tensor->lifetime_.start_) {
              if (tensor->IsGap()) continue;
              if (tensor->GetSize() == 0) continue;
              if (tensor->IsLifelong()) continue;
              if (tensor->IsSemiLifelongStart()) continue;
              if (tensor->IsRefOverlap()) continue;

              (*cannot_reuse_)(ancestor_tensor->GetId(), tensor->GetId()) = 0;
              (*cannot_reuse_)(tensor->GetId(), ancestor_tensor->GetId()) = 0;
              count_reuse++;
            }
          }
        }
      }
    }
  }

  // Loop for ancestor streams (no groups)
  for (SomasStreamPtr stream : streams_list_) {
    std::set<SomasStreamPtr> ancestors_no_groups = stream->ancestor_streams_;
    erase_set(&ancestors_no_groups, stream->ancestor_streams_group_);

    for (SomasStreamPtr ancestor_stream : ancestors_no_groups) {
      for (SomasTensorPtr ancestor_tensor : ancestor_stream->tensors_) {
        if (ancestor_tensor->GetSize() == 0) continue;
        if (ancestor_tensor->IsLifelong()) continue;
        if (ancestor_tensor->IsSemiLifelongEnd()) continue;
        if (ancestor_tensor->IsRefOverlap()) continue;

        if (!ancestor_tensor->IsBetweenStreams()) {
          for (SomasTensorPtr tensor : stream->tensors_) {
            if (tensor->IsGap()) continue;
            if (tensor->GetSize() == 0) continue;
            if (tensor->IsLifelong()) continue;
            if (tensor->IsSemiLifelongStart()) continue;
            if (tensor->IsRefOverlap()) continue;

            size_t max_ancestor_order = tensor->GetSourceNode()->anc_stream_max_order_[ancestor_stream->GetId()];

            if (ancestor_tensor->lifetime_.end_ <= max_ancestor_order) {
              (*cannot_reuse_)(ancestor_tensor->GetId(), tensor->GetId()) = 0;
              (*cannot_reuse_)(tensor->GetId(), ancestor_tensor->GetId()) = 0;
              count_reuse++;
            }
          }
        } else {  // ancestor tensor goes to another stream (might go to same stream also)
          std::set<SomasStreamPtr> dest_streams = ancestor_tensor->destinationStreams_;
          std::set<SomasStreamPtr> ancestors = stream->ancestor_streams_;

          std::set<SomasStreamPtr> ancestors_and_self = ancestors;
          ancestors_and_self.insert(stream);

          for (SomasTensorPtr tensor : stream->tensors_) {
            if (tensor->IsGap()) continue;
            if (tensor->GetSize() == 0) continue;
            if (tensor->IsLifelong()) continue;
            if (tensor->IsSemiLifelongStart()) continue;
            if (tensor->IsRefOverlap()) continue;

            if (valid_subset(dest_streams, ancestors_and_self, ancestor_tensor, tensor)) {
              (*cannot_reuse_)(ancestor_tensor->GetId(), tensor->GetId()) = 0;
              (*cannot_reuse_)(tensor->GetId(), ancestor_tensor->GetId()) = 0;
              count_reuse++;
            }
          }
        }
      }
    }
  }

  // Loop for same stream
  for (SomasStreamPtr stream : streams_list_) {
    for (SomasTensorPtr tensor1 : stream->tensors_) {
      if (tensor1->GetSize() == 0) continue;
      if (tensor1->IsLifelong()) continue;
      if (tensor1->IsRefOverlap()) continue;

      for (SomasTensorPtr tensor2 : stream->tensors_) {
        if (tensor2->GetId() >= tensor1->GetId())
          break;  // keep only when tensors kept sorted in tensors-vector of each stream, otherwise remove

        if (tensor2->GetSize() == 0) continue;
        if (tensor2->IsLifelong()) continue;
        if (tensor2->IsRefOverlap()) continue;

        // Between streams extra safety
        if (tensor1->IsBetweenStreams() && tensor2->IsBetweenStreams()) continue;

        // Check lifetime overlap
        lifetime_t lifetime1 = tensor1->lifetime_;
        lifetime_t lifetime2 = tensor2->lifetime_;

        if (!lifetime_overlap(lifetime1, lifetime2)) {
          // Between-streams extra safety
          if (tensor1->IsBetweenStreams() && lifetime1.end_ < lifetime2.start_) continue;
          if (tensor2->IsBetweenStreams() && lifetime2.end_ < lifetime1.start_) continue;

          // Semi-lifelong extra safety
          if (lifetime1.end_ < lifetime2.start_ && (tensor2->IsSemiLifelongStart() || tensor1->IsSemiLifelongEnd()))
            continue;
          if (lifetime2.end_ < lifetime1.start_ && (tensor1->IsSemiLifelongStart() || tensor2->IsSemiLifelongEnd()))
            continue;

          // If arrived here, allow reuse
          (*cannot_reuse_)(tensor2->GetId(), tensor1->GetId()) = 0;
          (*cannot_reuse_)(tensor1->GetId(), tensor2->GetId()) = 0;
          count_reuse++;
        }
      }
    }
  }

  MS_LOG(INFO) << "End Conflict Computing";
  MS_LOG(INFO) << "Found " << count_reuse << " tensor pairs of allowed reusability";
}

uint8_t *SomasTensorMemAssigner::GetNodeOutputPtr(const AnfNodePtr &node, size_t index) const {
  auto key = node.get();
  auto iter = nodes_map_.find(key);
  uint8_t *ptr = nullptr;
  if (iter != nodes_map_.end()) {
    if (index >= iter->second->output_tensors.size()) {
      MS_LOG(EXCEPTION) << "index:[" << index << "] is larger than it's workspace size:["
                        << iter->second->output_tensors.size() << "]";
    }
    auto output_tensor = iter->second->output_tensors[index];
    ptr = mem_base_addr_ + output_tensor->offset_;
  } else {
    MS_LOG(EXCEPTION) << "node [" << AnfAlgo::GetCNodeName(node) << "] don't exist in nodes_map";
  }
  return ptr;
}
std::string SomasTensorMemAssigner::GetSplitName(const std::string &scope_name) const {
  auto indx = scope_name.rfind('/');
  if (indx == std::string::npos) {
    return scope_name;
  } else {
    if (indx < scope_name.size() - 1) {
      auto split_name = scope_name.substr(indx + 1);
      return split_name;
    }
    return scope_name;
  }
}
uint8_t *SomasTensorMemAssigner::GetNodeWorkSpacePtr(const AnfNodePtr &node, size_t index) const {
  auto key = node.get();
  auto iter = nodes_map_.find(key);
  uint8_t *ptr = nullptr;
  if (iter != nodes_map_.end()) {
    if (index >= iter->second->workspace_tensors.size()) {
      MS_LOG(EXCEPTION) << "index:[" << index << "] is larger than it's workspace size:["
                        << iter->second->workspace_tensors.size() << "]";
    }
    auto workspace_tensor = iter->second->workspace_tensors[index];
    ptr = mem_base_addr_ + workspace_tensor->offset_;
  }
  return ptr;
}

void SomasTensorMemAssigner::DumpSomasBasicIR(const string filename) {
  if (filename.size() > PATH_MAX) {
    MS_LOG(ERROR) << "File path " << filename << " is too long.";
    return;
  }
  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, filename.c_str(), PATH_MAX) == nullptr) {
    MS_LOG(DEBUG) << "dir " << filename << " does not exit.";
  }
#else
  if (nullptr == realpath(filename.c_str(), real_path)) {
    MS_LOG(DEBUG) << "Dir " << filename << " does not exit.";
  }
#endif

  std::string path_string = real_path;
  ChangeFileMode(path_string, S_IRWXU);
  std::ofstream ofs(real_path);

  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open dump file '" << real_path << "' failed!";
    return;
  }
  ofs << "All Tensors:\n\n";
  ofs << "index:"
      << "\tsize:"
      << "\treal_size:"
      << "\toffset:"
      << "\taddr:"
      << "\ttype:"
      << "\tworkspace:"
      << "\tlifelong:\n";

  for (auto &tensor : tensors_list_) {
    ofs << "%" << tensor->GetId() << "T"
        << "\t"
        << "#" << tensor->GetSize() << "S"
        << "\t"
        << "#" << tensor->GetRealSize() << "S"
        << "\t"
        << "&" << tensor->GetOffset() << ""
        << "\t"
        << "&" << static_cast<void *>(tensor->GetOffset() + mem_base_addr_) << "\t" << static_cast<int>(tensor->type_)
        << "\t" << tensor->IsWorkspace() << "\t" << tensor->IsLifelong() << "\n";
  }

  ofs << "\n\nAll Nodes:\n\n";
  for (auto &node : nodes_list_) {
    auto scope_name = node->scope_full_name_;
    std::string split_name = GetSplitName(scope_name);
    ofs << "$" << node->GetId() << "\t" << split_name << "\t" << static_cast<int>(node->GetType()) << "\t";
    ofs << "inputs[";
    for (auto &in : node->input_tensors) {
      ofs << "%" << in->GetId() << "T"
          << ", ";
    }
    ofs << "]";
    ofs << "\toutpus[";
    for (auto &out : node->output_tensors) {
      ofs << "%" << out->GetId() << "T"
          << ", ";
    }
    ofs << "]";
    ofs << "\tworkspace[";
    for (auto &wk : node->workspace_tensors) {
      ofs << "%" << wk->GetId() << "T"
          << ", ";
    }
    ofs << "]";
    ofs << "\tstreamID["
        << "@" << node->GetStream()->GetId() << "]\n";
  }

  ofs << "\n\nAll Stream Groups:\n\n";
  for (auto &stream_group : streams_groups_) {
    for (auto &stream : stream_group) {
      ofs << "stm" << stream << " ";
    }
    ofs << "\n";
  }

  ofs << "\n\nAll Ref Node Info:\n\n";
  for (auto &ref_in_out : ref_node_constraints_) {
    ofs << "refnode input-output:";
    for (auto &item : ref_in_out) {
      ofs << "%" << item << "T ";
    }
    ofs << "\n";
  }
}

void SomasTensorMemAssigner::DumpOfflineIR(const string filename) {
  MS_LOG(INFO) << "Priting somes-log-from-graph log: " << filename;
  if (filename.size() > PATH_MAX) {
    MS_LOG(ERROR) << "File path " << filename << " is too long.";
    return;
  }
  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, filename.c_str(), PATH_MAX) == nullptr) {
    MS_LOG(DEBUG) << "dir " << filename << " does not exit.";
  }
#else
  if (nullptr == realpath(filename.c_str(), real_path)) {
    MS_LOG(DEBUG) << "Dir " << filename << " does not exit.";
  }
#endif

  std::string path_string = real_path;
  ChangeFileMode(path_string, S_IRWXU);
  std::ofstream ofs(real_path);

  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open dump file '" << real_path << "' failed!";
    return;
  }

  for (SomasTensorPtr tensor : tensors_list_) {
    if (tensor->gap_) continue;
    if (tensor->output_) {
      ofs << "Somas EDGE ERROR src=n" << tensor->GetSourceNode()->GetId()
          << ", srcstm=" << tensor->GetSourceStream()->GetId() << ", dst=nc"
          << ", dststm=nc"
          << ", workspace=0, size=" << tensor->GetSize() << ", lifelong=" << tensor->lifelong_
          << ", tid=" << tensor->GetId() << ", start=" << tensor->lifetime_.start_ << ", end=" << tensor->lifetime_.end_
          << std::endl;
    } else {
      for (SomasNodePtr DestNode : tensor->destinations_) {
        ofs << "Somas EDGE src=n" << tensor->GetSourceNode()->GetId()
            << ", srcstm=" << tensor->GetSourceStream()->GetId() << ", dst=n" << DestNode->GetId()
            << ", dststm=" << DestNode->GetStream()->GetId() << ", workspace=0, size=" << tensor->GetSize()
            << ", lifelong=" << tensor->lifelong_value_ << ", tid=" << tensor->GetId()
            << ", start=" << tensor->lifetime_.start_ << ", end=" << tensor->lifetime_.end_ << std::endl;
      }
    }
  }
  for (vector<size_t> tList : contiguous_tensors_list_) {
    ofs << "Somas CONTIGUOUS ";
    // ignore 512 front and behind gap
    for (size_t i = 1; i < tList.size() - 1; ++i) {
      if (tensors_map_[tList[i]]->IsGap()) {
        ofs << "INPUT";
        break;
      }
      if (i == tList.size() - 2) ofs << "OUTPUT";
    }
    for (size_t tid : tList) {
      if (tensors_map_[tid]->IsGap()) continue;
      ofs << " " << tid;
    }
    ofs << std::endl;
  }
  for (auto &group : streams_groups_) {
    ofs << "Somas GROUP";
    for (int64_t sid : group) {
      ofs << " " << sid;
    }
    ofs << std::endl;
  }
  ofs.close();
}

void SomasTensorMemAssigner::DumpSomasModelIR(const string filename) {
  if (filename.size() > PATH_MAX) {
    MS_LOG(ERROR) << "File path " << filename << " is too long.";
    return;
  }
  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, filename.c_str(), PATH_MAX) == nullptr) {
    MS_LOG(DEBUG) << "dir " << filename << " does not exit.";
  }
#else
  if (nullptr == realpath(filename.c_str(), real_path)) {
    MS_LOG(DEBUG) << "Dir " << filename << " does not exit.";
  }
#endif

  std::string path_string = real_path;
  ChangeFileMode(path_string, S_IRWXU);
  std::ofstream ofs(real_path);

  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open dump file '" << real_path << "' failed!";
    return;
  }
  ofs << "All Tensors:\n\n";
  ofs << "index:"
      << "\tnode:"
      << "\tstream:"
      << "\tsize:"
      << "\treal_size:"
      << "\tstart:"
      << "\tend:"
      << "\tworkspace:"
      << "\toutput:"
      << "\tbetween_streams:"
      << "\tgap:\n";

  for (auto &tensor : tensors_list_) {
    ofs << "%" << tensor->GetId() << "T"
        << "\t"
        << "$" << tensor->GetSourceNode()->GetId() << "N\t"
        << "#" << tensor->GetSourceStream()->GetId() << "\t"
        << "#" << tensor->GetSize() << "S"
        << "\t"
        << "#" << tensor->GetRealSize() << "S"
        << "\t$" << tensor->lifetime_.start_ << "N\t$" << tensor->lifetime_.end_ << "N\t" << tensor->IsWorkspace()
        << "w\t" << tensor->IsOutput() << "o\t" << tensor->between_streams_ << "bt\t" << tensor->gap_ << "g\t"
        << "\tdstNode[";
    for (auto &node : tensor->destinations_) {
      ofs << "$" << node->GetId() << "N ";
    }
    ofs << "]";
    ofs << "\tdstStream[";
    for (auto &stream : tensor->destinationStreams_) {
      ofs << stream->GetId() << " ";
    }
    ofs << "]\n";
  }

  ofs << "\n\nAll Nodes:\n\n";
  ofs << "index:"
      << "\tstream:"
      << "\tIsOutput:"
      << "\ttensors:"
      << "\tancestor_nodes:\n";
  for (auto &node : nodes_list_) {
    ofs << "$" << node->GetId() << "N\t" << node->GetStream()->GetId() << "\t" << node->output_ << "\t";
    for (auto &tensor : node->tensors_) {
      ofs << "%" << tensor->GetId() << "T ";
    }
    ofs << "\t### ";
    for (auto &ancestor_node : node->ancestor_nodes_) {
      ofs << "$" << ancestor_node->GetId() << "N ";
    }
    ofs << "\n";
  }

  ofs << "\n\nAll Stream Groups:\n";
  for (auto &stream_group : streams_groups_) {
    for (auto &stream : stream_group) {
      ofs << "stm" << stream << " ";
    }
    ofs << "\n";
  }

  ofs << "\n\nAll Streams:\n\n";
  for (auto &stream : streams_list_) {
    ofs << "#" << stream->GetId() << "\n";
    ofs << "Tensors[";
    for (auto &tensor : stream->tensors_) {
      ofs << "%" << tensor->GetId() << "T ";
    }
    ofs << "]\n";
    ofs << "AncestorStreams[";
    for (auto &ancestor : stream->ancestor_streams_) {
      ofs << ancestor->GetId() << " ";
    }
    ofs << "]\n";
  }
}

void SomasTensorMemAssigner::DumpSomasMemoryIR(const string filename) {
  if (filename.size() > PATH_MAX) {
    MS_LOG(ERROR) << "File path " << filename << " is too long.";
    return;
  }
  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, filename.c_str(), PATH_MAX) == nullptr) {
    MS_LOG(DEBUG) << "dir " << filename << " does not exit.";
  }
#else
  if (nullptr == realpath(filename.c_str(), real_path)) {
    MS_LOG(DEBUG) << "Dir " << filename << " does not exit.";
  }
#endif

  std::string path_string = real_path;
  ChangeFileMode(path_string, S_IRWXU);
  std::ofstream ofs(real_path);

  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open dump file '" << real_path << "' failed!";
    return;
  }

  std::map<size_t, std::map<size_t, SomasTensorPtr>> mem_list;
  for (auto &tensor : tensors_list_) {
    size_t key = tensor->offset_;
    auto iter = mem_list.find(key);
    if (iter == mem_list.end()) {
      std::map<size_t, SomasTensorPtr> id_tensor_map;
      id_tensor_map[tensor->GetId()] = tensor;
      mem_list[key] = id_tensor_map;
    } else {
      iter->second[tensor->GetId()] = tensor;
    }
  }

  ofs << "start_offset:"
      << "\tend_offset:"
      << "\ttensor_id:"
      << "\treal_size:"
      << "\tstart_addr:"
      << "\tend_addr:"
      << "\ttype:"
      << "\tsrc_node:"
      << "\tsrc_stm_id:"
      << "\tsrc_node_id:\n";

  for (auto &mem : mem_list) {
    auto id_tensor_map = mem.second;
    for (auto &id_tensor : id_tensor_map) {
      auto tensor = id_tensor.second;
      std::string scope_name;
      size_t src_node_id = 0xffff;
      size_t src_stm_id = 0xffff;
      if (tensor->GetSourceNode() != nullptr) {
        scope_name = tensor->GetSourceNode()->scope_full_name_;
        src_node_id = tensor->GetSourceNode()->GetId();
        src_stm_id = tensor->GetSourceNode()->GetStream()->GetId();
      } else {
        scope_name = "Somas Tensor";
      }

      std::string split_name = GetSplitName(scope_name);
      ofs << tensor->GetOffset() << "\t" << tensor->GetOffset() + tensor->GetSize() << "\t%" << tensor->GetId() << "T"
          << "\t#" << tensor->GetRealSize() << "S"
          << "\t&" << static_cast<void *>(tensor->GetOffset() + mem_base_addr_) << "\t&"
          << static_cast<void *>(tensor->GetOffset() + mem_base_addr_ + tensor->GetSize()) << "\t"
          << static_cast<int>(tensor->type_) << "\t" << split_name << "\tstm" << src_stm_id << "\t" << src_node_id
          << "\n";
    }
  }
}

}  // namespace somas
}  // namespace mindspore
