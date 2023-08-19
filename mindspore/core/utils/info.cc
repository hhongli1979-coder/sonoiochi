/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#include "utils/info.h"
#include <fstream>
#include <sstream>
#include "ir/anf.h"
#include "ir/graph_utils.h"
#include "ir/func_graph.h"
#include "utils/convert_utils_base.h"
#include "utils/file_utils.h"
#include "utils/trace_base.h"

namespace mindspore {
namespace {
/// \brief Record a stack of anf node info for node trans.
thread_local std::vector<TransActionPtr> node_action_stack_;

/// \brief Record a stack of graph info for graph trans.
thread_local std::vector<TransActionPtr> graph_action_stack_;

/// \brief Record a stack of location.
thread_local std::vector<LocationPtr> location_stack_;
}  // namespace

void ClearThreadLocal() {
  node_action_stack_.clear();
  graph_action_stack_.clear();
}

std::string HighLightLine(const std::string &line, int col_begin, int col_end, SourceLineTip tip) {
  std::string temp_line = line;
  if (col_begin < col_end && col_begin != -1 && col_end <= SizeToLong(temp_line.length()) &&
      tip != kSourceLineTipDiscard) {
    std::string start = temp_line.substr(0, LongToSize(col_begin));
    std::string trimmed = temp_line.substr(LongToSize(col_begin), LongToSize(col_end - col_begin));
    std::string end = temp_line.substr(LongToSize(col_end), LongToSize(SizeToLong(temp_line.length()) - col_end));
    std::stringstream oss;
    std::stringstream tip_ss;
    std::string start_spaces(start.length(), ' ');
    if (tip == kSourceLineTipInLine) {
      temp_line = start + "<" + trimmed + ">" + end;
    } else if (tip == kSourceLineTipNextLine) {
      tip_ss << start_spaces << "^";
    } else if (tip == kSourceSectionTipNextLineHere) {
      tip_ss << start_spaces << "~<-------------HERE";
    }
    oss << temp_line << "\n" << tip_ss.str();
    return oss.str();
  }
  return temp_line;
}

// Generate debug information for the location node .
// print the file name, line no and column no, and part of the content
std::string Location::ToString(SourceLineTip tip, int start_line) const {
  std::ostringstream debug_info_ss;
  std::ostringstream section_debug_info_ss;
  debug_info_ss << "In file " << file_name_ << ":" << line_ << std::endl;
  section_debug_info_ss << "In file " << file_name_ << ":" << line_ << std::endl;
  if (line_ <= 0) {
    return debug_info_ss.str();
  }
  auto path = FileUtils::GetRealPath(file_name_.c_str());
  if (!path.has_value()) {
    return debug_info_ss.str();
  }
  std::ifstream file(path.value());
  if (!file.is_open()) {
    return debug_info_ss.str();
  }

  int line_num = 0;
  std::string line;
  (void)getline(file, line);
  while (line_num != line_ - 1) {
    if (line_num >= start_line - 1) {
      section_debug_info_ss << line << "\n";
    }
    (void)getline(file, line);
    line_num++;
  }
  file.close();
  if (tip == kSourceSectionTipNextLineHere) {
    section_debug_info_ss << HighLightLine(line, column_, column_end_, tip) << std::endl;
    return section_debug_info_ss.str();
  }
  debug_info_ss << HighLightLine(line, column_, column_end_, tip) << std::endl;
  return debug_info_ss.str();
}

bool Location::operator<(const Location &other) const {
  auto ret = file_name_.compare(other.file_name());
  if (ret != 0) {
    return ret < 0;
  }
  return line_ < other.line();
}

bool IsSameLine(const LocationPtr &loc1, const LocationPtr &loc2) {
  if (loc1 == nullptr || loc2 == nullptr) {
    return false;
  }
  if (loc1 == loc2) {
    return true;
  }
  auto ret = loc1->file_name().compare(loc2->file_name());
  if (ret != 0) {
    return false;
  }
  return loc1->line() == loc2->line();
}

LocationGuard::LocationGuard(const LocationPtr &location) { (void)location_stack_.emplace_back(location); }

LocationGuard::~LocationGuard() { location_stack_.pop_back(); }

LocationPtr LocationGuard::GetTopLocation() {
  if (location_stack_.empty()) {
    return nullptr;
  }
  return location_stack_.back();
}

std::vector<LocationPtr> LocationGuard::GetLocationStack() { return location_stack_; }

DebugInfo::DebugInfo() { location_ = LocationGuard::GetTopLocation(); }

DebugInfo::DebugInfo(const std::string &name) : DebugInfo() { name_ = name; }

DebugInfo::DebugInfo(const LocationPtr &loc) { location_ = loc; }

DebugInfo::DebugInfo(const TraceInfoPtr &trace_info) : DebugInfo() { trace_info_ = trace_info; }

int64_t DebugInfo::get_id() const {
  // cppcheck-suppress variableScope
  static int64_t current_id = 1;
  if (id_ == 0) {
    id_ = current_id++;
  }
  return id_;
}

// This function only used for update debug info link copy.
std::shared_ptr<DebugInfo> DebugInfo::Copy() {
  auto new_debug_info = std::make_shared<DebugInfo>();
  DebugInfoCopy(this, new_debug_info.get());
  return new_debug_info;
}

void DebugInfo::DebugInfoCopy(const DebugInfo *src_debug_info, DebugInfo *dst_debug_info) {
  dst_debug_info->location_ = src_debug_info->location_;
  dst_debug_info->trace_info_ = src_debug_info->trace_info_;
  dst_debug_info->id_ = src_debug_info->id_;
  dst_debug_info->name_ = src_debug_info->name_;
}

std::string NodeDebugInfo::debug_name() {
  if (!name_.empty()) {
    return name_;
  }
  std::string prefix = "";
  if (node_.lock() != nullptr) {
    std::ostringstream oss;
    oss << "[" << node_.lock()->type_name() << "]";
    prefix = oss.str();
  }
  name_ = prefix + std::to_string(get_id());
  return name_;
}

DebugInfoPtr NodeDebugInfo::Copy() {
  auto new_debug_info = std::make_shared<NodeDebugInfo>();
  DebugInfoCopy(this, new_debug_info.get());
  new_debug_info->set_debug_info_action(debug_info_action_);
  return new_debug_info;
}

void NodeDebugInfo::GetNodeCodeTrace(NodeCodeTrace *node_code_trace) {
  MS_EXCEPTION_IF_NULL(node_code_trace);
  if (debug_info_action_ != nullptr) {
    debug_info_action_->GetNodeCodeTrace(shared_from_base<NodeDebugInfo>(), node_code_trace);
    return;
  }
  if (location_ != nullptr) {
    (void)node_code_trace->self_location_list_.emplace_back(location_);
  }
}

std::string GraphDebugInfo::debug_name() {
  if (name_.empty()) {
    name_ = std::to_string(get_id());
  }
  return name_;
}

LocationPtr GraphDebugInfo::location() const {
  // Function may have decorator which is included in its location.
  auto loc = DebugInfo::location();
  if (deco_loc_ != nullptr && loc != nullptr) {
    auto loc_line = loc->line() + ((deco_loc_->line_end() - deco_loc_->line()) + 1);
    auto comments = loc->comments();
    return std::make_shared<Location>(loc->file_name(), loc_line, loc->line_end(), loc->column(), loc->column_end(),
                                      loc->expr_src(), std::move(comments));
  }
  return loc;
}

void GraphDebugInfo::set_deco_location(const LocationPtr &deco_list_loc) { deco_loc_ = deco_list_loc; }

DebugInfoPtr GraphDebugInfo::Copy() {
  auto new_debug_info = std::make_shared<GraphDebugInfo>();
  DebugInfoCopy(this, new_debug_info.get());
  new_debug_info->set_full_name(full_name_);
  new_debug_info->set_deco_location(deco_loc_);
  return new_debug_info;
}

void DebugInfoAction::GetNodeCodeTrace(const NodeDebugInfoPtr &debug_info, NodeCodeTrace *node_code_trace) {
  MS_EXCEPTION_IF_NULL(debug_info);
  MS_EXCEPTION_IF_NULL(node_code_trace);
  auto location = debug_info->location();
  if (location != nullptr) {
    (void)node_code_trace->self_location_list_.emplace_back(location);
  }
}

GraphDebugInfoPtr GraphDebugInfoNew::DoGraphDebugInfoAction() {
  auto debug_info = std::make_shared<GraphDebugInfo>(trace_info_);
  return debug_info;
}

GraphDebugInfoPtr GraphDebugInfoCopy::DoGraphDebugInfoAction() {
  return old_debug_info_->Copy()->cast<GraphDebugInfoPtr>();
}

NodeDebugInfoPtr NodeDebugInfoNew::DoNodeDebugInfoAction() {
  if (new_debug_info_ == nullptr) {
    // Make DebugInfo with no Location.
    new_debug_info_ = std::make_shared<NodeDebugInfo>();
    new_debug_info_->set_location(nullptr);
  }
  auto debug_info = new_debug_info_->Copy()->cast<NodeDebugInfoPtr>();
  debug_info->set_debug_info_action(shared_from_base<NodeDebugInfoNew>());
  return debug_info;
}

NodeDebugInfoPtr NodeDebugInfoCopy::DoNodeDebugInfoAction() {
  return old_debug_info_->Copy()->cast<NodeDebugInfoPtr>();
}

NodeDebugInfoPtr NodeDebugInfoMerge::DoNodeDebugInfoAction() {
  return std::make_shared<NodeDebugInfo>(shared_from_base<NodeDebugInfoMerge>());
}

NodeDebugInfoFusion::NodeDebugInfoFusion(const AnfNodePtrList &fused_nodes) {
  for (const auto &fused_node : fused_nodes) {
    if (fused_node == nullptr) {
      continue;
    }
    (void)fused_debug_info_set_.emplace(fused_node->debug_info());
  }
}

void NodeDebugInfoFusion::GetNodeCodeTrace(const NodeDebugInfoPtr &, NodeCodeTrace *node_code_trace) {
  MS_EXCEPTION_IF_NULL(node_code_trace);
  for (const auto &fused_debug_info : fused_debug_info_set_) {
    MS_EXCEPTION_IF_NULL(fused_debug_info);

    NodeCodeTrace sub_node_code_trace;
    fused_debug_info->GetNodeCodeTrace(&sub_node_code_trace);
    if (sub_node_code_trace.fused_debug_info_set_.empty()) {
      if (sub_node_code_trace.primal_debug_info_set_.empty()) {
        node_code_trace->fused_debug_info_set_.insert(fused_debug_info);
      } else {
        node_code_trace->primal_debug_info_set_.insert(sub_node_code_trace.primal_debug_info_set_.cbegin(),
                                                       sub_node_code_trace.primal_debug_info_set_.cend());
      }
    } else {
      node_code_trace->fused_debug_info_set_.insert(sub_node_code_trace.fused_debug_info_set_.cbegin(),
                                                    sub_node_code_trace.fused_debug_info_set_.cend());
    }
  }
}

NodeDebugInfoPtr NodeDebugInfoFusion::DoNodeDebugInfoAction() {
  auto new_debug_info = std::make_shared<NodeDebugInfo>(shared_from_base<NodeDebugInfoFusion>());
  // Fused CNode doesn't have self location.
  new_debug_info->set_location(nullptr);
  return new_debug_info;
}

void NodeDebugInfoInline::GetNodeCodeTrace(const NodeDebugInfoPtr &, NodeCodeTrace *node_code_trace) {
  MS_EXCEPTION_IF_NULL(node_code_trace);
  call_node_debug_info_->GetNodeCodeTrace(node_code_trace);
  inlined_node_debug_info_->GetNodeCodeTrace(node_code_trace);
}

NodeDebugInfoPtr NodeDebugInfoInline::DoNodeDebugInfoAction() {
  auto new_debug_info = std::make_shared<NodeDebugInfo>(shared_from_base<NodeDebugInfoInline>());
  new_debug_info->set_location(inlined_node_debug_info_->location());
  new_debug_info->set_name(inlined_node_debug_info_->name());
  generated_debug_info_ = NodeDebugInfoWeakPtr(new_debug_info);
  return new_debug_info;
}

void NodeDebugInfoGrad::GetNodeCodeTrace(const NodeDebugInfoPtr &, NodeCodeTrace *node_code_trace) {
  MS_EXCEPTION_IF_NULL(node_code_trace);

  node_code_trace->primal_debug_info_set_.insert(primal_debug_info_set_.begin(), primal_debug_info_set_.end());
}

NodeDebugInfoPtr NodeDebugInfoGrad::DoNodeDebugInfoAction() {
  auto new_debug_info = std::make_shared<NodeDebugInfo>(shared_from_base<NodeDebugInfoGrad>());
  return new_debug_info;
}

NodeDebugInfoPtr NodeDebugInfoMixedPrecision::DoNodeDebugInfoAction() {
  auto new_debug_info = std::make_shared<NodeDebugInfo>(shared_from_base<NodeDebugInfoMixedPrecision>());
  return new_debug_info;
}

void AddAction::DoAction(AnfNode *new_node) { new_node->set_debug_info(debug_info_action_->DoNodeDebugInfoAction()); }

void AddAction::DoAction(FuncGraph *new_graph) {
  new_graph->set_debug_info(debug_info_action_->DoGraphDebugInfoAction());
}

CopyAction::CopyAction(const AnfNodePtr &old_node) { old_node_ = old_node; }

CopyAction::CopyAction(const FuncGraphPtr &old_graph) { old_graph_ = old_graph; }

void CopyAction::DoAction(AnfNode *new_node) {
  new_node->set_unique_id_through_copy(old_node_->unique_id_through_copy());
  new_node->set_debug_info(debug_info_action_->DoNodeDebugInfoAction());
}

void CopyAction::DoAction(FuncGraph *new_graph) {
  new_graph->set_debug_info(debug_info_action_->DoGraphDebugInfoAction());
  new_graph->debug_info()->set_location(old_graph_->debug_info()->location());
}

NodeTransGuard::NodeTransGuard(const TransActionPtr &action) { (void)node_action_stack_.emplace_back(action); }

NodeTransGuard::~NodeTransGuard() { node_action_stack_.pop_back(); }

TransActionPtr NodeTransGuard::GetTopAction() {
  if (node_action_stack_.empty()) {
    return nullptr;
  }
  return node_action_stack_.back();
}

GraphTransGuard::GraphTransGuard(const TransActionPtr &action) { (void)graph_action_stack_.emplace_back(action); }

GraphTransGuard::~GraphTransGuard() { graph_action_stack_.pop_back(); }

TransActionPtr GraphTransGuard::GetTopAction() {
  if (graph_action_stack_.empty()) {
    return nullptr;
  }
  return graph_action_stack_.back();
}

bool DebugInfoCompare::operator()(const DebugInfoPtr &left, const DebugInfoPtr &right) const {
  MS_EXCEPTION_IF_NULL(left);
  MS_EXCEPTION_IF_NULL(right);
  if (left == right) {
    return false;
  }
  auto left_loc = left->location();
  auto right_loc = right->location();
  if (left_loc == nullptr || right_loc == nullptr) {
    return left < right;
  }
  if (left_loc == right_loc) {
    return false;
  }
  return *left_loc < *right_loc;
}

CopyActionPtr MakeCopyAction(const AnfNodePtr &old_node) { return std::make_shared<CopyAction>(old_node); }

CopyActionPtr MakeCopyAction(const FuncGraphPtr &old_graph) { return std::make_shared<CopyAction>(old_graph); }

AddActionPtr MakeAddAction() { return std::make_shared<AddAction>(); }

void UpdateDebugInfo(const FuncGraphPtr &func_graph, const ScopePtr &scope, const NodeDebugInfoPtr &debug_info) {
  if (func_graph == nullptr || scope == nullptr || debug_info == nullptr) {
    return;
  }
  auto nodes = TopoSort(func_graph->get_return(), SuccDeeperSimple);
  NodeTransGuard g(MakeAddAction()->SetDebugInfoAction(std::make_shared<NodeDebugInfoCopy>(debug_info)));
  for (const auto &node : nodes) {
    if (!node->isa<CNode>()) {
      continue;
    }
    node->set_scope(std::make_shared<Scope>(scope->name()));
    node->set_debug_info(std::make_shared<NodeDebugInfo>());
  }
}
}  // namespace mindspore
