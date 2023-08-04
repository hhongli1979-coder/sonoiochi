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

#ifndef MINDSPORE_CORE_UTILS_INFO_H_
#define MINDSPORE_CORE_UTILS_INFO_H_

#include <string>
#include <memory>
#include <utility>
#include <vector>
#include <set>

#include "base/base.h"
#include "mindapi/base/macros.h"
#include "ir/scope.h"

namespace mindspore {
enum SourceLineTip {
  kSourceLineTipDiscard = 0,
  kSourceLineTipNextLine = 1,
  kSourceLineTipInLine = 2,
  kSourceSectionTipNextLineHere = 3
};

// typedef enum CacheBool { UNCACHED = -1, FALSE, TRUE } CacheBool;
using CacheBool = int32_t;
const CacheBool Uncached = -1;
const CacheBool False = 0;
const CacheBool True = 1;

MS_CORE_API void ClearThreadLocal();

class TraceInfo;
using TraceInfoPtr = std::shared_ptr<TraceInfo>;
class DebugInfo;
using DebugInfoPtr = std::shared_ptr<DebugInfo>;
class NodeDebugInfo;
using NodeDebugInfoPtr = std::shared_ptr<NodeDebugInfo>;
using NodeDebugInfoWeakPtr = std::weak_ptr<NodeDebugInfo>;
class GraphDebugInfo;
using GraphDebugInfoPtr = std::shared_ptr<GraphDebugInfo>;
class Location;
using LocationPtr = std::shared_ptr<Location>;

struct MS_CORE_API DebugInfoCompare {
  bool operator()(const DebugInfoPtr &left, const DebugInfoPtr &right) const;
};
using NodeDebugInfoSet = std::set<NodeDebugInfoPtr, DebugInfoCompare>;

struct NodeCodeTrace {
  std::vector<LocationPtr> self_location_list_;
  NodeDebugInfoSet fused_debug_info_set_;
  NodeDebugInfoSet primal_debug_info_set_;
};

// Location class record the location in source code.
class Location {
 public:
  Location(const std::string &file_name, int line, int column, int line_end, int column_end, const std::string &expr,
           std::vector<std::string> &&comments)
      : file_name_(file_name),
        line_(line),
        column_(column),
        line_end_(line_end),
        column_end_(column_end),
        expr_src_(expr),
        comments_(std::move(comments)) {}
  ~Location() = default;
  MS_CORE_API std::string ToString(SourceLineTip tip = kSourceLineTipNextLine, int start_line = 0) const;
  std::string file_name() const { return file_name_; }
  int line() const { return line_; }
  int line_end() const { return line_end_; }
  int column() const { return column_; }
  int column_end() const { return column_end_; }
  const std::string &expr_src() const { return expr_src_; }
  void set_expr_src(const std::string &expr_src) { expr_src_ = expr_src; }
  const std::vector<std::string> &comments() const { return comments_; }

  bool operator<(const Location &other) const;

 private:
  std::string file_name_;
  int line_;
  int column_;
  int line_end_;
  int column_end_;
  std::string expr_src_;
  std::vector<std::string> comments_;
};

bool IsSameLine(const LocationPtr &loc1, const LocationPtr &loc2);

class MS_CORE_API LocationGuard {
 public:
  explicit LocationGuard(const LocationPtr &location);

  ~LocationGuard();

  static LocationPtr GetTopLocation();

  static std::vector<LocationPtr> GetLocationStack();
};

class MS_CORE_API DebugInfoAction : public Base {
 public:
  DebugInfoAction() = default;
  ~DebugInfoAction() = default;

  virtual NodeDebugInfoPtr DoNodeDebugInfoAction() { MS_LOG(INTERNAL_EXCEPTION) << "Unexpected call"; }
  virtual GraphDebugInfoPtr DoGraphDebugInfoAction() { MS_LOG(INTERNAL_EXCEPTION) << "Unexpected call"; }
  virtual void GetNodeCodeTrace(const NodeDebugInfoPtr &debug_info, NodeCodeTrace *node_code_trace);
};
using DebugInfoActionPtr = std::shared_ptr<DebugInfoAction>;

class MS_CORE_API GraphDebugInfoNew : public DebugInfoAction {
 public:
  explicit GraphDebugInfoNew(const TraceInfoPtr &trace_info) : trace_info_(trace_info) {}
  ~GraphDebugInfoNew() = default;

  GraphDebugInfoPtr DoGraphDebugInfoAction() override;

 private:
  TraceInfoPtr trace_info_;
};

class MS_CORE_API GraphDebugInfoCopy : public DebugInfoAction {
 public:
  explicit GraphDebugInfoCopy(const GraphDebugInfoPtr &debug_info) : old_debug_info_(debug_info) {}
  ~GraphDebugInfoCopy() = default;

  GraphDebugInfoPtr DoGraphDebugInfoAction() override;

 private:
  GraphDebugInfoPtr old_debug_info_;
};

class MS_CORE_API NodeDebugInfoNew : public DebugInfoAction {
 public:
  NodeDebugInfoNew() = default;
  explicit NodeDebugInfoNew(const LocationPtr &location) : new_debug_info_(std::make_shared<NodeDebugInfo>(location)) {}
  ~NodeDebugInfoNew() = default;

  NodeDebugInfoPtr DoNodeDebugInfoAction() override;

 private:
  NodeDebugInfoPtr new_debug_info_;
};

class MS_CORE_API NodeDebugInfoCopy : public DebugInfoAction {
 public:
  explicit NodeDebugInfoCopy(const NodeDebugInfoPtr &old_debug_info) : old_debug_info_(old_debug_info) {}
  ~NodeDebugInfoCopy() = default;

  NodeDebugInfoPtr DoNodeDebugInfoAction() override;

 private:
  NodeDebugInfoPtr old_debug_info_;
};

class MS_CORE_API NodeDebugInfoMerge : public DebugInfoAction {
 public:
  NodeDebugInfoMerge() = default;
  ~NodeDebugInfoMerge() = default;

  NodeDebugInfoPtr DoNodeDebugInfoAction() override;
};

class MS_CORE_API NodeDebugInfoFusion : public NodeDebugInfoMerge {
 public:
  explicit NodeDebugInfoFusion(const AnfNodePtrList &fused_nodes);
  ~NodeDebugInfoFusion() = default;

  void GetNodeCodeTrace(const NodeDebugInfoPtr &debug_info, NodeCodeTrace *node_code_trace) override;
  NodeDebugInfoPtr DoNodeDebugInfoAction() override;

 private:
  NodeDebugInfoSet fused_debug_info_set_;
};

class MS_CORE_API NodeDebugInfoInline : public NodeDebugInfoMerge {
 public:
  NodeDebugInfoInline(const NodeDebugInfoPtr &inlined_node_debug_info, const NodeDebugInfoPtr &call_node_debug_info)
      : inlined_node_debug_info_(inlined_node_debug_info), call_node_debug_info_(call_node_debug_info) {}
  ~NodeDebugInfoInline() = default;
  void GetNodeCodeTrace(const NodeDebugInfoPtr &debug_info, NodeCodeTrace *node_code_trace) override;
  NodeDebugInfoPtr DoNodeDebugInfoAction() override;

 private:
  NodeDebugInfoPtr inlined_node_debug_info_;
  NodeDebugInfoPtr call_node_debug_info_;

  // A weak pointer to generated DebugInfo.
  NodeDebugInfoWeakPtr generated_debug_info_;
};

class MS_CORE_API NodeDebugInfoAttach : public DebugInfoAction {
 public:
  NodeDebugInfoAttach() = default;
  ~NodeDebugInfoAttach() = default;
};

class MS_CORE_API NodeDebugInfoGrad : public NodeDebugInfoAttach {
 public:
  explicit NodeDebugInfoGrad(const std::vector<NodeDebugInfoPtr> &primal_debug_info_vec) {
    (void)std::for_each(
      primal_debug_info_vec.begin(), primal_debug_info_vec.end(),
      [this](const NodeDebugInfoPtr &debug_info) { (void)primal_debug_info_set_.emplace(debug_info); });
  }
  ~NodeDebugInfoGrad() = default;

  void GetNodeCodeTrace(const NodeDebugInfoPtr &debug_info, NodeCodeTrace *node_code_trace) override;
  NodeDebugInfoPtr DoNodeDebugInfoAction() override;

 private:
  NodeDebugInfoSet primal_debug_info_set_;
};

class MS_CORE_API NodeDebugInfoMixedPrecision : public NodeDebugInfoAttach {
 public:
  explicit NodeDebugInfoMixedPrecision(const NodeDebugInfoPtr &attached_debug_info)
      : attached_debug_info_(attached_debug_info) {}
  ~NodeDebugInfoMixedPrecision() = default;

  NodeDebugInfoPtr DoNodeDebugInfoAction() override;

 private:
  NodeDebugInfoPtr attached_debug_info_;
};

class MS_CORE_API TransAction : public Base {
 public:
  TransAction() = default;
  ~TransAction() = default;

  virtual void DoAction(AnfNode *new_node) {}
  virtual void DoAction(FuncGraph *new_graph) {}
  virtual std::shared_ptr<TransAction> SetDebugInfoAction(const DebugInfoActionPtr &debug_info_action) {
    debug_info_action_ = debug_info_action;
    return shared_from_base<TransAction>();
  }

 protected:
  DebugInfoActionPtr debug_info_action_;
};

using TransActionPtr = std::shared_ptr<TransAction>;

class MS_CORE_API AddAction : public TransAction {
 public:
  AddAction() = default;
  ~AddAction() = default;
  void DoAction(AnfNode *new_node) override;
  void DoAction(FuncGraph *new_graph) override;
};

using AddActionPtr = std::shared_ptr<AddAction>;

class MS_CORE_API CopyAction : public TransAction {
 public:
  explicit CopyAction(const AnfNodePtr &old_node);
  explicit CopyAction(const FuncGraphPtr &old_graph);
  ~CopyAction() = default;
  void DoAction(AnfNode *new_node) override;
  void DoAction(FuncGraph *new_graph) override;

 private:
  AnfNodePtr old_node_;
  FuncGraphPtr old_graph_;
};

using CopyActionPtr = std::shared_ptr<CopyAction>;

class MS_CORE_API NodeTransGuard {
 public:
  explicit NodeTransGuard(const TransActionPtr &action);

  ~NodeTransGuard();

  static TransActionPtr GetTopAction();
};

class MS_CORE_API GraphTransGuard {
 public:
  explicit GraphTransGuard(const TransActionPtr &action);

  ~GraphTransGuard();

  static TransActionPtr GetTopAction();
};

/// \brief DebugInfo defines information for debug trace.
class MS_CORE_API DebugInfo : public Base {
 public:
  /// \brief Construct a default DebugInfo.
  DebugInfo();

  /// \brief Construct DebugInfo with the given name.
  ///
  /// \param[in] name The DebugInfo name.
  explicit DebugInfo(const std::string &name);

  /// \brief Construct DebugInfo with the given location.
  ///
  /// \param[in] loc The location for DebugInfo.
  explicit DebugInfo(const LocationPtr &loc);

  /// \brief Construct DebugInfo with the given trace info.
  ///
  /// \param[in] trace_info The trace info for DebugInfo.
  explicit DebugInfo(const TraceInfoPtr &trace_info);

  /// \brief Destructor of DebugInfo.
  virtual ~DebugInfo() = default;

  /// \brief Get the id.
  ///
  /// \return The id of the debug info.
  int64_t get_id() const;

  /// \brief Set the trace info.
  ///
  /// \param[in] trace_info The trace info to be set.
  void set_trace_info(const TraceInfoPtr &trace_info) { trace_info_ = trace_info; }

  /// \brief Get the trace info.
  ///
  /// \return The trace info.
  TraceInfoPtr trace_info() const { return trace_info_; }

  /// \brief Set the location.
  ///
  /// \param[in] loc The location to be set.
  void set_location(const LocationPtr &loc) { location_ = loc; }

  /// \brief Get the location.
  ///
  /// \return The location.
  virtual LocationPtr location() const { return location_; }

  /// \brief Get the name.
  ///
  /// \return The name of the DebugInfo.
  std::string name() { return name_; }

  /// \brief Set the name.
  ///
  /// \param[in] name The name to be set.
  void set_name(const std::string &name) { name_ = name; }

  /// \brief Get the debug name.
  ///
  /// \return The debug name of the DebugInfo.
  virtual std::string debug_name() { return name_; }

  /// \brief Get the python function name that this DebugInfo belongs to.
  ///
  /// \return The python function name that this DebugInfo belongs to.
  virtual std::string get_python_func_belonged() { return ""; }

  virtual std::shared_ptr<DebugInfo> Copy();
  virtual std::string DumpSourceLines() { return ""; }
  static void DebugInfoCopy(const DebugInfo *src_debug_info, DebugInfo *dst_debug_info);

 protected:
  mutable int64_t id_ = 0;
  TraceInfoPtr trace_info_;
  LocationPtr location_;
  std::string name_;
};

/// \brief NodeDebugInfo defines debug information for a node.
class MS_CORE_API NodeDebugInfo : public DebugInfo {
 public:
  /// \brief Construct a default NodeDebugInfo.
  NodeDebugInfo() : DebugInfo() {}

  explicit NodeDebugInfo(const LocationPtr &location) : DebugInfo(location) {}

  /// \brief Construct NodeDebugInfo with a given name.
  ///
  /// \param[in] name the name of the NodeDebugInfo.
  explicit NodeDebugInfo(const std::string &name) : DebugInfo(name) {}

  explicit NodeDebugInfo(const DebugInfoActionPtr &debug_info_action) : debug_info_action_(debug_info_action) {}

  /// \brief Construct NodeDebugInfo with the given trace info.
  ///
  /// \param[in] trace_info The trace info for NodeDebugInfo.
  explicit NodeDebugInfo(TraceInfoPtr &&trace_info) : DebugInfo(std::move(trace_info)) {}

  /// \brief Destructor of the NodeDebugInfo.
  ~NodeDebugInfo() override = default;

  std::string debug_name() override;

  /// \brief Set the node.
  ///
  /// \param[in] node The node to be set.
  void set_node(const AnfNodePtr &node) { node_ = AnfNodeWeakPtr(node); }

  /// \brief Get the node.
  ///
  /// \return The node.
  AnfNodePtr get_node() const { return node_.lock(); }

  /// \brief Set python function name that this NodeDebugInfo belongs to.
  ///
  /// \param[in] name The python function name to be set.
  void set_py_func_belonged(const std::string &name) { py_func_belonged_ = name; }

  std::string get_python_func_belonged() override { return py_func_belonged_; }

  void set_debug_info_action(const DebugInfoActionPtr &debug_info_action) { debug_info_action_ = debug_info_action; }

  DebugInfoActionPtr debug_info_action() const { return debug_info_action_; }

  DebugInfoPtr Copy() override;

  void GetNodeCodeTrace(NodeCodeTrace *node_code_trace);

 private:
  AnfNodeWeakPtr node_;
  std::string py_func_belonged_;
  DebugInfoActionPtr debug_info_action_{nullptr};
};

class MS_CORE_API GraphDebugInfo : public DebugInfo {
 public:
  GraphDebugInfo() : DebugInfo() {}

  explicit GraphDebugInfo(const std::string &name) : DebugInfo(name) {}

  explicit GraphDebugInfo(const TraceInfoPtr &trace_info) : DebugInfo(trace_info) {}

  ~GraphDebugInfo() override = default;

  std::string debug_name() override;
  LocationPtr location() const override;
  LocationPtr deco_location() { return deco_loc_; }
  void set_graph(const FuncGraphPtr &func_graph) { func_graph_ = FuncGraphWeakPtr(func_graph); }
  FuncGraphPtr get_graph() const { return func_graph_.lock(); }
  void set_full_name(const std::string &name) { full_name_ = name; }
  std::string get_full_name() { return full_name_; }
  void set_deco_location(const LocationPtr &deco_list_loc);
  std::string get_python_func_belonged() override { return py_func_name_; }
  DebugInfoPtr Copy() override;

 private:
  FuncGraphWeakPtr func_graph_;
  LocationPtr deco_loc_;
  std::string py_func_name_;
  std::string full_name_;
};

MS_CORE_API CopyActionPtr MakeCopyAction(const AnfNodePtr &old_node);
MS_CORE_API CopyActionPtr MakeCopyAction(const FuncGraphPtr &old_graph);
MS_CORE_API AddActionPtr MakeAddAction();

MS_CORE_API void UpdateDebugInfo(const FuncGraphPtr &func_graph, const ScopePtr &scope,
                                 const NodeDebugInfoPtr &debug_info);
}  // namespace mindspore

#endif  // MINDSPORE_CORE_UTILS_INFO_H_
