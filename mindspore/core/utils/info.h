/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "base/base.h"
#include "mindapi/base/macros.h"
#include "ir/scope.h"
#include "utils/trace_info.h"
namespace mindspore {
enum SourceLineTip { kSourceLineTipDiscard = 0, kSourceLineTipNextLine = 1, kSourceLineTipInLine = 2 };

// typedef enum CacheBool { UNCACHED = -1, FALSE, TRUE } CacheBool;
using CacheBool = int32_t;
const CacheBool Uncached = -1;
const CacheBool False = 0;
const CacheBool True = 1;

MS_CORE_API void ClearThreadLocal();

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
  MS_CORE_API std::string ToString(SourceLineTip tip = kSourceLineTipNextLine) const;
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

class TraceContext {
 public:
  explicit TraceContext(const LocationPtr &loc);
  explicit TraceContext(const std::string &func_name);
  explicit TraceContext(const TraceInfoPtr &trace_info);
  TraceContext(const LocationPtr &loc, const std::string &func_name);
  ~TraceContext() = default;
  const LocationPtr &location() const { return location_; }
  const TraceInfoPtr &trace_info() const { return trace_info_; }
  const std::string &func_name() const { return func_name_; }

 private:
  LocationPtr location_;
  TraceInfoPtr trace_info_;
  std::string func_name_;
};

using TraceContextPtr = TraceContext *;

/// \brief TraceManager defines interface for debug trace management.
class MS_CORE_API TraceManager {
 public:
  /// \brief Constructor of TraceManager.
  TraceManager() = default;

  /// \brief Destructor of TraceManager.
  ~TraceManager() = default;

  /// \brief Get current trace context.
  ///
  /// \return The current trace context.
  static TraceContextPtr CurrentContextInfo();

  /// \brief Debug trace with the given function name and location.
  ///
  /// \param[in] func_name The function name for debug trace.
  /// \param[in] location The source code location for debug trace.
  static void DebugTrace(const std::string &func_name, const LocationPtr &location);

  /// \brief Debug trace with the given location.
  ///
  /// \param[in] location The source code location for debug trace.
  static void DebugTrace(const LocationPtr &location);

  /// \brief Debug trace with the given trace info.
  ///
  /// \param[in] trace_info The trace info for debug.
  static void DebugTrace(const TraceInfoPtr &trace_info);

  /// \brief Debug trace with a cloned trace info and debug info.
  ///
  /// \param[in] debug_info The debug info for debug trace.
  /// \param[in] trace_info The trace info for debug trace.
  static void DebugTrace(const DebugInfoPtr &debug_info, const TraceInfoPtr &trace_info);

  /// \brief End current debug trace.
  static void EndTrace() noexcept;

  /// \brief Clear debug info for parse or resolve.
  static void ClearParseOrResolveDebugInfo();

  /// \brief Get debug info for parse or resolve.
  ///
  /// \return The debug info for parse or resolve.
  static DebugInfoPtr record_debug_info();

  /// \brief Get the flag of recording a debug info.
  ///
  /// \return A bool.
  static bool record_debug_info_flag();

  /// \brief Set the flag to false for not recording a debug info.
  static void CloseRecordDebugInfoFlag();

  /// \brief Set the flag to true for recording a debug info.
  static void OpenRecordDebugInfoFlag();
};

class MS_CORE_API TraceGuard {
 public:
  TraceGuard(const std::string &func_name, const LocationPtr &location);
  explicit TraceGuard(const LocationPtr &location);
  explicit TraceGuard(const TraceInfoPtr &trace_info);
  TraceGuard(const DebugInfoPtr &debug_info, const TraceInfoPtr &trace_info);
  ~TraceGuard();
};

class NodeDebugInfo;
using NodeDebugInfoPtr = std::shared_ptr<NodeDebugInfo>;

class MS_CORE_API NodeDebugInfoAction : public Base {
 public:
  NodeDebugInfoAction() = default;
  ~NodeDebugInfoAction() = default;

  virtual NodeDebugInfoPtr DoAction() {}
  virtual std::string Dump() { return ""; }
};

class MS_CORE_API NodeDebugInfoNew : public NodeDebugInfoAction {
 public:
  explicit NodeDebugInfoNew(const LocationPtr &location);
  ~NodeDebugInfoNew() = default;

  NodeDebugInfoPtr DoAction() override;

 private:
  NodeDebugInfoPtr new_debug_info_
};

using NodeDebugInfoActionPtr = std::shared_ptr<NodeDebugInfoAction>;
using NodeDebugInfoActionWeakPtr = std::weak_ptr<NodeDebugInfoAction>;

class MS_CORE_API NodeDebugInfoCopy : public NodeDebugInfoAction {
 public:
  NodeDebugInfoCopy(const NodeDebugInfoPtr &old_debug_info) : old_debug_info_(old_debug_info){}
  ~NodeDebugInfoCopy() = default;

  NodeDebugInfoPtr DoAction() override;

 private:
  NodeDebugInfoPtr old_debug_info_;
};

class MS_CORE_API NodeDebugInfoMerge : public NodeDebugInfoAction {
 public:
  NodeDebugInfoMerge() = default;
  ~NodeDebugInfoMerge() = default;

  NodeDebugInfoPtr DoAction() override;
};

class MS_CORE_API NodeDebugInfoFusion : public NodeDebugInfoMerge {
 public:
  NodeDebugInfoFusion() = default;
  ~NodeDebugInfoFusion() = default;
};

class MS_CORE_API NodeDebugInfoInline : public NodeDebugInfoMerge {
 public:
  NodeDebugInfoInline(const NodeDebugInfoPtr &inlined_node_debug_info, const NodeDebugInfoPtr &call_node_debug_info)
      : inlined_node_debug_info_(inlined_node_debug_info), call_node_debug_info_(call_node_debug_info) {}
  ~NodeDebugInfoInline() = default;
  std::string Dump() override;
  NodeDebugInfoPtr DoAction() override;

 private:
  NodeDebugInfoPtr inlined_node_debug_info_;
  NodeDebugInfoPtr call_node_debug_info_;
};

class MS_CORE_API NodeReplaceAction : public Base {
 public:
  NodeReplaceAction() = default;
  ~NodeReplaceAction() = default;

  virtual void DoAction(AnfNode *new_node) {}
  virtual std::shared_ptr<NodeReplaceAction> SetDebugInfoAction(const NodeDebugInfoActionPtr &debug_info_action) {
    debug_info_action_ = debug_info_action;
    return shared_from_base<NodeReplaceAction>();
  }

 protected:
  NodeDebugInfoActionPtr debug_info_action_;
};

using NodeReplaceActionPtr = std::shared_ptr<NodeReplaceAction>;

class MS_CORE_API NodeAddAction : public NodeReplaceAction {
 public:
  NodeAddAction() = default;
  ~NodeAddAction() = default;
};

class MS_CORE_API NodeCopyAction : public NodeReplaceAction {
 public:
  explicit NodeCopyAction(const AnfNodePtr &old_node);
  ~NodeCopyAction() = default;
  void DoAction(AnfNode *new_node) override;

 private:
  AnfNodePtr old_node_;
};
//
// class MS_CORE_API NodeInlineAction : public NodeReplaceAction {
// public:
//  explicit NodeInlineAction(const AnfNodePtr &child_node, const AnfNodePtr &call_node);
//  ~NodeInlineAction() = default;
//  void DoAction(AnfNode *new_node) override;
//
// private:
//  AnfNodePtr child_node_;
//  AnfNodePtr call_node_;
//};

class MS_CORE_API NodeReplaceGuard {
 public:
  explicit NodeReplaceGuard(const NodeReplaceActionPtr &action);

  ~NodeReplaceGuard();

  static NodeReplaceActionPtr GetTopAction();
};

/// \brief DebugInfo defines information for debug trace.
class MS_CORE_API DebugInfo : public Base {
 public:
  /// \brief Construct a default DebugInfo.
  DebugInfo() : DebugInfo("") {}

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
  explicit DebugInfo(TraceInfoPtr &&trace_info) : trace_info_(std::move(trace_info)) {}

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

  virtual DebugInfoPtr Copy() const;
  virtual std::string DumpSourceLines() const { return ""; }
  static void DebugInfoCopy(const DebugInfo *src_debug_info, DebugInfo *dst_debug_info);

  bool inlined() const { return inlined_; }

  static DebugInfoPtr UpdateInlineCNodeDebugInfo(const DebugInfoPtr &call_debug_info, const DebugInfoPtr &debug_info);

 protected:
  mutable int64_t id_ = 0;
  TraceInfoPtr trace_info_;
  LocationPtr location_;
  std::string name_;
  bool inlined_{false};
};

/// \brief NodeDebugInfo defines debug information for a node.
class MS_CORE_API NodeDebugInfo : public DebugInfo {
 public:
  /// \brief Construct a default NodeDebugInfo.
  NodeDebugInfo() : DebugInfo() {
    auto top = TraceManager::CurrentContextInfo();
    if (top != nullptr) {
      py_func_belonged_ = top->func_name();
    }
  }

  explicit NodeDebugInfo(const LocationPtr &location);

  /// \brief Construct NodeDebugInfo with a given name.
  ///
  /// \param[in] name the name of the NodeDebugInfo.
  explicit NodeDebugInfo(const std::string &name) : DebugInfo(name) {
    auto top = TraceManager::CurrentContextInfo();
    if (top != nullptr) {
      py_func_belonged_ = top->func_name();
    }
  }

  explicit NodeDebugInfo(const NodeDebugInfoActionPtr &trans_action) : trans_action_(trans_action) {}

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

  DebugInfoPtr Copy() const override;

  std::string DumpSourceLines() const override;

 private:
  AnfNodeWeakPtr node_;
  std::string py_func_belonged_;
  NodeDebugInfoActionPtr trans_action_{nullptr};
};

class MS_CORE_API GraphDebugInfo : public DebugInfo {
 public:
  GraphDebugInfo() : DebugInfo() {
    auto top = TraceManager::CurrentContextInfo();
    if (top != nullptr) {
      py_func_name_ = top->func_name();
    }
  }

  explicit GraphDebugInfo(const std::string &name) : DebugInfo(name) {
    auto top = TraceManager::CurrentContextInfo();
    if (top != nullptr) {
      py_func_name_ = top->func_name();
    }
  }

  explicit GraphDebugInfo(TraceInfoPtr &&trace_info) : DebugInfo(std::move(trace_info)) {}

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
  DebugInfoPtr Copy() const override;

 private:
  FuncGraphWeakPtr func_graph_;
  LocationPtr deco_loc_;
  std::string py_func_name_;
  std::string full_name_;
};

using GraphDebugInfoPtr = std::shared_ptr<GraphDebugInfo>;

inline TraceContext::TraceContext(const LocationPtr &loc) : location_(loc) {
  auto top = TraceManager::CurrentContextInfo();
  if (top != nullptr) {
    trace_info_ = top->trace_info();
    func_name_ = top->func_name();
  }
}

inline TraceContext::TraceContext(const std::string &func_name) : func_name_(func_name) {
  auto top = TraceManager::CurrentContextInfo();
  if (top != nullptr) {
    location_ = top->location();
    trace_info_ = top->trace_info();
  }
}

inline TraceContext::TraceContext(const TraceInfoPtr &trace_info) : trace_info_(trace_info) {
  auto top = TraceManager::CurrentContextInfo();
  if (top != nullptr) {
    location_ = top->location();
    func_name_ = top->func_name();
  }
}

inline TraceContext::TraceContext(const LocationPtr &loc, const std::string &func_name)
    : location_(loc), func_name_(func_name) {
  auto top = TraceManager::CurrentContextInfo();
  if (top != nullptr) {
    trace_info_ = top->trace_info();
  }
}

struct MS_CORE_API DebugInfoCompare {
  bool operator()(const DebugInfoPtr &left, const DebugInfoPtr &right) const;
};

MS_CORE_API void UpdateDebugInfo(const FuncGraphPtr &func_graph, const ScopePtr &scope, const DebugInfoPtr &debug_info);
}  // namespace mindspore

#endif  // MINDSPORE_CORE_UTILS_INFO_H_
