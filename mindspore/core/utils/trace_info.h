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

#ifndef MINDSPORE_CORE_UTILS_TRACE_INFO_H_
#define MINDSPORE_CORE_UTILS_TRACE_INFO_H_

#include <string>
#include <memory>

namespace mindspore {
class TraceLabelInfo;
using TraceLabelInfoPtr = std::shared_ptr<TraceLabelInfo>;
class Location;
using LocationPtr = std::shared_ptr<Location>;
class DebugInfo;
using DebugInfoPtr = std::shared_ptr<DebugInfo>;

class TraceLabelInfo {
 public:
  explicit TraceLabelInfo() {}
  TraceLabelInfo(const TraceLabelInfo &other) = default;
  TraceLabelInfo &operator=(const TraceLabelInfo &) = default;
  virtual ~TraceLabelInfo() = default;
  virtual std::string name() const { return ""; }
  virtual std::string symbol() const { return ""; }
  virtual TraceLabelInfoPtr clone() { return std::make_shared<TraceLabelInfo>(*this); }
  std::string GetActionBetweenNode(const DebugInfoPtr &info) const;
  template <typename T>
  bool isa() const {
    return dynamic_cast<const T *>(this) != nullptr;
  }
  void set_prev_label_info(const TraceLabelInfoPtr &label_info) { prev_label_info_ = label_info; }
  const TraceLabelInfoPtr &prev_label_info() { return prev_label_info_; }

 private:
  std::shared_ptr<TraceLabelInfo> prev_label_info_;
};

#define MS_DECLARE_TRACE_NAME_SYMBOL(trace_name, trace_symbol) \
  std::string name() const override { return trace_name; }     \
  std::string symbol() const override { return trace_symbol; }

class TracePhi : public TraceLabelInfo {
 public:
  explicit TracePhi() {}
  ~TracePhi() override = default;
  // phi: Φ
#ifdef _WIN32
  MS_DECLARE_TRACE_NAME_SYMBOL("phi", "phi-");
#else
  MS_DECLARE_TRACE_NAME_SYMBOL("phi", "\u0444");
#endif
  TraceLabelInfoPtr clone() override { return std::make_shared<TracePhi>(*this); }
};

class TraceIfStmtTrueBranch : public TraceLabelInfo {
 public:
  TraceIfStmtTrueBranch(const TraceIfStmtTrueBranch &) = default;
  TraceIfStmtTrueBranch &operator=(const TraceIfStmtTrueBranch &) = default;
  explicit TraceIfStmtTrueBranch() {}
  ~TraceIfStmtTrueBranch() override = default;
  // if_true: ✓
  MS_DECLARE_TRACE_NAME_SYMBOL("if_true", "\u2713");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceIfStmtTrueBranch>(*this); }
};

class TraceIfStmtFalseBranch : public TraceLabelInfo {
 public:
  TraceIfStmtFalseBranch(const TraceIfStmtFalseBranch &) = default;
  TraceIfStmtFalseBranch &operator=(const TraceIfStmtFalseBranch &) = default;
  explicit TraceIfStmtFalseBranch() {}
  ~TraceIfStmtFalseBranch() override = default;
  // if_false: ✗
  MS_DECLARE_TRACE_NAME_SYMBOL("if_false", "\u2717");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceIfStmtFalseBranch>(*this); }
};

class TraceIfStmtAfterBranch : public TraceLabelInfo {
 public:
  explicit TraceIfStmtAfterBranch() {}
  ~TraceIfStmtAfterBranch() override = default;
  // if_after: ↓
  MS_DECLARE_TRACE_NAME_SYMBOL("if_after", "\u2193");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceIfStmtAfterBranch>(*this); }
};

class TraceIfExpTrueBranch : public TraceLabelInfo {
 public:
  explicit TraceIfExpTrueBranch() {}
  ~TraceIfExpTrueBranch() override = default;
  // ifexp_true: ↰
  MS_DECLARE_TRACE_NAME_SYMBOL("ifexp_true", "\u21B0");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceIfExpTrueBranch>(*this); }
};

class TraceIfExpFalseBranch : public TraceLabelInfo {
 public:
  explicit TraceIfExpFalseBranch() {}
  ~TraceIfExpFalseBranch() override = default;
  // ifexp_false: ↱
  MS_DECLARE_TRACE_NAME_SYMBOL("ifexp_false", "\u21B1");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceIfExpFalseBranch>(*this); }
};

class TraceCopy : public TraceLabelInfo {
 public:
  TraceCopy() : TraceLabelInfo() {}
  ~TraceCopy() override = default;
  std::string name() const override { return "copy"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceCopy>(*this); }
};

class TraceIterator : public TraceLabelInfo {
 public:
  explicit TraceIterator() {}
  ~TraceIterator() override = default;
  MS_DECLARE_TRACE_NAME_SYMBOL("iterator", "@");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceIterator>(*this); }
};

class TraceWhileHeader : public TraceLabelInfo {
 public:
  explicit TraceWhileHeader() = default;
  ~TraceWhileHeader() override = default;
  // while_header: ↵
  MS_DECLARE_TRACE_NAME_SYMBOL("while_header", "\u21B5");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceWhileHeader>(*this); }
};

class TraceWhileBody : public TraceLabelInfo {
 public:
  explicit TraceWhileBody() {}
  ~TraceWhileBody() override = default;
  // while_body: ↻
  MS_DECLARE_TRACE_NAME_SYMBOL("while_body", "\u21BB");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceWhileBody>(*this); }
};

class TraceWhileAfter : public TraceLabelInfo {
 public:
  explicit TraceWhileAfter() {}
  ~TraceWhileAfter() override = default;
  // while_after: ↓
  MS_DECLARE_TRACE_NAME_SYMBOL("while_after", "\u2193");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceWhileAfter>(*this); }
};

class TraceForHeader : public TraceLabelInfo {
 public:
  explicit TraceForHeader() {}
  ~TraceForHeader() override = default;
  // for_header: ↵
  MS_DECLARE_TRACE_NAME_SYMBOL("for_header", "\u21B5");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceForHeader>(*this); }
};

class TraceForBody : public TraceLabelInfo {
 public:
  explicit TraceForBody() {}
  ~TraceForBody() override = default;
  // for_body: ↻
  MS_DECLARE_TRACE_NAME_SYMBOL("for_body", "\u21BB");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceForBody>(*this); }
};

class TraceForRolledBody : public TraceLabelInfo {
 public:
  explicit TraceForRolledBody() {}
  ~TraceForRolledBody() override = default;
  MS_DECLARE_TRACE_NAME_SYMBOL("for_rolled_body", "R-");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceForRolledBody>(*this); }
};

class TraceForAfter : public TraceLabelInfo {
 public:
  explicit TraceForAfter() {}
  ~TraceForAfter() override = default;
  // for_after: ↓
  MS_DECLARE_TRACE_NAME_SYMBOL("for_after", "\u2193");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceForAfter>(*this); }
};

class TraceLoopEnd : public TraceLabelInfo {
 public:
  explicit TraceLoopEnd() {}
  ~TraceLoopEnd() override = default;
  // loop_end: ⇊
  MS_DECLARE_TRACE_NAME_SYMBOL("loop_end", "\u21CA");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceLoopEnd>(*this); }
};

class TraceEquiv : public TraceLabelInfo {
 public:
  explicit TraceEquiv() {}
  ~TraceEquiv() override = default;
  MS_DECLARE_TRACE_NAME_SYMBOL("equiv", "equiv");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceEquiv>(*this); }
};

class TraceGradFpropApp : public TraceLabelInfo {
 public:
  TraceGradFpropApp() {}
  ~TraceGradFpropApp() override = default;
  // grad_fprop_app: ▲
  MS_DECLARE_TRACE_NAME_SYMBOL("grad_fprop_app", "\u25B2");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGradFpropApp>(*this); }
};

class TraceGradFprop : public TraceLabelInfo {
 public:
  TraceGradFprop() {}
  ~TraceGradFprop() override = default;
  // grad_fprop: ▶
  MS_DECLARE_TRACE_NAME_SYMBOL("grad_fprop", "\u25B8");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGradFprop>(*this); }
};

class TraceGradBprop : public TraceLabelInfo {
 public:
  TraceGradBprop() : TraceLabelInfo() {}
  ~TraceGradBprop() override = default;
  // grad_bprop: ◀
  MS_DECLARE_TRACE_NAME_SYMBOL("grad_bprop", "\u25C2");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGradBprop>(*this); }
};

class TraceGradSens : public TraceLabelInfo {
 public:
  TraceGradSens() : TraceLabelInfo() {}
  ~TraceGradSens() override = default;
  // grad_sens: ∇
  MS_DECLARE_TRACE_NAME_SYMBOL("grad_sens", "\u25BD");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGradSens>(*this); }
};

class TraceSpecialize : public TraceLabelInfo {
 public:
  explicit TraceSpecialize(int64_t counter) : counter_(counter) {}
  std::string name() const override { return "specialize" + std::to_string(counter_); }
  std::string symbol() const override { return std::to_string(counter_) + "_"; }
  ~TraceSpecialize() override = default;
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceSpecialize>(*this); }

 private:
  int64_t counter_;
};

class TraceGradOperation : public TraceLabelInfo {
 public:
  explicit TraceGradOperation() {}
  ~TraceGradOperation() override = default;
  std::string name() const override { return "grad_ops"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGradOperation>(*this); }
};

class TraceVmapOperation : public TraceLabelInfo {
 public:
  explicit TraceVmapOperation() {}
  ~TraceVmapOperation() override = default;
  std::string name() const override { return "vmap_ops"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceVmapOperation>(*this); }
};

class TraceForceWhileCond : public TraceLabelInfo {
 public:
  explicit TraceForceWhileCond() {}
  ~TraceForceWhileCond() override = default;
  std::string name() const override { return "force_while_cond"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceForceWhileCond>(*this); }
};

class TraceExpandJ : public TraceLabelInfo {
 public:
  explicit TraceExpandJ() {}
  ~TraceExpandJ() override = default;
  std::string name() const override { return "expand_j"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceExpandJ>(*this); }
};

class TraceGenMetaFuncGraph : public TraceLabelInfo {
 public:
  explicit TraceGenMetaFuncGraph() {}
  ~TraceGenMetaFuncGraph() override = default;
  std::string name() const override { return "GenMetaFuncGraph"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGenMetaFuncGraph>(*this); }
};

class TraceResolve : public TraceLabelInfo {
 public:
  explicit TraceResolve() {}
  ~TraceResolve() override = default;
  std::string name() const override { return "resolve"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceResolve>(*this); }
};

class TraceTransform : public TraceLabelInfo {
 public:
  TraceTransform() {}
  explicit TraceTransform(const std::string &transform_name) : transform_name_(transform_name) {}
  ~TraceTransform() override = default;
  std::string name() const override { return "transform_" + transform_name_; }
  std::string symbol() const override { return transform_name_.empty() ? "" : (transform_name_ + "_"); }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceTransform>(*this); }

 private:
  std::string transform_name_;
};

class TraceGenerateVarArg : public TraceLabelInfo {
 public:
  explicit TraceGenerateVarArg() {}
  ~TraceGenerateVarArg() override = default;
  std::string name() const override { return "GenerateVarArg"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGenerateVarArg>(*this); }
};

class TraceGenerateKwArg : public TraceLabelInfo {
 public:
  explicit TraceGenerateKwArg() {}
  ~TraceGenerateKwArg() override = default;
  std::string name() const override { return "GenerateKwArg"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGenerateKwArg>(*this); }
};

class TracePartialTransform : public TraceLabelInfo {
 public:
  explicit TracePartialTransform() {}
  ~TracePartialTransform() override = default;
  std::string name() const override { return "PartialTransform"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TracePartialTransform>(*this); }
};

class TraceDoSignature : public TraceLabelInfo {
 public:
  explicit TraceDoSignature() {}
  ~TraceDoSignature() override = default;
  std::string name() const override { return "DoSignature"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceDoSignature>(*this); }
};

class TraceCombileLikeGraphs : public TraceLabelInfo {
 public:
  TraceCombileLikeGraphs() {}
  ~TraceCombileLikeGraphs() override = default;
  MS_DECLARE_TRACE_NAME_SYMBOL("CombileLike", "L-");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceCombileLikeGraphs>(*this); }
};

class TraceGraphReusing : public TraceLabelInfo {
 public:
  TraceGraphReusing() : TraceLabelInfo() {}
  ~TraceGraphReusing() override = default;
  MS_DECLARE_TRACE_NAME_SYMBOL("CellReusing", "CR-");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceGraphReusing>(*this); }
};

class TraceSegmentTransform : public TraceLabelInfo, std::enable_shared_from_this<TraceSegmentTransform> {
 public:
  TraceSegmentTransform() = default;
  ~TraceSegmentTransform() override = default;
  std::string name() const override { return "segment_transform"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceSegmentTransform>(*this); }
};

class TraceOpt : public TraceLabelInfo {
 public:
  explicit TraceOpt() {}
  ~TraceOpt() override = default;
  std::string name() const override { return "opt"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceOpt>(*this); }
};

class TraceListComp : public TraceLabelInfo {
 public:
  explicit TraceListComp() {}
  ~TraceListComp() override = default;
  MS_DECLARE_TRACE_NAME_SYMBOL("ListComp", "G-");
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceListComp>(*this); }
};

class TraceMixedPrecision : public TraceLabelInfo {
 public:
  explicit TraceMixedPrecision() {}
  MS_DECLARE_TRACE_NAME_SYMBOL("MixedPrecision", "C-");
  ~TraceMixedPrecision() override = default;
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceMixedPrecision>(*this); }
};

class TraceShard : public TraceLabelInfo {
 public:
  explicit TraceShard() {}
  ~TraceShard() override = default;
  std::string name() const override { return "shard_ops"; }
  TraceLabelInfoPtr clone() override { return std::make_shared<TraceShard>(*this); }
};
}  // namespace mindspore

#endif  // MINDSPORE_CORE_UTILS_TRACE_INFO_H_
