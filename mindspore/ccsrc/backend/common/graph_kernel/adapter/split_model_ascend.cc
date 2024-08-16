/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "backend/common/graph_kernel/adapter/split_model_ascend.h"
#include <memory>
#include <string>
#include "mindspore/ops/op_def/array_op_name.h"
#include "mindspore/ops/op_def/math_op_name.h"
#include "mindspore/ops/op_def/nn_optimizer_op_name.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"
#include "backend/common/graph_kernel/graph_kernel_flags.h"

namespace mindspore::graphkernel::inner {
namespace ascend {
constexpr size_t kReduceFusionDepth = 10;
constexpr size_t kBroadcastFusionDepth = 6;

class FuseReduceBwd : public FusePattern {
 public:
  FuseReduceBwd() : FusePattern("reduce_bwd") { direction_ = FuseDirection::BACKWARD; }
  ~FuseReduceBwd() = default;

 protected:
  bool Check(const AreaPtr &dom) override { return dom->IsAlive() && dom->pattern() == NodePattern::REDUCE; }
  bool Match(const AreaPtr &dom) override {
    auto op_attrs = dom->dom()->attrs();
    if (op_attrs.find("reduce_output_fuse") == op_attrs.end()) {
      return false;
    }
    for (auto &[a, r] : dom->users_with_relation()) {
      if (a->pattern() <= NodePattern::BROADCAST && r == EdgeRelation::INJECTIVE && !HasCircle(dom, a)) {
        (void)fused_areas_.emplace_back(a);
      }
    }
    return !fused_areas_.empty();
  }
};

class FuseSlice : public FusePattern {
 public:
  FuseSlice() : FusePattern("slice") { direction_ = FuseDirection::BACKWARD; }
  ~FuseSlice() = default;

 protected:
  bool Check(const AreaPtr &dom) override { return dom->dom()->op() == "Slice" || dom->dom()->op() == "StridedSlice"; }
  bool Match(const AreaPtr &dom) override {
    for (auto &[a, r] : dom->users_with_relation()) {
      if (a->pattern() < NodePattern::BROADCAST && r == EdgeRelation::INJECTIVE && !HasCircle(dom, a)) {
        (void)fused_areas_.emplace_back(a);
      }
    }
    return !fused_areas_.empty();
  }
};

class FuseTransdata : public FusePattern {
 public:
  FuseTransdata() : FusePattern("transdata") {}
  ~FuseTransdata() = default;

 protected:
  bool Check(const AreaPtr &dom) override { return dom->IsAlive() && dom->dom()->op() == kTransDataOpName; }
  bool Match(const AreaPtr &dom) override {
    for (auto &a : dom->inputs()) {
      if (a->IsAlive() && Supported(dom, a) && !HasCircle(a, dom)) {
        (void)fused_areas_.emplace_back(a);
      }
    }
    return !fused_areas_.empty();
  }

 private:
  bool NeedPad(const DShape &in_shape, const DShape &out_shape) const {
    const size_t min_rank = 2;
    const int64_t block_sz = 16;
    return !(in_shape.size() >= min_rank && out_shape.size() >= min_rank &&
             in_shape[in_shape.size() - kIndex1] == block_sz && in_shape[in_shape.size() - kIndex2] == block_sz &&
             out_shape[out_shape.size() - kIndex1] == block_sz && out_shape[out_shape.size() - kIndex2] == block_sz);
  }
  bool Supported(const AreaPtr &dom, const AreaPtr &a) const {
    if (dom->size() != 1 || dom->dom()->inputs().empty() || NeedPad(dom->dom()->input(0)->shape, dom->dom()->shape)) {
      return false;
    }
    if (a->dom()->op() == kMatMulOpName) {
      return true;
    }
    if (a->pattern() > NodePattern::BROADCAST) {
      return false;
    }
    auto op_attrs = dom->dom()->attrs();
    if (op_attrs.find(kAttrSrcFormat) == op_attrs.end() || op_attrs.find(kAttrDstFormat) == op_attrs.end()) {
      MS_LOG(ERROR) << "For '" << dom->dom()->op() << "', can not find the attr '" << kAttrSrcFormat << "' or '"
                    << kAttrDstFormat << "'";
      return false;
    }
    auto src_format = GetValue<std::string>(op_attrs[kAttrSrcFormat]);
    auto dst_format = GetValue<std::string>(op_attrs[kAttrDstFormat]);
    if (src_format == kOpFormat_FRAC_NZ && (dst_format == kOpFormat_DEFAULT || dst_format == kOpFormat_NCHW)) {
      return true;
    }
    return (src_format == kOpFormat_DEFAULT || src_format == kOpFormat_NCHW) && dst_format == kOpFormat_FRAC_NZ &&
           a->size() == 1 && a->dom()->op() == kCastOpName && !a->is_output();
  }
};

class FuseElemAny : public FusePattern {
 public:
  FuseElemAny() : FusePattern("elemany_addn") {}
  ~FuseElemAny() = default;

 protected:
  bool Check(const AreaPtr &dom) override { return dom->dom()->op() == "ElemAny"; }
  bool Match(const AreaPtr &dom) override {
    for (auto &[a, r] : dom->inputs_with_relation()) {
      if (a->pattern() <= NodePattern::BROADCAST && r == EdgeRelation::INJECTIVE && !HasCircle(dom, a)) {
        (void)fused_areas_.emplace_back(a);
      }
    }
    return !fused_areas_.empty();
  }
};
}  // namespace ascend

namespace dvm {
class FuseReduceFwd : public FusePattern {
 public:
  FuseReduceFwd(FuseType fuse_type, size_t size_limit)
      : FusePattern("reduce_fwd"), fuse_type_(fuse_type), size_limit_(size_limit) {
    direction_ = FuseDirection::FORWARD;
    name_ += (fuse_type == FuseType::kWidth ? "_width" : "_depth");
  }
  ~FuseReduceFwd() = default;
  static FusePatternPtr CreateDepthMatcher(size_t size_limit) {
    return std::make_shared<FuseReduceFwd>(FuseType::kDepth, size_limit);
  }
  static FusePatternPtr CreateWidthMatcher(size_t size_limit) {
    return std::make_shared<FuseReduceFwd>(FuseType::kWidth, size_limit);
  }

 protected:
  bool Check(const AreaPtr &dom) override {
    if (dom->pattern() != NodePattern::REDUCE) {
      return false;
    }
    return fuse_type_ == FuseType::kWidth || dom->input_num() == 1;
  }
  bool Match(const AreaPtr &dom) override {
    for (auto &[a, r] : dom->inputs_with_relation()) {
      if (fuse_type_ == FuseType::kDepth && a->user_num() != 1) {
        continue;
      }
      if (a->size() > size_limit_) {
        continue;
      }
      if (a->pattern() <= NodePattern::BROADCAST) {
        if (r != EdgeRelation::INJECTIVE && (a->user_num() != 1 || a->is_output())) {
          continue;
        }
        if (fuse_type_ == FuseType::kWidth && HasCircle(a, dom)) {
          continue;
        }
        (void)fused_areas_.emplace_back(a);
      }
    }
    return !fused_areas_.empty();
  }

  FuseType fuse_type_;
  size_t size_limit_;
};

class FuseBroadcastHorizontal : public FusePattern {
 public:
  FuseBroadcastHorizontal() : FusePattern("broadcast_horizontal") { direction_ = FuseDirection::HORIZONTAL; }
  ~FuseBroadcastHorizontal() = default;

 protected:
  bool Check(const AreaPtr &dom) override {
    if (dom->input_num() > 1 || dom->input_num() == 0) return false;
    if (dom->pattern() > NodePattern::BROADCAST) return false;
    return dom->input(0)->user_num() > 1;
  }
  bool Match(const AreaPtr &dom) override {
    for (auto &a : dom->input(0)->users()) {
      if (a == dom) continue;
      if (a->pattern() > NodePattern::BROADCAST) {
        continue;
      }
      if (a->dom()->shape == dom->dom()->shape && !HasCircle(dom, a)) {
        (void)fused_areas_.emplace_back(a);
        break;
      }
    }
    return !fused_areas_.empty();
  }
};

class FuseReduceHorizontal : public FusePattern {
 public:
  FuseReduceHorizontal() : FusePattern("reduce_horizontal") { direction_ = FuseDirection::HORIZONTAL; }
  ~FuseReduceHorizontal() = default;

 protected:
  bool is_reduce(const AreaPtr &dom) {
    auto op_name = dom->dom()->op();
    if (op_name == kReduceMaxOpName || op_name == kReduceMinOpName || op_name == kReduceSumOpName) return true;
    return false;
  }

  bool Check(const AreaPtr &dom) override {
    if (dom->input_num() > 1 || dom->input_num() == 0) return false;
    if (dom->pattern() != NodePattern::REDUCE || !is_reduce(dom)) return false;
    return dom->input(0)->user_num() > 1;
  }

  bool Match(const AreaPtr &dom) override {
    for (auto &a : dom->input(0)->users()) {
      if (a == dom) continue;
      if (a->pattern() != NodePattern::REDUCE || !is_reduce(a)) {
        continue;
      }
      auto dom_op = dom->dom();
      auto op = a->dom();
      auto reduce_axis0 = dom_op->input(1)->As<inner::ConstTensorNode>();
      auto reduce_axis1 = op->input(1)->As<inner::ConstTensorNode>();
      if (reduce_axis0 == nullptr || reduce_axis1 == nullptr) {
        return false;
      }
      auto axis0 = CheckAndConvertUtils::CheckTensorIntValue("axis", reduce_axis0->data(), "Reduce");
      auto axis1 = CheckAndConvertUtils::CheckTensorIntValue("axis", reduce_axis1->data(), "Reduce");
      if (dom_op->input(0)->shape == op->input(0)->shape && axis0 == axis1 && !HasCircle(dom, a)) {
        (void)fused_areas_.emplace_back(a);
        break;
      }
    }
    return !fused_areas_.empty();
  }
};
}  // namespace dvm

void SplitModelAscend::InitFusePatterns() {
  is_dvm_ = (GraphKernelFlags::GetInstance().kernel_generator == "DVM");
  if (is_dvm_) {
    // fuse pattern for dvm
    AddPattern(std::make_shared<FuseVirtualNode>(), true);
    AddPattern(std::make_shared<FuseReshape>(), true);
    AddPattern(FuseElemwiseBroadcastFwd::CreateDepthMatcher(), true);
    AddPattern(FuseElemwiseBroadcastFwd::CreateWidthMatcher(), true);
    AddPattern(inner::dvm::FuseReduceFwd::CreateDepthMatcher(inner::ascend::kReduceFusionDepth), true);
    AddPattern(inner::dvm::FuseReduceFwd::CreateWidthMatcher(inner::ascend::kReduceFusionDepth), true);
    AddPattern(FuseElemwiseBroadcastBwd::CreateDepthMatcher(inner::ascend::kBroadcastFusionDepth), true);
    AddPattern(FuseElemwiseBroadcastBwd::CreateWidthMatcher(inner::ascend::kBroadcastFusionDepth), true);
    if (GraphKernelFlags::GetInstance().enable_horizontal_fusion) {
      AddPattern(std::make_shared<inner::dvm::FuseBroadcastHorizontal>(), true);
      AddPattern(std::make_shared<inner::dvm::FuseReduceHorizontal>(), true);
    }
    AddPattern(std::make_shared<inner::ascend::FuseElemAny>(), true);
    AddPattern(std::make_shared<inner::ascend::FuseSlice>(), true);
  } else {
    // fuse pattern for akg
    AddPattern(std::make_shared<FuseVirtualNode>(), true);
    AddPattern(std::make_shared<FuseReshape>(), true);
    AddPattern(FuseElemwiseBroadcastFwd::CreateDepthMatcher(), true);
    AddPattern(FuseElemwiseBroadcastFwd::CreateWidthMatcher(), true);
    AddPattern(FuseReduceFwd::CreateDepthMatcher(inner::ascend::kReduceFusionDepth), true);
    AddPattern(FuseReduceFwd::CreateWidthMatcher(inner::ascend::kReduceFusionDepth), true);
    AddPattern(FuseElemwiseBroadcastBwd::CreateDepthMatcher(inner::ascend::kBroadcastFusionDepth), true);
    AddPattern(FuseElemwiseBroadcastBwd::CreateWidthMatcher(inner::ascend::kBroadcastFusionDepth), true);
    AddPattern(std::make_shared<inner::ascend::FuseMatMul>(), true);
    AddPattern(std::make_shared<inner::ascend::FuseReduceBwd>(), true);
    AddPattern(std::make_shared<inner::ascend::FuseTransdata>(), true);
  }
}

AreaMode SplitModelAscend::GetDefaultAreaMode(const PrimOpPtr &node) const {
  if (node != nullptr) {
    auto node_name = node->op();
    if (node_name == kReshapeOpName || node_name == kAssignOpName) {
      return AreaMode::BASIC;
    }
    if (is_dvm_ && (node_name == kTransposeOpName || node_name == kCastOpName)) {
      return AreaMode::BASIC;
    }
  }
  return AreaMode::COMPOSITE;
}
}  // namespace mindspore::graphkernel::inner
