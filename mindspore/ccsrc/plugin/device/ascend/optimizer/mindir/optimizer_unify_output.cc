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

#include "plugin/device/ascend/optimizer/mindir/optimizer_unify_output.h"

#include <vector>
#include <memory>

#include "abstract/abstract_value.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kFtrlOutputNum = 3;
constexpr size_t kMomentumOutputNum = 2;
constexpr size_t kRMSPropOutputNum = 3;
constexpr size_t kCenteredRMSPropOutputNum = 4;
constexpr auto var = "var";
constexpr auto accum = "accum";
constexpr auto linear = "linear";
constexpr auto grad = "grad";
constexpr auto lr = "lr";
constexpr auto l1 = "l1";
constexpr auto l2 = "l2";
constexpr auto lr_power = "lr_power";
constexpr auto u = "u";
constexpr auto index = "index";
constexpr auto momentum = "momentum";
constexpr auto inputs = "inputs";
constexpr auto mg = "mg";
constexpr auto ms = "ms";
constexpr auto mom = "mom";
constexpr auto rho = "rho";
constexpr auto epsilon = "epsilon";
constexpr auto m_optimizer = "m_optimizer";
constexpr auto r_tuple_get = "r_tuple_get";

bool CheckNode(const AnfNodePtr &node) {
  auto cnode_ptr = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode_ptr);

  auto abstract = cnode_ptr->abstract();
  MS_EXCEPTION_IF_NULL(abstract);

  if (common::AnfAlgo::HasNodeAttr("optim_output_passed", cnode_ptr) && abstract->isa<abstract::AbstractTuple>()) {
    return false;
  }
  return true;
}

AnfNodePtr BuildZero(const PatternMap &) {
  return NewValueNode(static_cast<int64_t>(0));
}
}  // namespace

AnfNodePtr BuildTupleGetFunc::operator()(const PatternMap &m, const AnfNodePtr &get_item) const {
  auto node = m.Get(m_optimizer);
  MS_EXCEPTION_IF_NULL(node);

  auto cnode_ptr = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode_ptr);

  auto abstract = cnode_ptr->abstract();
  MS_EXCEPTION_IF_NULL(abstract);
  common::AnfAlgo::SetNodeAttr("optim_output_passed", MakeValue(true), cnode_ptr);

  std::vector<AbstractBasePtr> abstract_list;
  for (size_t i = 0; i < output_size_; i++) {
    abstract_list.push_back(abstract->Clone());
  }
  auto abstract_tuple = std::make_shared<abstract::AbstractTuple>(abstract_list);
  cnode_ptr->set_abstract(abstract_tuple);

  get_item->set_abstract(abstract->Clone());
  return get_item;
}

bool FtrlUnifyOutput::CheckMatchedDAG(const PatternMap &, const FuncGraphPtr &, const AnfNodePtr &node) const {
  return CheckNode(node);
}

void FtrlUnifyOutput::DefineSrcPattern(SrcPattern *src_pattern) {
  (*src_pattern)
    .AddVar(var)
    .AddVar(accum)
    .AddVar(linear)
    .AddVar(grad)
    .AddVar(lr)
    .AddVar(l1)
    .AddVar(l2)
    .AddVar(lr_power)
    .AddVar(u)
    .AddCNode(m_optimizer, {prim::kPrimApplyFtrl, var, accum, linear, grad, lr, l1, l2, lr_power, u});
}

void FtrlUnifyOutput::DefineDstPattern(DstPattern *dst_pattern) {
  (*dst_pattern)
    .AddValueNode(index, BuildZero)
    .AddCNode(r_tuple_get, {prim::kPrimTupleGetItem, m_optimizer, index}, BuildTupleGetFunc(kFtrlOutputNum));
}

bool MomentumUnifyOutput::CheckMatchedDAG(const PatternMap &, const FuncGraphPtr &, const AnfNodePtr &node) const {
  return CheckNode(node);
}

void MomentumUnifyOutput::DefineSrcPattern(SrcPattern *src_pattern) {
  (*src_pattern)
    .AddVar(var)
    .AddVar(accum)
    .AddVar(lr)
    .AddVar(grad)
    .AddVar(momentum)
    .AddVar(u)
    .AddCNode(m_optimizer, {prim::kPrimApplyMomentum, var, accum, lr, grad, momentum, u});
}

void MomentumUnifyOutput::DefineDstPattern(DstPattern *dst_pattern) {
  (*dst_pattern)
    .AddValueNode(index, BuildZero)
    .AddCNode(r_tuple_get, {prim::kPrimTupleGetItem, m_optimizer, index}, BuildTupleGetFunc(kMomentumOutputNum));
}

bool RMSPropUnifyOutput::CheckMatchedDAG(const PatternMap &, const FuncGraphPtr &, const AnfNodePtr &node) const {
  return CheckNode(node);
}

void RMSPropUnifyOutput::DefineSrcPattern(SrcPattern *src_pattern) {
  (*src_pattern).AddSeqVar(inputs).AddCNode(m_optimizer, {prim::kPrimApplyRMSProp, inputs});
}

void RMSPropUnifyOutput::DefineDstPattern(DstPattern *dst_pattern) {
  (*dst_pattern)
    .AddValueNode(index, BuildZero)
    .AddCNode(r_tuple_get, {prim::kPrimTupleGetItem, m_optimizer, index}, BuildTupleGetFunc(kRMSPropOutputNum));
}

bool CenteredRMSPropUnifyOutput::CheckMatchedDAG(const PatternMap &, const FuncGraphPtr &,
                                                 const AnfNodePtr &node) const {
  return CheckNode(node);
}

void CenteredRMSPropUnifyOutput::DefineSrcPattern(SrcPattern *src_pattern) {
  (*src_pattern)
    .AddVar(var)
    .AddVar(mg)
    .AddVar(ms)
    .AddVar(mom)
    .AddVar(grad)
    .AddVar(lr)
    .AddVar(rho)
    .AddVar(momentum)
    .AddVar(epsilon)
    .AddVar(u)
    .AddCNode(m_optimizer, {prim::kPrimApplyCenteredRMSProp, var, mg, ms, mom, grad, lr, rho, momentum, epsilon, u});
}

void CenteredRMSPropUnifyOutput::DefineDstPattern(DstPattern *dst_pattern) {
  (*dst_pattern)
    .AddValueNode(index, BuildZero)
    .AddCNode(r_tuple_get, {prim::kPrimTupleGetItem, m_optimizer, index}, BuildTupleGetFunc(kCenteredRMSPropOutputNum));
}
}  // namespace opt
}  // namespace mindspore
