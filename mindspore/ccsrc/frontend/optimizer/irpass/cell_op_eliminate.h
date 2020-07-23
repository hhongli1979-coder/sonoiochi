/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_OPTIMIZER_IRPASS_CELL_OP_ELIMINATE_H_
#define MINDSPORE_CCSRC_OPTIMIZER_IRPASS_CELL_OP_ELIMINATE_H_

#include <vector>
#include <utility>
#include <algorithm>
#include <unordered_map>
#include <memory>
#include <deque>
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/operator/ops.h"
#include "ir/visitor.h"
#include "ir/func_graph.h"
#include "ir/func_graph_cloner.h"
#include "utils/symbolic.h"

namespace mindspore {
namespace opt {
namespace irpass {

// {prim::kPrimCellGetAttr, {kPrimSetParams, Cell, D}, A}
// -> {prim::kPrimParamDictGetItem, D, {prim::kPrimCellGetAttr, Cell, A}}
class CellGetAttrPrimSetParams : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto abs = node->abstract();
    if (abs == nullptr || !(abs->isa<abstract::AbstractRef>())) {
      return nullptr;
    }
    PatternNode<AnfNodePtr> cell, d, a;
    MATCH_REPLACE(node, PPrimitive(prim::kPrimCellGetAttr, PPrimitive(prim::kPrimSetParams, cell, d), a),
                  PPrimitive(prim::kPrimParamDictGetItem, d, PPrimitive(prim::kPrimCellGetAttr, cell, a)));
    return nullptr;
  }
};

// {[prim::kPrimTupleGetItem or prim::kPrimCellGetAttr], {prim::kPrimCellGetAttr, Cell, A}, I}
// N                                                      1
// -> {prim::kPrimCellGetAttr, Cell, (A, I)}
class TupleGetCellGet : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    auto abs = node->abstract();
    if (abs == nullptr || !(abs->isa<abstract::AbstractRef>())) {
      return nullptr;
    }
    // {kPrimTupleGetItem, X, A} or {kPrimCellGetAttr, X, A}
    MatchNext(node);
    if (depth_ > 1 && cell_ != nullptr) {
      // {prim::kPrimCellGetAttr, Cell, attrs}}
      // ValuePtr attr_tuple = std::make_shared<ValueTuple>(attrs_);
      auto attrs_node = NewValueNode(attrs_);
      auto new_node = node->func_graph()->NewCNode({NewValueNode(prim::kPrimCellGetAttr), cell_, attrs_node});
      new_node->set_abstract(node->abstract());
      return new_node;
    }
    return nullptr;
  }
  void MergeAttr(const ValuePtr &attr) {
    while (!ids_.empty()) {
      attrs_.push_back(ids_.front());
      ids_.pop_front();
      depth_ += 1;
    }
    depth_ += 1;
    if (attr->isa<ValueTuple>()) {
      auto &tuple = attr->cast<ValueTuplePtr>()->value();
      (void)std::copy(tuple.begin(), tuple.end(), std::back_inserter(attrs_));
    } else if (attr->isa<StringImm>()) {
      attrs_.push_back(attr);
    }
  }
  void MatchNext(const AnfNodePtr &node) {
    if (IsPrimitiveCNode(node, prim::kPrimCellGetAttr)) {
      MatchCellGetAttr(node);
    } else if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem) || IsPrimitiveCNode(node, prim::kPrimListGetItem)) {
      MatchSeqGet(node);
    }
  }
  void MatchCellGetAttr(const AnfNodePtr &node) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return;
    }
    auto attr = cnode->input(2);
    if (!attr->isa<ValueNode>()) {
      return;
    }
    MergeAttr(attr->cast<ValueNodePtr>()->value());
    auto cell = cnode->input(1);
    cell_ = cell;
    MatchNext(cell_);
  }
  void MatchSeqGet(const AnfNodePtr &node) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return;
    }
    auto attr = cnode->input(2);
    if (!attr->isa<ValueNode>()) {
      return;
    }
    ids_.push_back(attr->cast<ValueNodePtr>()->value());
    auto tuple = cnode->input(1);
    tuple_ = tuple;
    MatchNext(tuple_);
  }
  void Reset() {
    depth_ = 0;
    cell_ = nullptr;
    tuple_ = nullptr;
    attrs_.clear();
    ids_.clear();
  }

 private:
  int depth_{0};
  AnfNodePtr tuple_{nullptr}, cell_{nullptr};
  std::vector<ValuePtr> attrs_;
  std::deque<ValuePtr> ids_;
};

// {prim::kPrimParamDictMerge, {prim::kPrimParamDictMerge, A, {kPrimMakeParamDict, ref1}}, {kPrimMakeParamDict, ref2}}
// {1,                                                      , {N                        }}
// -> {kPrimMakeParamDict, {kPrimMakeTuple, ref1, ref2}}
class ParamDictMerge : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    // {prim::kPrimParamDictMerge, D1, D2}
    // AnfVisitor::Match(prim::kPrimParamDictMerge, {IsCNode, IsCNode})(node);
    auto ok = MatchParamDictMerge(node);

    if (ok && refs_.size() > 1) {
      // {kPrimMakeParamDict, {kPrimMakeTuple, k1, k2}}
      auto graph = node->func_graph();
      return NewCNode({NewValueNode(prim::kPrimMakeParamDict), NewCNode(refs_, graph)}, graph);
    }
    return nullptr;
  }
  void Update(const CNodePtr &cnode) {
    if (refs_.size() == 0) {
      refs_.push_back(NewValueNode(prim::kPrimMakeTuple));
    }
    // should check if key is make tuple or a tuple
    refs_.push_back(cnode->input(1));
  }
  bool MatchParamDictMerge(const AnfNodePtr &node) {
    if (IsPrimitiveCNode(node, prim::kPrimParamDictMerge)) {
      auto cnode = node->cast<CNodePtr>();
      bool first = true;
      for (auto input : cnode->inputs()) {
        if (first) {
          first = false;
          continue;
        }
        // {prim::kPrimMakeParamDict, ref}
        if (IsPrimitiveCNode(input, prim::kPrimMakeParamDict)) {
          auto make_dict_node = input->cast<CNodePtr>();
          if (make_dict_node->size() != 2) {
            return false;
          }
          Update(make_dict_node);
        } else if (IsPrimitiveCNode(input, prim::kPrimParamDictMerge)) {
          auto ok = MatchParamDictMerge(input);
          if (!ok) {
            return false;
          }
        } else {
          return false;
        }
      }
    }
    return true;
  }

  void Reset() { refs_.clear(); }

 private:
  std::vector<AnfNodePtr> refs_;
};
// {prim::kPrimParamDictGetItem, D1, {prim::kPrimParamDictGetItem, D2, k}}
// -> {prim::kPrimParamDictGetItem, D1, k}
class ParamDictGetDouble : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto abs = node->abstract();
    if (abs == nullptr || !(abs->isa<abstract::AbstractRef>())) {
      return nullptr;
    }
    PatternNode<AnfNodePtr> d1, d2, k;
    MATCH_REPLACE(node, PPrimitive(prim::kPrimParamDictGetItem, d1, PPrimitive(prim::kPrimParamDictGetItem, d2, k)),
                  PPrimitive(prim::kPrimParamDictGetItem, d1, k));
    return nullptr;
  }
};
// {prim::kPrimParamDictGetItem, {kPrimMakeParamDict, {kPrimMakeTuple, r1, r2}}, k1}
// {prim::kPrimParamDictGetItem, {kPrimMakeParamDict, r1}, k1}
// -> r1
class ParamDictGetMake : public AnfVisitor {
 public:
  ParamDictGetMake()
      : prim_zeros_like_(prim::GetPythonOps("zeros_like", "mindspore.ops.functional")->cast<PrimitivePtr>()) {}
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    // {prim::kPrimParamDictGetItem, dict, k}
    if (!IsPrimitiveCNode(node, prim::kPrimParamDictGetItem)) {
      return nullptr;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return nullptr;
    }
    auto dict_node = cnode->input(1);
    auto key_node = cnode->input(2);
    // {prim::kPrimMakeParamDict, refs}
    if (!IsPrimitiveCNode(dict_node, prim::kPrimMakeParamDict)) {
      return nullptr;
    }
    ref_key_ = GetKeyValueFromRefAbstract(key_node->abstract());
    if (ref_key_ == nullptr) {
      return nullptr;
    }
    // for {prim::kPrimMakeParamDict, xxx}
    cnode = dict_node->cast<CNodePtr>();
    if (cnode->size() != 2) {
      return nullptr;
    }
    auto refs_node = cnode->input(1);
    auto refs_node_abs = refs_node->abstract();
    // for {kPrimMakeParamDict, ref}
    if (refs_node_abs && refs_node_abs->isa<abstract::AbstractRef>()) {
      RefKeyPtr key_v = nullptr;
      auto can_match = GetRefkey(refs_node, &key_v);
      if (!can_match) {
        return nullptr;
      }
      if (*ref_key_ == *key_v) {
        return refs_node;
      }
    }
    // for {kPrimMakeParamDict, {kPrimMakeTuple, ref1, ref2}}
    if (!IsPrimitiveCNode(refs_node, prim::kPrimMakeTuple)) {
      return nullptr;
    }
    auto refs_cnode = refs_node->cast<CNodePtr>();
    auto inputs = refs_cnode->inputs();
    auto abs = cnode->abstract();
    if (abs && abs->isa<abstract::AbstractParamDict>()) {
      auto dict = abs->cast<abstract::AbstractParamDictPtr>();
      if (!dict->ready_) {
        std::unordered_map<RefKeyPtr, size_t, NamedHasher, NamedEqual> key_idx;
        for (size_t idx = 1; idx < inputs.size(); idx++) {
          RefKeyPtr key_v = nullptr;
          auto ref_node = inputs[idx];
          auto can_match = GetRefkey(ref_node, &key_v);
          if (!can_match) {
            return nullptr;
          }
          key_idx[key_v] = idx;
          if (result_ == nullptr && *ref_key_ == *key_v) {
            result_ = ref_node;
          }
        }
        auto new_abs = std::make_shared<abstract::AbstractParamDict>(key_idx);
        cnode->set_abstract(new_abs);
        return result_;
      }
      auto &key_idx = dict->key_idx_;
      auto iter = key_idx.find(ref_key_);
      if (iter != key_idx.end() && iter->second < inputs.size()) {
        return inputs[iter->second];
      }
    }
    auto refed_v = NewCNode({NewValueNode(prim::kPrimGetRefValue), key_node}, node->func_graph());
    return NewCNode({NewValueNode(prim_zeros_like_), refed_v}, node->func_graph());
  }
  bool GetRefkey(const AnfNodePtr &ref_node, RefKeyPtr *key) {
    bool is_ref_value = IsValueNode<Ref>(ref_node);
    bool is_make_ref = IsPrimitiveCNode(ref_node, prim::kPrimMakeRef);
    RefKeyPtr key_v = nullptr;
    if (!(is_make_ref || is_ref_value)) {
      return false;
    }
    if (is_ref_value) {
      auto ref_node_abs = ref_node->abstract();
      if (ref_node_abs == nullptr || !ref_node_abs->isa<abstract::AbstractRef>()) {
        return false;
      }
      key_v = GetKeyValueFromRefAbstract(ref_node_abs);
    } else if (is_make_ref) {
      auto cnode = ref_node->cast<CNodePtr>();
      auto key = cnode->input(1);
      auto ref_key_abs = key->abstract();
      key_v = GetKeyValueFromRefKeyAbstract(ref_key_abs);
    }
    if (key_v == nullptr) {
      return false;
    }
    *key = key_v;
    return true;
  }
  inline RefKeyPtr GetKeyValueFromRefKeyAbstract(const abstract::AbstractBasePtr &key_abs_in) {
    // key should be a ref
    auto key_abs = key_abs_in;
    if (key_abs && key_abs->isa<abstract::AbstractRefKey>()) {
      return key_abs->cast<abstract::AbstractRefKeyPtr>()->ref_key_value();
    }
    return nullptr;
  }
  inline RefKeyPtr GetKeyValueFromRefAbstract(const abstract::AbstractBasePtr &key_abs_in) {
    // key should be a ref
    auto key_abs = key_abs_in;
    if (key_abs && key_abs->isa<abstract::AbstractRef>()) {
      return key_abs->cast<abstract::AbstractRefPtr>()->ref_key_value();
    }
    return nullptr;
  }

  void Reset() {
    result_ = nullptr;
    ref_key_ = nullptr;
  }

 private:
  AnfNodePtr result_{nullptr};
  RefKeyPtr ref_key_{nullptr};
  PrimitivePtr prim_zeros_like_;
};

// {prim::kPrimCellSetAttr, Cell, name, attr} -> Cell
class EliminateCellSetAttr : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    // {prim::kPrimCellSetAttr, Cell, name, attr}
    if (!IsPrimitiveCNode(node, prim::kPrimCellSetAttr)) {
      return nullptr;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 4) {
      return nullptr;
    }
    auto cell_node = cnode->input(1);
    // {prim::kPrimSetParams, Cell, D}
    return cell_node;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_OPTIMIZER_IRPASS_CELL_OP_ELIMINATE_H_
