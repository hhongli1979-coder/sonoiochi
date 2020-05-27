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

#include "optimizer/irpass.h"
#include "optimizer/optimizer.h"
#include "ir/visitor.h"
#include "ir/func_graph.h"
#include "ir/func_graph_cloner.h"
#include "operator/ops.h"
#include "utils/symbolic.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimGetParams, {kPrimCellGetAttr, Cell, A}}
// {1,                  , {N                        }}
// -> {prim::kPrimGetParams, Cell}}
class GetParamsShortCut : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    // {prim::kPrimGetParams, Cell}
    if (!IsPrimitiveCNode(node, prim::kPrimGetParams)) {
      return nullptr;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 2) {
      return nullptr;
    }
    auto cell_node = cnode->input(1);
    // {kPrimCellGetAttr, Cell, A}
    MatchCellGetAttr(cell_node);

    if (cell_attr_input_ != nullptr) {
      // {prim::kPrimGetParams, Cell}}
      return node->func_graph()->NewCNode({NewValueNode(prim::kPrimGetParams), cell_attr_input_});
    }
    return nullptr;
  }

  void MatchCellGetAttr(const AnfNodePtr &node) {
    if (!IsPrimitiveCNode(node, prim::kPrimCellGetAttr) && !IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
      return;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return;
    }
    auto cell = cnode->input(1);
    cell_attr_input_ = cell;
    MatchCellGetAttr(cell);
  }

  void Reset() { cell_attr_input_ = nullptr; }

 private:
  AnfNodePtr cell_attr_input_{nullptr};
};

// {prim::kPrimGetParams, {kPrimSetParams, Cell, D}} -> D
class SetGetParams : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    // {prim::kPrimGetParams, Cell}
    if (!IsPrimitiveCNode(node, prim::kPrimGetParams)) {
      return nullptr;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 2) {
      return nullptr;
    }
    auto cell_node = cnode->input(1);
    // {prim::kPrimSetParams, Cell, D}
    if (!IsPrimitiveCNode(cell_node, prim::kPrimSetParams)) {
      return nullptr;
    }
    cnode = cell_node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return nullptr;
    }
    return cnode->input(2);
  }
};

// {prim::kPrimCellGetAttr, ... {kPrimCellGetAttr, Cell, A1}, An}
//                               N
// -> {prim::kPrimCellGetAttr, Cell, (A1, ... , An)}
class MergeCellGetAttr : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    // {kPrimCellGetAttr, Cell, A}
    MatchCellGetAttr(node);

    if (depth_ > 1 && cell_ != nullptr) {
      // {prim::kPrimGetParams, Cell}}
      // ValuePtr attr_tuple = std::make_shared<ValueTuple>(attrs_);
      auto attrs_node = NewValueNode(attrs_);
      auto new_node = node->func_graph()->NewCNode({NewValueNode(prim::kPrimCellGetAttr), cell_, attrs_node});
      new_node->set_abstract(node->abstract());
      return new_node;
    }
    return nullptr;
  }
  void MergeAttr(const ValuePtr &attr) {
    if (attr->isa<ValueTuple>()) {
      auto &tuple = attr->cast<ValueTuplePtr>()->value();
      (void)std::copy(tuple.begin(), tuple.end(), std::back_inserter(attrs_));
    } else if (attr->isa<StringImm>()) {
      attrs_.push_back(attr);
    }
  }
  void MatchCellGetAttr(const AnfNodePtr &node) {
    if (!IsPrimitiveCNode(node, prim::kPrimCellGetAttr)) {
      return;
    }
    depth_ += 1;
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
    if (IsPrimitiveCNode(cell, prim::kPrimTupleGetItem)) {
      cnode = cell->cast<CNodePtr>();
      if (cnode->size() != 3) {
        return;
      }
      auto idx = cnode->input(2);
      if (!idx->isa<ValueNode>()) {
        return;
      }
      attrs_.push_back(idx->cast<ValueNodePtr>()->value());
      cell = cnode->input(1);
      cell_ = cell;
    }
    MatchCellGetAttr(cell);
  }

  void Reset() {
    depth_ = 0;
    cell_ = nullptr;
    attrs_.clear();
  }

 private:
  int depth_{0};
  AnfNodePtr cell_{nullptr};
  std::vector<ValuePtr> attrs_;
};

// {prim::kPrimCellGetAttr, {kPrimSetParams, Cell, D}, A}
// -> {prim::kPrimCellGetAttr, Cell, A}
class CellGetAttrPrimSetParams : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto abs = node->abstract();
    if (abs == nullptr || !(abs->isa<abstract::AbstractRef>() || abs->isa<abstract::AbstractTuple>())) {
      return nullptr;
    }
    if (abs->isa<abstract::AbstractTuple>()) {
      auto abs_0 = abs->cast<abstract::AbstractTuplePtr>()->elements()[0];
      if (!abs_0->isa<abstract::AbstractRef>()) {
        return nullptr;
      }
    }
    // {prim::kPrimCellGetAttr, Cell, A}
    if (!IsPrimitiveCNode(node, prim::kPrimCellGetAttr)) {
      return nullptr;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return nullptr;
    }
    auto cell_node = cnode->input(1);
    auto attr_node = cnode->input(2);
    // {prim::kPrimSetParams, Cell, D}
    if (!IsPrimitiveCNode(cell_node, prim::kPrimSetParams)) {
      return nullptr;
    }
    cnode = cell_node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return nullptr;
    }
    auto origin_cell_node = cnode->input(1);
    auto new_node = node->func_graph()->NewCNode({NewValueNode(prim::kPrimCellGetAttr), origin_cell_node, attr_node});
    new_node->set_abstract(node->abstract());
    return new_node;
  }
};

// {prim::kPrimParamDictMerge, {prim::kPrimParamDictMerge, A, {kPrimMakeParamDict, k1, v2}}, {kPrimMakeParamDict, k2,
// v2}} {1,                                                      , {N                        }}
// -> {kPrimMakeParamDict, {kPrimMakeTuple, k1, k2}, {kPrimMakeTuple, v1, v2}}
class EliminateParamDictMerge : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    Reset();
    // {prim::kPrimParamDictMerge, D1, D2}
    AnfVisitor::Match(prim::kPrimParamDictMerge, {IsCNode, IsCNode})(node);

    if (!fail_ && keys_.size() > 1 && values_.size() > 1) {
      // {kPrimMakeParamDict, {kPrimMakeTuple, k1, k2}, {kPrimMakeTuple, v1, v2}}
      auto graph = node->func_graph();
      return NewCNode({NewValueNode(prim::kPrimMakeParamDict), NewCNode(keys_, graph), NewCNode(values_, graph)},
                      graph);
    }
    return nullptr;
  }
  void Update(const CNodePtr &cnode) {
    if (keys_.size() == 0) {
      keys_.push_back(NewValueNode(prim::kPrimMakeTuple));
      values_.push_back(NewValueNode(prim::kPrimMakeTuple));
    }
    // should check if key is make tuple or a tuple
    keys_.push_back(cnode->input(1));
    values_.push_back(cnode->input(2));
  }
  void Visit(const CNodePtr &cnode) override {
    // {prim::kPrimCellGetAttr, Cell, A}
    if (IsPrimitiveCNode(cnode, prim::kPrimMakeParamDict)) {
      if (cnode->size() != 3) {
        fail_ = true;
        return;
      }
      Update(cnode);
    } else {
      AnfVisitor::Match(prim::kPrimParamDictMerge, {IsCNode, IsCNode})(cnode);
    }
  }

  void Reset() {
    fail_ = false;
    keys_.clear();
    values_.clear();
  }

 private:
  bool fail_{false};
  std::vector<AnfNodePtr> keys_;
  std::vector<AnfNodePtr> values_;
};

// {prim::kPrimParamDictGetItem, {kPrimMakeParamDict, {kPrimMakeTuple, k1, k2}, {kPrimMakeTuple, v1, v2}}, k1}
// {prim::kPrimParamDictGetItem, {kPrimMakeParamDict, k1, v1}, k1}
// -> v1
class ParamDictGetMake : public AnfVisitor {
 public:
  ParamDictGetMake() : prim_fill_(prim::GetPythonOps("fill", "mindspore.ops.functional")->cast<PrimitivePtr>()) {}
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
    auto key_abs = key_node->abstract();
    if (key_abs == nullptr || !key_abs->isa<abstract::AbstractRef>()) {
      return nullptr;
    }
    auto ref_abs = key_abs->cast<abstract::AbstractRefPtr>();
    auto ref_key_abs = ref_abs->ref_key();  // GetValueNode(key_node);
    if (ref_key_abs == nullptr) {
      return nullptr;
    }
    auto ref_key_v = ref_key_abs->BuildValue();
    if (ref_key_v == nullptr) {
      return nullptr;
    }
    ref_key_ = ref_key_v->cast<RefKeyPtr>();
    // {prim::kPrimMakeParamDict, keys, values}
    if (!IsPrimitiveCNode(dict_node, prim::kPrimMakeParamDict)) {
      return nullptr;
    }
    cnode = dict_node->cast<CNodePtr>();
    if (cnode->size() != 3) {
      return nullptr;
    }
    auto keys_node = cnode->input(1);
    auto values_node = cnode->input(2);
    auto keys_abs = keys_node->abstract();
    // for key in value tuple
    if (IsValueNode<ValueTuple>(keys_node)) {
      auto keys = GetValueNode<ValueTuplePtr>(keys_node)->value();
      for (size_t i = 0; i < keys.size(); i++) {
        if (!keys[i]->isa<Ref>()) {
          return nullptr;
        }
        auto value = keys[i]->cast<RefPtr>();
        if (value && ref_key_ && value->tag() == ref_key_->tag()) {
          hit_ = true;
          hit_idx_ = i + 1;
        }
      }
    } else if (keys_abs && keys_abs->isa<abstract::AbstractRef>()) {
      // for {kPrimMakeParamDict, k1, v1}
      if (!IsValueNode<Ref>(keys_node)) {
        can_match_ = false;
      } else {
        auto value = GetValueNode<RefPtr>(keys_node);
        if (value && ref_key_ && value->tag() == ref_key_->tag()) {
          return values_node;
        }
      }
    } else {  // for key in make_tuple
      AnfVisitor::Match(prim::kPrimMakeTuple)(keys_node);
    }
    if (!IsPrimitiveCNode(values_node, prim::kPrimMakeTuple)) {
      return nullptr;
    }
    auto keys_cnode = keys_node->cast<CNodePtr>();
    auto values_cnode = values_node->cast<CNodePtr>();
    if (hit_ && hit_idx_ < values_cnode->size()) {
      return values_cnode->input(hit_idx_);
    }
    // Should be a zerolike xxx.
    if (can_match_) {
      return MakeZerolike(ref_abs, node->func_graph());
    }
    return nullptr;  // NewValueNode(kNone);
  }
  AnfNodePtr MakeZerolike(const abstract::AbstractRefPtr &ref_abs, const FuncGraphPtr &fg) {
    auto source = ref_abs->ref();
    auto shape = source->BuildShape();
    auto type = source->BuildType();
    if (!shape->isa<Shape>() || !type->isa<TensorType>()) {
      return nullptr;
    }
    auto dtype_node = NewValueNode(type->cast<TensorTypePtr>()->element());
    auto shape_node = NewValueNode(shape->cast<ShapePtr>()->shape());
    return NewCNode({NewValueNode(prim_fill_), dtype_node, shape_node, NewValueNode(0)}, fg);
  }
  void Visit(const AnfNodePtr &node) override {
    if (hit_) {
      return;
    }
    AnfNodePtr ref_node = node;
    if (IsPrimitiveCNode(node, prim::kPrimStopGradient)) {
      auto cnode = node->cast<CNodePtr>();
      ref_node = cnode->input(1);
    }
    if (!IsValueNode<Ref>(ref_node)) {
      can_match_ = false;
      return;
    }
    auto value = GetValueNode<RefPtr>(ref_node);
    if (value && ref_key_ && value->tag() == ref_key_->tag()) {
      hit_ = true;
      hit_idx_ = idx_;
    }
    idx_++;
  }
  void Reset() {
    can_match_ = true;
    hit_ = false;
    hit_idx_ = 0;
    idx_ = 1;
    ref_key_ = nullptr;
  }

 private:
  bool can_match_{true};
  bool hit_{false};
  size_t hit_idx_{0};
  size_t idx_{1};
  RefKeyPtr ref_key_{nullptr};
  PrimitivePtr prim_fill_;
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

class CellOpEliminate : public OptimizerCaller {
 public:
  CellOpEliminate()
      : set_get_params_(std::make_shared<SetGetParams>()),
        get_params_short_cut_(std::make_shared<GetParamsShortCut>()),
        cell_get_attr_set_params_(std::make_shared<CellGetAttrPrimSetParams>()),
        merge_cell_get_attr_(std::make_shared<MergeCellGetAttr>()),
        eliminate_param_dict_merge_(std::make_shared<EliminateParamDictMerge>()),
        param_dict_get_make_(std::make_shared<ParamDictGetMake>()),
        eliminate_cell_set_attr_(std::make_shared<EliminateCellSetAttr>()) {
    eliminaters_.emplace_back(eliminate_cell_set_attr_);
    eliminaters_.emplace_back(set_get_params_);
    eliminaters_.emplace_back(get_params_short_cut_);
    eliminaters_.emplace_back(cell_get_attr_set_params_);
    eliminaters_.emplace_back(merge_cell_get_attr_);
    eliminaters_.emplace_back(eliminate_param_dict_merge_);
    eliminaters_.emplace_back(param_dict_get_make_);
  }
  ~CellOpEliminate() = default;

  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
    AnfNodePtr new_node;
    for (auto &eliminater : eliminaters_) {
      new_node = (*eliminater)(optimizer, node);
      if (new_node != nullptr) {
        return new_node;
      }
    }
    return nullptr;
  }

 private:
  OptimizerCallerPtr set_get_params_, get_params_short_cut_, cell_get_attr_set_params_, merge_cell_get_attr_,
    eliminate_param_dict_merge_, param_dict_get_make_, eliminate_cell_set_attr_;
  std::vector<OptimizerCallerPtr> eliminaters_{};
};

}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_OPTIMIZER_IRPASS_CELL_OP_ELIMINATE_H_
