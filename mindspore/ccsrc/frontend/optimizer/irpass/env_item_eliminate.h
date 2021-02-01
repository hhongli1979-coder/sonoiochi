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
#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ENV_ITEM_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ENV_ITEM_ELIMINATE_H_
#include <algorithm>
#include <memory>
#include <utility>
#include <vector>
#include <unordered_map>
#include "ir/func_graph.h"
#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/optimizer/optimizer.h"
#include "utils/symbolic.h"

namespace mindspore::opt::irpass {
namespace internal {
// std::vector<std::pair<AnfNodePtr, AnfNodePtr>> GetDataPaths(const AnfNodePtr &node, AnfNodePtr first_tuple_getitem,
//                                                           std::vector<CNodePtr> *path);
// size_t GetInputIndex(const AnfNodePtr &origin_input, const CNodePtr &node);

// class EnvGetitemMoveForwardTransform {
// public:
//  EnvGetitemMoveForwardTransform() : cache_() {}
//  ~EnvGetitemMoveForwardTransform() = default;
//  void operator()(const std::pair<AnfNodePtr, AnfNodePtr> &real_node_pair, const SymbolicKeyInstancePtr &key,
//                  const AnfNodePtr &default_node);
//
// private:
//  std::unordered_map<FuncGraphPtr,
//                     std::unordered_map<std::pair<SymbolicKeyInstancePtr, AnfNodePtr>, FuncGraphPtr, PairHasher>>
//    cache_;
//};

class EnvGetitemTransform {
 public:
  EnvGetitemTransform() : cache_() {}
  ~EnvGetitemTransform() = default;
  FuncGraphPtr operator()(const FuncGraphPtr &fg, const SymbolicKeyInstancePtr &key, const AnfNodePtr &default_node);

 private:
  std::unordered_map<FuncGraphPtr,
                     std::unordered_map<std::pair<SymbolicKeyInstancePtr, AnfNodePtr>, FuncGraphPtr, PairHasher>>
    cache_;
};

class EnvGetitemTransformACrossGraph {
 public:
  EnvGetitemTransformACrossGraph() : cache_() {}
  ~EnvGetitemTransformACrossGraph() = default;

  FuncGraphPtr operator()(const FuncGraphPtr &fg, const SymbolicKeyInstancePtr &key, const AnfNodePtr &default_node);

 private:
  std::unordered_map<FuncGraphPtr,
                     std::unordered_map<std::pair<SymbolicKeyInstancePtr, AnfNodePtr>, FuncGraphPtr, PairHasher>>
    cache_;
};
}  // namespace internal

// {prim::kPrimEnvGetItem, C1, C2, Y} -> Y
class NewEnvGetItem : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
};

// {prim::kPrimEnvGetItem, {prim::kPrimEnvAdd, X, Y}, C, Z} ->
// {prim::GetPythonOps("hyper_add"), {prim::kPrimEnvGetItem, X, C, Z}, {prim::kPrimEnvGetItem, Y, C, Z}}
class AddEnvGetItem : public AnfVisitor {
 public:
  AddEnvGetItem() : PrimHyperAdd_(prim::GetPythonOps("hyper_add")) {}
  ~AddEnvGetItem() override = default;

  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  bool is_match_{false};
  ValuePtr PrimHyperAdd_;
};

// {prim::kPrimEnvGetItem, {prim::kPrimEnvSetItem, X, C1, Y}, C2, Z}
class EnvGetSetItem : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  bool is_match_{false};
};

// {prim::kPrimEnvGetItem, {prim::kPrimEnvSetItem, X, C1, Y}, C2, Z}
class EraseAllEnvSetItem : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  bool is_match_{false};
};

class EnvGetItemEliminater : public OptimizerCaller {
 public:
  EnvGetItemEliminater()
      : new_env_get_item_(std::make_shared<NewEnvGetItem>()),
        add_env_get_item_(std::make_shared<AddEnvGetItem>()),
        env_get_set_item_(std::make_shared<EnvGetSetItem>()) {
    eliminaters_.emplace_back(new_env_get_item_);
    eliminaters_.emplace_back(add_env_get_item_);
    eliminaters_.emplace_back(env_get_set_item_);
  }
  ~EnvGetItemEliminater() = default;

  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override;

 private:
  OptimizerCallerPtr new_env_get_item_, add_env_get_item_, env_get_set_item_;
  std::vector<OptimizerCallerPtr> eliminaters_{};
};

// {prim::kPrimEnvGetItem, {Graph,Xs}, C, Y}
// {prim::kPrimEnvGetItem, {Switch,Xs}, C, Y}
// {prim::kPrimEnvGetItem, {prim::kPrimTupleGetItem, Xs}, C, Y}
class EnvGetItemMoveForward : public AnfVisitor {
 public:
  EnvGetItemMoveForward() = default;
  ~EnvGetItemMoveForward() override = default;
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  //  static int64_t MoveForward(const std::pair<AnfNodePtr, AnfNodePtr> &real_node_pair, const SymbolicKeyInstancePtr
  //  &key,
  //                             const AnfNodePtr &default_node);
  bool is_match_{false};
  //  std::unordered_map<AnfNodePtr, int64_t> tuple_getitem_cache_;
};

class IncorporateEnvGetEnvSet : public AnfVisitor {
 public:
  IncorporateEnvGetEnvSet() = default;
  ~IncorporateEnvGetEnvSet() override = default;
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  bool is_match_{false};
};

// {prim::kPrimEnvGetItem, {G, Xs}, C, Y}
class IncorporateEnvGetitem : public AnfVisitor {
 public:
  explicit IncorporateEnvGetitem(bool bypass_recursive = false)
      : env_get_item_transform_(), bypass_recursive_(bypass_recursive) {}
  ~IncorporateEnvGetitem() override = default;

  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  bool is_match_{false};
  internal::EnvGetitemTransform env_get_item_transform_;
  bool bypass_recursive_;
};

// {prim::kPrimEnvGetItem, {{prim::kPrimSwitch, X, G1, G2}, Xs}, C, Y}
class IncorporateEnvGetitemSwitch : public AnfVisitor {
 public:
  IncorporateEnvGetitemSwitch() : env_get_item_transform_() {}
  ~IncorporateEnvGetitemSwitch() override = default;

  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  bool is_match_{false};
  internal::EnvGetitemTransform env_get_item_transform_;
};

// {prim::kPrimEnvGetItem, {{{prim::kPrimSwitchLayer, X, {prim::kPrimMakeTuple, G1, G2...}}, Xs}, Ys}, C, Y}
class IncorporateEnvGetitemSwitchLayer : public AnfVisitor {
 public:
  IncorporateEnvGetitemSwitchLayer() : env_get_item_transform_() {}
  ~IncorporateEnvGetitemSwitchLayer() override = default;

  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &) override { is_match_ = true; }

 private:
  bool is_match_{false};
  internal::EnvGetitemTransformACrossGraph env_get_item_transform_;
};
}  // namespace mindspore::opt::irpass
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ENV_ITEM_ELIMINATE_H_
