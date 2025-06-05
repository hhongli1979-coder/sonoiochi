/**
 * Copyright 2023-2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ITEM_DICT_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ITEM_DICT_ELIMINATE_H_

#include <vector>

#include "base/base.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace irpass {
// (a, b, c, ...)['a'] => a
// {prim::kPrimDictGetItem, {prim::kPrimMakeDict, Xs}, C}
class DictGetitemEliminator : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const CNodePtr &cnode) override;
  void Visit(const ValueNodePtr &vnode) override;
  void Reset();

 private:
  size_t id_{0};
  AnfNodePtr keys_tuple_{nullptr};
  AnfNodePtr values_tuple_{nullptr};
};

// (a, b, c, ...)['a'] => a
// {prim::kPrimDictGetItem, C1, C}
class DictGetitemConstEliminator : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const ValueNodePtr &vnode) override;
  void Visit(const CNodePtr &cnode) override;
  void Reset();

 private:
  ValuePtr real_value_{nullptr};
  ValueDictionaryPtr dict_{nullptr};
};

// (a, b, c, ...)['a'] = z => (z, b, c, ...)
// {prim::kPrimDictSetItem, {prim::kPrimMakeDict, a, b, c, ...}, 'a', z} => {prim::kPrimMakeDict, z, b, c, ...}
// {prim::kPrimDictSetItem, (a, b, c, ...), 'a', z} => {prim::kPrimMakeDict, z, b, c, ...}
class DictSetitemEliminator : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override;
  void Visit(const AnfNodePtr &node) override;
  void Visit(const CNodePtr &cnode) override;
  void Visit(const ValueNodePtr &vnode) override;
  void Reset();

 private:
  bool is_match_{false};
  AnfNodePtr keys_tuple_{nullptr};
  AnfNodePtr values_tuple_{nullptr};
  ValueDictionaryPtr dict_value_{nullptr};
  ValueNodePtr key_{nullptr};
  AnfNodePtr z_{nullptr};

  void GetNewMakeDictInputs(std::vector<AnfNodePtr> *key_tuple_inputs, std::vector<AnfNodePtr> *value_tuple_inputs);
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_ITEM_DICT_ELIMINATE_H_
