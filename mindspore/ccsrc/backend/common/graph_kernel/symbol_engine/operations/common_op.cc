/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "backend/common/graph_kernel/symbol_engine/operations/common_op.h"

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "utils/shape_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/hash_set.h"

namespace mindspore::graphkernel::symbolshape {
namespace ops {
SymbolPtr ScalarAdd::DoEval() {
  // only on Init
  auto lhs = input_as_ptr<IntSymbol>(0);
  auto rhs = input_as_ptr<IntSymbol>(1);
  if (lhs->HasData() && rhs->HasData()) {
    return GenInt(lhs->value() + rhs->value());
  }
  if (lhs->HasData() && lhs->value() == 0) {
    SetNoEval();
    return input(1);
  }
  if (rhs->HasData() && rhs->value() == 0) {
    SetNoEval();
    return input(0);
  }
  return GenVInt();
}

SymbolPtr ScalarSub::DoEval() {
  // only on Init
  auto lhs = input_as_ptr<IntSymbol>(0);
  auto rhs = input_as_ptr<IntSymbol>(1);
  if (lhs->HasData() && rhs->HasData()) {
    return GenInt(lhs->value() - rhs->value());
  }
  if (lhs->HasData() && lhs->value() == 0) {
    SetNoEval();
    return input(1);
  }
  if (rhs->HasData() && rhs->value() == 0) {
    SetNoEval();
    return input(0);
  }
  return GenVInt();
}

SymbolPtr ScalarMul::DoEval() {
  // only on Init
  auto lhs = input_as_ptr<IntSymbol>(0);
  auto rhs = input_as_ptr<IntSymbol>(1);
  if (lhs->HasData() && rhs->HasData()) {
    return GenInt(lhs->value() * rhs->value());
  }
  if ((lhs->HasData() && lhs->value() == 0) || (rhs->HasData() && rhs->value() == 0)) {
    return GenInt(0);
  }
  if (lhs->HasData() && lhs->value() == 1) {
    SetNoEval();
    return input(1);
  }
  if (rhs->HasData() && rhs->value() == 1) {
    SetNoEval();
    return input(0);
  }
  return GenVInt();
}

SymbolPtr ScalarDiv::DoEval() {
  // only on Init
  auto lhs = input_as_ptr<IntSymbol>(0);
  auto rhs = input_as_ptr<IntSymbol>(1);
  if (lhs->HasData() && rhs->HasData()) {
    return GenInt(lhs->value() / rhs->value());
  }
  if (lhs->HasData() && lhs->value() == 0) {
    return GenInt(0);
  }
  if (rhs->HasData() && rhs->value() == 1) {
    SetNoEval();
    return input(0);
  }
  return GenVInt();
}

SymbolPtr ScalarMax::DoEval() {
  // only on Init
  auto lhs = input_as_ptr<IntSymbol>(0);
  auto rhs = input_as_ptr<IntSymbol>(1);
  if (lhs->HasData() && rhs->HasData()) {
    return GenInt(std::max(lhs->value(), rhs->value()));
  }
  if (*lhs == *rhs) {
    SetNoEval();
    return input(0);
  }
  return GenVInt();
}

SymbolPtr ScalarMin::DoEval() {
  // only on Init
  auto lhs = input_as_ptr<IntSymbol>(0);
  auto rhs = input_as_ptr<IntSymbol>(1);
  if (lhs->HasData() && rhs->HasData()) {
    return GenInt(std::min(lhs->value(), rhs->value()));
  }
  if (*lhs == *rhs) {
    SetNoEval();
    return input(0);
  }
  return GenVInt();
}

void Product::DoEvalOnInit() {
  auto data = input(0)->as_sptr<ShapeSymbol>();
  MS_EXCEPTION_IF_NULL(data);
  if (!data->AllHaveData()) {
    output_ = GenVInt();
  }
  auto shape = ToShape(data);
  output_ = GenInt(std::accumulate(shape.cbegin(), shape.cend(), 1LL, std::multiplies<int64_t>()));
}

void Product::DoEvalOnRun() {
  auto data = input(0)->as_sptr<ShapeSymbol>();
  MS_EXCEPTION_IF_NULL(data);
  auto shape = ToShape(data);
  auto v = std::accumulate(shape.cbegin(), shape.cend(), 1LL, std::multiplies<int64_t>());
  output_as_ptr<IntSymbol>()->SetValue(v);
}

SymbolPtr Find::DoEval() {
  auto inp = input_as_ptr<ListSymbol>(0);
  auto value = input(1);
  if (!inp->HasData()) {
    return GenVInt();
  }
  auto &list = inp->symbols();
  for (size_t i = 0; i < list.size(); i++) {
    if (list[i]->EqualsTo(value)) {
      return GenInt(SizeToLong(i));
    }
  }
  return GenVInt();
}

SymbolPtr SetValue::DoEval() {
  auto inp = input_as_ptr<ListSymbol>(kIndex0);
  auto index = input_as_ptr<IntSymbol>(kIndex1);
  if (!inp->HasData()) {
    return GenVList();
  }
  if (!index->HasData()) {
    return GenVIntList(inp->size());
  }
  // on Init, if 'input' is static rank and 'index' is const value, unnecessary to evaluate on Run.
  SetNoEval();
  auto list = inp->symbols();
  auto idx = index->value();
  if (LongToSize(idx) >= list.size()) {
    MS_LOG(EXCEPTION) << "Index " << idx << " is out of range of list " << inp->ToString();
  }
  list[idx] = input(kIndex2);
  if (is_init() || !output_as_ptr<ListSymbol>()->is_dyn_len()) {
    return GenList(std::move(list));
  }
  // OnEval and output is dynamic rank
  output_as_ptr<ListSymbol>()->SetList(std::move(list));
  return output_;
}

SymbolPtr ListAppend::DoEval() {
  auto a = input(kIndex0)->as<ListSymbol>();
  MS_EXCEPTION_IF_NULL(a);
  auto b = input(kIndex1);
  auto b_list = b->as<ListSymbol>();
  if (!a->HasData() || (b_list != nullptr && !b_list->HasData())) {
    return GenVList();
  }
  SetNoEval();
  SymbolPtrList result;
  result.reserve(a->size() + (b_list != nullptr ? b_list->size() : 1));
  (void)result.insert(result.end(), a->symbols().begin(), a->symbols().end());
  if (b_list != nullptr) {
    (void)result.insert(result.end(), b_list->symbols().begin(), b_list->symbols().end());
  } else {
    (void)result.emplace_back(b);
  }
  if (is_init() || !output_as_ptr<ListSymbol>()->is_dyn_len()) {
    return GenList(std::move(result));
  }
  // OnEval and output is dynamic rank
  output_as_ptr<ListSymbol>()->SetList(std::move(result));
  return output_;
}
}  // namespace ops
}  // namespace mindspore::graphkernel::symbolshape
