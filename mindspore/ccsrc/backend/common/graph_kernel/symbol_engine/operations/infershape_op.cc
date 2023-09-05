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
#include "backend/common/graph_kernel/symbol_engine/operations/infershape_op.h"

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "utils/shape_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/hash_set.h"
#include "backend/common/graph_kernel/symbol_engine/operations/common_op.h"

namespace mindspore::graphkernel::symbolshape {
namespace ops::infershape {
SymbolPtr RealShape::DoEval() {
  auto base_shape_ptr = input_as_ptr<InputSymbol>(0)->abstract()->BuildShape();
  // todo, support tuple shape
  auto shape_ptr = base_shape_ptr->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape_ptr);
  return FromShape(shape_ptr->shape());
}

SymbolPtr BinElemwise::DoEval() {
  auto lhs = input_as_ptr<ShapeSymbol>(0);
  auto rhs = input_as_ptr<ShapeSymbol>(1);
  if (!lhs->HasData() || !rhs->HasData()) {
    return GenVList();
  }
  // the following ScalarMax is added to global ops list.
  SetNoEval();
  SymbolPtrList result(std::max(lhs->size(), rhs->size()));
  int i = static_cast<int>(result.size()) - 1;
  auto a = lhs->symbols().rbegin();
  auto b = rhs->symbols().rbegin();
  for (; i >= 0; i--) {
    if (b == rhs->symbols().rend()) {
      result[i] = *a;
    } else if (a == lhs->symbols().rend()) {
      result[i] = *b;
    } else {
      // broadcast rules. assume the input shape is valid.
      // rule 1: s1 & s2 -> s3=max(s1, s2)
      // rule 2: s1 & 1  -> s1
      // rule 3: s1 & n  -> n  (n != 1)
      if (!(*a)->HasData() && !(*b)->HasData()) {
        result[i] = emitter_->Emit(std::make_shared<ScalarMax>(*a, *b));
      } else if ((*a)->HasData() && lhs->item(a - lhs->symbols().rbegin()) == 1) {
        result[i] = *b;
      } else if ((*b)->HasData() && lhs->item(b - rhs->symbols().rbegin()) != 1) {
        result[i] = *b;
      } else {
        result[i] = *a;
      }
      if (a != lhs->symbols().rend()) {
        ++a;
      }
      if (b != rhs->symbols().rend()) {
        ++b;
      }
    }
    return GenList(std::move(result));
  }
}

bool Reduce::GetAxisSet(const SymbolPtr &axis, int64_t rank, bool skip_mode, HashSet<int64_t> *axis_set) const {
  auto axis_list = axis->as<ShapeSymbol>();
  if (axis_list != nullptr) {
    if (axis_list->symbols().empty()) {
      if (skip_mode) {
        return false;
      } else {
        for (int64_t i = 0; i < rank; i++) {
          (void)axis_set->insert(i);
        }
      }
    } else {
      for (size_t i = 0; i < axis_list->size(); i++) {
        (void)axis_set->insert(axis_list->item(i));
      }
    }
  } else {
    auto axis_int = axis->as<IntSymbol>();
    MS_EXCEPTION_IF_NULL(axis_int);
    (void)axis_set->insert(axis_int->value());
  }
  return true;
}

SymbolPtr Reduce::DoEval() {
  auto data = input_as_ptr<ListSymbol>(kIndex0);
  auto axis = input(kIndex1);
  bool keep_dims = input_as_ptr<BoolSymbol>(kIndex2)->value();
  bool skip_mode = input_as_ptr<BoolSymbol>(kIndex3)->value();
  if (!data->HasData() || !axis->HasData()) {
    // for empty axis
    auto axis_list = axis->as<ListSymbol>();
    if (axis_list != nullptr && axis_list->HasData() && axis_list->size() == 0) {
      if (skip_mode) {
        SetNoEval();
        return input(kIndex0);
      }
      // if not keepdims, and the axis is a reduce-all case, then output shape is empty.
      if (!keep_dims) {
        return GenList({});
      }
    }
    return GenVList();
  }
  SetNoEval();
  HashSet<int64_t> axis_set;
  auto &inp = data->symbols();
  auto rank = SizeToLong(inp.size());
  if (!GetAxisSet(axis, rank, skip_mode, &axis_set)) {
    return input(kIndex0);
  }
  SymbolPtrList out_shape;
  out_shape.reserve(inp.size());
  for (int64_t i = 0; i < rank; i++) {
    if (axis_set.count(i) != 0 || axis_set.count(i - rank) != 0) {
      if (keep_dims) {
        (void)out_shape.emplace_back(GenInt(1));
      }
    } else {
      (void)out_shape.emplace_back(inp[i]);
    }
  }
  return GenList(out_shape);
}
}  // namespace ops::infershape
}  // namespace mindspore::graphkernel::symbolshape
