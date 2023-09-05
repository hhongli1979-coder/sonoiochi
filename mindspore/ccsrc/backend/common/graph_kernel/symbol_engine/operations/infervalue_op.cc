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
#include "backend/common/graph_kernel/symbol_engine/operations/infervalue_op.h"

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "utils/check_convert_utils.h"
#include "backend/common/graph_kernel/symbol_engine/operations/infershape_op.h"

namespace mindspore::graphkernel::symbolshape {
namespace ops::infervalue {
SymbolPtr RealValue::DoEval() {
  auto v = input_as_ptr<InputSymbol>(0)->abstract()->BuildValue();
  if (is_init() && v->isa<ValueAny>()) {
    OperationEmitter e;
    auto s = e.Emit(std::make_shared<infershape::RealShape>(input(0)))->as<ShapeSymbol>();
    if (s != nullptr && s->HasData()) {
      if (s->symbols().empty()) {
        // scalar value
        return GenVInt();
      }
      if (s->AllHaveData()) {
        return GenVIntList(LongToSize(s->item(0)));
      }
    }
    return GenVList();
  }
  if (v->isa<ValueSequence>()) {
    return FromShape(GetValue<std::vector<int64_t>>(v), true);
  }
  if (v->isa<tensor::Tensor>()) {
    auto tensor_value = CheckAndConvertUtils::CheckTensorIntValue(v->ToString(), v, "RealValue");
    return FromShape(tensor_value, true);
  }
  if (v->isa<IntegerImm>()) {
    return GenInt(GetValue<int64_t>(v));
  }
  MS_LOG(EXCEPTION) << "Value should be one of {ValueSequence, Tensor, Integer}, but got " << v->ToString();
}
#if 0
SymbolPtr StridedSlice::DoEval() {
  auto &x = input(kIndex0);
  if (!x->has_data()) {
    return GenVList();
  }
  // check begin/end/strides
  for (size_t i = kIndex1; i <= kIndex3; i++) {
    auto &inp = input(i);
    if (!inp->has_data()) {
      return GenVList();
    }
    auto &list = inp->AsList();
    MS_EXCEPTION_IF_CHECK_FAIL(
      list.size() == 1, "StridedSlice only supports 1-D tensor, but got list size: " + std::to_string(list.size()));
    if (!inp->AsList()[0]->has_data()) {
      return GenVList();
    }
  }

  SetNoEval();
  auto &x_list = x->AsList();
  auto begin = input(kIndex1)->ToIntValues()[0];
  auto end = input(kIndex2)->ToIntValues()[0];
  auto strides = input(kIndex3)->ToIntValues()[0];
  if (strides == 0) {
    MS_EXCEPTION(ValueError) << "For StridedSlice, the strides should not be 0";
  }
  if (begin < 0) {
    begin += SizeToLong(x_list.size());
  }
  if (end < 0) {
    end += SizeToLong(x_list.size());
  }
  auto size = end - begin;
  if (size * strides <= 0) {
    return GenList({});
  }
  if (size % strides == 0) {
    size = size / strides;
  } else {
    size = size / strides + 1;
  }
  SymbolPtrList result(size, nullptr);
  for (size_t i = 0; i < result.size(); i++, begin += strides) {
    if (begin >= SizeToLong(x_list.size())) {
      MS_LOG(EXCEPTION) << "The index " << begin << " out of range of x_list: " << x_list.size();
    }
    result[i] = x_list[begin];
  }
  return GenList(result);
}

SymbolPtr BinElemwise::ProcessListAndInt(const SymbolPtrList &x_list, const SymbolPtr &y_int) {
  SymbolPtrList result(x_list.size());
  (void)std::transform(x_list.begin(), x_list.end(), result.begin(),
                       [this, &y_int](const SymbolPtr &x_int) { return scalar_calc_(x_int, y_int); });
  return GenList(result);
}

SymbolPtr BinElemwise::DoEval() {
  auto x = input(kIndex0);
  auto y = input(kIndex1);
  if (!x->has_data() || !y->has_data()) {
    return GenVList();
  }
  SetNoEval();
  if (x->IsInt() && y->IsInt()) {
    return GenList({scalar_calc_(x, y)});
  }
  if (x->IsInt()) {
    // after this, x is a List and y is Int.
    std::swap(x, y);
  }
  auto &xlist = x->AsList();
  if (xlist.empty()) {
    return y;
  }

  if (y->IsList()) {
    auto &ylist = y->AsList();
    if (ylist.empty()) {
      return x;
    }
    if (xlist.size() == ylist.size()) {
      SymbolPtrList result(xlist);
      for (size_t i = 0; i < xlist.size(); i++) {
        result[i] = scalar_calc_(xlist[i], ylist[i]);
      }
      return GenList(result);
    }
    return (xlist.size() < ylist.size()) ? ProcessListAndInt(ylist, xlist[0]) : ProcessListAndInt(xlist, ylist[0]);
  }
  return ProcessListAndInt(xlist, y);
}
#endif
}  // namespace ops::infervalue
}  // namespace mindspore::graphkernel::symbolshape
