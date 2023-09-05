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
#ifdef LOCALTEST
#undef LOCALTEST
#define LOCALTEST
#endif

#ifdef LOCALTEST
#include "symbol.h"
#else
#include "backend/common/graph_kernel/symbol_engine/symbol.h"
#include "backend/common/graph_kernel/symbol_engine/utils.h"
#endif

namespace mindspore::graphkernel::symbolshape {
void ScalarSymbol::Update(const SymbolPtr &s) {
  if (s.get() == this) {
    return;
  }
  if (is_const_) {
    MS_LOG(EXCEPTION) << "Const symbol '" << ToString() << "' cannot be updated, other: " << s->ToString();
    return;
  }
  ScalarSymbol *other = s->as<ScalarSymbol>();
  if (other == nullptr && other->tid() != tid()) {
    MS_LOG(EXCEPTION) << "Symbol " << s->ToString() << " is not a " << type_name();
    return;
  }
  if (other->has_data_) {
    SetValueByScalar(other);
    has_data_ = true;
  }
}

bool ListSymbol::operator==(const Symbol &s) const {
  if (this == &s) {
    return true;
  }
  auto *list = s.as<ListSymbol>();
  if (size() != list->size()) {
    return false;
  }
  for (size_t i = 0; i < symbols_.size(); i++) {
    if (!symbols_[i]->EqualsTo(list->symbols_[i])) {
      return false;
    }
  }
  return true;
}

void ListSymbol::Update(const SymbolPtr &s) {
  if (s.get() == this) {
    return;
  }
  ListSymbol *other = s->as<ListSymbol>();
  if (other == nullptr) {
    MS_LOG(EXCEPTION) << "Symbol " << s->ToString() << " is not a ListSymbol";
  }
  has_data_ = true;
  if (is_dyn_len_) {
    symbols_ = other->symbols_;
  } else {
    if (size() != other->size()) {
      MS_LOG(EXCEPTION) << "Symbol " << ToString() << " size does not equals to the other symbol " << other->ToString()
                        << " size. " << size() << " vs " << other->size();
    }
    for (size_t i = 0; i < symbols_.size(); i++) {
      if (symbols_[i]->CanUpdate()) {
        symbols_[i]->Update(other->symbols_[i]);
      }
    }
  }
}

void ListSymbol::SetList(SymbolPtrList &&slist) {
  if (is_dyn_len_) {
    symbols_ = slist;
  } else {
    MS_LOG(EXCEPTION) << "The SetList cannot be used for static rank symbol: " << ToString();
  }
}

ShapeSymbol::SPtr ShapeSymbol::FromShape(const ShapeVector &shape, bool real_value, const OpPtr &op) {
  if (!real_value && IsDynamicRank(shape)) {
    return ShapeSymbol::Make(op);
  }
  SymbolPtrList result(shape.size());
  (void)std::transform(shape.begin(), shape.end(), result.begin(), [real_value, op](int64_t s) {
    if (!real_value && s == abstract::Shape::kShapeDimAny) {
      return IntSymbol::Make(op);
    } else {
      return IntSymbol::Make(s, op);
    }
  });
  return ShapeSymbol::Make(std::move(result), op);
}

std::string SymbolListToStr(const SymbolPtrList &slist, const std::string &pre, const std::string &post, bool expr) {
  std::ostringstream oss;
  oss << pre;
  bool first = true;
  for (auto &s : slist) {
    if (first) {
      first = false;
    } else {
      oss << ", ";
    }
    oss << (expr ? s->ToExpr() : s->ToString());
  }
  oss << post;
  return oss.str();
}
}  // namespace mindspore::graphkernel::symbolshape

#ifdef LOCALTEST
namespace mindspore::graphkernel::symbolshape {
void Run() {
  auto s1 = IntSymbol::Make(10LL)->as_sptr<Symbol>();
  auto s2 = BoolSymbol::Make(true)->as_sptr<Symbol>();
  auto s3 = FloatSymbol::Make(10.01)->as_sptr<Symbol>();
  MS_LOG(INFO) << s1->ToString();
  // MS_LOG(error) << std::make_shared<ScalarSymbol<bool>>(true)->ToString();
  // MS_LOG(error) << std::make_shared<ScalarSymbol<bool>>(false)->ToString();
  // MS_LOG(error) << std::make_shared<ScalarSymbol<double>>(20.23)->ToString();
  auto s4 = IntSymbol::Make()->as_sptr<Symbol>();
  // s2->SetValue(30);
  // MS_LOG(ERROR) << s2->ToString();
  // auto slist = SymbolPtrList{s1, s2, s3, s4};

  s1->Update(s2);

  auto l1 = ListSymbol::Make({s2, s3, s4});
  MS_LOG(INFO) << "l1: " << l1->ToString();
  auto l2 = ListSymbol::Make();
  l2->Update(l1);
  MS_LOG(INFO) << "l2: " << l2->ToString();
  l2->Update(ListSymbol::Make({s2, s3, s1}));
  MS_LOG(INFO) << "l1: " << l1->ToString();
  MS_LOG(INFO) << "l2: " << l2->ToString();

  // MS_LOG(ERROR) << "s4: " << s4->ToString();
  // s4->Update(s2);
  // MS_LOG(ERROR) << "s4: " << s4->ToString();
  // s4->Update(s3);
  // MS_LOG(ERROR) << "s4: " << s4->ToString();
  // auto s5 = std::make_shared<DynamicSymbol>()->cast<SymbolPtr>();
  // MS_LOG(ERROR) << "l1  " << l1->ToString();
  // MS_LOG(ERROR) << "s5  " << s5->ToString();
  // s5->Update(s1);
  // MS_LOG(ERROR) << s5->ToString();
  // s5->Update(l1);
  // MS_LOG(ERROR) << s5->ToString();
  // s4->Update(s1);
  // MS_LOG(ERROR) << s5->ToString();
  // s5->Update(l2);
  // MS_LOG(ERROR) << s5->ToString();
  // s4->Update(s3);
  // MS_LOG(ERROR) << std::make_shared<ListSymbol>({s2, s2}, nullptr)->ToString();
  // MS_LOG(ERROR) << std::make_shared<ListSymbol>(nullptr)->ToString();
}
}  // namespace mindspore::graphkernel::symbolshape
int main() {
  mindspore::graphkernel::symbolshape::Run();
  std::cout << "\n\n" << std::endl;
  return 0;
}
#endif
