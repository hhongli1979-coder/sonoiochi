/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef UT_CPP_SYMBOL_ENGINE_SYMBOLIC_SHAPE_TEST_UTILS_H_
#define UT_CPP_SYMBOL_ENGINE_SYMBOLIC_SHAPE_TEST_UTILS_H_

#include "symbolic_shape/symbol.h"
#include "include/common/symbol_engine/symbol_engine_impl.h"

#include "common/common_test.h"
#include "backend/graph_optimizer_test_framework.h"

namespace mindspore::symshape {
using test::ConstructGraph;
// private inherit from SymbolEngineImpl, only make some interfaces public.
class SymbolEngineImplTestHelper : public ConstructGraph {
 public:
  SymbolEngineImplTestHelper() : SymbolEngineImpl(this->GetGraph()) {}
  ~SymbolEngineImplTestHelper() = default;
  // "this" object hold a FuncGraph from ConstructGraph, set the symbol engine to FuncGraph will cause loop reference of
  // shared pointer, so it's necessary to reset the symbol engine in TearDown.
  void SetUp() { GetGraph()->set_symbol_engine(symbol_engine_); }
  void TearDown() { GetGraph()->set_symbol_engine(nullptr); }

  ListSymbolPtr BuildSymbolicShape(const CNodePtr &cnode);
  SymbolPtr BuildSymbolicValue(const CNodePtr &cnode);
  using SymbolEngineImpl::SupportInfer;
  BaseShapePtr ConvertSymbolToShape(const AnfNodePtr &node);
  ValuePtr ConvertSymbolToValue(const AnfNodePtr &node);

 private:
  // Use a inner class to make the testsuite can visit the protected functions of SymbolEngineImpl
  class InnerSymbolEngine : public SymbolEngineImpl {
   public:
    friend class SymbolEngineImplTestHelper;
  };
  std::shared_ptr<InnerSymbolEngine> symbol_engine_{nullptr};
};

class TestSymbolEngine : public UT::Common {
 public:
  void SetUp() override {
    helper_ = std::make_shared<SymbolEngineImplTestHelper>();
    helper_->SetUp();
  }
  void TearDown() override {
    helper_->TearDown();
    helper_ = nullptr;
  }

  std::shared_ptr<SymbolEngineImplTestHelper> helper_{nullptr};
};
}  // namespace mindspore::symshape
#endif  // UT_CPP_SYMBOL_ENGINE_SYMBOLIC_SHAPE_TEST_UTILS_H_
