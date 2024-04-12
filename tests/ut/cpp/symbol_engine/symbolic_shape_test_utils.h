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
#include "utils/ms_context.h"
#include "common/py_func_graph_fetcher.h"
#include "pipeline/jit/ps/parse/data_converter.h"

namespace mindspore::symshape {
class SymbolEngineImplTestHelper {
 public:
  void InitSymbolEngine(const FuncGraphPtr &fg) {
    symbol_engine_ = std::make_shared<InnerSymbolEngine>(fg);
    fg->set_symbol_engine(symbol_engine_);
  }
  void BuildSymbolEngine(const FuncGraphPtr &fg) {
    if (fg->symbol_engine() != nullptr) {
      CleanSymbols(fg);
    }
    symbol_engine_ = std::make_shared<InnerSymbolEngine>(fg);
    fg->set_symbol_engine(symbol_engine_);
    symbol_engine_->PreBuild();
    symbol_engine_->BuildImpl();
  }

  ListSymbolPtr BuildSymbolicShape(const CNodePtr &cnode);
  SymbolPtr BuildSymbolicValue(const CNodePtr &cnode);
  bool SupportInfer() { return symbol_engine_->SupportInfer(); }

  BaseShapePtr ConvertSymbolToShape(const AnfNodePtr &node);
  ValuePtr ConvertSymbolToValue(const AnfNodePtr &node);

 private:
  // Use a inner class to make the testsuite can visit the protected functions of SymbolEngineImpl
  class InnerSymbolEngine : public SymbolEngineImpl {
   public:
    friend class SymbolEngineImplTestHelper;
    using SymbolEngineImpl::SymbolEngineImpl;
  };
  std::shared_ptr<InnerSymbolEngine> symbol_engine_{nullptr};
};

class TestSymbolEngine : public UT::Common {
 public:
  void SetUp() override { helper_ = std::make_shared<SymbolEngineImplTestHelper>(); }
  void TearDown() override { helper_ = nullptr; }

  std::shared_ptr<SymbolEngineImplTestHelper> helper_{nullptr};
};

class TestSymbolOps : public TestSymbolEngine {
 public:
  TestSymbolOps() : getPyFun("gtest_input.symbol_engine.test_ops", true) {}
  void SetUp() override {
    TestSymbolEngine::SetUp();
    UT::InitPythonPath();
    parse::data_converter::ClearObjectCache();
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, kGraphMode);
  }
  void TearDown() override { TestSymbolEngine::TearDown(); }

  UT::PyFuncGraphFetcher getPyFun;
};
}  // namespace mindspore::symshape
#endif  // UT_CPP_SYMBOL_ENGINE_SYMBOLIC_SHAPE_TEST_UTILS_H_
