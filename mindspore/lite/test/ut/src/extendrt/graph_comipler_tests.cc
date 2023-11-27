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
#include "common/common_test.h"
#include "include/api/model.h"
#include "include/api/status.h"
#include "include/api/types.h"

// change private to public for calling private functions
#define private public
#include "mindspore/core/load_mindir/load_model.h"
#include "extendrt/graph_compiler/factory.h"
#include "extendrt/graph_compiler/default_graph_compiler.h"
#define private private

namespace mindspore {
class ExtendGraphCompiler : public mindspore::CommonTest {
 public:
  ExtendGraphCompiler() = default;
};

TEST_F(ExtendGraphExecutorTest, compilerFactoryTest) {
  auto context = std::make_shared<mindspore::Context>();
  context->MutableDeviceInfo().push_back(std::make_shared<mindspore::CPUDeviceInfo>());
  auto compiler = GraphCompilerRegistry::GetInstance().GetCompiler(kDefaultCompiler, context);
  ASSERT_TRUE(compiler != nullptr);

  // check executor is instance of MindRTGraphExecutor
  auto impl_executor = std::dynamic_pointer_cast<lite::DefaultGraphCompiler>(compiler);
  ASSERT_TRUE(impl_executor != nullptr);
}

TEST_F(ExtendGraphCompiler, reluDefaultCompileTest) {
  auto context = std::make_shared<mindspore::Context>();
  context->MutableDeviceInfo().push_back(std::make_shared<mindspore::CPUDeviceInfo>());
  MindIRLoader mindir_loader(true, nullptr, 0, kDecModeAesGcm, false);
  auto func_graph = mindir_loader.LoadMindIR("./relu.mindir");
  ASSERT_TRUE(func_graph != nullptr);

  auto compiler = GraphCompilerRegistry::GetInstance().GetCompiler(kDefaultCompiler, context);
  ASSERT_TRUE(compiler != nullptr);

  auto execution_plan = compiler->Compile(func_graph);
  ASSERT_TRUE(execution_plan != nullptr)

  // checkout result: relu should have one kernel
  auto kernels = execution_plan->GetKernels();
  ASSERT_EQ(kernels.size(), 1);
}
}  // namespace mindspore
