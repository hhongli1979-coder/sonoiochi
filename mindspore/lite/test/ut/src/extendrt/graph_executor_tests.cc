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

// change private to public for calling private functions
#define private public
#include "extendrt/execution_plan.h"
#include "extendrt/graph_executor/factory.h"
#include "extendrt/graph_executor/default_executor.h"
#include "extendrt/graph_executor/mindrt_graph_executor.h"
#include "src/executor/sub_graph_kernel.h"
#define private private

#define TENSOR_SIZE 4

namespace mindspore {
class ExtendGraphExecutorTest : public mindspore::CommonTest {
 public:
  ExtendGraphExecutorTest() = default;
};

TEST_F(ExtendGraphExecutorTest, executorFactoryTest1) {
  auto execution_plan = std::make_shared<ExecutionPlan>();
  auto executor = GraphExecutorRegistry::GetInstance().GetExecutor(kDefaultExecutor, "DefaultExecutor", execution_plan);
  ASSERT_TRUE(executor != nullptr);

  // check executor is instance of DefaultExecutor
  auto impl_executor = std::dynamic_pointer_cast<DefaultExecutor>(executor);
  ASSERT_TRUE(impl_executor != nullptr);
}

TEST_F(ExtendGraphExecutorTest, executorFactoryTest2) {
  auto execution_plan = std::make_shared<ExecutionPlan>();
  auto executor = GraphExecutorRegistry::GetInstance().GetExecutor(kMindRTExecutor, "MindRTExecutor", execution_plan);
  ASSERT_TRUE(executor != nullptr);

  // check executor is instance of MindRTGraphExecutor
  auto impl_executor = std::dynamic_pointer_cast<MindRTGraphExecutor>(executor);
  ASSERT_TRUE(impl_executor != nullptr);
}

TEST_F(ExtendGraphExecutorTest, singleOpDefaultExecutorTest) {
  auto execution_plan = std::make_shared<ExecutionPlan>();
  auto input1 = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  auto *data1 = static_cast<int32_t *>(input1->data());
  for (int i = 0; i < TENSOR_SIZE; ++i) {
    data1[i] = 4;
  }
  auto input2 = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  auto data2 = static_cast<int32_t *>(input2->data());
  for (int i = 0; i < TENSOR_SIZE; ++i) {
    data2[i] = 2;
  }
  std::vector<infer::abstract::Tensor *> inputs = {input1, input2};
  auto output = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  std::vector<infer::abstract::Tensor *> outputs = {output};
  auto op = std::makeshred<TestAddKernel>();
  op->set_inputs(inputs);
  op->set_outputs(outputs);
  auto kernel = std::make_shared<infer::abstract::Kernel>(op);
  auto sub_graph =
    std::make_shared<CpuSubGraph>({kernel}, {kernel}, {kernel}, std::make_shared<kernel::MSKernel>().get());
  execution_plan->AddKernel(sub_graph);
  execution_plan->SetInputs(inputs);
  execution_plan->SetOutputs(outputs);

  auto executor = GraphExecutorRegistry::GetInstance().GetExecutor(kDefaultExecutor, "DefaultExecutor", execution_plan);
  ASSERT_TRUE(executor != nullptr);

  auto ret = executor->Prepare();
  ASSERT_EQ(ret == kSuccess);

  auto ret = executor->Execute();
  ASSERT_EQ(ret == kSuccess);

  /* checkout output */
  auto *out_data = static_cast<int32_t *>(output->data());
  ASSERT_EQ(out_data[0], 6);
  ASSERT_EQ(out_data[1], 6);
  ASSERT_EQ(out_data[2], 6);
  ASSERT_EQ(out_data[3], 6);
}

TEST_F(ExtendGraphExecutorTest, twoSubGraphKernelMindRTExecutorTest) {
  // MindRT is used for multi sub graphs for parallelization speedup
  auto execution_plan = std::make_shared<ExecutionPlan>();
  // sub graph 1
  auto input1 = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  auto *data1 = static_cast<int32_t *>(input1->data());
  for (int i = 0; i < TENSOR_SIZE; ++i) {
    data1[i] = 1;
  }
  auto input2 = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  auto data2 = static_cast<int32_t *>(input2->data());
  for (int i = 0; i < TENSOR_SIZE; ++i) {
    data2[i] = 2;
  }
  std::vector<infer::abstract::Tensor *> inputs1 = {input1, input2};
  auto output1 = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  std::vector<infer::abstract::Tensor *> outputs1 = {output1};
  auto op1 = std::makeshred<TestAddKernel>();
  op1->set_inputs(inputs1);
  op1->set_outputs(output1);
  auto kernel1 = std::make_shared<infer::abstract::Kernel>(op1);
  auto sub_graph1 =
    std::make_shared<CpuSubGraph>({kernel1}, {kernel1}, {kernel1}, std::make_shared<kernel::MSKernel>().get());
  execution_plan->AddKernel(sub_graph1);

  // sub graph 2
  auto input3 = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  auto *data3 = static_cast<int32_t *>(input3->data());
  for (int i = 0; i < TENSOR_SIZE; ++i) {
    data3[i] = 4;
  }
  std::vector<infer::abstract::Tensor *> inputs2 = {input2, input3};
  auto output2 = new infer::abstract::Tensor(kNumberTypeUInt32, {TENSOR_SIZE});
  std::vector<infer::abstract::Tensor *> outputs2 = {output2};
  auto op2 = std::makeshred<TestMulKernel>();
  op2->set_inputs(inputs2);
  op2->set_outputs(outputs2);
  auto kernel2 = std::make_shared<infer::abstract::Kernel>(op2);
  auto sub_graph2 =
    std::make_shared<CpuSubGraph>({kernel2}, {kernel2}, {kernel2}, std::make_shared<kernel::MSKernel>().get());
  execution_plan->AddKernel(sub_graph2);
  execution_plan->SetInputs({input1, input2, input3});
  execution_plan->SetOutputs({output1, output2});

  auto executor = GraphExecutorRegistry::GetInstance().GetExecutor(kMindRTExecutor, "MindRTExecutor", execution_plan);
  ASSERT_TRUE(executor != nullptr);

  auto ret = executor->Prepare();
  ASSERT_EQ(ret == kSuccess);

  auto ret = executor->Execute();
  ASSERT_EQ(ret == kSuccess);

  /* checkout output */
  auto *out_data1 = static_cast<int32_t *>(output1->data());
  ASSERT_EQ(out_data1[0], 3);
  ASSERT_EQ(out_data1[1], 3);
  ASSERT_EQ(out_data1[2], 3);
  ASSERT_EQ(out_data1[3], 3);

  auto *out_data1 = static_cast<int32_t *>(output2->data());
  ASSERT_EQ(out_data1[0], 8);
  ASSERT_EQ(out_data1[1], 8);
  ASSERT_EQ(out_data1[2], 8);
  ASSERT_EQ(out_data1[3], 8);
}
}  // namespace mindspore
