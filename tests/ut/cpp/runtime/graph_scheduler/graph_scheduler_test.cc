/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "tests/ut/cpp/common/device_common_test.h"

#include "mindspore/core/ops/comparison_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/ccsrc/plugin/device/ascend/hal/hardware/ge_kernel_executor.h"

namespace mindspore {
namespace runtime {
using namespace test;
class GraphSchedulerTest : public UT::Common {
 public:
  GraphSchedulerTest() {}
};

namespace {
FuncGraphPtr BuildFuncGraph() {
  std::vector<int64_t> shp{2, 2};
  auto func_graph = std::make_shared<FuncGraph>();
  auto abstract_x = std::make_shared<abstract::AbstractTensor>(kFloat32, shp);
  auto parameter_x = func_graph->add_parameter();
  parameter_x->set_abstract(abstract_x);

  auto abstract_y = std::make_shared<abstract::AbstractTensor>(kFloat32, shp);
  auto parameter_y = func_graph->add_parameter();
  parameter_y->set_abstract(abstract_y);
  return func_graph;
}

FuncGraphPtr BuildGraphs() {
  auto root_func_graph = BuildFuncGraph();
  auto true_func_graph = BuildFuncGraph();
  auto false_func_graph = BuildFuncGraph();
  std::vector<int64_t> shp{2, 2};

  // root graph.
  auto parameters = root_func_graph->parameters();
  // Less.
  std::vector<AnfNodePtr> less_inputs{NewValueNode(prim::kPrimLess), parameters[0], parameters[1]};
  auto less = root_func_graph->NewCNode(less_inputs);
  AbstractTensorPtr root_less_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  less->set_abstract(root_less_abs);
  // True partial.
  std::vector<AnfNodePtr> true_partial_inputs{NewValueNode(prim::kPrimPartial), NewValueNode(true_func_graph),
                                              parameters[0], parameters[1]};
  auto true_partial = root_func_graph->NewCNode(true_partial_inputs);
  auto true_partial_abs = std::make_shared<FuncGraphAbstractClosure>(true_func_graph, AnalysisContext::DummyContext());
  true_partial->set_abstract(true_partial_abs);

  // False partial.
  std::vector<AnfNodePtr> false_partial_inputs{NewValueNode(prim::kPrimPartial), NewValueNode(false_func_graph),
                                               parameters[0], parameters[1]};
  auto false_partial = root_func_graph->NewCNode(false_partial_inputs);
  auto false_partial_abs =
    std::make_shared<FuncGraphAbstractClosure>(false_func_graph, AnalysisContext::DummyContext());
  false_partial->set_abstract(false_partial_abs);

  // Switch.
  std::vector<AnfNodePtr> switch_inputs{NewValueNode(prim::kPrimSwitch), less, true_partial, false_partial};
  auto switch_node = root_func_graph->NewCNode(switch_inputs);
  auto switch_abs = std::make_shared<AbstractFuncUnion>(true_partial_abs, false_partial_abs);
  switch_node->set_abstract(switch_abs);

  // Call.
  std::vector<AnfNodePtr> call_inputs{switch_node};
  auto root_call_node = root_func_graph->NewCNode(call_inputs);
  auto call_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  root_call_node->set_abstract(call_abs);
  // Return.
  std::vector<AnfNodePtr> return_inputs{NewValueNode(prim::kPrimReturn), root_call_node};
  auto root_return_node = root_func_graph->NewCNode(return_inputs);
  auto root_return_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  root_return_node->set_abstract(call_abs);
  root_func_graph->set_return(root_return_node);

  // true graph.
  auto true_parameters = true_func_graph->parameters();
  // Call.
  std::vector<AnfNodePtr> true_call_inputs{NewValueNode(root_func_graph), true_parameters[0], true_parameters[1]};
  auto true_call_node = true_func_graph->NewCNode(true_call_inputs);
  auto true_call_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  true_call_node->set_abstract(true_call_abs);
  // Add.
  std::vector<AnfNodePtr> true_add_inputs{NewValueNode(prim::kPrimAdd), true_parameters[0], true_call_node};
  auto true_add = true_func_graph->NewCNode(true_add_inputs);
  AbstractTensorPtr true_add_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  true_add->set_abstract(true_add_abs);
  // Return.
  std::vector<AnfNodePtr> true_return_inputs{NewValueNode(prim::kPrimReturn), true_add};
  auto true_return_node = true_func_graph->NewCNode(true_return_inputs);
  AbstractTensorPtr true_return_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  true_return_node->set_abstract(true_return_abs);
  true_func_graph->set_return(true_return_node);

  // false graph.
  // Add.
  auto false_parameters = false_func_graph->parameters();
  std::vector<AnfNodePtr> false_add_inputs{NewValueNode(prim::kPrimAdd), false_parameters[0], false_parameters[1]};
  auto false_add = false_func_graph->NewCNode(false_add_inputs);
  const auto &false_add_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  false_add->set_abstract(false_add_abs);
  // Return.
  std::vector<AnfNodePtr> false_return_inputs{NewValueNode(prim::kPrimReturn), false_add};
  auto false_return_node = false_func_graph->NewCNode(false_return_inputs);
  AbstractTensorPtr false_return_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  false_return_node->set_abstract(false_return_abs);
  false_func_graph->set_return(false_return_node);
  return root_func_graph;
}

FuncGraphPtr BuildSwitchInlineGraphs() {
  auto root_func_graph = BuildFuncGraph();
  auto true_func_graph = BuildFuncGraph();
  auto false_func_graph = BuildFuncGraph();
  std::vector<int64_t> shp{2, 2};

  // root graph.
  auto parameters = root_func_graph->parameters();
  // Less.
  std::vector<AnfNodePtr> less_inputs{NewValueNode(prim::kPrimLess), parameters[0], parameters[1]};
  auto less = root_func_graph->NewCNode(less_inputs);
  AbstractTensorPtr root_less_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  less->set_abstract(root_less_abs);
  // True partial.
  const auto &true_graph_value_node = NewValueNode(true_func_graph);
  true_graph_value_node->set_abstract(true_func_graph->ToAbstract());
  std::vector<AnfNodePtr> true_partial_inputs{NewValueNode(prim::kPrimPartial), true_graph_value_node,
                                              parameters[0], parameters[1]};
  auto true_partial = root_func_graph->NewCNode(true_partial_inputs);
  auto true_partial_abs = std::make_shared<FuncGraphAbstractClosure>(true_func_graph, AnalysisContext::DummyContext());
  true_partial->set_abstract(true_partial_abs);

  // False partial.
  const auto &false_graph_value_node = NewValueNode(false_func_graph);
  false_graph_value_node->set_abstract(false_func_graph->ToAbstract());
  std::vector<AnfNodePtr> false_partial_inputs{NewValueNode(prim::kPrimPartial), false_graph_value_node,
                                               parameters[0], parameters[1]};
  auto false_partial = root_func_graph->NewCNode(false_partial_inputs);
  auto false_partial_abs =
    std::make_shared<FuncGraphAbstractClosure>(false_func_graph, AnalysisContext::DummyContext());
  false_partial->set_abstract(false_partial_abs);

  // Switch.
  std::vector<AnfNodePtr> switch_inputs{NewValueNode(prim::kPrimSwitch), less, true_partial, false_partial};
  auto switch_node = root_func_graph->NewCNode(switch_inputs);
  auto switch_abs = std::make_shared<AbstractFuncUnion>(true_partial_abs, false_partial_abs);
  switch_node->set_abstract(switch_abs);

  // Call.
  std::vector<AnfNodePtr> call_inputs{switch_node};
  auto root_call_node = root_func_graph->NewCNode(call_inputs);
  auto call_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  root_call_node->set_abstract(call_abs);
  // Return.
  std::vector<AnfNodePtr> return_inputs{NewValueNode(prim::kPrimReturn), root_call_node};
  auto root_return_node = root_func_graph->NewCNode(return_inputs);
  auto root_return_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  root_return_node->set_abstract(call_abs);
  root_func_graph->set_return(root_return_node);

  // true graph.
  auto true_parameters = true_func_graph->parameters();
  // Add.
  std::vector<AnfNodePtr> true_add_inputs{NewValueNode(prim::kPrimAdd), true_parameters[0], true_parameters[1]};
  auto true_add = true_func_graph->NewCNode(true_add_inputs);
  AbstractTensorPtr true_add_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  true_add->set_abstract(true_add_abs);
  // Return.
  std::vector<AnfNodePtr> true_return_inputs{NewValueNode(prim::kPrimReturn), true_add};
  auto true_return_node = true_func_graph->NewCNode(true_return_inputs);
  AbstractTensorPtr true_return_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  true_return_node->set_abstract(true_return_abs);
  true_func_graph->set_return(true_return_node);

  // false graph.
  // Add.
  auto false_parameters = false_func_graph->parameters();
  std::vector<AnfNodePtr> false_add_inputs{NewValueNode(prim::kPrimAdd), false_parameters[0], false_parameters[1]};
  auto false_add = false_func_graph->NewCNode(false_add_inputs);
  const auto &false_add_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  false_add->set_abstract(false_add_abs);
  // Return.
  std::vector<AnfNodePtr> false_return_inputs{NewValueNode(prim::kPrimReturn), false_add};
  auto false_return_node = false_func_graph->NewCNode(false_return_inputs);
  AbstractTensorPtr false_return_abs = std::make_shared<AbstractTensor>(kFloat32, shp);
  false_return_node->set_abstract(false_return_abs);
  false_func_graph->set_return(false_return_node);
  return root_func_graph;
}
}  // namespace

/// Feature: unify runtime.
/// Description: Test the compile graphs.
/// Expectation: As expected.
TEST_F(GraphSchedulerTest, Transform) {
  const char device_name[] = "CPU";
  uint32_t device_id = 0;

  auto ms_context = MsContext::GetInstance();
  int last_execution_mode = ms_context->get_param<int>(MS_CTX_EXECUTION_MODE);
  bool last_enable_mindrt = ms_context->get_param<bool>(MS_CTX_ENABLE_MINDRT);
  uint32_t last_device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  std::string last_device_target = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);

  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, kGraphMode);
  ms_context->set_param<bool>(MS_CTX_ENABLE_MINDRT, true);
  ms_context->set_param<uint32_t>(MS_CTX_DEVICE_ID, device_id);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, device_name);

  FuncGraphPtr func_graph = BuildGraphs();
  std::vector<FuncGraphPtr> graphs{func_graph};
  FuncGraphManagerPtr manager = std::make_shared<FuncGraphManager>(graphs);
  manager->AddFuncGraph(func_graph);
  MS_REGISTER_DEVICE(device_name, TestDeviceContext);
  DeviceContextKey device_context_key{device_name, device_id};
  auto device_context = std::make_shared<TestDeviceContext>(device_context_key);

  const auto backend = std::make_shared<compile::MindRTBackend>("vm", device_name, 0);
  const auto actor_info = backend->CompileGraphs(func_graph);
  ASSERT_EQ(actor_info.find("kernel_graph") != std::string::npos, true);

  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, last_execution_mode);
  ms_context->set_param<bool>(MS_CTX_ENABLE_MINDRT, last_enable_mindrt);
  ms_context->set_param<uint32_t>(MS_CTX_DEVICE_ID, last_device_id);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, last_device_target);
}

FuncGraphPtr BuildAnyTypeGraph() {
  auto func_graph = BuildFuncGraph();
  MS_EXCEPTION_IF_NULL(func_graph);

  // root graph.
  auto parameters = func_graph->parameters();

  // PyExecute.
  auto script_value = MakeValue("___test_script___");
  auto script_value_node = NewValueNode(script_value);
  script_value_node->set_abstract(script_value->ToAbstract());

  auto key_value = MakeValue("___test_key___");
  auto key_value_node = NewValueNode(key_value);
  key_value_node->set_abstract(key_value->ToAbstract());
  std::vector<AnfNodePtr> pyexecute_input{NewValueNode(prim::kPrimPyExecute), script_value_node, key_value_node,
                                          parameters[0]};
  auto pyexecute_node = func_graph->NewCNode(pyexecute_input);
  auto pyexecute_abs = std::make_shared<abstract::AbstractAny>();
  pyexecute_node->set_abstract(pyexecute_abs);

  // Add.
  std::vector<AnfNodePtr> add_inputs{NewValueNode(prim::kPrimAdd), pyexecute_node, parameters[1]};
  auto add_node = func_graph->NewCNode(add_inputs);
  auto add_abs = std::make_shared<abstract::AbstractAny>();
  add_node->set_abstract(add_abs);

  // Return.
  std::vector<AnfNodePtr> return_inputs{NewValueNode(prim::kPrimReturn), add_node};
  auto return_node = func_graph->NewCNode(return_inputs);
  auto return_abs = std::make_shared<abstract::AbstractAny>();
  return_node->set_abstract(return_abs);
  func_graph->set_return(return_node);
  return func_graph;
}

/// Feature: Pyexecute any type output.
/// Description: Test the compile of any type.
/// Expectation: As expected.
TEST_F(GraphSchedulerTest, AnyTypeKernelGraphTransform) {
  const char device_name[] = "CPU";
  uint32_t device_id = 0;

  auto ms_context = MsContext::GetInstance();
  int last_execution_mode = ms_context->get_param<int>(MS_CTX_EXECUTION_MODE);
  bool last_enable_mindrt = ms_context->get_param<bool>(MS_CTX_ENABLE_MINDRT);
  uint32_t last_device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  std::string last_device_target = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);

  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, kGraphMode);
  ms_context->set_param<bool>(MS_CTX_ENABLE_MINDRT, true);
  ms_context->set_param<uint32_t>(MS_CTX_DEVICE_ID, device_id);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, device_name);

  FuncGraphPtr func_graph = BuildAnyTypeGraph();
  std::vector<FuncGraphPtr> graphs{func_graph};
  FuncGraphManagerPtr manager = std::make_shared<FuncGraphManager>(graphs);
  manager->AddFuncGraph(func_graph);
  MS_REGISTER_DEVICE(device_name, TestDeviceContext);
  DeviceContextKey device_context_key{device_name, device_id};
  auto device_context = std::make_shared<TestDeviceContext>(device_context_key);

  const auto backend = std::make_shared<compile::MindRTBackend>("ms", device_name, 0);
  const auto actor_info = backend->CompileGraphs(func_graph);
  ASSERT_EQ(actor_info.find("kernel_graph") != std::string::npos, true);

  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, last_execution_mode);
  ms_context->set_param<bool>(MS_CTX_ENABLE_MINDRT, last_enable_mindrt);
  ms_context->set_param<uint32_t>(MS_CTX_DEVICE_ID, last_device_id);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, last_device_target);
}
/*
namespace{
class TestGEKernelExecutor : public device::KernelExecutor {
 public:
  TestGEKernelExecutor(){
    kernel_executor_=std::make_shared<device::ascend::GeKernelExecutor>(); };
  ~TestGEKernelExecutor() override = default;

  virtual void OptimizeGraph(const FuncGraphPtr &graph) const {
    kernel_executor_->OptimizeGraph(graph);
  }

  virtual void CreateKernel(const std::vector<CNodePtr> &nodes) const {
    for (const auto node : nodes) {
      MS_EXCEPTION_IF_NULL(node);
      SetKernelInfo(node);

      std::vector<size_t> input_size_list;
      std::vector<size_t> output_size_list;
      size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
      for (size_t input_index = 0; input_index < input_num; ++input_index) {
        auto [input_node, index] = common::AnfAlgo::GetPrevNodeOutput(node, input_index, true);
        size_t tensor_size = AnfAlgo::GetOutputTensorMemSize(input_node, index);
        (void)input_size_list.emplace_back(tensor_size);
        if (AnfAlgo::OutputAddrExist(input_node, index)) {
          continue;
        }
        AnfAlgo::SetOutputAddr(std::make_shared<TestDeviceAddress>(nullptr, tensor_size), index, input_node.get());
      }
      size_t output_num = AnfAlgo::GetOutputTensorNum(node);
      for (size_t output_index = 0; output_index < output_num; ++output_index) {
        size_t tensor_size = AnfAlgo::GetOutputTensorMemSize(node, output_index);
        (void)output_size_list.emplace_back(tensor_size);
        AnfAlgo::SetOutputAddr(std::make_shared<TestDeviceAddress>(nullptr, tensor_size), output_index, node.get());
      }

      const size_t kDefaultWorkSpaceSize = 4;
      auto kernel_mod_ptr = std::make_shared<TestKernelMod>();
      kernel_mod_ptr->SetInputSizeList(input_size_list);
      kernel_mod_ptr->SetOutputSizeList(output_size_list);
      kernel_mod_ptr->SetWorkspaceSizeList({kDefaultWorkSpaceSize});
      AnfAlgo::SetKernelMod(kernel_mod_ptr, node.get());
      AnfAlgo::SetWorkspaceAddr(std::make_shared<TestDeviceAddress>(nullptr, kDefaultWorkSpaceSize), 0, node.get());
    }
  }

 private:
  void SetKernelInfo(const CNodePtr &node) const {
    MS_EXCEPTION_IF_NULL(node);
    if (node->kernel_info() == nullptr) {
      auto kernel_info = std::make_shared<device::KernelInfo>();
      node->set_kernel_info(kernel_info);
    }

    const auto &kernel_info = dynamic_cast<device::KernelInfo *>(node->kernel_info());
    MS_EXCEPTION_IF_NULL(kernel_info);
    if (kernel_info->select_kernel_build_info() != nullptr) {
      return;
    }

    std::shared_ptr<KernelBuildInfoBuilder> builder = std::make_shared<KernelBuildInfoBuilder>();
    std::vector<std::string> inputs_format;
    std::vector<TypeId> inputs_type;
    size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
    for (size_t input_index = 0; input_index < input_num; ++input_index) {
      (void)inputs_format.emplace_back(kOpFormat_DEFAULT);
      (void)inputs_type.emplace_back(common::AnfAlgo::GetPrevNodeOutputInferDataType(node, input_index));
    }

    std::vector<std::string> outputs_format;
    std::vector<TypeId> outputs_type;
    size_t output_num = AnfAlgo::GetOutputElementNum(node);
    for (size_t output_index = 0; output_index < output_num; ++output_index) {
      (void)outputs_format.emplace_back(kOpFormat_DEFAULT);
      (void)outputs_type.emplace_back(common::AnfAlgo::GetOutputInferDataType(node, output_index));
    }

    builder->SetOriginDataFormat(kOpFormat_DEFAULT);
    builder->SetInputsFormat(inputs_format);
    builder->SetInputsDeviceType(inputs_type);
    builder->SetOutputsFormat(outputs_format);
    builder->SetOutputsDeviceType(outputs_type);
    kernel_info->set_select_kernel_build_info(builder->Build());
  }
  std::shared_ptr<device::ascend::GeKernelExecutor> kernel_executor_;
};

class TestGEDeviceContext : public device::DeviceInterface<TestGEKernelExecutor, TestDeviceResManager> {
 public:
  explicit TestGEDeviceContext(const DeviceContextKey &device_context_key) : DeviceInterface(device_context_key) {}
  ~TestGEDeviceContext() override = default;

  virtual void Initialize() {}
  virtual DeviceType GetDeviceType() const { return DeviceType::kCPU; }
  device::RunMode GetRunMode(const FuncGraphPtr &func_graph) const override { return device::RunMode::kKernelMode; }
};
}
*/


class GeKernelExecutor;
/// Feature: unify runtime.
/// Description: Test the compile graphs.
/// Expectation: As expected.
TEST_F(GraphSchedulerTest, SwitchInline) {
  const char device_name[] = "Ascend2";
  uint32_t device_id = 0;

  auto ms_context = MsContext::GetInstance();
  int last_execution_mode = ms_context->get_param<int>(MS_CTX_EXECUTION_MODE);
  bool last_enable_mindrt = ms_context->get_param<bool>(MS_CTX_ENABLE_MINDRT);
  uint32_t last_device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  std::string last_device_target = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  std::string last_backend_policy = ms_context->backend_policy();

  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, kGraphMode);
  ms_context->set_param<bool>(MS_CTX_ENABLE_MINDRT, true);
  ms_context->set_param<uint32_t>(MS_CTX_DEVICE_ID, device_id);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, device_name);
  ms_context->set_backend_policy("ge");

  FuncGraphPtr func_graph = BuildSwitchInlineGraphs();
  std::vector<FuncGraphPtr> graphs{func_graph};
  FuncGraphManagerPtr manager = std::make_shared<FuncGraphManager>(graphs);
  manager->AddFuncGraph(func_graph);
  auto kernel_executor = std::make_shared<device::ascend::GeKernelExecutor>();
  kernel_executor->OptimizeGraph(func_graph);
  /*
  MS_REGISTER_DEVICE(device_name, TestGEDeviceContext);
  DeviceContextKey device_context_key{device_name, device_id};
  auto device_context = std::make_shared<TestGEDeviceContext>(device_context_key);

  const auto backend = std::make_shared<compile::MindRTBackend>("ge", device_name, 0);
  const auto actor_info = backend->CompileGraphs(func_graph);
  ASSERT_EQ(actor_info.find("kernel_graph") != std::string::npos, true);
*/
  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, last_execution_mode);
  ms_context->set_param<bool>(MS_CTX_ENABLE_MINDRT, last_enable_mindrt);
  ms_context->set_param<uint32_t>(MS_CTX_DEVICE_ID, last_device_id);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, last_device_target);
  ms_context->set_backend_policy(last_backend_policy);
}
}  // namespace runtime
}  // namespace mindspore
