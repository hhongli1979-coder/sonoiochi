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

#include "plugin/device/ascend/hal/hardware/ge_graph_executor.h"
#include <tuple>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include "include/transform/graph_ir/types.h"
#include "include/transform/graph_ir/utils.h"
#include "include/common/utils/utils.h"
#include "include/common/debug/draw.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/utils/scoped_long_running.h"
#include "abstract/abstract_value.h"
#include "include/backend/kernel_graph.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "runtime/device/ms_device_shape_transfer.h"
#include "runtime/device/device_address_utils.h"
#include "plugin/device/cpu/hal/device/cpu_memory_manager.h"
#include "plugin/device/ascend/optimizer/ge_optimization.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "plugin/device/ascend/hal/hardware/ge_device_res_manager.h"
#include "plugin/device/ascend/hal/hardware/ge_utils.h"
#include "runtime/dev.h"
#include "runtime/stream.h"
#include "runtime/mem.h"
#include "plugin/device/ascend/hal/hardware/ascend_graph_optimization.h"
#include "ge/ge_graph_compile_summary.h"
#include "kernel/kernel_build_info.h"
#include "ops/array_ops.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace {
void GetMeRetDataType(const AbstractBasePtr &cnode_data, std::vector<TypeId> *me_types) {
  MS_EXCEPTION_IF_NULL(cnode_data);

  if (cnode_data->isa<abstract::AbstractNone>()) {
    return;
  }

  if (cnode_data->isa<abstract::AbstractTensor>()) {
    TypeId me_type = cnode_data->BuildType()->type_id();
    if (me_type == kObjectTypeTensorType) {
      me_type = dyn_cast<TensorType>(cnode_data->BuildType())->element()->type_id();
      (void)me_types->emplace_back(me_type);
    }
    return;
  }
  if (cnode_data->isa<abstract::AbstractScalar>()) {
    TypeId me_type = cnode_data->BuildType()->type_id();
    (void)me_types->emplace_back(me_type);
  }
  auto abstract_tuple = cnode_data->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_NULL(abstract_tuple);
  auto elements = abstract_tuple->elements();
  for (size_t i = 0; i < abstract_tuple->size(); ++i) {
    GetMeRetDataType(elements[i], me_types);
  }
}

transform::TensorOrderMap GetParams(const FuncGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(anf_graph);
  transform::TensorOrderMap res;
  for (auto &anf_node : anf_graph->parameters()) {
    MS_EXCEPTION_IF_NULL(anf_node);
    auto para = anf_node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(para);
    if (para->has_default()) {
      auto value = para->default_param();
      MS_EXCEPTION_IF_NULL(value);
      auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
      MS_EXCEPTION_IF_NULL(tensor);
      // need ref shape when auto parallel
      auto build_shape = para->abstract()->BuildShape();
      if (build_shape != nullptr) {
        (void)tensor->set_shape(build_shape->cast<abstract::ShapePtr>()->shape());
        MS_LOG(INFO) << "ref abstract Parameter: " << para->name() << ", tensor: " << tensor->ToString();
      }
      res.emplace(para->name(), tensor);
      MS_LOG(DEBUG) << "Parameter " << para->name() << " has default value.";
    }
  }
  return res;
}

void SetDynamicShapeAttr(const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto nodes = TopoSort(kernel_graph->output());
  for (auto &node : nodes) {
    if (common::AnfAlgo::IsDynamicShape(node)) {
      MS_LOG(DEBUG) << "Set Dynamic Shape Attr to Node : " << node->fullname_with_scope();
      kernel_graph->SetGraphDynamicAttr(true);
      return;
    }
  }
}

struct GraphSummary {
  size_t const_memory_size = 0;
  size_t feature_memory_size = 0;
  bool is_feature_memory_refreshable = false;
  size_t stream_num = 0;
  size_t event_num = 0;
  std::vector<ShapeVector> output_shapes = {};

  GraphSummary() = default;
  explicit GraphSummary(const ::ge::CompiledGraphSummaryPtr &graph_summary) {
    MS_EXCEPTION_IF_NULL(graph_summary);
    (void)graph_summary->GetConstMemorySize(const_memory_size);
    (void)graph_summary->GetFeatureMemorySize(feature_memory_size);
    (void)graph_summary->GetFeatureMemoryBaseRefreshable(is_feature_memory_refreshable);
    (void)graph_summary->GetStreamNum(stream_num);
    (void)graph_summary->GetEventNum(event_num);
    std::vector<::ge::Shape> ge_shapes;
    (void)graph_summary->GetOutputShapes(ge_shapes);
    std::transform(ge_shapes.begin(), ge_shapes.end(), std::back_inserter(output_shapes),
                   [](const ::ge::Shape &ge_shape) -> ShapeVector { return ge_shape.GetDims(); });
  }

  std::string ToString() const {
    std::stringstream ss;
    ss << "const_memory_size[" << const_memory_size << "], feature_memory_size[" << feature_memory_size
       << "], is_feature_memory_refreshable[" << is_feature_memory_refreshable << "], stream_num[" << stream_num
       << "], event_num[" << event_num << "], output size[" << output_shapes.size() << "]";
    if (!output_shapes.empty()) {
      for (size_t i = 0; i < output_shapes.size(); ++i) {
        std::string shape_str = "[";
        for (size_t j = 0; j < output_shapes[i].size(); ++j) {
          if (j != output_shapes[i].size() - 1) {
            shape_str += std::to_string(output_shapes[i][j]) + ",";
          } else {
            shape_str += std::to_string(output_shapes[i][j]) + "]";
          }
        }
        if (output_shapes[i].empty()) {
          shape_str = "[]";
        }
        ss << ", output[" << i << "] shape = " << shape_str;
      }
    }
    return ss.str();
  }
};

std::map<std::string, ParameterPtr> FilterAllParameters(const KernelGraphPtr &kernel_graph) {
  std::map<std::string, ParameterPtr> ret;
  std::vector<AnfNodePtr> todo = kernel_graph->inputs();
  (void)todo.insert(todo.end(), kernel_graph->child_graph_result().begin(), kernel_graph->child_graph_result().end());
  // auto todo = TopoSort(kernel_graph->get_return());
  for (const auto &node : todo) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->isa<Parameter>()) {
      continue;
    }
    auto parameter = node->cast<ParameterPtr>();
    MS_EXCEPTION_IF_NULL(parameter);
    std::string name = parameter->name();
    ret.emplace(name, parameter);
  }
  return ret;
}

void SetKernelInfo(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  const auto &output_with_indexs = common::AnfAlgo::GetAllOutputWithIndex(node);

  std::vector<TypeId> output_infer_types;
  std::vector<std::string> output_formats;
  for (size_t i = 0; i < output_with_indexs.size(); ++i) {
    output_infer_types.emplace_back(
      common::AnfAlgo::GetOutputInferDataType(output_with_indexs[i].first, output_with_indexs[i].second));
    output_formats.emplace_back(kOpFormat_DEFAULT);
  }
  std::shared_ptr<device::KernelInfo> kernel_info =
    std::dynamic_pointer_cast<device::KernelInfo>(node->kernel_info_ptr());
  if (kernel_info == nullptr) {
    kernel_info = std::make_shared<device::KernelInfo>();
    node->set_kernel_info(kernel_info);
  }
  MS_EXCEPTION_IF_NULL(kernel_info);

  kernel::KernelBuildInfoPtr build_info = kernel_info->GetMutableSelectKernelBuildInfo();
  if (build_info == nullptr) {
    auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
    build_info = builder->Build();
  }
  MS_EXCEPTION_IF_NULL(build_info);
  build_info->SetOutputsDeviceType(output_infer_types);
  build_info->SetOutputsFormat(output_formats);
  kernel_info->set_select_kernel_build_info(build_info);
}

std::string RemoveSuffix(const std::string &str, const std::string &suffix) {
  if (str.size() >= suffix.size() && str.substr(str.size() - suffix.size()) == suffix) {
    return str.substr(0, str.length() - suffix.length());
  }
  return str;
}
}  // namespace

void GeGraphExecutor::AllocConstMemory(const transform::RunOptions &options, size_t memory_size) const {
  if (memory_size == 0) {
    return;
  }
  auto memory = ResManager()->AllocateMemory(memory_size);
  auto graph_runner = transform::GetGraphRunner();
  MS_EXCEPTION_IF_NULL(graph_runner);
  auto ret = graph_runner->SetConstMemory(options, memory, memory_size);
  if (ret != transform::Status::SUCCESS) {
    MS_LOG(EXCEPTION) << "SetConstMemory for graph " << options.name << " failed.";
  }
}

void GeGraphExecutor::AllocFeatureMemory(const transform::RunOptions &options, size_t memory_size) const {
  if (memory_size == 0) {
    return;
  }
  auto memory = ResManager()->AllocateMemory(memory_size);
  auto graph_runner = transform::GetGraphRunner();
  MS_EXCEPTION_IF_NULL(graph_runner);
  auto ret = graph_runner->UpdateFeatureMemory(options, memory, memory_size);
  if (ret != transform::Status::SUCCESS) {
    MS_LOG(EXCEPTION) << "UpdateFeatureMemory for graph " << options.name << " failed.";
  }
}

void GeGraphExecutor::AllocParameterMemory(const KernelGraphPtr &kernel_graph, std::set<KernelGraphPtr> *memo) const {
  // Set Device Type to be same as Host Type, AssignStaticMemoryInput will ignore parameters without DeviceType
  if (memo == nullptr) {
    MS_LOG(INFO) << "Start AllocParameterMemory.";
    std::set<KernelGraphPtr> memo_set;
    AllocParameterMemory(kernel_graph, &memo_set);
    MS_LOG(INFO) << "AllocParameterMemory finish.";
    return;
  } else if (memo->find(kernel_graph) != memo->end()) {
    return;
  }
  MS_EXCEPTION_IF_NULL(kernel_graph);
  memo->insert(kernel_graph);
  auto parameters = FilterAllParameters(kernel_graph);
  for (auto iter : parameters) {
    auto parameter = utils::cast<ParameterPtr>(iter.second);
    if (parameter == nullptr) {
      continue;
    }
    SetKernelInfo(parameter);
  }
  runtime::DeviceAddressUtils::CreateParameterDeviceAddress(device_context_, kernel_graph);
  // call AssignStaticMemoryInput recursively
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto runtime_instance = dynamic_cast<AscendKernelRuntime *>(
    device::KernelRuntimeManager::Instance().GetKernelRuntime(kAscendDevice, device_id));
  MS_EXCEPTION_IF_NULL(runtime_instance);
  runtime_instance->AssignStaticMemoryInput(*kernel_graph.get());
  for (auto &child_graph : kernel_graph->child_graph_order()) {
    AllocParameterMemory(child_graph.lock(), memo);
  }
}

void GeGraphExecutor::AllocRefDataMemory(const KernelGraphPtr &kernel_graph) {
  MS_LOG(INFO) << "Start AllocRefDataMemory.";
  MS_EXCEPTION_IF_NULL(kernel_graph);
  std::vector<GeTensor> ref_inputs;
  auto ref_data_list = kernel_graph->user_data<transform::RefDataList>();
  if (ref_data_list == nullptr) {
    MS_LOG(INFO) << "11111dsj ref_data_list is nullptr";
    ref_data_inputs_[kernel_graph] = ref_inputs;
    return;
  }
  auto parameters = FilterAllParameters(kernel_graph);
  for (const auto &op : ref_data_list->ref_datas) {
    auto name = op->GetName();
    auto iter = parameters.find(name);
    if (iter == parameters.end()) {
      MS_LOG(WARNING) << "Cannot find parameter " << name << " from kernel graph.";
      name = RemoveSuffix(name, "_temp");
      iter = parameters.find(name);
    }
    if (iter != parameters.end()) {
      auto output_addr = AnfAlgo::GetMutableOutputAddr(iter->second, 0);
      auto shapes = trans::GetRuntimePaddingShape(iter->second, 0);
      auto host_type = common::AnfAlgo::GetOutputInferDataType(iter->second, 0);
      auto ge_tensor_desc = transform::TransformUtil::GetGeTensorDesc(shapes, host_type, kOpFormat_DEFAULT);
      MS_EXCEPTION_IF_NULL(ge_tensor_desc);
      GeTensor ge_tensor(*ge_tensor_desc);
      ge_tensor.SetData(reinterpret_cast<uint8_t *>(output_addr->GetMutablePtr()), output_addr->GetSize(),
                        [](void *) {});
      MS_LOG(INFO) << "ref data " << ref_inputs.size() << " name: " << name << " size: " << output_addr->GetSize()
                   << " attr idx: " << std::static_pointer_cast<::ge::op::RefData>(op)->get_attr_index();
      ;
      ref_inputs.emplace_back(std::move(ge_tensor));
    } else {
      MS_LOG(WARNING) << "Cannot find parameter " << name << " from kernel graph.";
    }
  }
  ref_data_inputs_[kernel_graph] = ref_inputs;
  MS_LOG(INFO) << "AllocRefDataMemory finish.";
}

void GeGraphExecutor::AllocOutputMemory(const KernelGraphPtr &kernel_graph,
                                        const std::vector<ShapeVector> &outputs_shape) const {
  MS_LOG(INFO) << "Start AllocOutputMemory.";
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(kernel_graph->output());
  for (const auto &output : outputs) {
    const auto &output_with_index = common::AnfAlgo::FetchRealNodeSkipMonadControl(output);
    auto &output_node = output_with_index.first;
    auto index = output_with_index.second;
    MS_EXCEPTION_IF_NULL(output_node);
    SetKernelInfo(output_node);

    // Parameter's memory is allocated earlier, and there is no need to reallocate memory if Parameter is output.
    if (output_node->isa<Parameter>()) {
      continue;
    }
    // todo: calc output size
    void *mem = ResManager()->AllocateMemory(999);
    TypeId output_type_id = common::AnfAlgo::GetOutputInferDataType(output_node, index);
    auto output_device_addr =
      std::make_shared<AscendDeviceAddress>(mem, 999, kOpFormat_DEFAULT, output_type_id, kAscendDevice, device_id);
    AnfAlgo::SetOutputAddr(output_device_addr, index, output_node.get());

    if (common::AnfAlgo::IsNopNode(output_node)) {
      auto [real_node, real_idx] = common::AnfAlgo::GetPrevNodeOutput(output_node, index, true);
      if (real_node != output_node || real_idx != index) {
        SetKernelInfo(real_node);
        AnfAlgo::SetOutputAddr(output_device_addr, real_idx, real_node.get());
      }
    }
  }
  MS_LOG(INFO) << "AllocOutputMemory finish.";
}

GeDeviceResManager *GeGraphExecutor::ResManager() const {
  auto res_manager = dynamic_cast<GeDeviceResManager *>(device_context_->device_res_manager_.get());
  MS_EXCEPTION_IF_NULL(res_manager);
  return res_manager;
}

bool GeGraphExecutor::CompileGraph(const FuncGraphPtr &graph, const std::map<string, string> & /* compile_options */) {
  MS_EXCEPTION_IF_NULL(graph);
  KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(graph);
  MS_EXCEPTION_IF_NULL(kg);
  AscendGraphOptimization::GetInstance().OptimizeACLGraph(kg);
  (void)BuildDFGraph(kg, GetParams(kg), false);
  SetDynamicShapeAttr(kg);
  MS_EXCEPTION_IF_NULL(kg->GetFuncGraph());
  transform::RunOptions run_options;
  run_options.name = kg->GetFuncGraph()->ToString();
  auto graph_runner = transform::GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(EXCEPTION) << "Can not found GraphRunner.";
  }
  // create loop var
  RunInitGraph(run_options.name);
  ::ge::CompiledGraphSummaryPtr ge_graph_summary = nullptr;
  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    auto ret = graph_runner->CompileGraph(run_options, &ge_graph_summary);
    if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Compile graph " << run_options.name << " failed.";
    }
  }
  GraphSummary summary(ge_graph_summary);
  MS_LOG(INFO) << "Graph " << run_options.name << " summary: " << summary.ToString();
  AllocConstMemory(run_options, summary.const_memory_size);
  AllocFeatureMemory(run_options, summary.feature_memory_size);
  AllocParameterMemory(kg);
  AllocRefDataMemory(kg);
  AllocOutputMemory(kg, summary.output_shapes);
  kg->set_run_mode(RunMode::kGraphMode);
  if (ConfigManager::GetInstance().dataset_mode() == DatasetMode::DS_SINK_MODE) {
    kg->set_is_loop_count_sink(true);
  }
  return true;
}

bool GeGraphExecutor::RunGraph(const FuncGraphPtr &graph, const std::vector<tensor::Tensor> &inputs,
                               std::vector<tensor::Tensor> *outputs,
                               const std::map<string, string> & /* compile_options */) {
  MS_EXCEPTION_IF_NULL(graph);
  auto graph_name = GetGraphName(graph);
  MS_LOG(INFO) << "GE run graph " << graph_name << " start.";

  // call ge rungraph
  KernelGraphPtr kg = std::dynamic_pointer_cast<session::KernelGraph>(graph);
  if (kg != nullptr) {
    graph_name = kg->GetFuncGraph()->ToString();
  }
  transform::RunOptions run_options;
  run_options.name = graph_name;
  auto graph_runner = transform::GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(EXCEPTION) << "Can not found GraphRunner.";
  }
  std::vector<GeTensor> ge_inputs = GenerateInputGeTensor(kg);
  std::vector<GeTensor> ge_outputs = GenerateOutputGeTensor(kg);
  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    MS_LOG(INFO) << "Run graph begin, inputs size is: " << inputs.size();
    transform::Status ret =
      transform::RunGraphWithStreamAsync(graph_runner, run_options, ResManager()->GetStream(), ge_inputs, &ge_outputs);
    if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Exec graph failed";
    }
    auto rt_ret = rtStreamSynchronize(ResManager()->GetStream());
    if (rt_ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "rtStreamSynchronize failed, ret = " << rt_ret;
    }
    MS_LOG(INFO) << "Run graph finish, outputs size is: " << ge_outputs.size();
  }

  // copy output from host to device
  auto graph_outputs = common::AnfAlgo::GetAllOutputWithIndex(graph->output());
  if (graph_outputs.size() != ge_outputs.size()) {
    MS_LOG(EXCEPTION) << "Invalid output size, graph's size " << graph_outputs.size() << " tensor size "
                      << ge_outputs.size();
  }

  ConfigManager::GetInstance().ResetConfig();
  ConfigManager::GetInstance().ResetIterNum();

  MS_LOG(INFO) << "GE run graph end.";
  return true;
}

FuncGraphPtr GeGraphExecutor::BuildDFGraph(const FuncGraphPtr &anf_graph,
                                           const transform::TensorOrderMap &init_inputs_map, bool export_air) {
  MS_EXCEPTION_IF_NULL(anf_graph);
#ifdef ENABLE_DUMP_IR
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->CanDump(kIntroductory)) {
    if (context->CanDump(kFully)) {
      draw::Draw("anf_graph.dot", anf_graph);  // for debug
    }
    DumpIR("anf_graph.ir", anf_graph, true);
  }
#endif
  (void)setenv("GE_TRAIN", IsGeTrain() ? "1" : "0", 1);
  if (!AddDFGraph(anf_graph, init_inputs_map, export_air)) {
    MS_LOG(ERROR) << "GenConvertor failed";
    return nullptr;
  }

  auto inputs = anf_graph->get_inputs();
  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(anf_graph->output());
  GeDeviceResManager::CreateSessionAndGraphRunner(IsGeTrain(), inputs.size(), outputs.size());
  auto graph_runner = transform::GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(ERROR) << "Can not found GraphRunner";
    return nullptr;
  }

  return anf_graph;
}

std::vector<GeTensor> GeGraphExecutor::GenerateInputGeTensor(const KernelGraphPtr &kernel_graph) const {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  const auto &cur_inputs = kernel_graph->get_inputs();
  std::vector<GeTensor> ge_inputs;
  for (const auto &input : cur_inputs) {
    MS_EXCEPTION_IF_NULL(input);
    auto output_addr = AnfAlgo::GetMutableOutputAddr(input, 0);
    auto shapes = trans::GetRuntimePaddingShape(input, 0);
    auto host_type = common::AnfAlgo::GetOutputInferDataType(input, 0);
    MS_LOG(INFO) << "Input " << input->fullname_with_scope() << " size " << output_addr->GetSize();

    auto ge_tensor_desc = transform::TransformUtil::GetGeTensorDesc(shapes, host_type, kOpFormat_DEFAULT);
    MS_EXCEPTION_IF_NULL(ge_tensor_desc);
    GeTensor ge_tensor(*ge_tensor_desc);
    ge_tensor.SetData(reinterpret_cast<uint8_t *>(output_addr->GetMutablePtr()), output_addr->GetSize(), [](void *) {});
    ge_inputs.emplace_back(std::move(ge_tensor));
  }
  auto iter = ref_data_inputs_.find(kernel_graph);
  if (iter == ref_data_inputs_.end()) {
    return ge_inputs;
  }
  const auto &ref_datas = iter->second;
  ge_inputs.insert(ge_inputs.end(), ref_datas.begin(), ref_datas.end());
  for (size_t i = 0; i < ge_inputs.size(); ++i) {
    MS_LOG(INFO) << "Input " << i << " size " << ge_inputs[i].GetSize();
  }
  return ge_inputs;
}

std::vector<GeTensor> GeGraphExecutor::GenerateOutputGeTensor(const KernelGraphPtr &kernel_graph) const {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  std::vector<GeTensor> ge_outputs;
  auto outputs = common::AnfAlgo::GetAllOutputWithIndex(kernel_graph->output());
  for (const auto &output : outputs) {
    const auto &output_with_index = common::AnfAlgo::FetchRealNodeSkipMonadControl(output);
    auto &output_node = output_with_index.first;
    auto index = output_with_index.second;
    MS_EXCEPTION_IF_NULL(output_node);
    auto output_device_addr = AnfAlgo::GetMutableOutputAddr(output_node, index);
    auto shapes = trans::GetRuntimePaddingShape(output_node, index);
    auto host_type = common::AnfAlgo::GetOutputInferDataType(output_node, index);
    auto ge_tensor_desc = transform::TransformUtil::GetGeTensorDesc(shapes, host_type, kOpFormat_DEFAULT);
    MS_EXCEPTION_IF_NULL(ge_tensor_desc);
    GeTensor ge_tensor(*ge_tensor_desc);
    MS_LOG(INFO) << "Output addr " << output_device_addr->GetMutablePtr();
    ge_tensor.SetData(reinterpret_cast<uint8_t *>(output_device_addr->GetMutablePtr()), output_device_addr->GetSize(),
                      [](void *) {});
    ge_outputs.emplace_back(std::move(ge_tensor));
  }
  return ge_outputs;
}

void GeGraphExecutor::RunInitGraph(const std::string &graph_name) {
  transform::RunOptions run_options;
  run_options.name = "init_subgraph." + graph_name;
  if (transform::GetGraphByName(run_options.name) == nullptr) {
    MS_LOG(WARNING) << "Can not find " << run_options.name
                    << " sub graph, don't need data init subgraph in INFER mode.";
    return;
  }
  auto graph_runner = transform::GetGraphRunner();
  if (graph_runner == nullptr) {
    MS_LOG(EXCEPTION) << "Can not found GraphRunner.";
  }

  std::vector<transform::GeTensorPtr> ge_outputs;
  std::vector<transform::GeTensorPtr> ge_tensors;
  {
    // Release GIL before calling into (potentially long-running) C++ code
    mindspore::ScopedLongRunning long_running;
    transform::Status ret = transform::RunGraph(graph_runner, run_options, ge_tensors, &ge_outputs);
    if (ret != transform::Status::SUCCESS) {
      MS_LOG(EXCEPTION) << "Exec " << run_options.name << " graph failed.";
    }
    MS_LOG(INFO) << "Exec " << run_options.name << " graph success.";
  }
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
