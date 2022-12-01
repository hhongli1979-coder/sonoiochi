/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/forward/forward.h"
#include <chrono>
#include <time.h>
#include <set>
#include <algorithm>
#include <vector>
#include "pipeline/pynative/pynative_utils.h"
#include "include/common/utils/scoped_long_running.h"
#include "backend/graph_compiler/transform.h"
#include "utils/ms_context.h"
#include "frontend/optimizer/expander.h"
#include "common/graph_kernel/adapter/expander.h"

#define DEBUG false

namespace mindspore {
namespace pynative {
namespace {
const std::set<std::string> kVmOperators = {"InsertGradientOf", "StopGradient", "HookBackward", "CellBackwardHook"};
constexpr char kBegin[] = "Begin";
constexpr char kEnd[] = "End";
enum class RunOpArgsEnum : size_t { PY_PRIM = 0, PY_NAME, PY_INPUTS, PY_ARGS_NUM };

// Shallow Copy Value and change shape
ValuePtr ShallowCopyValue(const FrontendOpRunInfoPtr &op_run_info, const ValuePtr &value) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  MS_EXCEPTION_IF_NULL(value);
  auto tensor_abs = op_run_info->base_op_run_info.abstract;
  if (tensor_abs->isa<abstract::AbstractRefTensor>()) {
    tensor_abs = tensor_abs->cast<abstract::AbstractRefPtr>()->CloneAsTensor();
  }
  auto new_shape = tensor_abs->BuildShape()->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(new_shape);
  if (value->isa<mindspore::tensor::Tensor>()) {
    auto tensor_value = value->cast<mindspore::tensor::TensorPtr>();
    return std::make_shared<mindspore::tensor::Tensor>(tensor_value->data_type(), new_shape->shape(),
                                                       tensor_value->data_c(), tensor_value->Size());
  } else if (value->isa<ValueTuple>()) {
    std::vector<ValuePtr> values;
    auto value_tuple = value->cast<ValueTuplePtr>();
    (void)std::transform(value_tuple->value().begin(), value_tuple->value().end(), std::back_inserter(values),
                         [op_run_info](const ValuePtr &elem) { return ShallowCopyValue(op_run_info, elem); });
    return std::make_shared<ValueTuple>(values);
  } else {
    return value;
  }
}

MsBackendPolicy GetBackendPolicy(const std::string &device_target) {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  MsBackendPolicy backend_policy = kMsBackendVmOnly;
  if (device_target == kAscendDevice) {
    if (ms_context->backend_policy() == "ge") {
      MS_LOG(EXCEPTION) << "In PyNative mode, not support ge backend!";
    }
#ifdef WITH_BACKEND
    const auto &device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
      {kAscendDevice, ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
    MS_EXCEPTION_IF_NULL(device_context);
    MS_EXCEPTION_IF_NULL(device_context->GetDeprecatedInterface());

    if (!device_context->GetDeprecatedInterface()->IsTsdOpened(ms_context)) {
      if (!device_context->GetDeprecatedInterface()->OpenTsd(ms_context)) {
        MS_LOG(EXCEPTION) << "Open tsd failed";
      }
    }
#endif
  }
  return backend_policy;
}

void GetSingleOpGraphInfo(const FrontendOpRunInfoPtr &op_run_info, const std::string &cur_target) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  const std::vector<tensor::TensorPtr> &input_tensors = op_run_info->base_op_run_info.input_tensor;
  const std::vector<int64_t> &tensors_mask = op_run_info->base_op_run_info.input_mask;
  if (input_tensors.size() != tensors_mask.size()) {
    MS_LOG(EXCEPTION) << "Input tensors size " << input_tensors.size() << " should be equal to tensors mask size "
                      << tensors_mask.size();
  }
  std::ostringstream buf;
  buf << cur_target << "_dynamic" << op_run_info->base_op_run_info.use_dynamic_shape_process << "_";
  buf << op_run_info->base_op_run_info.op_name << "_";
  const auto &op_prim = op_run_info->op_prim;
  MS_EXCEPTION_IF_NULL(op_prim);
  bool has_hidden_side_effect = op_prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN);
  for (size_t index = 0; index < input_tensors.size(); ++index) {
    const auto &input_tensor = input_tensors[index];
    MS_EXCEPTION_IF_NULL(input_tensor);
    bool use_dynamic_shape_process = op_run_info->base_op_run_info.use_dynamic_shape_process;
    if (use_dynamic_shape_process) {
      buf << input_tensor->shape().size() << "_";
    } else {
      if (input_tensor->base_shape_ptr() != nullptr) {
        buf << input_tensor->base_shape_ptr()->ToString();
      } else {
        buf << input_tensor->shape();
      }
    }
    buf << input_tensor->data_type();
    buf << input_tensor->padding_type();
    // In the case of the same shape, but dtype and format are inconsistent
    auto tensor_addr = input_tensor->device_address();
    if (tensor_addr != nullptr && !has_hidden_side_effect) {
      auto p_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor_addr);
      MS_EXCEPTION_IF_NULL(p_address);
      buf << p_address->type_id();
      buf << p_address->format();
    }
    // For constant input
    if (tensors_mask[index] == kValueNodeTensorMask) {
      buf << common::AnfAlgo::GetTensorValueString(input_tensor);
    }
    buf << "_";
  }
  // The value of the attribute affects the operator selection
  const auto &attr_map = op_prim->attrs();
  (void)std::for_each(attr_map.begin(), attr_map.end(),
                      [&buf](const auto &element) { buf << element.second->ToString(); });

  // Operator with hidden side effect.
  if (has_hidden_side_effect) {
    buf << "_" << std::to_string(op_prim->id());
  }
  op_run_info->base_op_run_info.graph_info = buf.str();
}
}  // namespace

GradExecutorPtr ForwardExecutor::grad() const {
  auto grad_executor = grad_executor_.lock();
  MS_EXCEPTION_IF_NULL(grad_executor);
  return grad_executor;
}

void ForwardExecutor::Init() {
  if (init_) {
    return;
  }
  MS_LOG(DEBUG) << "Init ForwardExecutor";
  compile::SetMindRTEnable();
  python_adapter::set_python_env_flag(true);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  device_target_ = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  init_ = true;
}

void ForwardExecutor::RunOpForward(const FrontendOpRunInfoPtr &op_run_info) {
  Init();
  MS_EXCEPTION_IF_NULL(op_run_info);
  MS_LOG(DEBUG) << "RunOp name: " << op_run_info->base_op_run_info.op_name;
  // 1.Set cast for inputs
  SetCastForInputs(op_run_info);
  // 2. Infer output abstract
  InferOutputAbstract(op_run_info);

  if (op_run_info->base_op_run_info.op_name == "ReduceLogSumExp") {
    // DeCompositeExpander
    auto todos = op_run_info->base_op_run_info.abstract->todos;
    std::vector<ValuePtr> cur_input_value;
    std::vector<std::string> cur_input_value_id;

    for (const auto &n : todos) {
      if (!n->isa<CNode>()) {
        continue;
      }
      auto cnode = n->cast<CNodePtr>();
      auto prim = GetCNodePrimitive(cnode);
      if (prim->name() == "Return") {
        // Fake node in composite
        continue;
      }
      MS_LOG(ERROR)<<"cnode prim: "<< GetCNodePrimitive(cnode)->name() <<" abstract: "<< cnode->abstract();
      BaseOpRunInfo base_op_run_info;
      base_op_run_info.op_name = prim->name();
      base_op_run_info.next_op_name = std::string();
      base_op_run_info.graph_info = std::string();
      base_op_run_info.device_target = op_run_info->base_op_run_info.device_target;
      base_op_run_info.lazy_build = op_run_info->base_op_run_info.lazy_build;
      base_op_run_info.use_dynamic_shape_process = op_run_info->base_op_run_info.use_dynamic_shape_process;
      base_op_run_info.is_mixed_precision_cast = op_run_info->base_op_run_info.is_mixed_precision_cast;
      base_op_run_info.abstract = cnode->abstract();
      const auto &single_op_run_info = std::make_shared<FrontendOpRunInfo>();
      single_op_run_info->op_prim = std::make_shared<PrimitivePy>(prim->name());
      single_op_run_info->base_op_run_info = base_op_run_info;
      single_op_run_info->custom_bprop_cell_count = op_run_info->custom_bprop_cell_count;
      single_op_run_info->grad_flag = op_run_info->grad_flag;
      single_op_run_info->run_in_vm = op_run_info->run_in_vm;
      single_op_run_info->output_get_by_infer_value = op_run_info->output_get_by_infer_value;
      single_op_run_info->mix_type = op_run_info->mix_type;
      
      auto inputs = cnode->inputs();
      // Preprare input value_ptr
      if (op_run_info->base_op_run_info.op_name == "Embedding") {
        if (base_op_run_info.op_name == "Reshape") {
          if (cur_input_value.empty()) {
            // No.1
            single_op_run_info->input_value.emplace_back(op_run_info->input_value[0]); // ids
            single_op_run_info->input_value.emplace_back(op_run_info->input_value[2]); // axis
            single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[0]);
            single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[2]);
          } else {
            // No.4
            single_op_run_info->input_value.emplace_back(cur_input_value.back()); // output_for_reshape
            single_op_run_info->input_value_id.emplace_back(PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
            single_op_run_info->input_value.emplace_back(op_run_info->input_value[3]); // out_shape
            single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[3]);
          }
        } else if (base_op_run_info.op_name == "OneHot") {
          // No.2
          single_op_run_info->input_value.emplace_back(cur_input_value.back()); // flat_ids
          single_op_run_info->input_value_id.emplace_back(PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
        } else if (base_op_run_info.op_name == "MatMul") {
          // No.3
          single_op_run_info->input_value.emplace_back(cur_input_value.back()); // one_hot_ids
          single_op_run_info->input_value_id.emplace_back(PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
          single_op_run_info->input_value.emplace_back(op_run_info->input_value[1]); // embedding_table
          single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[1]);
        } else if (base_op_run_info.op_name == "Gather") {
          // No.2
          single_op_run_info->input_value.emplace_back(op_run_info->input_value[1]); // embedding_table
          single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[1]);
          single_op_run_info->input_value.emplace_back(cur_input_value.back()); // flat_ids
          single_op_run_info->input_value_id.emplace_back(PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
        } else if (base_op_run_info.op_name == "Cast") {
          single_op_run_info->input_value.emplace_back(cur_input_value.back()); // one_hot_ids
          single_op_run_info->input_value_id.emplace_back(PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
          single_op_run_info->input_value.emplace_back(op_run_info->input_value[4]); // fp16
          single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[4]);
        } 
      } else if (op_run_info->base_op_run_info.op_name == "ReduceLogSumExp") {
        if (cur_input_value.empty()) {
          // No.1
          single_op_run_info->input_value.emplace_back(op_run_info->input_value[0]); // input_x
          single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[0]);
        } else {
          if (base_op_run_info.op_name == "Sub") {
            // No.2
            single_op_run_info->input_value.emplace_back(op_run_info->input_value[0]); // input_x
            single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[0]);
          }
          // No.3, No.5
          single_op_run_info->input_value.emplace_back(cur_input_value.back()); // one_hot_ids
          single_op_run_info->input_value_id.emplace_back(cur_input_value_id.back()); // one_hot_ids
          // single_op_run_info->input_value_id.emplace_back(PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
          if (base_op_run_info.op_name == "ReduceSum") {
            // No.4
            single_op_run_info->input_value.emplace_back(op_run_info->input_value[1]); // axis
            single_op_run_info->input_value_id.emplace_back(op_run_info->input_value_id[1]);
          } else if (base_op_run_info.op_name == "Add") {
            // No.6
            single_op_run_info->input_value.emplace_back(cur_input_value[0]); // x_max
            single_op_run_info->input_value_id.emplace_back(cur_input_value_id.back()); // one_hot_ids
          }
        }
      }

      for (size_t i = 1; i < inputs.size(); i++) {
        auto input_abs = inputs[i]->abstract();
        single_op_run_info->input_abs.push_back(input_abs);
        if (inputs[i]->isa<ValueNode>()) {
          single_op_run_info->input_value.push_back(GetValueNode(inputs[i]));
          single_op_run_info->input_value_id.push_back(PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
        }
      }
      
      single_op_run_info->input_size = single_op_run_info->input_value.size();

      single_op_run_info->op_info = std::string();
      single_op_run_info->out_value_id = std::string();

      // 3. Launch kernel
      GetOutput(single_op_run_info);

      // 4. Do op grad and record op info
      if (enable_async_) {
        grad()->AsyncProcessOpGradInfo(single_op_run_info);
      } else {
        grad()->ProcessOpGradInfo(single_op_run_info);
      }
      
      cur_input_value.emplace_back(single_op_run_info->out_value);
      cur_input_value_id.emplace_back(single_op_run_info->out_value_id);
      
      op_run_info->out_value = single_op_run_info->out_value;
      op_run_info->out_value_id = single_op_run_info->out_value_id;
    }
    return;
  }  // endif CompositeOp
  
  // 3. Run op with selected backend
  if (!op_run_info->output_get_by_infer_value) {
    GetOutput(op_run_info);
  }
  if (!op_run_info->grad_flag) {
    MS_LOG(DEBUG) << "Grad flag is false";
    return;
  }

  // Set forward output flag for release memory,
  // Because tensor address may change, it should set in main thread to ensure consistency.
  PyNativeAlgo::Common::SetForwardOutputFlag(op_run_info->out_value);

  // Const value no need do op grad
  if (op_run_info->output_get_by_infer_value) {
    return;
  }
  // 4. Do op grad and record op info
  if (!is_ms_function_compiling_) {
    grad()->ProcessOpGradInfo(op_run_info);
  }
}

FrontendOpRunInfoPtr ForwardExecutor::GenerateOpRunInfo(const py::args &args) const {
  if (args.size() != static_cast<size_t>(RunOpArgsEnum::PY_ARGS_NUM)) {
    MS_LOG(EXCEPTION) << "Three args are needed by RunOp";
  }
  const auto &op_run_info = std::make_shared<FrontendOpRunInfo>();
  // Used for async run
  op_run_info->grad_flag = grad()->grad_flag();
  op_run_info->custom_bprop_cell_count = grad()->custom_bprop_cell_count();
  op_run_info->base_op_run_info.op_name = args[static_cast<size_t>(RunOpArgsEnum::PY_NAME)].cast<std::string>();
  op_run_info->base_op_run_info.use_dynamic_shape_process =
    grad()->use_dynamic_shape_process() &&
    OpCompiler::GetInstance().NeedEnableDynamicProcess(op_run_info->base_op_run_info.op_name);
  op_run_info->base_op_run_info.lazy_build = lazy_build_;
  PyNativeAlgo::PyParser::SetPrim(op_run_info, args[static_cast<size_t>(RunOpArgsEnum::PY_PRIM)]);
  PyNativeAlgo::PyParser::ParseOpInputByPythonObj(op_run_info, args[static_cast<size_t>(RunOpArgsEnum::PY_INPUTS)]);
  (void)op_run_prim_py_list_.emplace_back(op_run_info->op_prim);
  return op_run_info;
}

void ForwardExecutor::SetCastForInputs(const FrontendOpRunInfoPtr &op_run_info) const {
  MS_EXCEPTION_IF_NULL(op_run_info);
  // No need cast self
  if (op_run_info->base_op_run_info.op_name == prim::kPrimCast->name()) {
    return;
  }
  cast_operation()->DoCast(op_run_info);
}

void ForwardExecutor::ClearNodeAbsMap() const { infer_operation()->ClearNodeAbsCache(); }

void ForwardExecutor::SetNodeAbsMapByValue(const FrontendOpRunInfoPtr &op_run_info) const {
  infer_operation()->SetNodeAbsCacheByValue(op_run_info);
}

void ForwardExecutor::SetNodeAbsMapById(const std::string &id, const abstract::AbstractBasePtr &abs) const {
  infer_operation()->SetNodeAbsCacheById(id, abs);
}

const NodeAbsCache &ForwardExecutor::NodeAbsMap() const { return infer_operation()->node_abs_cache(); }

void ForwardExecutor::InferOutputAbstract(const FrontendOpRunInfoPtr &op_run_info) const {
  infer_operation()->DoInfer(op_run_info);
}

void ForwardExecutor::GetOutput(const FrontendOpRunInfoPtr &op_run_info) {
  // Run op with selected backend, nop is no need run backend
  op_run_info->out_value = RunOpWithBackendPolicy(op_run_info);
  if (op_run_info->out_value->isa<ValueSequence>()) {
    const auto &result_v_list = op_run_info->out_value->cast<ValueSequencePtr>();
    if (result_v_list->size() == 1 && op_run_info->base_op_run_info.abstract != nullptr &&
        !op_run_info->base_op_run_info.abstract->isa<abstract::AbstractSequence>()) {
      op_run_info->out_value = result_v_list->value().front();
    }
  }

  // Not use GetNext abs
  if (op_run_info->base_op_run_info.op_name != kGetNextOpName) {
    op_run_info->out_value_id = PyNativeAlgo::Common::GetIdByValue(op_run_info->out_value);
    SetNodeAbsMapByValue(op_run_info);
  }
}

compile::MindRTBackendPtr ForwardExecutor::GetMindRtBackend(const std::string &device_target) {
  auto iter = mindrt_backends_.find(device_target);
  if (iter == mindrt_backends_.end()) {
    std::lock_guard<std::mutex> guard(pipeline::Resource::GetBackendInitMutex());
    auto backend = std::make_shared<compile::MindRTBackend>("ms", device_target, device_id_);
    MS_EXCEPTION_IF_NULL(backend);
    mindrt_backends_[device_target] = backend;
    return backend;
  } else {
    return iter->second;
  }
}

ValuePtr ForwardExecutor::RunOpWithBackendPolicy(const FrontendOpRunInfoPtr &op_run_info) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  ValuePtr result;
  auto backend_policy = GetBackendPolicy(device_target_);
  if (backend_policy == kMsBackendVmOnly) {
#ifndef ENABLE_TEST
    if (kVmOperators.find(op_run_info->base_op_run_info.op_name) != kVmOperators.end()) {
      result = RunOpInVM(op_run_info);
    } else {
      result = RunOpInMs(op_run_info);
    }
#else
    result = RunOpInVM(op_run_info);
#endif
  }
  return result;
}

ValuePtr ForwardExecutor::RunOpInVM(const FrontendOpRunInfoPtr &op_run_info) const {
  MS_LOG(DEBUG) << "RunOpInVM start";
  MS_EXCEPTION_IF_NULL(op_run_info);
  MS_EXCEPTION_IF_NULL(op_run_info->op_prim);
  op_run_info->run_in_vm = true;
  if (kVmOperators.find(op_run_info->base_op_run_info.op_name) != kVmOperators.end()) {
    std::vector<ValuePtr> result(op_run_info->input_size);
    for (size_t i = 0; i < op_run_info->input_size; i++) {
      auto tensor = op_run_info->input_value[i]->cast<TensorPtr>();
      MS_EXCEPTION_IF_NULL(tensor);
      if (op_run_info->base_op_run_info.op_name == prim::kPrimHookBackward->name() ||
          op_run_info->base_op_run_info.op_name == prim::kPrimCellBackwardHook->name()) {
        // the input object is not a output of forward cnode, eg: parameter
        result[i] = tensor;
      } else {
        // the input object is a output of forward cnode
        auto new_tensor = std::make_shared<tensor::Tensor>(tensor->data_type(), tensor->shape(), tensor->data_ptr());
        new_tensor->set_device_address(tensor->device_address());
        new_tensor->set_sync_status(tensor->sync_status());
        result[i] = new_tensor;
      }
    }
    auto result_v = std::make_shared<ValueTuple>(result);
    MS_LOG(DEBUG) << "RunOpInVM end";
    return result_v;
  }

  MS_EXCEPTION_IF_NULL(op_run_info->op_prim);
  py::list vm_op_inputs = py::list(op_run_info->input_size);
  for (size_t i = 0; i < op_run_info->input_size; ++i) {
    vm_op_inputs[i] = PyNativeAlgo::DataConvert::ValueToPyObj(op_run_info->input_value[i]);
  }
  auto result = op_run_info->op_prim->RunPyComputeFunction(vm_op_inputs);
  if (py::isinstance<py::none>(result)) {
    MS_LOG(EXCEPTION) << "VM op " << op_run_info->base_op_run_info.op_name << " run failed!";
  }
  ValuePtr result_v = PyNativeAlgo::DataConvert::PyObjToValue(result);
  MS_LOG(DEBUG) << "RunOpInVM end";
  if (result_v->isa<ValueSequence>()) {
    return result_v;
  }
  return std::make_shared<ValueTuple>(std::vector{result_v});
}

void ForwardExecutor::CheckIfNeedSyncForHeterogeneous(const std::string &cur_target) {
  if (last_target_ != "Unknown" && last_target_ != cur_target) {
    Sync();
  }
  last_target_ = cur_target;
}

bool ForwardExecutor::CellNotSetMixedPrecision(const FrontendOpRunInfoPtr &op_run_info) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  const auto &cur_cell = forward_cell_stack_.top();
  MS_EXCEPTION_IF_NULL(cur_cell);
  MixedPrecisionType mix_type = cur_cell->GetMixedPrecisionType();
  if (mix_type == kNotSet) {
    return true;
  }
  op_run_info->mix_type = mix_type;
  return false;
}

void ForwardExecutor::ExecuteLazyTask() {
  mindspore::ScopedLongRunning long_running;
  for (const auto &item : mindrt_backends_) {
    MS_EXCEPTION_IF_NULL(item.second);
    item.second->WaitTaskFinish();
  }
}

void ForwardExecutor::PrintPyObjInfo(const py::object &obj, const std::string &str, bool is_cell) const {
  if (is_cell) {
    MS_LOG(DEBUG) << str << " run " << obj.cast<CellPtr>()->ToString();
    return;
  }
  MS_LOG(DEBUG) << str << " run python function " << py::getattr(obj, "__name__").cast<std::string>();
}

void ForwardExecutor::ProcessBeforeNewGraph(const py::object &obj, const py::args &args) {
  bool is_cell = py::isinstance<Cell>(obj);
  if (is_cell) {
    PushForwardCell(obj);
  }
  PrintPyObjInfo(obj, kBegin, is_cell);
  infer_operation()->set_only_single_op_run(false);
}

void ForwardExecutor::ProcessBeforeEndGraph(const py::object &obj, bool is_cell) {
  if (is_cell) {
    PopForwardCell();
  }
  if (!grad()->grad_flag()) {
    PrintPyObjInfo(obj, kEnd, is_cell);
  }

  // Do some finishing work before end graph
  if (IsFirstCell()) {
    // Reset lazy build
    set_lazy_build(false);
    // Finish lazy task
    ExecuteLazyTask();
    if (!grad()->grad_flag()) {
      ClearNodeAbsMap();
    }
  }
}

void ForwardExecutor::ProcessAfterEndGraph(const py::object &obj, bool is_cell) const {
  if (IsFirstCell()) {
    ClearNodeAbsMap();
  }
  PrintPyObjInfo(obj, kEnd, is_cell);
}

std::string ForwardExecutor::GetCurrentDeviceTarget(const PrimitivePtr &op_prim) {
  MS_EXCEPTION_IF_NULL(op_prim);
  const auto &attr_map = op_prim->attrs();
  auto iter = attr_map.find("primitive_target");
  if (iter != attr_map.end()) {
    return GetValue<std::string>(iter->second);
  }
  return device_target_;
}

void ForwardExecutor::Sync() {
  ExecuteLazyTask();

  for (auto &item : mindrt_backends_) {
    MS_EXCEPTION_IF_NULL(item.second);
    item.second->SyncStream();
  }
  op_run_prim_py_list_.clear();
}

void ForwardExecutor::DumpFrontendOpRunInfo(const FrontendOpRunInfoPtr &op_run_info) {
  std::cout << ">>>>>>>> FrontendOpRunInfo:" << std::endl;
  std::cout << " --- BaseOpRunInfo:--- " << std::endl;
  std::cout << "op_name :" << op_run_info->base_op_run_info.op_name << std::endl;
  std::cout << "next_op_name :" << op_run_info->base_op_run_info.next_op_name << std::endl;
  std::cout << "graph_info :" << op_run_info->base_op_run_info.graph_info << std::endl;
  std::cout << "lazy_build :" << op_run_info->base_op_run_info.lazy_build << std::endl;
  std::cout << "input_tensor :[" << std::endl;
  for (auto it : op_run_info->base_op_run_info.input_tensor) {
    std::cout << "    " << it << std::endl;
  }
  std::cout << "]\ninput_mask : " << op_run_info->base_op_run_info.input_mask << std::endl;
  std::cout << op_run_info->base_op_run_info.abstract << std::endl;
  std::cout << " --- End BaseOpRunInfo:--- " << std::endl;

  std::cout << "run_in_vm  " << op_run_info->run_in_vm << std::endl;
  std::cout << "grad_flag  " << op_run_info->grad_flag << std::endl;
  std::cout << "output_get_by_infer_value  " << op_run_info->output_get_by_infer_value << std::endl;
  std::cout << "mix_type  " << op_run_info->mix_type << std::endl;
  std::cout << "input_size  " << op_run_info->input_size << std::endl;
  std::cout << "custom_bprop_cell_count  " << op_run_info->custom_bprop_cell_count << std::endl;
  std::cout << "op_prim  " << op_run_info->op_prim << std::endl;
  std::cout << "out_value  " << op_run_info->out_value << std::endl;
  std::cout << "op_info  " << op_run_info->op_info << std::endl;
  std::cout << "out_value_id  " << op_run_info->out_value_id << std::endl;
  std::cout << "input_abs :[" << std::endl;
  for (auto it : op_run_info->input_abs) {
    std::cout << "    " << it << std::endl;
    std::cout << "      BuildValue = " << it->BuildValue() << "\n";
  }
  std::cout << "]\ninput_value :[" << std::endl;
  for (auto it : op_run_info->input_value) {
    std::cout << "    " << it << " to abs " << it->ToAbstract() << " to str " << it->ToString() << std::endl;
    std::cout << "        DebugSTring = " << it->DumpText() << "\n";
  }
  std::cout << "]\ninput_value_id : " << op_run_info->input_value_id << std::endl;
  std::cout << "<<<<<<<<<< FrontendOpRunInfo:" << std::endl;
}

ValuePtr ForwardExecutor::RunOpInMs(const FrontendOpRunInfoPtr &op_run_info) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  MS_LOG(DEBUG) << "RunOpInMs start";
#if DEBUG
  DumpFrontendOpRunInfo(op_run_info);
#endif
  mindspore::ScopedLongRunning long_running;
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  device_id_ = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  ms_context->set_param<bool>(MS_CTX_ENABLE_PYNATIVE_INFER, true);
  const auto &cur_target = GetCurrentDeviceTarget(op_run_info->op_prim);
  op_run_info->base_op_run_info.device_target = cur_target;
  CheckIfNeedSyncForHeterogeneous(cur_target);
  PyNativeAlgo::DataConvert::GetInputTensor(op_run_info, cur_target);
  // get graph info for checking it whether existing in the cache
  GetSingleOpGraphInfo(op_run_info, cur_target);
  auto backend_op_run_info =
    std::make_shared<BackendOpRunInfo>(op_run_info->base_op_run_info, op_run_info->op_prim.get(), true, false);
#if defined(__APPLE__)
  backend_op_run_info->base_op_run_info.lazy_build = false;
#endif

  VectorRef outputs;
  const auto &cur_mind_rt_backend = GetMindRtBackend(cur_target);
  MS_EXCEPTION_IF_NULL(cur_mind_rt_backend);
  bool use_dynamic_shape_process = op_run_info->base_op_run_info.use_dynamic_shape_process;
  if (use_dynamic_shape_process) {
    backend_op_run_info->op_prim->AddAttr(kAttrMutableKernel, MakeValue(true));
    backend_op_run_info->op_prim->AddAttr(kAttrInputIsDynamicShape, MakeValue(true));
    backend_op_run_info->op_prim->AddAttr(kAttrOutputIsDynamicShape, MakeValue(true));
    cur_mind_rt_backend->RunOpDynamic(backend_op_run_info, &outputs);
  } else {
    cur_mind_rt_backend->RunOp(backend_op_run_info, &outputs);
  }

  if (op_run_info->base_op_run_info.has_dynamic_output) {
    op_run_info->base_op_run_info.abstract = backend_op_run_info->base_op_run_info.abstract;
  }
  const auto &result_v = PyNativeAlgo::DataConvert::VectorRefToValue(outputs);
  ms_context->set_param<bool>(MS_CTX_ENABLE_PYNATIVE_INFER, false);
  MS_LOG(DEBUG) << "RunOpInMs end";
  return result_v;
}

void ForwardExecutor::ClearRes() {
  MS_LOG(DEBUG) << "Clear forward res";
  for (const auto &item : mindrt_backends_) {
    MS_EXCEPTION_IF_NULL(item.second);
    item.second->ClearOpExecutorResource();
  }
  init_ = false;
  lazy_build_ = false;
  ClearNodeAbsMap();
  infer_operation()->ClearPrimAbsList();
  infer_operation()->ClearConstFlagPrimCache();
  std::stack<CellPtr>().swap(forward_cell_stack_);
  mindrt_backends_.clear();
  op_run_prim_py_list_.clear();
}
}  // namespace pynative
}  // namespace mindspore
