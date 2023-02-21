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
#include <set>
#include <algorithm>
#include <vector>
#include "pipeline/pynative/pynative_utils.h"
#include "include/common/utils/scoped_long_running.h"
#include "backend/graph_compiler/transform.h"
#include "utils/ms_context.h"
#include "pipeline/pynative/composite/composite_expander.h"
// #include <time.h>

#define USE_COMP_KERNEL true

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
    bool is_composite_op = op_prim->HasAttr(expander::composite::kCompFuncGraph);

    if (tensor_addr != nullptr && !has_hidden_side_effect && !is_composite_op) {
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

std::string ForwardExecutor::device_target() const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  return ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
}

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
  init_ = true;
}

void ForwardExecutor::RunOpForward(const FrontendOpRunInfoPtr &op_run_info) {
  const char *ret = getenv("TIME");
  auto need_time = ret != nullptr ? std::string(ret) : std::string();
  if (!need_time.empty()) {
    std::cout << "--------------------------RunOpForward Start--------------------------\n";
  }
  clock_t start, end_init, end_cast, end_infer, end_extent, end_fw, end_bp;
  start = clock();
  Init();
  end_init = clock();

  MS_EXCEPTION_IF_NULL(op_run_info);
  MS_LOG(DEBUG) << "RunOp name: " << op_run_info->base_op_run_info.op_name;
  // 1.Set cast for inputs
  SetCastForInputs(op_run_info);
  end_cast = clock();

  // 2.Infer output abstract
  InferOutputAbstract(op_run_info);
  // 3. Run op with selected backend
  end_infer = clock();

  bool is_composite_op = op_run_info->op_prim->HasAttr(expander::composite::kCompFuncGraph);
  // bool is_composite_op = op_run_info->op_prim->HasAttr("curr_key");
  
  if (is_composite_op) {
    // if (!op_run_info->op_prim->HasAttr("is_extent_graph")) {
    //   ExtentCompOpFwGraphOutputs(op_run_info);
    // }
    ExtentCompOpFwGraphInputs(op_run_info);
  }
  end_extent = clock();

  if (!op_run_info->output_get_by_infer_value) {
    MS_LOG(ERROR) << "Start GetOutput";
    GetOutput(op_run_info);
    MS_LOG(ERROR) << "End GetOutput";
  } else if (!need_time.empty()) {
    std::cout << "        " << op_run_info->op_prim->name() << " output_get_by_infer_value\n";
  }
  if (is_composite_op) {
    ClearMetaOpInputs(op_run_info);
  }
  end_fw = clock();
  if (!need_time.empty()) {
    std::cout << ">>> InitTime: " << double(end_init - start) / CLOCKS_PER_SEC << "\n";
    std::cout << ">>> CastTime: " << double(end_cast - end_init) / CLOCKS_PER_SEC << "\n";
    std::cout << ">>> InferTime: " << double(end_infer - end_cast) / CLOCKS_PER_SEC << "\n";
    std::cout << ">>> ExtentTime: " << double(end_extent - end_infer) / CLOCKS_PER_SEC << "\n";
    std::cout << ">>> ForwardTime: " << double(end_fw - end_extent) / CLOCKS_PER_SEC << "\n";
    std::cout << "--------------------------RunOpForward End--------------------------\n";
  }

  if (!op_run_info->grad_flag) {
    MS_LOG(ERROR) << "Grad flag is false";
    return;
  }
  // Set forward output flag for release memory,
  // Because tensor address may change, it should set in main thread to ensure consistency.
  PyNativeAlgo::Common::SetForwardOutputFlag(op_run_info->out_value);

  // Const value no need do op grad
  if (op_run_info->output_get_by_infer_value) {
    return;
  }

  // if (is_composite_op) {
  //   const char *ret = getenv("GI");
  //   auto grad_inline = ret != nullptr ? std::string(ret) : std::string();

  //   if (grad_inline == "1") {
  //     CompOpGradInline(op_run_info);
  //   }
  // }  // else: Bprop Expander

  // 4. Do op grad and record op info
  // If ms function is compile, op info will not be find in second training step
  if (!is_ms_function_compiling_ && grad()->custom_bprop_cell_count() <= 0) {
    MS_LOG(ERROR) << "Start Grad";
    grad()->ProcessOpGradInfo(op_run_info);
    MS_LOG(ERROR) << "End Grad";
  }
  end_bp = clock();
  if (!need_time.empty()) {
    std::cout << ">>> BPropTime: " << double(end_bp - end_fw) / CLOCKS_PER_SEC << "\n";
  }
}

void ForwardExecutor::ExtentCompOpFwGraphOutputs(const FrontendOpRunInfoPtr &op_run_info) {
  // auto func_key = GetValue<size_t>(op_run_info->op_prim->GetAttr("curr_key"));
  // auto curr_key = GetValue<std::string>(op_run_info->op_prim->GetAttr("curr_key"));
  // auto func_key = curr_key + "_" + expander::composite::kCompFuncGraph;
  // auto orig_fg = op_run_info->op_prim->GetAttr(func_key)->cast<FuncGraphPtr>();
  auto orig_fg = op_run_info->op_prim->GetAttr(expander::composite::kCompFuncGraph)->cast<FuncGraphPtr>();
  MS_EXCEPTION_IF_NULL(orig_fg);
  MS_EXCEPTION_IF_ZERO("Composite op original output size", orig_fg->get_return()->size());
  size_t orig_out_size = 0;
  // const char *ret = getenv("EXTENT");
  // auto need_extent = ret != nullptr ? std::string(ret) : std::string();
  // if (!need_extent.empty()) {
  if (true) {
    auto extend_fg = InnerOutputExtend(orig_fg);
    MS_EXCEPTION_IF_NULL(orig_fg);
    MS_EXCEPTION_IF_NULL(extend_fg->output());
    auto extend_output_abs = extend_fg->output()->abstract();
    MS_EXCEPTION_IF_NULL(extend_output_abs);
    op_run_info->base_op_run_info.abstract = extend_output_abs;
    // op_run_info->op_prim->set_attr(func_key, extend_fg);
    op_run_info->op_prim->set_attr(expander::composite::kCompFuncGraph, extend_fg);
    op_run_info->op_prim->set_attr("is_extent_graph", MakeValue(true));  // extent graph only once
  } else {
    op_run_info->op_prim->set_attr("is_extent_graph", MakeValue(false));  // extent graph only once
  }
  auto todos = TopoSort(orig_fg->get_return());
  for (auto todo : todos) {
    auto todo_cnode = todo->cast<CNodePtr>();
    if (!todo_cnode || !AnfUtils::IsRealKernel(todo_cnode)) {
      continue;
    }
    auto prim = GetCNodePrimitive(todo);
    if (prim->HasAttr(expander::composite::kOrigOutIdx)) {
      ++orig_out_size;
    }
  }
  MS_LOG(ERROR) << "Set orig out size " << orig_out_size;
  op_run_info->op_prim->set_attr(expander::composite::kOrigOutSize, MakeValue(orig_out_size));
  auto orig_in_size = orig_fg->parameters().size();
  MS_LOG(ERROR) << "Set orig in size " << orig_in_size;
  op_run_info->op_prim->set_attr("orig_in_size", MakeValue(orig_in_size));
}


void ForwardExecutor::ClearMetaOpInputs(const FrontendOpRunInfoPtr &op_run_info) {
  MS_LOG(ERROR) << "ClearMetaOpInputs";
  std::vector<ValuePtr> new_input_value;
  std::vector<AbstractBasePtr> new_input_abs;
  auto orig_in_size = GetValue<size_t>(op_run_info->op_prim->GetAttr("orig_in_size"));
  for (size_t i = 0; i < orig_in_size; ++i) {
    new_input_value.push_back(op_run_info->input_value[i]);
    new_input_abs.push_back(op_run_info->input_abs[i]);
  }
  op_run_info->input_value = new_input_value;
  op_run_info->input_abs = new_input_abs;
  MS_LOG(ERROR) << "Orig in size " << op_run_info->input_size << " new size " << orig_in_size;
  op_run_info->input_size = orig_in_size;
}

void ForwardExecutor::ExtentCompOpFwGraphInputs(const FrontendOpRunInfoPtr &op_run_info) {
  // auto func_key = GetValue<size_t>(op_run_info->op_prim->GetAttr("curr_key"));
  // auto curr_key = GetValue<std::string>(op_run_info->op_prim->GetAttr("curr_key"));
  // auto func_key = curr_key + "_" + expander::composite::kCompFuncGraph;
  // auto orig_fg = op_run_info->op_prim->GetAttr(func_key)->cast<FuncGraphPtr>();
  auto orig_fg = op_run_info->op_prim->GetAttr(expander::composite::kCompFuncGraph)->cast<FuncGraphPtr>();
  MS_EXCEPTION_IF_NULL(orig_fg);
  MS_EXCEPTION_IF_ZERO("Composite op original output size", orig_fg->get_return()->size());
#if 0
  auto orig_in_size = op_run_info->input_size;
#endif
  std::vector<AbstractBasePtr> new_input_abs;
  std::vector<ValuePtr> new_input_value;
  MS_LOG(ERROR) << "Orig input size " << op_run_info->input_size << " abs size " << op_run_info->input_abs.size() << " in size " << op_run_info->input_value.size();
  for (size_t i = 0; i < op_run_info->input_size; ++i) {
#if 0
    if (op_run_info->input_abs[i]->isa<abstract::AbstractSlice>()|| op_run_info->input_abs[i]->isa<abstract::AbstractEllipsis>()) {
      MS_LOG(ERROR) << "Remove slice!!!";
      orig_in_size--;
      continue;
    }
#endif
    new_input_abs.push_back(op_run_info->input_abs[i]);
    new_input_value.push_back(op_run_info->input_value[i]);
  }
  MS_LOG(ERROR) << "Orig Clean input size " << new_input_abs.size();

#if 0
  op_run_info->op_prim->set_attr("orig_in_size", MakeValue(orig_in_size));
#else
  auto orig_in_size = GetValue<size_t>(op_run_info->op_prim->GetAttr("orig_in_size"));
#endif

#if 0
  AnfNodePtrList new_param;
  if (!op_run_info->op_prim->HasAttr("is_extent_input")) {
    new_param = InnerInputExtend(orig_fg);
  } else {
    new_param = orig_fg->parameters();
  }

  MS_LOG(ERROR) << "ExtentCompOpFwGraphInputs: new param size " << new_param.size() << " orig param size " << orig_in_size;

  AnfNodePtrList clean_param;
  for (auto p : new_param) {
    if (!p->abstract() || p->abstract()->isa<abstract::AbstractSlice>() || p->abstract()->isa<abstract::AbstractEllipsis>()) {
      continue;
    }
    clean_param.push_back(p);
  }
#else
  AnfNodePtrList clean_param = orig_fg->parameters();
#endif

  MS_LOG(ERROR) << "clean_param size = " << clean_param.size();
  for (size_t i = orig_in_size; i < clean_param.size(); ++i) {
    auto p = clean_param[i];
    new_input_abs.push_back(p->abstract());
    UpdateInputValue(p, new_input_value);
  }
  MS_LOG(ERROR) << "new input size = " << new_input_abs.size() << " orig input size = " << op_run_info->input_size;
  op_run_info->input_size = new_input_abs.size();
  op_run_info->input_value = new_input_value;
  op_run_info->input_abs = new_input_abs;

  // orig_fg->set_parameters(clean_param);
  // op_run_info->op_prim->set_attr(expander::composite::kCompFuncGraph, orig_fg);
}

void ForwardExecutor::UpdateInputValue(const AnfNodePtr &p, ValuePtrList &new_input_value) {
  if (p->isa<Value>()) {
    new_input_value.push_back( p->cast<ValuePtr>());
  } else if (p->isa<ValueNode>()) {
    new_input_value.push_back(p->cast<ValueNodePtr>()->value());
  } else if (p->isa<ValueTuple>()) {
    new_input_value.push_back(p->cast<ValueTuplePtr>());
  } else if (p->isa<ValueSequence>()) {
    new_input_value.push_back(p->cast<ValueSequencePtr>());
  } else if (p->isa<CNode>()) {
    auto cnode = p->cast<CNodePtr>();
    if (GetCNodePrimitive(cnode)->name() == prim::kMakeTuple) {
      ValuePtrList value_list;
      for (size_t in_i = 1; in_i < cnode->size(); ++in_i) {
        auto in_node = cnode->input(in_i);
        UpdateInputValue(in_node, value_list);
      }
      auto value_tuple = std::make_shared<ValueTuple>(value_list);
      new_input_value.push_back(value_tuple);
    }
  } else {
    MS_LOG(ERROR) << " not a valuenode : ";
  }
}


void ForwardExecutor::CompOpGradInline(const FrontendOpRunInfoPtr &op_run_info) {
  std::unordered_map<AnfNodePtr, ValuePtr> comp_op_data;
  auto expand_fg = op_run_info->op_prim->GetAttr(expander::composite::kCompFuncGraph)->cast<FuncGraphPtr>();
  MS_EXCEPTION_IF_NULL(expand_fg);

  // 1. Load inputs valueptr from FuncGraph's parameters
  auto param = expand_fg->parameters();
  for (size_t i = 0; i < param.size(); ++i) {
    auto p = param[i];
    if (i >= op_run_info->input_value.size()) {
      MS_LOG(ERROR) << "Cannot find " << i << "-th parameter in input value";
      continue;
    }
    comp_op_data[p] = op_run_info->input_value[i];
  }

  // 2. Prepare previsouly launched output valueptr as a list
  ValuePtrList out_value_list;
  if (op_run_info->out_value->isa<ValueSequence>()) {
    auto comp_out = op_run_info->out_value->cast<ValueSequencePtr>();
    out_value_list = comp_out->value();
  } else {
    out_value_list.push_back(op_run_info->out_value);
  }

  size_t op_count = 0;
  auto fw_output = expand_fg->output()->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(fw_output);
  auto todos = fw_output->inputs();
  for (const auto &n : todos) {
    if (!n->isa<CNode>()) {
      continue;
    }
    auto cnode = n->cast<CNodePtr>();
    if (!AnfUtils::IsRealKernel(cnode)) {
      continue;
    }
    auto prim = GetCNodePrimitive(cnode);
    MS_LOG(DEBUG) << "No." << op_count << " cnode " << cnode << " prim: " << GetCNodePrimitive(cnode)->name()
                  << " abstract: " << cnode->abstract();

    const auto &single_op_run_info = GenerateSingleGradRunInfo(op_run_info);
    single_op_run_info->base_op_run_info.op_name = prim->name();
    single_op_run_info->base_op_run_info.abstract = cnode->abstract();
    single_op_run_info->op_prim = std::make_shared<PrimitivePy>(prim->name());

    // Load input value_ptr
    auto inputs = cnode->inputs();
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto input = inputs[i];
      auto in_iter = comp_op_data.find(input);
      if (in_iter == comp_op_data.end()) {
        MS_LOG(ERROR) << "Cannot find " << i << "-th input's value ptr!";
        continue;
      }
      single_op_run_info->input_value.emplace_back(in_iter->second);
      single_op_run_info->input_value_id.emplace_back(
        PyNativeAlgo::Common::GetIdByValue(single_op_run_info->input_value.back()));
    }
    single_op_run_info->input_size = single_op_run_info->input_value.size();
    // Load output value_ptr
    if (op_count + 1 == out_value_list.size()) {
      // FIXME: Last node must use all output, otherwise will get `RuntimeError: The node @kernel_graph_1:sensis a
      // single output node but got index [5`
      single_op_run_info->out_value = op_run_info->out_value;
    } else {
      single_op_run_info->out_value = out_value_list[op_count];
    }
    single_op_run_info->out_value_id = PyNativeAlgo::Common::GetIdByValue(single_op_run_info->out_value);
    comp_op_data[n] = single_op_run_info->out_value;

    // DumpFrontendOpRunInfo(single_op_run_info);

    // 3. Do op grad and record op info
    // FIXME: always make `enable_async_=true`, any risk?
    if (enable_async_) {
      grad()->AsyncProcessOpGradInfo(single_op_run_info);
    } else {
      grad()->ProcessOpGradInfo(single_op_run_info);
    }

    // 4. Save current op's output valueptr
    if (op_count >= out_value_list.size()) {
      MS_LOG(ERROR) << "Cannot find " << op_count << "-th cnode in output value";
      continue;
    }
    ++op_count;
  }
}

FrontendOpRunInfoPtr ForwardExecutor::GenerateSingleGradRunInfo(const FrontendOpRunInfoPtr &comp_op_run_info) {
  BaseOpRunInfo base_op_run_info;
  base_op_run_info.next_op_name = std::string();
  base_op_run_info.graph_info = std::string();
  base_op_run_info.device_target = comp_op_run_info->base_op_run_info.device_target;
  base_op_run_info.lazy_build = comp_op_run_info->base_op_run_info.lazy_build;
  base_op_run_info.use_dynamic_shape_process = comp_op_run_info->base_op_run_info.use_dynamic_shape_process;
  base_op_run_info.is_mixed_precision_cast = comp_op_run_info->base_op_run_info.is_mixed_precision_cast;
  const auto &single_op_run_info = std::make_shared<FrontendOpRunInfo>();
  single_op_run_info->base_op_run_info = base_op_run_info;
  single_op_run_info->grad_flag = comp_op_run_info->grad_flag;
  single_op_run_info->run_in_vm = comp_op_run_info->run_in_vm;
  single_op_run_info->output_get_by_infer_value = comp_op_run_info->output_get_by_infer_value;
  single_op_run_info->mix_type = comp_op_run_info->mix_type;
  single_op_run_info->op_info = std::string();
  return single_op_run_info;
}

FrontendOpRunInfoPtr ForwardExecutor::GenerateOpRunInfo(const py::args &args) const {
  if (args.size() != static_cast<size_t>(RunOpArgsEnum::PY_ARGS_NUM)) {
    MS_LOG(EXCEPTION) << "Three args are needed by RunOp";
  }
  const auto &op_run_info = std::make_shared<FrontendOpRunInfo>();
  // Used for async run
  op_run_info->grad_flag = grad()->grad_flag();
  op_run_info->base_op_run_info.use_dynamic_shape_process = grad()->use_dynamic_shape_process();
  op_run_info->base_op_run_info.op_name = args[static_cast<size_t>(RunOpArgsEnum::PY_NAME)].cast<std::string>();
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
  auto backend_policy = GetBackendPolicy(device_target());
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
  return device_target();
}

void ForwardExecutor::Sync() {
  ExecuteLazyTask();

  for (auto &item : mindrt_backends_) {
    MS_EXCEPTION_IF_NULL(item.second);
    item.second->SyncStream();
  }
  op_run_prim_py_list_.clear();
}

ValuePtr ForwardExecutor::RunOpInMs(const FrontendOpRunInfoPtr &op_run_info) {
  MS_EXCEPTION_IF_NULL(op_run_info);
  MS_LOG(DEBUG) << "RunOpInMs start";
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
  is_ms_function_compiling_ = false;
  ClearNodeAbsMap();
  infer_operation()->ClearPrimAbsList();
  infer_operation()->ClearConstFlagPrimCache();
  std::stack<CellPtr>().swap(forward_cell_stack_);
  mindrt_backends_.clear();
  op_run_prim_py_list_.clear();
}
}  // namespace pynative
}  // namespace mindspore
