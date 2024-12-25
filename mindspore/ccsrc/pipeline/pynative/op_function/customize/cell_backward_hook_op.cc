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

#include "include/common/pybind_api/api_register.h"
#include "pipeline/pynative/grad/grad_utils.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "op_def/auto_generate/gen_ops_def.h"
#include "kernel/functions/auto_grad_guard.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/cell_backward_hook.h"

namespace mindspore::pynative {
py::object ME_EXPORT PyboostCellBackwardHookBase(const PrimitivePtr &prim, const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_CellBackwardHook start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
  op_run_info->signatures = ops::gCellBackwardHook.signatures_;
  static Converter converter(&ops::gCellBackwardHook);
  converter.Parse(args);
  auto input = converter.ToTensorList<py::tuple>(args, kIndex0);

  static auto top_type = PredictOutType(op_run_info);
  auto node = stub::MakeTopNode(top_type);

  GilReleaseWithCheck release_gil;
  op_run_info->stub_output = node.second;
  op_run_info->source_type = converter.source_type();

  DispatchOp(std::make_shared<FrontendTask>(
    [input, prim](const FrontendOpRunInfoPtr &op_run_info) {
      MS_LOG(DEBUG) << "Run frontend task Pyboost_CustomExt start";
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // stub tensor to tensor.
      auto input_tensor_list =
        PyNativeAlgo::Common::ConvertStubNodeToValueTuple(input, true, op_run_info->requires_grad);

      // Create op
      auto op = CREATE_PYBOOST_OP(CellBackwardHook, op_run_info->base_op_run_info.device_target);
      op->set_primitive(prim);
      // Run op
      (void)op->Call(input_tensor_list);

      // Create output value
      auto real_out = PyNativeAlgo::AutoGradUtil::MakeMultiOutput(
        op_run_info->requires_grad, op,
        op_run_info->requires_grad
          ? PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index()
          : 0,
        input_tensor_list);
      // Do auto grad
      if (op_run_info->requires_grad) {
        op_run_info->op_grad_info->op_prim = op->primitive();
        op_run_info->op_grad_info->input_value = {input_tensor_list};
        op_run_info->op_grad_info->out_value = real_out;
        PyNativeAlgo::AutoGradUtil::SetInferOutputToGrad(op_run_info->op_grad_info, op);
        PyNativeAlgo::PyBoost::DoGrad(op, op_run_info->op_grad_info, op_run_info->async_status);
      }

      // Set output value to python
      PyNativeAlgo::PyBoost::UpdateStubOutput(op, op_run_info->stub_output, op->output_abs(), real_out);
      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraph(op);
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      MS_LOG(DEBUG) << "Run frontend task Pyboost_CellBackwardHook end";
    },
    op_run_info));
  MS_LOG(DEBUG) << "Run Pyboost_CellBackwardHook end";
  return node.first;
#else
  return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
#endif
}

py::object ME_EXPORT Pyboost_CellBackwardHook(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, prim->name(),
                                     false, true);
  return PyboostCellBackwardHookBase(prim, args[1]);
}

void RegisterCellBackwardHookFunction(py::module *m) {
  m->def("pyboost_cell_backward_hook", &mindspore::pynative::Pyboost_CellBackwardHook, "cell backward hook op");
}
}  // namespace mindspore::pynative
