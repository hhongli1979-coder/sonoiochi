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
#include "pynative/grad/grad_utils.h"
#include "pynative/pynative_utils.h"
#include "pynative/op_function/converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pynative/predict_out_type_map.h"
#include "pynative/forward/forward_task.h"
#include "include/common/utils/tensor_utils.h"
#include "op_def/auto_generate/gen_ops_def.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"
#include "mindspore/ccsrc/pyboost/functions/base.h"
#include "mindspore/ccsrc/pyboost/auto_generate/reshape.h"
#include "mindspore/ccsrc/pyboost/customize/reshape_simple.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "pynative/op_function/customize/direct_ops.h"

namespace mindspore::pynative {
py::object Pyboost_Reshape_Simple_Save(const py::list &args) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     "ReshapeSimple", false, true);
  MS_LOG(DEBUG) << "Run Pyboost_Reshape_Simple start";
  static Converter converter(&ops::gReshape);
  converter.Parse(args);
  auto input = converter.ToTensor(args, kIndex0);
  const auto &shape = converter.ToIntVector(args, kIndex1);
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim::kPrimReshape);
  op_run_info->signatures = ops::gReshape.signatures_;
  op_run_info->source_type = converter.source_type();
  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(py_output);

  DispatchOp(std::make_shared<FrontendPromiseTask>(
    [input, shape, promises](const FrontendOpRunInfoPtr &op_run_info) {
      MS_LOG(DEBUG) << "Run frontend task Pyboost_Reshape_Simple start";
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // stub tensor to tensor.
      auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, op_run_info->requires_grad);

      kernel::pyboost::OpRunStatus::Get().set_run_info(kernel::pyboost::OpStatus(
        op_run_info->async_status.disable_mix_precision, op_run_info->async_status.is_jit_compiling,
        op_run_info->async_status.custom_bprop_cell_count, op_run_info->base_op_run_info.device_target));
      kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);

      // Run op
      auto output = kernel::pyboost::ReshapeSimpleCustomize_Save(
        runtime::OpRunner::GetDeviceContext(op_run_info->base_op_run_info.device_target),
        op_run_info->base_op_run_info.stream_id, input_tensor, shape);

      // Set output value and grad info
      auto real_out = PyNativeAlgo::AutoGradUtil::MakeOutputNew(
        op_run_info->requires_grad, output,
        op_run_info->requires_grad
          ? PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index()
          : 0,
        input_tensor);

      // Do auto grad
      if (op_run_info->requires_grad) {
        static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gReshape);
        auto grad_info = std::make_shared<OpGradInfo>(op_type, prim::kPrimReshape,
                                                      std::vector<ValuePtr>{input_tensor, kNone}, real_out);
        grad_info->output_value_simple_info = mindspore::kernel::pyboost::CreateOutputSimpleInfoNew(output);
        grad_info->output_value_simple_info->is_tuple_output_ = false;
        PyNativeAlgo::PyBoost::DoGradNew(grad_info, op_run_info->async_status);
      }
      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraphNew(output);
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);
      tensor::SetPromise(promises, output);
    },
    [promises]() { tensor::SetException(promises); }, op_run_info));
  MS_LOG(DEBUG) << "Run Pyboost_Reshape_Simple end";
  return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_output));
}

py::object Pyboost_Reshape_Simple(const py::list &args) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     "ReshapeSimple", false, true);
  MS_LOG(DEBUG) << "Run Pyboost_Reshape_Simple start";
  static Converter converter(&ops::gReshape);
  converter.Parse(args);
  auto input = converter.ToTensor(args, kIndex0);
  const auto &shape = converter.ToIntVector(args, kIndex1);

  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(py_output);

  pynative::DispatchOp(std::make_shared<pynative::PassthroughFrontendTask>(
    [input, shape, promises]() {
      auto requires_grad = GradState::Get().RequiresGrad();
      MS_LOG(DEBUG) << "Run frontend task Pyboost_Reshape_Simple start";
      // stub tensor to tensor.
      auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, false, requires_grad);
      // Run op
      auto output = kernel::pyboost::ReshapeSimpleCustomize(input_tensor, shape);
      // Set output value and grad info
      auto real_out = PyNativeAlgo::AutoGradUtil::MakeOutputNew(
        requires_grad, output,
        requires_grad ? PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor()->top_cell()->op_index() : 0,
        input_tensor);
      tensor::SetPromise(promises, output);
    },
    [promises]() { tensor::SetException(promises); }));
  MS_LOG(DEBUG) << "Run Pyboost_Reshape_Simple end";
  return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_output));
}
}  // namespace mindspore::pynative
