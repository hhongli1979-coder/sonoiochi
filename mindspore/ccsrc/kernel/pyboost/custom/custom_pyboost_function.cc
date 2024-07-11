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
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/forward/forward.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pipeline/jit/ps/parse/data_converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "mindspore/core/ops/custom_def/custom_op_def.h"
#include "kernel/pyboost/custom/custom.h"
#include "kernel/pyboost/op_register.h"

namespace mindspore::pynative {

py::object Pyboost_Custom_Base(const PrimitivePtr &prim, const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_Custom start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
  op_run_info->signatures = ops::gCustom.signatures_;
  static Converter converter(&ops::gCustom);
  converter.Parse(args);
  auto tensors = converter.ToTensorList<py::tuple>(args, kIndex0);

  static auto top_type = PredictOutType(op_run_info);
  auto node = stub::MakeTopNode(top_type);
  GilReleaseWithCheck release_gil;
  op_run_info->stub_output = node.second;
  op_run_info->source_type = converter.source_type();
  DispatchOp(std::make_shared<FrontendTask>(
    [tensors](const FrontendOpRunInfoPtr &op_run_info) {
      MS_LOG(DEBUG) << "Run frontend task Pyboost_Custom start";
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // stub tensor to tensor.
      auto tensors_tensor_list =
        PyNativeAlgo::Common::ConvertStubNodeToValueTuple(tensors, true, op_run_info->requires_grad);

      // Create op
      auto op = CREATE_PYBOOST_OP(Custom, op_run_info->base_op_run_info.device_target);

      // Do mixed precision and implicit cast
      static const std::vector<std::vector<size_t>> same_type_table{};
      auto [cast_tensors_tensor_list] =
        PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, tensors_tensor_list);

      // Run op
      (void)op->Call(cast_tensors_tensor_list);

      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_tensors_tensor_list});

      // Update op and op_run_info by op outputs
      PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

      // Do auto grad
      if (op_run_info->requires_grad) {
        PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_tensors_tensor_list});
      }
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      MS_LOG(DEBUG) << "Run frontend task Pyboost_Custom end";
    },
    op_run_info));
  MS_LOG(DEBUG) << "Run Pyboost_Custom end";
  return node.first;
#else
  return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
#endif
}

py::object Pyboost_Custom(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, prim->name(),
                                     false, true);
  return Pyboost_Custom_Base(prim, args[1]);
}

class CustomPrimAdapter : public PrimitiveFunctionAdapter {
 public:
  CustomPrimAdapter() : PrimitiveFunctionAdapter() {}
  ~CustomPrimAdapter() = default;
  std::string name() override { return "Custom"; }
  py::object Call(const py::args &args) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, "Custom",
                                       false, true);
    return Pyboost_Custom_Base(prim::kPrimCustom, args);
  }
};

void RegisterCustomPyBoostFunction(py::module *m) {
  (void)py::class_<CustomPrimAdapter, PrimitiveFunctionAdapter, std::shared_ptr<CustomPrimAdapter>>(*m, "CustomPrim_")
    .def(py::init<>())
    .def("__call__", &CustomPrimAdapter::Call, "Call Custom op.");
  m->def("pyboost_custom", &mindspore::pynative::Pyboost_Custom, "Encrypt the data.");
}

}  // namespace mindspore::pynative

namespace mindspore {
namespace kernel {
namespace pyboost {
template class OpFactory<Custom>;
}
}  // namespace kernel
}  // namespace mindspore
