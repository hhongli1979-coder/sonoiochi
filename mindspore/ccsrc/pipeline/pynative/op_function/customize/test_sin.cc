//
// Created by jojo on 25-2-15.
//
#include "pipeline/pynative/op_function/auto_generate/pyboost_functions.h"
#include "include/common/pybind_api/api_register.h"
#include "include/common/utils/tensor_py.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/grad/grad_utils.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "op_def/auto_generate/gen_ops_def.h"
#include "pybind_api/hal/comm_handle_py.h"
#include "pybind_api/ir/tensor_register/auto_generate/tensor_func_utils.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "mindspore/ops/kernel/functions/auto_grad_guard.h"
#include "mindspore/ops/kernel/functions/auto_generate/functions.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/sin.h"
#include "pipeline/pynative/op_function/customize/test_sin.h"
#include "runtime/pipeline/exception.h"
#include "include/common/utils/tensor_utils.h"

namespace mindspore::pynative {
py::object ME_EXPORT Pyboost_Sin_Base_New(const PrimitivePtr &prim, const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_Sin start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
  op_run_info->signatures = ops::gSin.signatures_;
  static Converter converter(&ops::gSin);
  converter.Parse(args);
  auto input = converter.ToTensor(args, kIndex0);

  op_run_info->source_type = converter.source_type();

  auto output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(output);

  DispatchOp(std::make_shared<FrontendPromiseTask>(
    [input, prim, promises](const FrontendOpRunInfoPtr &op_run_info) {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, true);

      // Do mixed precision and implicit cast
      static const std::vector<std::vector<size_t>> same_type_table{};
      auto [cast_input_tensor] =
        PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

      kernel::pyboost::OpRunStatus::Get().set_run_info(kernel::pyboost::OpStatus(
        op_run_info->async_status.disable_mix_precision, op_run_info->async_status.is_jit_compiling,
        op_run_info->async_status.custom_bprop_cell_count, op_run_info->base_op_run_info.device_target));
      kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);

      auto outputs = kernel::pyboost::sin(cast_input_tensor);
      auto op = kernel::pyboost::OpRunStatus::Get().GetLastOp();
      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraph(op);
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      tensor::SetPromise(promises, outputs);
    },
    [promises]() { tensor::SetException(promises); }, op_run_info));

  MS_LOG(DEBUG) << "Run Pyboost_Sin end";
  return py::reinterpret_steal<py::object>(TransformOutput(output));
#else
  return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
#endif
}

py::object ME_EXPORT Pyboost_Sin_New(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, prim->name(),
                                     false, true);
  return Pyboost_Sin_Base_New(prim, args[1]);
}

class ME_EXPORT SinPrimAdapterNew : public PrimitiveFunctionAdapter {
 public:
  SinPrimAdapterNew() : PrimitiveFunctionAdapter() {}
  ~SinPrimAdapterNew() = default;
  std::string name() override { return "Sin"; }
  py::object Call(const py::list &args) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, "Sin", false,
                                       true);
    return Pyboost_Sin_Base_New(prim::kPrimSin, args);
  }
};

py::object ME_EXPORT Pyboost_Cummax_Base_New(const PrimitivePtr &prim, const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_Cummax start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
  op_run_info->signatures = ops::gCummax.signatures_;
  static Converter converter(&ops::gCummax);
  converter.Parse(args);
  auto input = converter.ToTensorPtr(args, kIndex0, op_run_info->requires_grad);
  auto axis = converter.ToInt(args, kIndex1);

  op_run_info->source_type = converter.source_type();

  auto py_outputs = tensor::MakeTuple<tensor::TensorWrapper, 2>();
  auto promises = tensor::TransformPromise(py_outputs);

  DispatchOp(std::make_shared<FrontendTask>(
    [input, axis, prim, promises](const FrontendOpRunInfoPtr &op_run_info) {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // Do mixed precision and implicit cast
      static const std::vector<std::vector<size_t>> same_type_table{};
      auto [cast_input_tensor, cast_axis] =
        PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input, axis);

      kernel::pyboost::OpRunStatus::Get().set_run_info(kernel::pyboost::OpStatus(
        op_run_info->async_status.disable_mix_precision, op_run_info->async_status.is_jit_compiling,
        op_run_info->async_status.custom_bprop_cell_count, op_run_info->base_op_run_info.device_target));
      kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);

      auto outputs = kernel::pyboost::cummax(cast_input_tensor, cast_axis);
      auto op = kernel::pyboost::OpRunStatus::Get().GetLastOp();
      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraph(op);
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      tensor::SetPromise(promises, outputs);
    },
    op_run_info));

  MS_LOG(DEBUG) << "Run Pyboost_Cummax end";
  return py::reinterpret_steal<py::object>(tensor::TransformOutput(py_outputs));
#else
  return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
#endif
}

py::object ME_EXPORT Pyboost_Cummax_New(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, prim->name(),
                                     false, true);
  return Pyboost_Cummax_Base_New(prim, args[1]);
}

class ME_EXPORT CummaxPrimAdapterNew : public PrimitiveFunctionAdapter {
 public:
  CummaxPrimAdapterNew() : PrimitiveFunctionAdapter() {}
  ~CummaxPrimAdapterNew() = default;
  std::string name() override { return "CummaxNew"; }
  py::object Call(const py::list &args) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, "CummaxNew",
                                       false, true);
    return Pyboost_Cummax_Base_New(prim::kPrimCummax, args);
  }
};

void RegisterManualFunction(py::module *m) {
  (void)py::class_<SinPrimAdapterNew, PrimitiveFunctionAdapter, std::shared_ptr<SinPrimAdapterNew>>(*m, "SinNewPrim_")
    .def(py::init<>())
    .def("__call__", &SinPrimAdapterNew::Call, "Call Abs op.");
  m->def("pyboost_sin_new", &mindspore::pynative::Pyboost_Sin_New, "Encrypt the data.");

  (void)py::class_<CummaxPrimAdapterNew, PrimitiveFunctionAdapter, std::shared_ptr<CummaxPrimAdapterNew>>(
    *m, "CummaxPrimNew_")
    .def(py::init<>())
    .def("__call__", &CummaxPrimAdapterNew::Call, "Call Cummax op.");
  m->def("pyboost_cummax_new", &mindspore::pynative::Pyboost_Cummax_New, "Encrypt the data.");
}
}  // namespace mindspore::pynative
