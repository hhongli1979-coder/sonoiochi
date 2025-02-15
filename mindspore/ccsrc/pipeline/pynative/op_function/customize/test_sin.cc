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

namespace mindspore::pynative {
py::object ME_EXPORT Pyboost_Sin_Base_New(const PrimitivePtr &prim, const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_Sin start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
  op_run_info->signatures = ops::gSin.signatures_;
  static Converter converter(&ops::gSin);
  converter.Parse(args);
  auto input = converter.ToTensorPtr(args, kIndex0, op_run_info->requires_grad);

  op_run_info->source_type = converter.source_type();

  auto output = tensor::MakeTuple<tensor::TensorWrapper, 1>();
  auto promises = tensor::TransformPromise(output);

  DispatchOp(std::make_shared<FrontendTask>(
    [input, prim, promises](const FrontendOpRunInfoPtr &op_run_info) {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // Do mixed precision and implicit cast
      static const std::vector<std::vector<size_t>> same_type_table{};
      auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input);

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
    op_run_info));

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

py::object ME_EXPORT Pyboost_BatchNormExt_Base_New(const PrimitivePtr &prim, const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_BatchNormExt start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
  op_run_info->signatures = ops::gBatchNormExt.signatures_;
  static Converter converter(&ops::gBatchNormExt);
  converter.Parse(args);
  auto input = converter.ToTensorPtr(args, kIndex0, op_run_info->requires_grad);
  auto weight = converter.ToTensorPtr(args, kIndex1, op_run_info->requires_grad);
  auto bias = converter.ToTensorPtr(args, kIndex2, op_run_info->requires_grad);
  auto running_mean = converter.ToTensorPtrOptional(args, kIndex3, op_run_info->requires_grad);
  auto runnning_var = converter.ToTensorPtrOptional(args, kIndex4, op_run_info->requires_grad);
  auto training = converter.ToBool(args, kIndex5);
  auto momentum = converter.ToFloat(args, kIndex6);
  auto epsilon = converter.ToFloat(args, kIndex7);

  op_run_info->source_type = converter.source_type();

  auto output = tensor::MakeTuple<tensor::TensorWrapper, 3>();
  auto promises = tensor::TransformPromise(output);

  DispatchOp(std::make_shared<FrontendTask>(
    [input, weight, bias, running_mean, runnning_var, training, momentum, epsilon,
     prim, promises](const FrontendOpRunInfoPtr &op_run_info) {
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // Do mixed precision and implicit cast
      static const std::vector<std::vector<size_t>> same_type_table{};
      auto [cast_input_tensor, cast_weight_tensor, cast_bias_tensor, cast_running_mean_optional,
            cast_runnning_var_optional, cast_training, cast_momentum, cast_epsilon] =
        PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input, weight, bias,
                                                          running_mean, runnning_var, training, momentum, epsilon);

      kernel::pyboost::OpRunStatus::Get().set_run_info(kernel::pyboost::OpStatus(
        op_run_info->async_status.disable_mix_precision, op_run_info->async_status.is_jit_compiling,
        op_run_info->async_status.custom_bprop_cell_count, op_run_info->base_op_run_info.device_target));
      kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);

      auto outputs = kernel::pyboost::batch_norm_ext(cast_input_tensor, cast_weight_tensor, cast_bias_tensor,
                                                     cast_running_mean_optional, cast_runnning_var_optional,
                                                     cast_training, cast_momentum, cast_epsilon);
      auto op = kernel::pyboost::OpRunStatus::Get().GetLastOp();
      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraph(op);
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      tensor::SetPromise(promises, outputs);
    },
    op_run_info));
  MS_LOG(DEBUG) << "Run Pyboost_BatchNormExt end";
  return py::reinterpret_steal<py::object>(TransformOutput(output));
#else
  return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
#endif
}

py::object ME_EXPORT Pyboost_BatchNormExt_New(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp, prim->name(),
                                     false, true);
  return Pyboost_BatchNormExt_Base_New(prim, args[1]);
}

class ME_EXPORT BatchNormExtPrimAdapterNew : public PrimitiveFunctionAdapter {
 public:
  BatchNormExtPrimAdapterNew() : PrimitiveFunctionAdapter() {}
  ~BatchNormExtPrimAdapterNew() = default;
  std::string name() override { return "BatchNormExt"; }
  py::object Call(const py::list &args) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                       "BatchNormExt", false, true);
    return Pyboost_BatchNormExt_Base_New(prim::kPrimBatchNormExt, args);
  }
};

void RegisterManualFunction(py::module *m) {
  (void)py::class_<SinPrimAdapterNew, PrimitiveFunctionAdapter, std::shared_ptr<SinPrimAdapterNew>>(*m, "SinNewPrim_")
    .def(py::init<>())
    .def("__call__", &SinPrimAdapterNew::Call, "Call Abs op.");
  m->def("pyboost_sin_new", &mindspore::pynative::Pyboost_Sin_New, "Encrypt the data.");

  (void)py::class_<BatchNormExtPrimAdapterNew, PrimitiveFunctionAdapter, std::shared_ptr<BatchNormExtPrimAdapterNew>>(
    *m, "BatchNormExtPrimNew_")
    .def(py::init<>())
    .def("__call__", &BatchNormExtPrimAdapterNew::Call, "Call BatchNormExt op.");
  m->def("pyboost_batch_norm_ext_new", &mindspore::pynative::Pyboost_BatchNormExt_New, "Encrypt the data.");
}
}  // namespace mindspore::pynative
