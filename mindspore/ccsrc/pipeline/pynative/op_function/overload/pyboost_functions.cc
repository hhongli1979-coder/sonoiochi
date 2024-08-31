//
// Created by jojo on 24-9-3.
//

#include "include/common/pybind_api/api_register.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/forward/forward.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pipeline/jit/ps/parse/data_converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_def.h"
#include "mindspore/ops/kernel/common/pyboost/auto_generate/pow.h"

namespace mindspore::pynative {
void PowTensorTensorDiapatcher(const ValuePtr &input, const ValuePtr &exponent,
                               const FrontendOpRunInfoPtr &op_run_info) {
  DispatchOp(std::make_shared<FrontendTask>(
    [input, exponent](const FrontendOpRunInfoPtr &op_run_info) {
      MS_LOG(DEBUG) << "Run frontend task Pyboost_Pow start";
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // stub tensor to tensor.
      auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
      auto exponent_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(exponent, true, op_run_info->requires_grad);

      // Create op
      auto op = CREATE_PYBOOST_OP(Pow, op_run_info->base_op_run_info.device_target);

      // Do mixed precision and implicit cast
      static const std::vector<std::vector<size_t>> same_type_table{{0, 1}};
      auto [cast_input_tensor, cast_exponent_tensor] =
        PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<1>(op_run_info, same_type_table, input_tensor, exponent_tensor);

      // Run op
      (void)op->Call(cast_input_tensor, cast_exponent_tensor);

      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_exponent_tensor});

      // Update op and op_run_info by op outputs
      PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

      // Do auto grad
      if (op_run_info->requires_grad) {
        PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_exponent_tensor});
      }
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      MS_LOG(DEBUG) << "Run frontend task Pyboost_Pow end";
    },
    op_run_info));
}

void PowTensorScalarDispatcher(const ValuePtr &input, const ScalarPtr &exponent,
                               const FrontendOpRunInfoPtr &op_run_info) {
  DispatchOp(std::make_shared<FrontendTask>(
    [input, exponent](const FrontendOpRunInfoPtr &op_run_info) {
      MS_LOG(DEBUG) << "Run frontend task Pyboost_Pow start";
      auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

      // stub tensor to tensor.
      auto input_tensor = PyNativeAlgo::Common::ConvertStubNodeToTensor(input, true, op_run_info->requires_grad);
      // exponent is scalar, no need to convert.

      // Create op
      auto op = CREATE_PYBOOST_OP(Pow, op_run_info->base_op_run_info.device_target);

      // Do mixed precision and implicit cast
      static const std::vector<std::vector<size_t>> same_type_table{};
      auto [cast_input_tensor, cast_exponent] =
        PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor, exponent);

      // Run op
      //// create new Call functions
      // virtual tensor::BaseTensorPtr Pow::Call(const BaseTensorPtr &input_tensor,
      //                                         const ScalarPtr &exponent_tensor) = 0;
      (void)op->Call(cast_input_tensor, cast_exponent);

      // Data sync in mix mode(Graph and PyNative)
      PyNativeAlgo::PyBoost::DataSyncForGraph(op, {cast_input_tensor, cast_exponent});

      // Update op and op_run_info by op outputs
      PyNativeAlgo::PyBoost::UpdateOpRunInfo(op, op_run_info);

      // Do auto grad
      if (op_run_info->requires_grad) {
        PyNativeAlgo::PyBoost::DoGrad(op, op_run_info, {cast_input_tensor, cast_exponent});
      }
      kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

      MS_LOG(DEBUG) << "Run frontend task Pyboost_Pow end";
    },
    op_run_info));
}

// like torch THPVariable_xxx
py::object Pyboost_Pow_Base(const PrimitivePtr &prim, const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_Pow start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim, args);
  op_run_info->signatures = ops::gPow.signatures_;
  static Converter converter(&ops::gPow);
  converter.Parse(args);
  static auto top_type = PredictOutType(op_run_info);
  auto node = stub::MakeTopNode(top_type);
  GilReleaseWithCheck release_gil;
  op_run_info->stub_output = node.second;
  op_run_info->source_type = converter.source_type();

  static PythonArgParser parser({
    "pow(Tensor input, Tensor exponent)",
    "pow(Scalar self, Tensor exponent)",
    "pow(Tensor input, Scalar exponent)",
  });
  parser.parser(args, converter);
  switch (converter.idx){
    case 0: {
      // pow(Tensor self, Tensor exponent) -> Tensor
      auto input = converter.ToTensor(args, kIndex0);
      auto exponent = converter.ToTensor(args, kIndex1);
      PowTensorTensorDiapatcher(input, exponent, op_run_info);
    }
    case 1: {
      // pow(Tensor self, Scalar exponent) -> Tensor
      auto input = convert.ToTensor(args, kIndex0);
      auto exponent = converter.ToScalar(args, kIndex1);
      PowTensorScalarDispatcher(input, exponent, op_run_info);
    }
    case 2: {
      // pow(Scalar self, Tensor exponent) -> Tensor
      auto input = convert.ToScalar(args, kIndex0);
      auto exponent = converter.ToTensor(args, kIndex1);
      PowScalarTensorDispatcher(input, exponent, op_run_info);
    }
  }
  MS_LOG(DEBUG) << "Run Pyboost_Pow end";
  return node.first;
#else
  return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
#endif
}
}  // namespace mindspore::pynative
