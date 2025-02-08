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
#include "pipeline/pynative/op_function/auto_generate/pyboost_functions.h"
#include "include/common/pybind_api/api_register.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/grad/grad_utils.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pipeline/pynative/predict_out_type_map.h"
#include "pipeline/pynative/forward/forward_task.h"
#include "op_def/auto_generate/gen_ops_def.h"
#include "pybind_api/hal/comm_handle_py.h"
#include "pybind_api/ir/tensor_register/tensor_func_reg.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "mindspore/ops/kernel/functions/auto_grad_guard.h"
#include "mindspore/ops/kernel/functions/auto_generate/functions.h"
#include "pipeline/pynative/op_function/manual_sin.h"

namespace mindspore::pynative {
py::object ME_EXPORT Pyboost_Manual_Sin_Base(const py::list &args) {
#ifndef ENABLE_TEST
  MS_LOG(DEBUG) << "Run Pyboost_Sin start";
  auto op_run_info = PyNativeAlgo::PyBoost::Init(prim::kPrimSin, args);
  op_run_info->signatures = ops::gSin.signatures_;
  static Converter converter(&ops::gSin);
  converter.Parse(args);

  // input
  auto input_variant = converter.ToTensorPy(args, kIndex0);

  // output
  PyObject *output = tensor::TensorPyUtils::MakeEmptyTensor();

  auto promise = tensor::TensorPyUtils::GetPromise(output);

  std::vector<std::promise<tensor::BaseTensorPtr>> promises;
  promises.emplace_back(std::move(promise));

  {
    GilReleaseWithCheck release_gil;
    op_run_info->source_type = converter.source_type();
    DispatchOp(
        std::make_shared<PyBoostFrontendTask>(
            [input_variant](const FrontendOpRunInfoPtr &op_run_info,
                const std::vector<std::promise<tensor::BaseTensorPtr>> &tps) {
              MS_LOG(DEBUG) << "Run frontend task Pyboost_Sin start";
              auto old_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
              kernel::pyboost::PyBoostUtils::set_cur_stream_id(op_run_info->base_op_run_info.stream_id);

              BaseTensorPtr input_tensor;
              if (input_variant.future_tensor != nullptr) {
                input_tensor = input_variant.future_tensor->GetValue();
              } else {
                input_tensor = input_variant.base_tensor;
              }

              // Do mixed precision and implicit cast
              static const std::vector<std::vector<size_t>> same_type_table{};
              auto [cast_input_tensor] = PyNativeAlgo::PyBoost::SetPyBoostCastForInputs<0>(op_run_info, same_type_table, input_tensor);

              kernel::pyboost::OpRunStatus::Get().set_run_info(
                  kernel::pyboost::OpStatus(op_run_info->async_status.disable_mix_precision,
                                            op_run_info->async_status.is_jit_compiling,
                                            op_run_info->async_status.custom_bprop_cell_count,
                                            op_run_info->base_op_run_info.device_target));
              kernel::pyboost::RequireGradGuard require_grad_guard(op_run_info->requires_grad);

              auto outputs = kernel::pyboost::sin(cast_input_tensor);
              auto op = kernel::pyboost::OpRunStatus::Get().GetLastOp();

              // update output

              // Data sync in mix mode(Graph and PyNative)
              PyNativeAlgo::PyBoost::DataSyncForGraph(op);
              kernel::pyboost::PyBoostUtils::set_cur_stream_id(old_stream_id);

              MS_LOG(DEBUG) << "Run frontend task Pyboost_Sin end";
            },
            op_run_info, std::move(promises)
        )
    );
    MS_LOG(DEBUG) << "Run Pyboost_Sin end";
  }
  return py::reinterpret_steal<py::object>(output);
#else
  return PyNativeAlgo::PyBoost::RunPyFunction(prim, args);
#endif
}
}// namespace mindspore::pynative
