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
#include "runtime/pynative/op_function/pyboost_grad_functions.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/pynative/op_function/value_converter.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "runtime/pynative/op_function/pyboost_grad_functions.h"
#include "backend/graph_compiler/vmimpl.h"
#include "include/common/utils/python_adapter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "kernel/pyboost/custom/custom.h"

namespace mindspore::runtime {
void Pyboost_Custom(OpRunnerInfo* op_runner_info, VectorRef *op_outputs) {
  MS_EXCEPTION_IF_NULL(op_runner_info);
  // Create op
  auto op = CREATE_PYBOOST_OP(Custom, op_runner_info->device_target);
  op->set_primitive(op_runner_info->prim);

  // Run op
  auto tensors = ValueConverter::ToValueTuple(op_runner_info->inputs, kIndex0);
  tensors = ValueConverter::ContiguousTensorValue(op_runner_info, tensors);
  (void)op->Call(tensors);
  if (op->output_value_simple_info() != nullptr) {
    op_runner_info->output_value_simple_info = op->output_value_simple_info();
  } else {
    MS_EXCEPTION_IF_NULL(op->output_abs());
    op_runner_info->output_abs = op->output_abs();
  }
  MS_EXCEPTION_IF_NULL(op_outputs);
  (void)std::transform(op->outputs().begin(), op->outputs().end(), std::back_inserter(*op_outputs),
                       [] (const auto &item) {return item;});
}
MS_REG_PYBOOST_GRAD_OP(Custom, mindspore::runtime::Pyboost_Custom);
}