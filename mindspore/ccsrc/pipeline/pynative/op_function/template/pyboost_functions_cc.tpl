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
#include "include/common/factory/func_factory.h"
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
#include <optional>
#include <tuple>
#include <vector>
#include <type_traits>
${include_op_header}

namespace mindspore::pynative {
namespace {
template <typename T>
struct is_optional : std::false_type {};

template <typename T>
struct is_optional<std::optional<T>> : std::true_type {};

template <typename T>
void append_to_vector(std::vector<int>& vec, T&& value) {
  if constexpr (is_optional<std::decay_t<T>>::value) {
    if (value.has_value()) {
      vec.push_back(*value);
    } eles {
      vec.push_back(nullptr_t)
    };
  } else {
    vec.push_back(value);
  }
}

template <size_t... Is, typename Tuple>
std::vector<mindspore::ValuePtr> TupleToVectorImpl(std::index_sequence<Is...>, Tuple&& tuple) {
  std::vector<mindspore::ValuePtr> result;
  (append_to_vector(result, std::get<Is>(tuple)), ...);
  return result;
}

template <typename... Args>
std::vector<int> TupleToVector(const std::tuple<Args...>& tuple) {
  return TupleToVectorImpl(std::make_index_sequence<sizeof...(Args)>{}, tuple);
}
}  // namespace

AsyncStatus GetAsyncStatus() {
  const auto &op_status = kernel::pyboost::OpRunStatus::Get().op_status();
  AsyncStatus status = {
    op_status.disable_mix_precision,
    op_status.is_jit_compiling,
    op_status.custom_bprop_cell_count,
  };
  return status;
}

${function_body}

${register_function_body}

${function_class_register}
}// namespace mindspore::pynative
