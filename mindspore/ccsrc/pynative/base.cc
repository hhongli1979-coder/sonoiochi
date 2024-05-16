/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "mindspore/ccsrc/pynative/base.h"

namespace mindspore {
namespace pynative {
std::string GradParam::DebugString() {
  std::ostringstream oss;
  oss << "Grad param str: ";
  oss << "\n";
  oss << "op name: " << (op_grad_info->op_prim != nullptr ? op_grad_info->op_prim->ToString() : "") << "\n";
  oss << "op attrs: " << (op_grad_info->op_prim != nullptr ? op_grad_info->op_prim->GetAttrsText() : "") << "\n";
  oss << "op inputs: "
      << "\n";
  for (size_t i = 0; i < op_grad_info->input_value.size(); ++i) {
    oss << "the " << i << "\'th input value: " << op_grad_info->input_value[i]->ToString();
  }
  for (size_t i = 0; i < op_grad_info->input_value_grad_type.size(); ++i) {
    oss << "the " << i << "\'th input type: " << op_grad_info->input_value_grad_type[i] << "\n";
  }
  oss << "op output: value: " << op_grad_info->out_value->ToString() << "\n";
  for (size_t i = 0; i < op_grad_info->input_abs.size(); ++i) {
    oss << "op input abstract " << op_grad_info->input_abs[i]->ToString() << "\n";
  }
  if (op_grad_info->out_abs != nullptr) {
    oss << "op output abstract: " << op_grad_info->out_abs->ToString() << "\n";
  }
  if (op_grad_info->output_value_simple_info != nullptr) {
    for (size_t i = 0; i < op_grad_info->output_value_simple_info->size_; ++i) {
      oss << "op output shape " << op_grad_info->output_value_simple_info->shape_vector_[i] << ", op output dtype "
          << op_grad_info->output_value_simple_info->dtype_vector_[i]->ToString() << "\n";
    }
  }
  oss << "op is need recompute: " << op_grad_info->is_need_recompute;
  oss << "op flag: "
      << "\n";
  oss << "use_dynamic_shape_process: " << use_dynamic_shape_process << ", is_control_flow: " << is_control_flow
      << ", is_jit_self_dynamic_shape: " << is_jit_self_dynamic_shape;
  return oss.str();
}
}  // namespace pynative
}  // namespace mindspore
