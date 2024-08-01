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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_PYBOOST_OP_GROUPEDMATMUL_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_PYBOOST_OP_GROUPEDMATMUL_H_

#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/op_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class BACKEND_EXPORT GroupedMatmul : public pyboost::OpRunner {
 public:
  GroupedMatmul(PrimitivePtr primitive, const DeviceContext *device_context)
      : OpRunner(std::move(primitive), device_context) {}
  ~GroupedMatmul() override = default;

  virtual std::vector<tensor::BaseTensorPtr> Call(const ValueTuplePtr &x_tensor_list, const ValueTuplePtr &weight_tensor_list, const std::optional<ValueTuplePtr> &bias_tensor_list, const std::optional<ValueTuplePtr> &scale_tensor_list, const std::optional<ValueTuplePtr> &offset_tensor_list, const std::optional<ValueTuplePtr> &antiquant_scale_tensor_list, const std::optional<ValueTuplePtr> &antiquant_offset_tensor_list, const std::optional<BaseTensorPtr> &group_list_tensor, const Int64ImmPtr &split_item, const Int64ImmPtr &group_type) = 0;

 protected:
  static const std::string &op_name() {return op_name_;}

  inline static std::string op_name_ = "GroupedMatmul";
};

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_PYBOOST_OP_GROUPEDMATMUL_H_
