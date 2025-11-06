/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/to_device.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"

namespace mindspore::prim {
TypeId GetNodeTypeId(const AnfNodePtr &node) {
  const auto &node_abs = node->abstract();
  MS_EXCEPTION_IF_NULL(node_abs);
  auto node_abs_type = node_abs->BuildType();
  MS_EXCEPTION_IF_NULL(node_abs_type);
  auto node_type = node_abs_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(node_type);
  return node_type->element()->type_id();
}

BeginFunction(ToDevice, x, device, dtype, non_blocking, copy) {
  NodePtr current = x;
  const auto &dtype_abs = dtype->abstract();
  MS_EXCEPTION_IF_NULL(dtype_abs);
  auto dtype_value = dtype_abs->BuildValue();
  if (dtype_value->isa<Int64Imm>() && static_cast<TypeId>(GetValue<int64_t>(dtype_value)) != GetNodeTypeId(x)) {
    MS_LOG(DEBUG) << "Insert Cast for dtype_value " << dtype_value->ToString();
    current = Call(Prim(Cast), current, dtype);
  } else {
    MS_LOG(DEBUG) << "No need insert cast for primitive " << prim().get() << " " << prim()->ToString();
  }

  const auto &device_abs = device->abstract();
  MS_EXCEPTION_IF_NULL(device_abs);
  auto device_value = device_abs->BuildValue();
  if (!device_value->isa<StringImm>()) {
    MS_LOG(DEBUG) << "No need insert MoveTo for primitive " << prim().get() << " " << prim()->ToString();
    Return(current);
  }
  std::string device_str = GetValue<std::string>(device_value);
  std::transform(device_str.begin(), device_str.end(), device_str.begin(), ::toupper);
  MS_LOG(DEBUG) << "Insert ToDevice for primitive " << prim().get() << " " << prim()->ToString()
                << ", target device: " << device_str;
  bool non_blocking_value = GetValue<bool>(non_blocking->abstract()->BuildValue());
  if (device_str == "CPU") {
    current = Call(Prim(CopyToHost), current, Value(!non_blocking_value));
  } else if (device_str == "ASCEND") {
    current = Call(Prim(CopyToDevice), current, Value(!non_blocking_value));
  } else {
    MS_LOG(DEBUG) << "Unsupported device type: " << device_str << ", cannot insert copy operation for primitive "
                  << prim()->ToString();
  }
  Return(current);
}
EndFunction(ToDevice)
}  // namespace mindspore::prim
