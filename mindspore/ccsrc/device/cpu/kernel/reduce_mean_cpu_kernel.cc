/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "reduce_mean_cpu_kernel.h"
#include "device/cpu/cpu_device_address.h"
namespace mindspore {
namespace device {
namespace cpu {
void ReduceMeanCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if (shape.size() < 2) {
    MS_LOG(EXCEPTION) << "invalid input shape size: " << shape.size();
  }
  int axis = AnfAlgo::GetNodeAttr<int>(kernel_node, AXIS);
  if (axis != -1 && IntToSize(axis)>=shape.size()) {
    MS_LOG(EXCEPTION) << "invalid axis: " << axis;
  }
  if (axis==-1){
    axis_ = shape.size() - 1;
  }else{
    axis_ = IntToSize(axis);
  }
  m_idx_ = shape[axis_];
  for (size_t i = 0; i < axis_; ++i){
    l_idx_ *= shape[i];
  }
  for (size_t j = axis_ + 1; j < shape.size(); ++j){
    r_idx_ *= shape[j];
  }
}
bool ReduceMeanCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspaces*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(EXCEPTION) << "input or output empty!";
  }
  size_t out_float_size = l_idx_ * sizeof(float) * r_idx_;
  size_t in_float_size = m_idx_ * out_float_size;
  if (inputs[0]->size != in_float_size || outputs[0]->size != out_float_size) {
    MS_LOG(EXCEPTION) << "invalid input or output data size!"<<" "<< in_float_size<<" "<< out_float_size << " "<< r_idx_;
  }
  auto input = reinterpret_cast<float *>(inputs[0]->addr);
  auto output = reinterpret_cast<float *>(outputs[0]->addr);
  size_t stride_ = r_idx_ * m_idx_;
  for (size_t i = 0; i < l_idx_; ++i) {
    for (size_t j = 0; j < r_idx_; ++j) {
      float max_value = 0.0;
      for (size_t k = 0; k < m_idx_; ++k) {
        max_value += input[i * stride_ + k * r_idx_ + j];
      }
      output[i * r_idx_ + j] = max_value / m_idx_;
    }
  }
  return true;
}
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
