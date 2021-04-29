/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "backend/kernel_compiler/cpu/mkldnn/gru_cpu_kernel.h"
#include <string>
#include "utils/ms_utils.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_kernel_engine.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
const int kMaxGRULayer = 100;
const int kOutputWorkSpaceIndex = 2;
const int kOutputResetIndex = 3;
const int kOutputNewIndex = 4;
const int kOutputHiddenNewIndex = 5;
const int kGateSize = 3;

void GRUCPUKernel::InitInputOutputSize(const CNodePtr &kernel_node) {
  CPUKernel::InitInputOutputSize(kernel_node);
  output_size_list_[kOutputWorkSpaceIndex] = reserve_size_;
  output_size_list_[kOutputResetIndex] = 1;
  output_size_list_[kOutputNewIndex] = 1;
  output_size_list_[kOutputHiddenNewIndex] = 1;
}

void GRUCPUKernel::InitKernel(const CNodePtr &kernel_node) {
#ifdef PLATFORM_86
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
  MS_EXCEPTION_IF_NULL(kernel_node);
  CheckParam(kernel_node);
  bidirectional_ = 0;
  num_directions_ = 1;
  weight_size_ = kGateSize * hidden_size_ * input_size_ * num_directions_;
  weight_h_size_ = kGateSize * hidden_size_ * hidden_size_ * num_directions_;
  using tag = dnnl::memory::format_tag;
  using dim = dnnl::memory::dims;
  auto eng = MKLKernelEngine::Get().engine();
  dnnl::stream s(eng);
  dnnl::rnn_direction direction = dnnl::rnn_direction::unidirectional;
  if (bidirectional_) {
    direction = dnnl::rnn_direction::bidirectional_concat;
  }
  dim src_dims = {seq_len_, batch_size_, input_size_};
  dim src_h_dims = {num_layers_, num_directions_, batch_size_, hidden_size_};
  weights_dims_ = {num_layers_, num_directions_, input_size_, kGateSize, hidden_size_};
  weights_h_dims_ = {num_layers_, num_directions_, hidden_size_, kGateSize, hidden_size_};
  bias_dims_ = {num_layers_, num_directions_, kGateSize, hidden_size_};
  dim dst_dims = {seq_len_, batch_size_, static_cast<int64_t>(hidden_size_) * num_directions_};
  dim dst_h_dims = {num_layers_, num_directions_, batch_size_, hidden_size_};
  dnnl::memory::desc src_desc = formatted_md(src_dims, tag::tnc);
  dnnl::memory::desc src_h_desc = formatted_md(src_h_dims, tag::ldnc);
  dnnl::memory::desc bias_desc = formatted_md(bias_dims_, tag::ldgo);
  dnnl::memory::desc dst_desc = formatted_md(dst_dims, tag::tnc);
  dnnl::memory::desc dst_h_desc = formatted_md(dst_h_dims, tag::ldnc);
  if (!kernel_node->HasAttr(kAttrIsTraining)) {
    MS_LOG(WARNING) << "GRU has no attr is_training";
  }
  is_training = GetValue<bool>(kernel_node->GetAttr(kAttrIsTraining));
  auto prop_kind = dnnl::prop_kind::forward_training;
  if (!is_training) {
    prop_kind = dnnl::prop_kind::forward_inference;
  }

  auto desc = std::make_shared<dnnl::gru_forward::desc>(
    prop_kind, direction, src_desc, src_h_desc, formatted_md(weights_dims_, tag::any),
    formatted_md(weights_h_dims_, tag::any), bias_desc, dst_desc, dst_h_desc);

  prim_desc_ = dnnl::gru_forward::primitive_desc(*desc, eng);
  primitive_ = std::make_shared<dnnl::gru_forward>(prim_desc_);
  if (is_training) {
    reserve_size_ = static_cast<size_t>(prim_desc_.workspace_desc().get_size());
    AddArgument(DNNL_ARG_WORKSPACE, prim_desc_.workspace_desc());
  } else {
    reserve_size_ = 1;
  }
  AddArgument(DNNL_ARG_SRC_LAYER, src_desc);
  AddArgument(DNNL_ARG_SRC_ITER, src_h_desc);
  AddArgument(DNNL_ARG_WEIGHTS_LAYER, prim_desc_.weights_layer_desc());
  AddArgument(DNNL_ARG_WEIGHTS_ITER, prim_desc_.weights_iter_desc());
  AddArgument(DNNL_ARG_BIAS, bias_desc);
  AddArgument(DNNL_ARG_DST_LAYER, dst_desc);
  AddArgument(DNNL_ARG_DST_ITER, dst_h_desc);
}

void GRUCPUKernel::CheckParam(const CNodePtr &kernel_node) {
  std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<size_t> src_h_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 5);
  if ((src_shape.size() != 3) || (src_h_shape.size() != 2)) {
    MS_LOG(EXCEPTION) << "GRU input shape error!";
  }
  input_size_ = src_shape[2];
  hidden_size_ = src_h_shape[1];
  num_layers_ = 1;
  batch_size_ = SizeToInt(src_shape[1]);
  seq_len_ = SizeToInt(src_shape[0]);
}

bool GRUCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                          const std::vector<kernel::AddressPtr> &workspace,
                          const std::vector<kernel::AddressPtr> &outputs) {
  using dt = dnnl::memory::data_type;
  using tag = dnnl::memory::format_tag;
  auto eng = MKLKernelEngine::Get().engine();
  auto user_weights_memory = dnnl::memory(dnnl::memory::desc{{weights_dims_}, dt::f32, tag::ldgoi}, eng);
  auto user_weights_h_memory = dnnl::memory(dnnl::memory::desc{{weights_h_dims_}, dt::f32, tag::ldgoi}, eng);
  auto weights_memory = dnnl::memory(prim_desc_.weights_layer_desc(), eng);
  auto weights_h_memory = dnnl::memory(prim_desc_.weights_iter_desc(), eng);
  user_weights_memory.set_data_handle(inputs[1]->addr);
  user_weights_h_memory.set_data_handle(inputs[2]->addr);
  Reorder(&user_weights_memory, &weights_memory);
  Reorder(&user_weights_h_memory, &weights_h_memory);
  auto bias_memory = dnnl::memory(prim_desc_.bias_desc(), eng);
  bias_memory.set_data_handle(inputs[3]->addr);

  // set handle
  SetArgumentHandle(DNNL_ARG_SRC_LAYER, inputs[0]->addr);
  SetArgumentHandle(DNNL_ARG_SRC_ITER, inputs[5]->addr);
  SetArgumentHandle(DNNL_ARG_WEIGHTS_LAYER, weights_memory.get_data_handle());
  SetArgumentHandle(DNNL_ARG_WEIGHTS_ITER, weights_h_memory.get_data_handle());
  SetArgumentHandle(DNNL_ARG_BIAS, bias_memory.get_data_handle());
  SetArgumentHandle(DNNL_ARG_DST_LAYER, outputs[0]->addr);
  SetArgumentHandle(DNNL_ARG_DST_ITER, outputs[1]->addr);
  if (is_training) {
    SetArgumentHandle(DNNL_ARG_WORKSPACE, outputs[2]->addr);
  }
  ExecutePrimitive();
  return true;
}
}  // namespace kernel
}  // namespace mindspore
