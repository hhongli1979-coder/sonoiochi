 /**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/cpu/kernel/dilation2d_backprop_input_cpu_kernel.h"
#include <utility>

namespace mindspore{
namespace kernel{
namespace{
constexpr size_t kDimSize3 = 3;
constexpr size_t kDimSize4 = 4;
constexpr size_t kInputNum = 3;
constexpr size_t kOutputNum = 1;
constexpr size_t kInputIndexi = 0;
constexpr size_t kFilterIndexi = 1;
constexpr size_t kBackpropIndexi = 2;
constexpr size_t kOutputIndexi = 0;
constexpr size_t kFormatNCHWIndexN = 0;
constexpr size_t kFormatNCHWIndexC = 1;
constexpr size_t kFormatNCHWIndexH = 2;
constexpr size_t kFormatNCHWIndexW = 3;
constexpr size_t kFormatCHWIndexH = 1;
constexpr size_t kFormatCHWIndexW = 2;
}

bool Dilation2DBackpropInputCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                               const std::vector<KernelTensorPtr> &outputs){
  auto kernel_ptr = std::dynamic_pointer_cast<ops::Dilation2DBackpropInput>(base_operator);
  kernel_name_ = kernel_ptr->name();
  
  i_input_shape_ = inputs[kInputIndexi]->GetShapeVector();
  i_filter_shape_ = inputs[kFilterIndexi]->GetShapeVector();
  i_out_backprop_shape_ = inputs[kBackpropIndexi]->GetShapeVector();
  i_output_shape_ = outputs[kOutputIndexi]->GetShapeVector();

  stride_ = kernel_ptr->get_stride();
  dilation_ = kernel_ptr->get_dilation();
  pad_mode_ = kernel_ptr->get_pad_mode();
  format_ = kernel_ptr->get_format();
  
  CheckKernelParam();

  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  return true;
}

bool Dilation2DBackpropInputCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                                 const std::vector<AddressPtr> &outputs){
  return kernel_func_(this, inputs, workspace, outputs);
}

int Dilation2DBackpropInputCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                                const std::vector<KernelTensorPtr> &outputs,
                                                const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost){
  auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != 0) {
    return ret;
  }
  return KRET_OK;
}

template <typename T>
bool Dilation2DBackpropInputCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  T *input = reinterpret_cast<T *>(inputs[kInputIndexi]->addr);
  T *filter = reinterpret_cast<T *>(inputs[kFilterIndexi]->addr);
  T *out_backprop = reinterpret_cast<T *>(inputs[kBackpropIndexi]->addr);
  T *output = reinterpret_cast<T *>(outputs[kOutputIndexi]->addr);

  int64_t num_batch = i_input_shape_[kFormatNCHWIndexN];
  int64_t input_height = i_input_shape_[kFormatNCHWIndexH];
  int64_t input_width =  i_input_shape_[kFormatNCHWIndexW];
  int64_t channel = i_input_shape_[kFormatNCHWIndexC];
  int64_t filter_height = i_filter_shape_[kFormatCHWIndexH];
  int64_t filter_width = i_filter_shape_[kFormatCHWIndexW];
  int64_t out_backprop_height = i_out_backprop_shape_[kFormatNCHWIndexH];
  int64_t out_backprop_width = i_out_backprop_shape_[kFormatNCHWIndexW];
  int64_t output_height = i_output_shape_[kFormatNCHWIndexH];
  int64_t output_width = i_output_shape_[kFormatNCHWIndexW];
  int64_t stride_height = stride_[kFormatNCHWIndexH];
  int64_t stride_width = stride_[kFormatNCHWIndexW];
  int64_t rate_height = dilation_[kFormatNCHWIndexH];
  int64_t rate_width = dilation_[kFormatNCHWIndexW];
  int64_t pad_top;
  int64_t pad_left;

  if (pad_mode_.compare("VALID") == 0 || pad_mode_.compare("valid") == 0) {
    pad_top = 0;
    pad_left = 0;
  }
  if (pad_mode_.compare("SAME") == 0 || pad_mode_.compare("same") == 0) {
    int64_t pad_height = (out_backprop_height - 1) * stride_height +
                                rate_height * (filter_height - 1) + 1 -
                                input_height >
                              0
                            ? (out_backprop_height - 1) * stride_height +
                                rate_height * (filter_height - 1) + 1 -
                                input_height
                            : 0;
    int64_t pad_width = (out_backprop_width - 1) * stride_width +
                              rate_width * (filter_width - 1) + 1 -
                              input_width >
                            0
                          ? (out_backprop_width - 1) * stride_width +
                              rate_width * (filter_width - 1) + 1 -
                              input_width
                          : 0;
    pad_top = pad_height / 2;
    pad_left = pad_width / 2;
  }

  int64_t out_bp_plane_size = out_backprop_height * out_backprop_width;
  int64_t output_plane_size = output_height * output_width;
  
  for(auto n = 0; n < num_batch; ++n){
    for(auto c = 0; c < channel; ++c){
      for(auto pos = 0; pos < output_plane_size; ++pos){
        output[(n * channel + c) * output_plane_size + pos] = static_cast<T>(0);
      }
    }
  }

  for(auto n = 0; n < num_batch; ++n){
    for(auto c = 0; c < channel; ++c){
      for(auto pos = 0; pos < out_bp_plane_size; ++pos){
        auto pos_h = pos / out_backprop_width % out_backprop_height;
        auto pos_w = pos % out_backprop_width;
        auto h_start = pos_h * stride_height - pad_top;
        auto w_start = pos_w * stride_width - pad_left;

        T max_val = std::numeric_limits<T>::lowest();
        int max_in_h = (h_start < 0) ? 0 : h_start;
        int max_in_w = (w_start < 0) ? 0 : w_start;
        for(int h = 0; h < filter_height; ++h){
          int h_in = h_start + h * rate_height;
          if(h_in >= 0 && h_in < input_height){
            for(int w = 0; w < filter_width; ++w){
              int w_in = w_start + w * rate_width;
              if(w_in >= 0 && w_in < input_width){
                T val = input[w_in + input_width * (h_in + input_height * (c + channel * n))] +
                        filter[w + filter_width * (h + filter_height * c)];
                if (val > max_val){
                  max_val = val;
                  max_in_h = h_in;
                  max_in_w = w_in;
                }
              }
            }
          }
        }
        output[max_in_w + input_width * (max_in_h + input_height * (c + channel * n))] += out_backprop[(n * channel + c) * out_bp_plane_size + pos];
      }
    }
  }
  return true;
}

const std::vector<std::pair<KernelAttr, Dilation2DBackpropInputCpuKernelMod::KernelRunFunc>> &Dilation2DBackpropInputCpuKernelMod::GetFuncList() const{
  static const std::vector<std::pair<KernelAttr, Dilation2DBackpropInputCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeFloat16),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<float16>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<float>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeFloat64),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<double>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt8)
       .AddOutputAttr(kNumberTypeInt8),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<int8_t>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt16)
       .AddOutputAttr(kNumberTypeInt16),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<int16_t>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt32),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<int32_t>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<int64_t>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeUInt8)
       .AddOutputAttr(kNumberTypeUInt8),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<uint8_t>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeUInt16)
       .AddOutputAttr(kNumberTypeUInt16),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<uint16_t>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeUInt32)
       .AddOutputAttr(kNumberTypeUInt32),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<uint32_t>},

    {KernelAttr()
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeUInt64)
       .AddOutputAttr(kNumberTypeUInt64),
    &Dilation2DBackpropInputCpuKernelMod::LaunchKernel<uint64_t>}
  };

  return func_list;
}

bool Dilation2DBackpropInputCpuKernelMod::CheckKernelParam(){
    size_t input_shape_dims = i_input_shape_.size();
    size_t filter_shape_dims = i_filter_shape_.size();
    size_t out_backprop_shape_dims = i_out_backprop_shape_.size();
    size_t output_shape_dims = i_output_shape_.size();
    size_t stride_dims = stride_.size();
    size_t dilation_dims = dilation_.size();
    if (input_shape_dims != kDimSize4) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'input_shape' must be equal to 4, but got "
                    << input_shape_dims << ".";
      return false;
    }
    if (filter_shape_dims != kDimSize3) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'filter_shape' must be equal to 3, but got "
                    << filter_shape_dims << ".";
      return false;
    }
    if (out_backprop_shape_dims != kDimSize4) {
      MS_LOG(ERROR) << "For '" << kernel_name_
                    << "', the dimension of 'out_backprop_shape' must be equal to 4, but got "
                    << out_backprop_shape_dims << ".";
      return false;
    }
    if (output_shape_dims != kDimSize4) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'output_shape' must be equal to 4, but got "
                    << output_shape_dims << ".";
      return false;
    }
    if (stride_dims != kDimSize4) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'stride' must be equal to 4, but got "
                    << stride_dims << ".";
      return false;
    }
    if (dilation_dims != kDimSize4) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'dilation' must be equal to 4, but got "
                    << dilation_dims << ".";
      return false;
    }
    if (pad_mode_ != "VALID" && pad_mode_ != "valid" && pad_mode_ != "SAME" && pad_mode_ != "same") {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', pad_mode_ must be VALID, valid, SAME or same, but got "
                    << pad_mode_ << ".";
      return false;
    }
    if (format_ != "NCHW") {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', data_format must be NCHW, but got " << format_ << ".";
      return false;
    }
  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Dilation2DBackpropInput, Dilation2DBackpropInputCpuKernelMod);
} 
}