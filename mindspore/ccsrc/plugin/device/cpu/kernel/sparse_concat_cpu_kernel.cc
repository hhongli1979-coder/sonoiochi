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
#include "plugin/device/cpu/kernel/sparse_concat_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <map>
#include "utils/ms_utils.h"
using namespace std;

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseConcatOutputNum = 3;
constexpr size_t kAxis = 0;
constexpr size_t kSpInputIndicesStart = 1;
constexpr size_t kSpInputValuesStart = 2;
constexpr size_t kSpInputShapesStart = 3;
constexpr size_t kOutputIndicesStart = 0;
constexpr size_t kOutputValuesStart = 1;
constexpr size_t kOutputShapesStart = 2;
}  //namespace
pair<bool, size_t> Match2OutputAttrFromNode(const KernelAttr &kernel_attr,
		                           const vector<KernelAttr> &kernel_attr_list) {
  for(size_t index = 0; index < kernel_attr_list.size(); ++index) {
    const auto &cur_kernel_attr = kernel_attr_list[index];
    if((kernel_attr.GetOutputAttr(0).fisrt == cur_kernel_attr.GetOutputAttr(0).fisrt) &&
      (kernel_attr.GetOutputAttr(1).fisrt == cur_kernel_attr.GetOutputAttr(1).fisrt)) {
      return make_pair(true, index);
    }
  }
  return make_pair(false, 0);
}

bool SparseConcatCpuKernelMod::Init(const BaseOperator &base_operator, const vector<KernelTensorPtr> &inputs,
                                   const vector<KernelTensorPtr> &output) {
  MS_EXCEPTION_IF_NULL(base_operator);
  auto prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);
  kernel_name_ = base_operator->name();
  input_num_ = inputs.size();
  if((input_num_ & 3 != 1) && (input_num_ < 7)) {
    MS_LOG(EXCEPTION) << "Input number must be bigger than 4 and the number must be 3X+1(each COO have 3 input), but got" <<
	              input_num_;
  }
  size_t output_num = outputs.size();
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kSparseConcatOutputNum, kernel_name_);
  expand_nonconcat_dims_ = false; //GetValue<bool>(prim->GetAttr("expand_nonconcat_dims"));
  if(expand_nonconcat_dims_ != false) {
    MS_LOG(EXCEPTION) << "Unsupport expand_nonconcat_dims set true now";
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = Match2OutputAttrFromNode(kernel_attr, GetOpSupport());
  if(!is_match) {
    MS_LOG(EXCEPTION) << "SparseConcat does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
  return true; 
}

int SparseConcatCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost = std::map<uint32_t, tensor::TensorPtr>()) {
  return NativeCpuKernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
}

struct VmpByValue {
  bool operator()(const pair<size_t, int64_t> &lhs, const pair<size_t, int64_t> &rhs) {
    return lhs.second < rhs.second9;
  }
};

template <typename T, typename S>
bool SparseConcatCpuKernelMod::SparseConcat(const vector<kernel::AddressPtr> &inputs, const vector<kernel::AddressPtr> &,
		                           const vector<kernel::AddressPtr> &outputs, const size_t shape_size, const int size, const int axis) {
  auto output_indices = reinterpret_cast<T *>(outputs[kOutputIndicesStart]->addr);
  auto output_values = reinterpret_cast<S *>(outputs[kOutputValuesStart]->addr);
  auto output_shape = reinterpret_cast<int64_t *>(outputs[kOutputShapesStart]->addr);
  const auto first_shape_ptr = reinterpret_cast<int64_t *>(inputs[kSpInputShapesStart]->addr);
  map<size_t, int64_t> dim_position_map = {};
  auto input_coo_num = (input_num_ - 1) / 3;
  int shape_cnt = 0;
  vector<T> in_indices = {};
  vector<S> in_values = {};
  for(unsigned int i=0; i<input_coo_num; i++) {
    const auto indices_ptr = reinterpret_cast<T *>(outputs[kSpInputIndicesStart+i]->addr);
    const auto values_ptr = reinterpret_cast<S *>(outputs[kSpInputValuesStart+i]->addr);
    const auto shape_ptr = reinterpret_cast<int64_t *>(outputs[kOutputShapesStart+i]->addr);
    auto cur_axis_shape = *(shape_ptr + axis);
    for(unsigned int j = 0; j < inputs[kSpInputIndicesStart+i]->size; j++) {
      if((int)(j % shape_size) == axis) {
        in_indices.push_back(*(indices_ptr + j) + shape_cnt);
      }
      else {
        in_indices.push_back(*(indices_ptr + j));
      }
    }
    for(unsigned int j = 0; j < inputs[kSpInputValuesStart+i]->size; j++) {
      in_values.push_back(*(values_ptr + j));
    }
    shape_cnt += cur_axis_shape;
  }
  vector<int64_t> shape_size = {};//用于计算每根轴数值变动对应全局内存空间的位置
  int64_t low_shape_size = 1; //最低维度上地址连续，故为1
  //从最低维开始，将每一个维度的地址偏移量压入队列，如1，shape[-1], shape[-1]*shape[-2],...,shape[-1]*...*shape[1]
  shape_sizes.push_back(low_shape_size);
  for(int i = shape_size - 1; i > 0; i--) {
    low_shape_size *= first_shape_ptr[i];
    shape_sizes.push_back(low_shape_size);
  }
  for(unsigned int i = 0; i < in_values.size(); i++) {
    int64_t dim_position = 0;
    for(size_t j = 0; j < shape_size; j++) {
      dim_position += in_indices[i*shape_size+j] * shape_sizes[shape_size-1-j];
    }
    dim_position_map.insert({i, dim_position});
  }
  vector<pair<int, int64_t>> dims_vec(dim_position_map.begin(), dim_position_map.end());
  sort(dims_vec.begin(), dims_vec.end(), VmpByValue());
  for(unsigned int i = 0; i < dims_vec.size(); i++) {
    auto out_number = dims_vec[i].first;
    for(size_t j = 0; j < shape_size; j++) {
      output_indices[i*shape_size+j] = in_indices[out_number*shape_size+j];
    }
    output_values[i] = in_value[out_number];
  }
  for(size_t i = 0; i < shape_size; i++) {
    output_shape[i] = first_shape_ptr[i];
  }
  return true;
}

template <typename T, typename S>
bool SparseConcatCpuKernelMod::LaunchKernel(const vector<kernel::AddressPtr> &inputs, 
                                           const vector<kernel::AddressPtr> &workspace,
                                           const vector<kernel::AddressPtr> &outputs) {
  const auto axis_ptr = reinterpret_cast<int64_t *>(inputs[kAxis]->addr);//axis not only support int64_t
  const auto shape = reinterpret_cast<int64_t *>(inputs[kSpInputIndicesStart]->addr);
  size_t shape_size = inputs[kSpInputIndicesStart]->size;
  size_t size = input_num_ / 3;
  int input_axis = 0;
  if(expand_nonconcat_dims_ == false) {
    for(unsigned int i = 0; i < size; i++) {
      const auto *temp_shape = reinterpret_cast<int64_t *>(inputs[kSpInputIndicesStart+i]->addr);
      if(shape_size != inputs[kSpInputIndicesStart+i]->size) {
        MS_LOG(EXCEPTION) << "The input COO sparse tensor shape dims is " << inputs[kSpInputIndicesStart+i]->size <<
                          " is not equal with the first COO sparse tensor dims: " << shape_size << ".";
      }
      for(unsigned int j = 0; j < shape_size; k++) {
	if((i != *axis_ptr) && (shape[j] != temp_shape[j])) {
	  MS_LOG(EXCEPTION) << "The No." << i << " input COO tensor shape size is incorrect. The No." << k << 
	                    " shape is " << temp_shape[k] << " not equal with first COO tensor shape: " <<
		            shape[k] << ".";	    
	}
      }
    }
    if(((*axis_ptr) < ((int64_t)shape_size * (-1)) || ((*axis_ptr) >= shape_size)) {
      MS_LOG(EXCEPTION) << "Input axis is error, axis is " << (*axis_ptr) <<
                        " but COO tensor shape dim size is " << shape_size <<
			" axis value must be in range -" << shape_size <<
			" to " << (shape_size - 1) << ".";
    }
    input_axis = (*axis_ptr < 0) ? (*axis_ptr + shape_size) : (*axis_ptr);
  }
  else {
    MS_LOG(EXCEPTION) << "Unsupport expand_nonconcat_dims set true now.";
  }

  SparseConcat<T, S>（inputs, workspace, outputs, shape_size, size, input_axis);
  return true; 
}

#define CPU_SPARSE_CONCAT_KERNEL_REGISTER(ms_index_type, ms_value_type, ms_shape_type, index_type, value_type) \
  {                                                                                                            \
    KernelAttr()                                                                                               \
      .AddInputAttr(kNumberTypeInt64)                                                                          \
      .AddInputAttr(ms_index_type)                                                                             \
      .AddInputAttr(ms_value_type)                                                                             \
      .AddInputAttr(ms_shape_type)                                                                             \
      .AddOutputAttr(ms_index_type)                                                                            \
      .AddOutputAttr(ms_value_type)                                                                            \
      .AddOutputAttr(ms_shape_type),                                                                           \
      &SparseConcatCpuKernelMod::LaunchKernel<index_type, value_type>                                          \
  }

vector<pair<KernelAttr, SparseConcatCpuKernelMod::SparseConcatFunc>> &SparseConcatCpuKernelMod::func_list_ = {
  CPU_SPARSE_CONCAT_KERNEL_REGISTER(kNumberTypeInt8, kNumberTypeInt8, kNumberTypeInt64, int8_t, int8_t),
};

vector<KernelAttr> SparseConcatCpuKernelMod::GetOpSupport() {
  vector<KernelAttr> supprot_list;
  (void)transform(func_list_.begin(), func_list_.end(), back_inserter(support_list),
                 [](const pair<KernelAttr, SparseConcatFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseConcat, SparseiConcatCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
  
