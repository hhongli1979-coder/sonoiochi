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

#include "plugin/device/cpu/kernel/ragged_tensor_to_sparse_cpu_kernel.h"
#include <algorithm>
#include <utility>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"


namespace mindspore {
namespace kernel {

void RaggedTensorToSparseCPUKernelMod::InitKernel(const CNodePtr &kernel_node) {//对应CheckAndInitParams
MS_EXCEPTION_IF_NULL(kernel_node);
cnode_ptr_ = kernel_node;
//auto node_ = cnode_ptr_.lock();
size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
n_= input_num-1;//异常情况，输入个数必须大于等于1
if(n_ < 1){
  MS_LOG(EXCEPTION) << "Input num must great equal 1, but got input num" << n_ ;
}
kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
input1_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
input2_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
input2_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);//rt_dense_values
output1_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

}

bool RaggedTensorToSparseCPUKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                                 const std::vector<kernel::AddressPtr> &outputs) {

//rt_dense_values的数据类型
  if (input2_dtype_ == kNumberTypeInt32) {
    LaunchKernel<int32>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeInt64) {
    LaunchKernel<int64>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeBool) {
    LaunchKernel<bool>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeInt8) {
    LaunchKernel<int8>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeUInt8) {
    LaunchKernel<uint8>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeInt16) {
    LaunchKernel<uint16>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeUInt16) {
    LaunchKernel<uint16>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (input2_dtype_ == kNumberTypeFloat16) {
    LaunchKernel<float16>(inputs, outputs);
  }  
  else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dtype of input 'rt_dense_values' must {DT_BOOL, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16,
                       DT_INT32, DT_INT64, DT_DOUBLE, DT_FLOAT, DT_FLOAT16} on CPU, but got "
                      << TypeIdToType(input2_dtype_)->ToString();
  }
  return true;
}


template <typename T>
bool RaggedTensorToSparseCPUKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &outputs) {
//输入1
 OpInputList rt_nested_splits_in;
//input_list(rt_nested_splits_in);
static size_t start = 0; 

  size_t tmp = 1;
  for (size_t i = 0; i < input1_shape_.size(); i++) {
    tmp = tmp * input1_shape_[i];
  }
  size_t input1_data_num = tmp;
if(input1_data_num > 0){
stop = start + static_cast<uint32_t>(input1_data_num);
 *list = OpInputList(start, stop);
}
const size_t rt_nested_splits_len =n_;//3-1=2个splits 
std::vector<typename TTypes<T1>::Flat> rt_nested_splits;
rt_nested_splits.reserve(n_); 
for (size_t i = 0; i < rt_nested_splits_len; ++i) {

    auto indice = reinterpret_cast<int32_t *>(inputs[i]->addr);
    auto shape_size = GetShapeSize(common::AnfAlgo::GetPrevNodeOutputInferShape(node_, i));
    for (size_t j = 0; j < shape_size; ++j) {
      rt_nested_splits.push_back(indice[j]);
    } 
}

//输入2
    for (size_t i = 0; i < rt_nested_splits.size(); ++i) {
      if (rt_nested_splits[i].size() == 0) {
       MS_LOG(EXCEPTION) << "ragged splits may not be empty";
      }
      if (rt_nested_splits[i](0) != 0) {
          MS_LOG(EXCEPTION) << "First value of ragged splits must be 0, but got" << rt_nested_splits[i](0) ;
      }
      if (i > 0) {
        T last_split =
            rt_nested_splits[i - 1](rt_nested_splits[i - 1].size() - 1);
        if (rt_nested_splits[i].size() != last_split + 1 || input2_shape_[0] !=  rt_nested_splits.back()(rt_nested_splits.back().size() - 1) ) {
         MS_LOG(EXCEPTION) <<"Final value of ragged splits must be equal with the length of the corresponding ragged values";
        }
      }
    }
size_t index_prefix(n_);
std::vector<std::vector<int64_t>> suffixes{{}};
for (size_t dim = 1; dim < input2_shape_.size(); ++dim) {
      std::vector<std::vector<int64_t>> new_suffixes;
      for (const auto& suffix : suffixes) {
        for (size_t i = 0; i < input2_shape_(dim); ++i) {
          new_suffixes.push_bSetDataTypeack(suffix);
          new_suffixes.back().push_back(i);
        }
      }
      suffixes.swap(new_suffixes);
      size_t tmp = suffixes;
    }
std::vector<std::vector<int64_t>> index_suffixes =  tmp;
    const size_t nvals =
        (rt_nested_splits.back()(rt_nested_splits.back().size() - 1) *
         index_suffixes.size());
const size_t indices_len = rt_nested_splits_len + input2_shape_.size();


//-----------------------------------------------------------------------------------------------------------------------
//第一个输出sparse_indices  output1
//auto output1_data_addr = reinterpret_cast<T *>(outputs[0]->addr);
auto sparse_indices_dims = output1_shape_;//auto sparse_indices_dims = sparse_indices->GetTensorShape()->GetDimSizes();
sparse_indices_dims[0]=nvals;
sparse_indices_dims[1]=indices_len;
//SetDataType(DT_INT64);//第一个输出的数据类型DT_INT64
auto sparse_indices_ptr = reinterpret_cast<int64_t *>(outputs[0]->addr);
std::vector<int64_t> pos(n_);
size_t& final_pos = pos[n_-1];
    int next_index = 0;
    size_t num=0;

   int max_final_pos = rt_nested_splits.back().size() - 1;
  for (; final_pos < max_final_pos; ++final_pos) {

    for (size_t dim = n_ - 2; dim >= 0; --dim) {

      size_t current_child = pos[dim + 1];
      size_t limit_child = rt_nested_splits[dim](pos[dim] + 1);
      while (current_child >= limit_child) {
          pos[dim] += 1;
        } 

      }
    for (size_t  dim = 0; dim < index_prefix.size(); ++dim) {
        int start = dim > 0 ? rt_nested_splits[dim - 1](pos[dim - 1]) : 0;
        index_prefix[dim] = pos[dim] - start;
      }

      const auto& final_splits = rt_nested_splits[n_ - 1];
      size_t slice_len = final_splits(final_pos + 1) - final_splits(final_pos);

 for (size_t i = 0; i < slice_len; ++i) {
        for (const auto& index_suffix : index_suffixes) {
          int dim = 0;
          for (size_t index : index_prefix) {  
            sparse_indices_ptr[num++]=index;
            dim++;
          }
          dim++;
          sparse_indices_ptr[num++]=i;
          for (int64_t index : index_suffix) {     
           sparse_indices_ptr[num++]=index;
            dim++;
          }   
          if(dim != indices_len){
              MS_LOG(EXCEPTION) <<"dim should be equal to indices_len,but get"<<dim;
          }
          ++next_index;
        }
      }
    }

//第二个输出 sparse_values
size_t tmp =1;

auto input2_data_addr = reinterpret_cast<T *>(inputs[1]->addr);
size_t input2_data_num = 0;
for (size_t i=0;;i++){}
if(input2_data_addr[i]== null){break;}
while(input2_data_addr[i]!= null){
      input2_data_num++;

}
 }

//auto output2_data_addr = reinterpret_cast<T *>(outputs[1]->addr);
if(input2_shape_.size() == 1){
//output2_data_addr->SetDataType(input2->GetDataType());第二个输入跟第二个输出数据类型一致
//auto rt_dense_shape= input2_shape_ ;
auto spares_values_out_ptr=reinterpret_cast<T2 *>(outputs[1]->addr);
  auto rt_dense_values_in_ptr=reinterpret_cast<T2 *>(inputs[n_]->addr);

  for(size_t = i=0;i<input2_data_num;i++){
    spares_values_out_ptr[i]=rt_dense_values_in_ptr[i];
  }

}else{
 // output2_data_addr->SetDataType(input2->GetDataType());
 // auto rt_dense_shape= input2_shape_ ;

auto spares_values_out_ptr=reinterpret_cast<T2 *>(outputs[1]->addr);
auto rt_dense_values_in_ptr=reinterpret_cast<T2 *>(inputs[n_]->addr);
for(size_t = i=0;i<input2_data_num;i++){
    spares_values_out_ptr[i]=rt_dense_values_in_ptr[i];
  }
}
//第三个输出 sparse_dense_shape
size_t *sparse_dense_shape=static_cast<int64_t *>(outputs[2]->addr);
 sparse_dense_shape[0] = input1_shape_[0].size()[0]-1;
    for (size_t dim = 0; dim < n_; ++dim) {
      const auto& splits = rt_nested_splits[dim];
      T max_width = 0;
      for (size_t i = 1; i < splits.size(); ++i) {
        max_width = std::max(max_width, splits(i) - splits(i - 1));
      }
      sparse_dense_shape[dim + 1] = max_width;
    }
       for (size_t dim = 1; dim <input2_shape_.size(); ++dim) {
      sparse_dense_shape[dim + n_] = input2_shape_[dim];
    }   

}


std::vector<KernelAttr> RaggedTensorToSparseCPUKernelMod::GetOpSupport() {//必须实现
 static std::vector<KernelAttr> support_list = {

  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64),
  KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64)
              .AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64)
 };
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, RaggedTensorToSparse, RaggedTensorToSparseCpuKernelMod);

  }  // namespace kernel
}  // namespace mindspore