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
#include "plugin/device/cpu/kernel/sparse_to_sparse_set_operation_cpu_kernel.h"
#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <complex>
#include "include/common/thread_pool.h"
#include "mindspore/core/ops/sparse_to_sparse_set_operation.h"

using std::cout;
using std::endl;

namespace mindspore {
namespace kernel {
constexpr size_t kInputNum = 6;
constexpr size_t kOutputNum = 3;
constexpr size_t kAIndicesIdx = 0;
constexpr size_t kAValuesIdx = 1;
constexpr size_t kAShapeIdx = 2;
constexpr size_t kBIndicesIdx = 3;
constexpr size_t kBValuesIdx = 4;
constexpr size_t kBShapeIdx = 5;
constexpr size_t kOutIndicesIdx = 0;
constexpr size_t kOutValuesIdx = 1;
constexpr size_t kOutShapeIdx = 2;
  
namespace{
    #define UNION 0
    #define INTERSECTION 1
    #define A_B 2
    #define B_A 3
};

bool SparseToSparseSetOperationCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs) {
  outputs_ = outputs;
  auto kernel_ptr = std::dynamic_pointer_cast<ops::SparseToSparseSetOperation>(base_operator);
  auto attrs = kernel_ptr->get_attr();
  validation_ = attrs.second;
  operation_ = attrs.first;
  kernel_name_ = kernel_ptr->name();
  size_t input_num = inputs.size();
  if (input_num != kInputNum) {
    MS_LOG(ERROR) << "For " << kernel_name_
                  << ", input should be a_indices, a_values, a_shape, b_indices, b_values, b_shape total "
                  << kInputNum << " tensors, but get " << input_num;
    return false;
  }
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }

  is_need_retrieve_output_shape_ = true;
  for (size_t i = 0; i < kOutputNum; i++) {
    auto dtype = inputs[i]->GetDtype();
    (void)types_.emplace_back(dtype);
  }
  return true;
}

template<class T>
void SparseToSparseSetOperationCpuKernelMod::bing(unordered_map<uint64_t, set<T>> &set1, unordered_map<uint64_t, set<T>> &set2){
  for(auto &item : set2){
    auto &key = item.first;
    auto &st2 = item.second;
    auto &st1 = set1[key];
    set_union(st1.begin(), st1.end(), st2.begin(), st2.end(), inserter(st1, st1.begin()));
  }
}

template<class T>
void SparseToSparseSetOperationCpuKernelMod::jiao(unordered_map<uint64_t, set<T>> &set1, unordered_map<uint64_t, set<T>> &set2){
  for(auto &item : set1){
    auto &key = item.first;
    auto &st1 = item.second;
    auto &st2 = set2[key];
    set<T> st3;
    set_intersection(st1.begin(), st1.end(), st2.begin(), st2.end(), inserter(st3, st3.begin()));
    st1 = st3;
  }
}

template<class T>
void SparseToSparseSetOperationCpuKernelMod::cha(unordered_map<uint64_t, set<T>> &set1, unordered_map<uint64_t, set<T>> &set2){
  for(auto &item : set1){
    auto key = item.first;
    auto st1 = item.second;
    auto st2 = set2[key];
    set<T> st3;
    set_difference(st1.begin(), st1.end(), st2.begin(), st2.end(), inserter(st3, st3.begin()));
    item.second = st3;
  }
}
/*
template<class T>
int bisearch(uint64_t x, vector<std::pair<uint64_t, set<T>>> &s){
    int l = 0, r = s.size() - 1;
    while(l < r){
	int mid = l + r + 1 >> 1;
        if(s[mid].first <= x) l = mid;
        else r = mid - 1;
    }
    if(s[l] == x) return l;
    return -1;
}
*/
int SparseToSparseSetOperationCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs,
                                  const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  
  auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  dim_a_ = inputs[kAShapeIdx]->GetShapeVector()[0];
  dim_b_ = inputs[kBShapeIdx]->GetShapeVector()[0];
  indices_cnt_a_ = inputs[kAIndicesIdx]->GetShapeVector()[0];
  indices_cnt_b_ = inputs[kBIndicesIdx]->GetShapeVector()[0];
  cout << "================================== rezize  ================================" << endl; 
  if (ret == KRET_UNKNOWN_OUT_SHAPE) {
    cout << "================================== dynamic ================================" << endl;
    if (input_size_list_.size() != kInputNum) {
      MS_LOG(ERROR) << "Input size list should be " << kInputNum << ", but got " << input_size_list_.size();
      return KRET_RESIZE_FAILED;
    }
    auto max_indices_out_size = input_size_list_[kAIndicesIdx] + input_size_list_[kBIndicesIdx];
    auto max_value_out_size = input_size_list_[kAValuesIdx] + input_size_list_[kBValuesIdx];
	output_size_list_[kOutIndicesIdx] = max_indices_out_size;
    output_size_list_[kOutValuesIdx] = max_value_out_size;
  }
  return ret;
}

template <class S, class T>
bool SparseToSparseSetOperationCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.size() != kInputNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be " << kInputNum << ", but got "
                      << inputs.size() << " input(s).";
  }
  if (outputs.size() != kOutputNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be " << kOutputNum << ", but got "
                      << outputs.size() << " output(s).";
  }
  // Inputs
  const auto a_indices = reinterpret_cast<S *>(inputs[kAIndicesIdx]->addr);
  const auto a_values = reinterpret_cast<T *>(inputs[kAValuesIdx]->addr);
  const auto a_shape = reinterpret_cast<S *>(inputs[kAShapeIdx]->addr);
  const auto b_indices = reinterpret_cast<S *>(inputs[kBIndicesIdx]->addr);
  const auto b_values = reinterpret_cast<T *>(inputs[kBValuesIdx]->addr);
  const auto b_shape = reinterpret_cast<S *>(inputs[kBShapeIdx]->addr);
 
 // Outputs
  auto out_indices = reinterpret_cast<S *>(outputs[kOutIndicesIdx]->addr);
  auto out_values = reinterpret_cast<T *>(outputs[kOutValuesIdx]->addr);
  auto out_shape = reinterpret_cast<S *>(outputs[kOutShapeIdx]->addr);
  
  // static vector<pair<uint64_t, std::set<T>>> set1, set2;
  static unordered_map<uint64_t, std::set<T>> set1, set2;
  set1.clear(), set2.clear();
  if(dim_a_ != dim_b_){
	  MS_LOG(EXCEPTION) << "For '" << kernel_name_ << ", x1 and x2 should have same dimensions.";
  }
  
  for(int i = 0; i < dim_a_ - 1; i ++)
	  if(a_shape[i] != b_shape[i]){
		  // error
		  MS_LOG(EXCEPTION) << "For '" << kernel_name_ << ", the shape of x1 and x2 should be equal except the last dimension.";
	  }
  
  int64_t dim = dim_a_;
  std::vector<int64_t> p{1};
  for(int i = dim - 2; i >= 0; i --)
	  p.push_back(p.back() * a_shape[i]);
  std::reverse(p.begin(), p.end());
  
  int64_t maxv = 0;
  for(int i = 0; i < indices_cnt_a_; i ++){
	  S id = 0;
	  for(int j = 0; j < dim - 1; j ++)
		  id += a_indices[i * dim + j] * p[j];
	  if(validation_){
      	  S last = a_indices[i * dim + dim - 1];
	      if(maxv < id + last){
	          maxv = id + last;
	          set1[id].insert(a_values[i]);
	      }else{
	          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << ", x1_indices should be in ascending order.";
	      }
	  }else{
  		set1[id].insert(a_values[i]);
	  }
  }
  maxv = 0;
  for(int i = 0; i < indices_cnt_b_; i ++){
	  S id = 0;
	  for(int j = 0; j < dim - 1; j ++)
		  id += b_indices[i * dim + j] * p[j];
	  if(validation_){
      	  S last = b_indices[i * dim + dim - 1];
	      if(maxv < id + last){
	          maxv = id + last;
                  set2[id].insert(b_values[i]);
	      }else{
	          MS_LOG(EXCEPTION) << "For '" << kernel_name_ << ", x2_indices should be in ascending order.";
	      }
	  }else{
               set2[id].insert(b_values[i]);
	  }
  }
  
  int op;
  transform(operation_.begin(), operation_.end(), operation_.begin(), ::tolower);
  if(operation_ == "union") {
    op = UNION;
  }
  else if(operation_ == "intersection") {
    op = INTERSECTION;
  }
  else if(operation_ == "a-b") {
    op = A_B;
  }
  else if(operation_ == "b-a") {
    op = B_A;
  }
  else{
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', set operation [" << operation_ << "]not support.";
  }
  
  switch(op){
    case UNION:
      bing<T>(set1, set2);
      break;
    case INTERSECTION:
      jiao<T>(set1, set2);
      break;
    case A_B:
      cha<T>(set1, set2);
      break;
    case B_A:
      cha<T>(set2, set1);
      break;
  }
  auto &sety = set1;
  if(operation_ == "b-a") {
    sety = set2;
  }
  
  int64_t k = 0;
  maxv = 0;
  for(auto &item : sety){
    int64_t ele_idx = 0;
    maxv = std::max(maxv, static_cast<int64_t>(item.second.size()));
    for(auto &st_ele : item.second){
      auto pos = item.first;
      for(int64_t j = 0; j < dim - 1; j ++){
        auto id = pos / p[j];
        out_indices[k * dim + j] = id;
        pos %= p[j];
      }
      out_indices[k * dim + dim - 1] = ele_idx;
      out_values[k] = st_ele;
      k ++;
      ele_idx ++;
    }
  }
  for(int i = 0; i < dim - 1; i ++){
    out_shape[i] = a_shape[i];
  }
  out_shape[dim - 1] = maxv;
  
/*
  cout << "=========================================================\n";
  cout << "k = " << k << endl;
  cout << "=========================================================\n";
*/
  // Update output shape and type
  std::vector<int64_t> out_indices_shape;
  std::vector<int64_t> out_values_shape;
  out_indices_shape.emplace_back(SizeToLong(k));
  out_indices_shape.emplace_back(SizeToLong(dim));
  out_values_shape.emplace_back(SizeToLong(k));
  outputs_[kOutIndicesIdx]->SetShapeVector(out_indices_shape);
  outputs_[kOutValuesIdx]->SetShapeVector(out_values_shape);
  return true;
}

#define CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(ms_index_type, ms_value_type, index_type, value_type)\
  {                                                                                                          \
    KernelAttr()                                                                                             \
      .AddInputAttr(ms_index_type)                                                                           \
      .AddInputAttr(ms_value_type)                                                                           \
      .AddInputAttr(ms_index_type)                                                                           \
      .AddInputAttr(ms_index_type)                                                                           \
      .AddInputAttr(ms_value_type)                                                                           \
      .AddInputAttr(ms_index_type)                                                                           \
      .AddOutputAttr(ms_index_type)                                                                          \
      .AddOutputAttr(ms_value_type)                                                                          \
      .AddOutputAttr(ms_index_type),                                                                         \
      &SparseToSparseSetOperationCpuKernelMod::LaunchKernel<index_type, value_type>                         \
  }

const std::vector<std::pair<KernelAttr, SparseToSparseSetOperationCpuKernelMod::KernelRunFunc>> &SparseToSparseSetOperationCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, SparseToSparseSetOperationCpuKernelMod::KernelRunFunc>> func_list = {
    CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt8, int64_t, int8_t),
    CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt16, int64_t, int16_t),
    CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt32, int64_t, int32_t),
    CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt64, int64_t, int64_t),
    CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeUInt8, int64_t, uint8_t),
    CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeUInt16, int64_t, uint16_t),
    CPU_SPARSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64, kObjectTypeString, int64_t, std::string)
  };
  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseToSparseSetOperation, SparseToSparseSetOperationCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

