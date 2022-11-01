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
#include "plugin/device/gpu/kernel/sparse/sparse_to_sparse_set_operation_gpu_kernel.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include "mindspore/core/abstract/utils.h"
#include "kernel/common_utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_to_sparse_set_operation_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputsNum = 6;
constexpr size_t kOutputsNum = 3;
constexpr size_t kAIndex0 = 0;
constexpr size_t kAIndex1 = 1;
constexpr size_t kAIndex2 = 2;
constexpr size_t kBIndex3 = 3;
constexpr size_t kBIndex4 = 4;
constexpr size_t kBIndex5 = 5;
constexpr size_t kOutIndices = 0;
constexpr size_t kOutValues = 1;
constexpr size_t kOutShape = 2;
constexpr size_t kdense1 = 0;
constexpr size_t kdense2 = 1;
constexpr size_t kintermediateResIndex = 2;
constexpr size_t kgroupIndicesIndex = 3;
constexpr size_t kshapeIndex = 4;
constexpr size_t kSeta_b = 0;
constexpr size_t kSetb_a = 1;
constexpr size_t kSetintersection = 2;
constexpr size_t kSetunion = 3;
}

template<typename T>
void printVector(const std::vector<T>& v) {

	for (auto it = v.begin(); it != v.end(); it++) {
		std::cout << *it << " ";
	}
	std::cout << std::endl;
}

// bool SparseToSparseSetOperationGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
//               const std::vector<AddressPtr> &outputs, void *stream){
//     cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);

//     // indices_shape = std::vector<size_t>(inputs.at(kAIndex0)->GetDeviceShape().begin(),
//     //                                    inputs.at(kAIndex0)->GetDeviceShape().end());
//     // ndims = indices_shape.size() > 1 ? indices_shape[1] : 1;

//      //ndims = inputs[kAIndex2]->GetShapeVector()[0];
//     // std::cout<<"ndims"<<ndims<<std::endl;

//     int64_t x_22_shape[sparse_ndims]={0};
//     std::cout<<"sparse_ndims"<<sparse_ndims<<std::endl;

//     int64_t *input_output_shape_B = GetDeviceAddress<int64_t>(inputs, kBIndex5);
//     CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//     cudaMemcpyAsync(x_22_shape, input_output_shape_B, sparse_ndims * sizeof(int64_t), cudaMemcpyDeviceToHost,
//                      reinterpret_cast<cudaStream_t>(cuda_stream)),
//      "cudaMemcpyAsync indices failed");
//      std::vector<int64_t>x_2_shape(x_22_shape,x_22_shape+sparse_ndims);
//     (void)std::transform(x_2_shape.begin(), x_2_shape.end(), std::back_inserter(x_2_shape_),
//                          [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
//                          std::cout<<"check 1"<<std::endl;
//                          printVector(x_2_shape_);
//                          std::cout<<"check 2"<<std::endl;


//     int64_t x_11_shape[sparse_ndims]={0};
//     int64_t *input_output_shape_A = GetDeviceAddress<int64_t>(inputs, kAIndex2);
//     CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
//     cudaMemcpyAsync(x_11_shape, input_output_shape_A, sparse_ndims * sizeof(int64_t), cudaMemcpyDeviceToHost,
//                      reinterpret_cast<cudaStream_t>(cuda_stream)),
//      "cudaMemcpyAsync indices failed");
//      std::vector<int64_t>x_1_shape(x_11_shape,x_11_shape+sparse_ndims);
//     (void)std::transform(x_1_shape.begin(), x_1_shape.end(), std::back_inserter(x_1_shape_),
//                          [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
//                          std::cout<<"check 1"<<std::endl;
//                          printVector(x_1_shape_);
//                          std::cout<<"check 2"<<std::endl;
//    x_2_last_dim_ = x_2_shape_[sparse_ndims - 1];
//    x_1_last_dim_ = x_1_shape_[sparse_ndims - 1];
//    std::cout<<"dims_number_"<<sparse_ndims<<std::endl;  
//    std::cout<<"x1_last_dim"<<x_1_last_dim_<<std::endl;
//    std::cout<<"x2_last_dim"<<x_2_last_dim_<<std::endl;
//     x_1_size_ = std::accumulate(x_1_shape.begin(), x_1_shape.end(), 1, std::multiplies{});
//   for (size_t i = 0; i < x_1_shape_.size(); ++i) {
//     output_elements_A *= x_1_shape_[i];
//   }
//     for (size_t i = 0; i < x_2_shape_.size(); ++i) {
//     output_elements_B *= x_2_shape_[i];
//   }
//   std::cout<<"output_elements_A"<<output_elements_A<<std::endl;
//   std::cout<<"output_elements_B"<<output_elements_B<<std::endl;
//   x_1_size_ = std::accumulate(x_1_shape.begin(), x_1_shape.end(), 1, std::multiplies{});
//   x_2_size_ = std::accumulate(x_2_shape.begin(), x_2_shape.end(), 1, std::multiplies{});

//           return true;




//               }

bool SparseToSparseSetOperationGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                  const std::vector<KernelTensorPtr> &inputs,
                                                  const std::vector<KernelTensorPtr> &outputs) {
  std::cout<<"init begin"<<std::endl;
  auto kernel_ptr = std::dynamic_pointer_cast<ops::SparseToSparseSetOperation>(base_operator);
  kernel_name_ = base_operator->GetPrim()->name();
  size_t input_num = inputs.size();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputsNum, kernel_name_);
  if (input_num != kInputsNum) {
    MS_LOG(ERROR) << "For " << kernel_name_ << ", input should  " << kInputsNum << " tensors, but get " << input_num;
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << " it does not support this kernel data type: " << kernel_attr;
    return false;
  }

  is_need_retrieve_output_shape_ = true;  // Need a dynamic shape.
  set_operation_ = kernel_ptr->get_operation(); 
  kernel_func_ = func_list_[index].second;
  indices_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  values_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex1).first);
  return true;
}

  void SparseToSparseSetOperationGpuKernelMod:: ResetResource() noexcept {
  //x_1_shape_.clear();
  //x_1_shape.clear();
  x_2_shape_.clear();
  a_indices_shape_.clear();
  a_values_shape_.clear();
  a_shape_shape_.clear();
  b_indices_shape_.clear();
  b_values_shape_.clear();
  b_shape_shape_.clear();
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

int SparseToSparseSetOperationGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                   const std::vector<KernelTensorPtr> &inputs,
                                                   const std::vector<KernelTensorPtr> &outputs,
                                                   const std::map<uint32_t, tensor::TensorPtr> &) {
  std::cout<<"resize begin"<<std::endl;
    for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  ResetResource();
  outputs_ = outputs;
  indices_shape_A = std::vector<size_t>(inputs.at(kAIndex0)->GetDeviceShapeAdaptively().begin(),
                                       inputs.at(kAIndex0)->GetDeviceShapeAdaptively().end());
  output_shape_A = std::vector<size_t>(inputs.at(kAIndex2)->GetDeviceShapeAdaptively().begin(),
                                      inputs.at(kAIndex2)->GetDeviceShapeAdaptively().end());
  std::vector<size_t> input_shape_values_A = std::vector<size_t>(inputs.at(kAIndex1)->GetDeviceShapeAdaptively().begin(),
                                                               inputs.at(kAIndex1)->GetDeviceShapeAdaptively().end());
  indices_dims_A = indices_shape_A.size();
  ndims_A = indices_shape_A.size() > 1 ? indices_shape_A[1] : 1;
  num_elems_A = indices_shape_A.size() > 0 ? indices_shape_A[0] : 1;
  values_size_A = input_shape_values_A[0];
  output_elements_A = 1;
  input_elements_indices_A = std::accumulate(indices_shape_A.begin(), indices_shape_A.end(), 1, std::multiplies<size_t>());
  input_elements_output_shape_A =
    std::accumulate(output_shape_A.begin(), output_shape_A.end(), 1, std::multiplies<size_t>());
  input_elements_values_A =
    std::accumulate(input_shape_values_A.begin(), input_shape_values_A.end(), 1, std::multiplies<size_t>());
  size_t input_size_indices_A = input_elements_indices_A * indices_size_;
  size_t input_size_values_A = input_elements_values_A * values_size_;
  size_t input_size_output_shape_A = input_elements_output_shape_A * indices_size_;
  size_t output_size_A = output_elements_A * values_size_;
  //size_t output_size_A = 9 * values_size_;
  input_size_list_.push_back(input_size_indices_A);
  input_size_list_.push_back(input_size_values_A);
  input_size_list_.push_back(input_size_output_shape_A);
  workspace_size_list_.push_back(output_size_A);

  std::cout<<"output_elements_A"<< output_elements_A <<std::endl;



  indices_shape_B = std::vector<size_t>(inputs.at(kBIndex3)->GetDeviceShapeAdaptively().begin(),
                                       inputs.at(kBIndex3)->GetDeviceShapeAdaptively().end());
  output_shape_B = std::vector<size_t>(inputs.at(kBIndex5)->GetDeviceShapeAdaptively().begin(),
                                      inputs.at(kBIndex5)->GetDeviceShapeAdaptively().end());
  std::vector<size_t> input_shape_values_B = std::vector<size_t>(inputs.at(kBIndex4)->GetDeviceShapeAdaptively().begin(),
                                                               inputs.at(kBIndex4)->GetDeviceShapeAdaptively().end());
  indices_dims_B = indices_shape_B.size();
  ndims_B = indices_shape_B.size() > 1 ? indices_shape_B[1] : 1;
  num_elems_B = indices_shape_B.size() > 0 ? indices_shape_B[0] : 1;
  values_size_B = input_shape_values_B[0];
  //output_elements_B = 1;
  input_elements_indices_B = std::accumulate(indices_shape_B.begin(), indices_shape_B.end(), 1, std::multiplies<size_t>());
  input_elements_values_B =
    std::accumulate(input_shape_values_B.begin(), input_shape_values_B.end(), 1, std::multiplies<size_t>());
  input_elements_output_shape_B =
    std::accumulate(output_shape_B.begin(), output_shape_B.end(), 1, std::multiplies<size_t>());
  size_t input_size_indices_B = input_elements_indices_B * indices_size_;
  size_t input_size_values_B = input_elements_values_B * values_size_;
  size_t input_size_output_shape_B = input_elements_output_shape_B * indices_size_;
  //size_t output_size_B = output_elements_B * values_size_;
  size_t output_size_B = 9 * values_size_;
  input_size_list_.push_back(input_size_indices_B);
  input_size_list_.push_back(input_size_values_B);
  input_size_list_.push_back(input_size_output_shape_B);
  workspace_size_list_.push_back(output_size_B);


  auto b_values_shape = inputs.at(kAIndex2)->GetShapeVector();
  auto a_values_shape = inputs.at(kBIndex5)->GetShapeVector();
  (void)std::transform(b_values_shape.begin(), b_values_shape.end(), std::back_inserter(b_values_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); }); 
  (void)std::transform(a_values_shape.begin(), a_values_shape.end(), std::back_inserter(a_values_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); }); 
  b_values_size_ = std::accumulate(b_values_shape_.begin(), b_values_shape_.end(), 1, std::multiplies{});
  a_values_size_ = std::accumulate(a_values_shape_.begin(), a_values_shape_.end(), 1, std::multiplies{});

//   std::cout<<"x_1_size_"<<x_1_size_<<std::endl;
   dims_number_ = ndims_A;
   auto x_2_shape = inputs.at(kBIndex5)->GetShapeVector();

   x_2_size_ = std::accumulate(x_2_shape.begin(), x_2_shape.end(), 1, std::multiplies{});
   std::cout<<"x_2_size_"<< x_2_size_<<std::endl;

  output_size_list_.push_back((a_values_size_ + a_values_size_) * dims_number_ * sizeof(int64_t));
  output_size_list_.push_back((a_values_size_ + a_values_size_) * values_size_);
  //output_size_list_.push_back(x_1_shape_.size() * sizeof(int64_t));
  output_size_list_.push_back(x_2_size_ * sizeof(int64_t));

  workspace_size_list_.push_back((a_values_size_ + a_values_size_) * indices_size_);//要改
  workspace_size_list_.push_back((dims_number_ - 1) * sizeof(int64_t));
  workspace_size_list_.push_back(dims_number_ * sizeof(size_t));
  std::cout << "input_size_list_:\n";
  for (auto i = input_size_list_.begin(); i != input_size_list_.end(); i++) {
    std::cout << *i << ' ';
  }
  std::cout << "\nworkspace_size_list_:\n";
  for (auto i = workspace_size_list_.begin(); i != workspace_size_list_.end(); i++) {
    std::cout << *i << ' ';
  }
  std::cout << "\noutput_size_list_:\n";
  for (auto i = output_size_list_.begin(); i != output_size_list_.end(); i++) {
    std::cout << *i << ' ';
  }
  std::cout << "end resize\n";
  return KRET_OK;
}

template <typename S>
bool SparseToSparseSetOperationGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                          const std::vector<AddressPtr> &workspace,
                                                          const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  std::cout<<"launch start"<<std::endl; 
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  int64_t *input_indices_A = GetDeviceAddress<int64_t>(inputs, kAIndex0);
  int64_t *input_output_shape_A = GetDeviceAddress<int64_t>(inputs, kAIndex2);
  S *input_values_A = GetDeviceAddress<S>(inputs, kAIndex1);
  S *output_A = GetDeviceAddress<S>(workspace, kdense1);

  int64_t *input_indices_B = GetDeviceAddress<int64_t>(inputs, kBIndex3);
  int64_t *input_output_shape_B = GetDeviceAddress<int64_t>(inputs, kBIndex5);
  S *input_values_B = GetDeviceAddress<S>(inputs, kBIndex4);
  S *output_B = GetDeviceAddress<S>(workspace, kdense2);
  
  int64_t *output_indices = GetDeviceAddress<int64_t>(outputs, kOutIndices);
  S *output_values = GetDeviceAddress<S>(outputs, kOutValues);
  int64_t *output_shape = GetDeviceAddress<int64_t>(outputs, kOutShape);



   int64_t x_11_shape[ndims_A]={0}; 
   //int64_t *x_1_shape = reinterpret_cast<int64_t *>(malloc(ndims_A));
   CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
     cudaMemcpyAsync(x_11_shape, input_output_shape_A, ndims_A * sizeof(int64_t), cudaMemcpyDeviceToHost,
                     reinterpret_cast<cudaStream_t>(cuda_stream_)),
     "cudaMemcpyAsync indices failed");
     //std::cout<<"sizeof(x_11_shape)"<< sizeof(x_11_shape)<<std::endl;
   std::vector<int64_t>x_1_shape(x_11_shape,x_11_shape+ndims_A);

    (void)std::transform(x_1_shape.begin(), x_1_shape.end(), std::back_inserter(x_1_shape_),
                         [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
   x_1_last_dim_ = x_1_shape_[dims_number_ - 1];

 
  groupshape_ = x_1_size_ / x_1_last_dim_;

   int64_t x_22_shape[ndims_B]={0}; 
   //int64_t *x_1_shape = reinterpret_cast<int64_t *>(malloc(ndims_A));
   CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
     cudaMemcpyAsync(x_22_shape, input_output_shape_B, ndims_B * sizeof(int64_t), cudaMemcpyDeviceToHost,
                     reinterpret_cast<cudaStream_t>(cuda_stream_)),
     "cudaMemcpyAsync indices failed");
     //std::cout<<"sizeof(x_11_shape)"<< sizeof(x_11_shape)<<std::endl;
   std::vector<int64_t>x_2_shape(x_22_shape,x_22_shape+ndims_B);

    (void)std::transform(x_2_shape.begin(), x_2_shape.end(), std::back_inserter(x_2_shape_),
                         [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
   x_2_last_dim_ = x_2_shape_[dims_number_ - 1];



  CallSparseToDense1(input_indices_A, input_values_A, num_elems_A, input_elements_values_A, input_output_shape_A, ndims_A, output_A,
                    device_id_, cuda_stream_);
  CallSparseToDense1(input_indices_B, input_values_B, num_elems_B, input_elements_values_B, input_output_shape_B, ndims_B, output_B,
                    device_id_, cuda_stream_);
    size_t set_operation = 0;
  if (set_operation_ == "a-b") {
    set_operation = kSeta_b;
  } else if (set_operation_ == "b-a") {
    set_operation = kSetb_a;
  } else if (set_operation_ == "intersection") {
    set_operation = kSetintersection;
  } else if (set_operation_ == "union") {
    set_operation = kSetunion;
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << ","
                      << ", the attr set_operation must be any one of "
                         "['a-b','b-a','intersection','union'], "
                      << "but got " << set_operation_ << ".";
  }
  S *intermediate_res = GetDeviceAddress<S>(workspace, kintermediateResIndex);
  int64_t *group_indices_d = GetDeviceAddress<int64_t>(workspace, kgroupIndicesIndex);
  size_t *shapes_d = GetDeviceAddress<size_t>(workspace, kshapeIndex);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(shapes_d, x_1_shape_.data(), x_1_shape_.size() * sizeof(size_t), cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(cuda_stream_)),
    "cuda memcpy failed!");
  output_length_ = CalSparseToSparseSetOperation(output_A, output_B, output_indices, output_values, output_shape, groupshape_, intermediate_res,
                                               set_operation, group_indices_d, shapes_d, x_1_last_dim_, x_2_last_dim_,
                                               dims_number_, device_id_, cuda_stream_);

  std::cout<<"launch end"<<std::endl; 
  return true;
}

void SparseToSparseSetOperationGpuKernelMod::SyncData() {
  std::cout<<"syncdata start"<<std::endl;
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(cuda_stream_),
                                     "For SparseToSparseSetOperation cudaStreamSynchronized failed.");
  std::vector<int64_t> output_indices_shape = {output_length_, int64_t(dims_number_)};
  std::vector<int64_t> output_values_shape = {output_length_};
  std::vector<int64_t> output_shape_shape = {int64_t(dims_number_)};
  outputs_[kIndex0]->SetShapeVector(output_indices_shape);
  outputs_[kIndex1]->SetShapeVector(output_values_shape);
  outputs_[kIndex2]->SetShapeVector(output_shape_shape);
  std::cout<<"syncdata end"<<std::endl;
}

std::vector<std::pair<KernelAttr, SparseToSparseSetOperationGpuKernelMod::SparseToSparseSetOperationLaunchFunc>>
  SparseToSparseSetOperationGpuKernelMod::func_list_ = {
    {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt8)
      .AddOutputAttr(kNumberTypeInt64),
      &SparseToSparseSetOperationGpuKernelMod::LaunchKernel<int8_t>},
    {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt16)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt16)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt16)
      .AddOutputAttr(kNumberTypeInt64),
      &SparseToSparseSetOperationGpuKernelMod::LaunchKernel<int16_t>},
    {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt32)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt32)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt32)
      .AddOutputAttr(kNumberTypeInt64),
      &SparseToSparseSetOperationGpuKernelMod::LaunchKernel<int32_t>},
    {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt8)
      .AddOutputAttr(kNumberTypeInt64),
      &SparseToSparseSetOperationGpuKernelMod::LaunchKernel<int64_t>},
      {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeUInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeUInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeUInt8)
      .AddOutputAttr(kNumberTypeInt64),
      &SparseToSparseSetOperationGpuKernelMod::LaunchKernel<uint8_t>},
    {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeUInt16)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeUInt16)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeUInt16)
      .AddOutputAttr(kNumberTypeInt64),
      &SparseToSparseSetOperationGpuKernelMod::LaunchKernel<uint16_t>}
};

std::vector<KernelAttr> SparseToSparseSetOperationGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](
      const std::pair<KernelAttr, SparseToSparseSetOperationGpuKernelMod::SparseToSparseSetOperationLaunchFunc> &pair) {
      return pair.first;
    });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseToSparseSetOperation, SparseToSparseSetOperationGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore