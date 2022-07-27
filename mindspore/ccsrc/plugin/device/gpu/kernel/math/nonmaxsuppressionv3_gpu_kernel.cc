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

#include "plugin/device/gpu/kernel/math/nonmaxsuppression_gpu_kernel.h"
#include <utility>
namespace mindspore {
namespace kernel {
namespace {
template <typename T, typename S>
std::unique_ptr<cukernel::GpuKernelHelperBase> CreateNonMaxSuppressionV3KernelPtr(const std::string &kernel_name,
                                                                     const uint32_t &device_id) {
  return std::make_unique<cukernel::NonMaxSuppressionV3HelperGpuKernel<T, S>>(kernel_name, device_id);
}
using NonMaxSuppressionV3PtrCreatorFunc =
  std::function<std::unique_ptr<cukernel::GpuKernelHelperBase>(const std::string &, const uint32_t &)>;

const std::vector<std::pair<KernelAttr, NonMaxSuppressionV3PtrCreatorFunc>> kernel_attr = {
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<float,float>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat16).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<float,half>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat64).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<float,double>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat16).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<half,float>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat16).
              AddInputAttr(kNumberTypeFloat16).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<half,half>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat16).
              AddInputAttr(kNumberTypeFloat64).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<half,double>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat64).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<double,float>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat64).
              AddInputAttr(kNumberTypeFloat16).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<double,half>},
  {KernelAttr().
              AddInputAttr(kNumberTypeFloat64).
              AddInputAttr(kNumberTypeFloat64).
              AddInputAttr(kNumberTypeInt32).
              AddInputAttr(kNumberTypeFloat32).
              AddInputAttr(kNumberTypeFloat32).
              AddOutputAttr(kNumberTypeInt32), CreateNonMaxSuppressionV3KernelPtr<double,double>}};
}  // namespace

bool NonMaxSuppressionV3GpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  std::vector<void *> input_ptrs = ConvertPtrs(inputs);
  std::vector<void *> work_ptrs = ConvertPtrs(workspace);
  std::vector<void *> output_ptrs = ConvertPtrs(outputs);
  if (helper_ptr_->Process(input_ptrs, output_ptrs, work_ptrs, stream_ptr) != 0) {
    return false;
  }
  return true;
}

bool NonMaxSuppressionV3GpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::NonMaxSuppressionV3>(base_operator);
  kernel_name_ = kernel_ptr->name();
  auto tensor_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(tensor_attr, GetOpSupport());
  if (!is_match) {
    return false;
  }
  helper_ptr_ = std::move(kernel_attr[index].second(kernel_name_, device_id_));
  helper_ptr_->SetKernelParam(attr_ptr_);
  // outputs_ = outputs;
  Resize(base_operator, inputs, outputs);
  return true;
}

int NonMaxSuppressionV3GpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs,
                               const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  outputs_ = outputs;
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<std::vector<int64_t>> output_shapes;
  std::vector<int64_t> inp_shape1 = inputs[0]->GetShapeVector();
  std::vector<int64_t> inp_shape2 = inputs[1]->GetShapeVector();
  std::vector<int64_t> out_shape = outputs_[0]->GetShapeVector();
  
  std::vector<int64_t> one = {1};
  input_shapes.emplace_back(inp_shape1);
  input_shapes.emplace_back(inp_shape2);
  input_shapes.emplace_back(one);
  input_shapes.emplace_back(one);
  input_shapes.emplace_back(one);
  output_shapes.emplace_back(out_shape);

  if (helper_ptr_->CalMemSize(input_shapes, output_shapes) == -1) {
    return KRET_RESIZE_FAILED;
  }

  input_size_list_ = helper_ptr_->GetInputSizeList();
  output_size_list_ = helper_ptr_->GetOutputSizeList();
  workspace_size_list_ = helper_ptr_->GetWorkSizeList();
  return KRET_OK;
}

void NonMaxSuppressionV3GpuKernelMod::SyncData() {
  // CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr_)),
  //                                    "cudaStreamSynchronized failed");
  // size_t output_num = outputs.size();
  // for (size_t i = 0; i < output_num; ++i) {
  //   std::vector<int64_t> shape = outputs_[i]->GetShapeVector();
  //   if (i == 0) {
  //     auto dyn_out = helper_ptr_->GetOutputTensorInfo();
  //     MS_EXCEPTION_IF_CHECK_FAIL(dyn_out.shapes.size() == 1 && dyn_out.shapes[0].size() == 1,
  //                                "NonMaxSuppressionV3 output info error.");
  //     shape[0] = dyn_out.shapes[0][0];
  //   }
  //   outputs_[i]->SetShapeVector(std::vector<int64_t>(shape.begin(), shape.end()));
  // }
  std::vector<int64_t> shape = outputs_[0]->GetShapeVector();
  auto dyn_out = helper_ptr_->GetOutputTensorInfo();
  MS_EXCEPTION_IF_CHECK_FAIL(dyn_out.shapes.size() == 1 && dyn_out.shapes[0].size() == 1,
                                  "NonMaxSuppressionV3 output info error.");
  shape[0] = dyn_out.shapes[0][0];
  outputs_[0]->SetShapeVector(std::vector<int64_t>(shape.begin(), shape.end()));
}

std::vector<KernelAttr>NonMaxSuppressionV3GpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(kernel_attr.begin(), kernel_attr.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, NonMaxSuppressionV3PtrCreatorFunc> &item) { return item.first; });
  return support_list;
}


MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, NonMaxSuppressionV3, NonMaxSuppressionV3GpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
