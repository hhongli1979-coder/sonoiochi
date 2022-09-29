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

#include "plugin/device/cpu/kernel/quantile_cpu_kernel.h"
#include "mindspore/core/ops/quantile.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kQuantileInputsNum = 2;
constexpr size_t kQuantileOutputsNum = 1;
constexpr int kQuantileDefaultDim = 10000;
}  // namespace

bool QuantileCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                            const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::Quantile>(base_operator);
  if (!kernel_ptr) {
    MS_LOG(ERROR) << "cast Quantile ops failed!";
    return false;
  }
  kernel_name_ = kernel_ptr->name();
  dim_ = GetValue<int>(base_operator_->GetAttr("dim"));
  keep_dims_ = GetValue<bool>(base_operator->GetAttr("keep_dims"));
  return MatchKernelFunc(base_operator, inputs, outputs);
}

bool QuantileCpuKernelMod::CheckInputAndAttr(){
}

int QuantileCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs,
                             const std::map<uint32_t, tensor::TensorPtr> &others) {
  int ret = 0;
  if ((ret = NativeCpuKernelMod::Resize(base_operator, inputs, outputs, others)) != 0) {
    MS_LOG(WARNING) << kernel_name_ << " reinit failed.";
    return ret;
  }
  return 0;
}

uint32_t QuantileCpuKernelMod::MaybeWrapDim(int dim, int dim_post_expr) {
  if (dim == kQuantileDefaultDim) {
    return dim;
  }
  if (dim_post_expr <= 0) {
    dim_post_expr = 1;
  }
  int min = -dim_post_expr;
  int max = dim_post_expr - 1;
  if(dim < min || dim > max) {
    MS_LOG(ERROR) << "For Quantile, Dimension out of range (expected to be in range of " << min  << " and [ "<< max "]).";
  }
  if (dim < 0) {
    dim += dim_post_expr;
  }
  return dim;
}

template <typename T>
std::vector<T> transpose(std::vector<T> &f, std::vector<int64_t> &shape,
                         int index) {
  int element_count = f.size();
  int m = shape.size();
  int i;
  int *indexA = (int *)malloc(sizeof(int) * m);
  if (indexA == nullptr) {
    return {};
  }

  std::vector<int> pos(m);
  for (int i = 0; i < m; i++) pos[i] = i;
  if (m != 0) {
    std::swap(pos[m - 1], pos[((index + m) % m)]);
  }

  int *indexB = (int *)malloc(sizeof(int) * m);
  if (indexB == nullptr) {
    free(indexA);
    return {};
  }

  std::vector<T> b(element_count);
  std::vector<int64_t> shapeb(shape);
  for (int i = 0; i < m; i++) {
    shapeb[i] = shape[pos[i]];
  }

  for (int src = 0; src < element_count; src++) {
    int temp = src;
    for (i = m - 1; i >= 0; i--) {
      indexA[i] = temp % shape[i];
      temp = temp / shape[i];
    }

    for (i = 0; i < m; i++) {
      indexB[i] = indexA[pos[i]];
    }

    int dst = 0;
    temp = 1;
    for (i = m - 1; i >= 0; i--) {
      dst = dst + indexB[i] * temp;
      temp = temp * shapeb[i];
    }
    b[dst] = f[src];
  }
  free(indexA);
  free(indexB);

  return b;
}


template <typename T>
void QuantileComputeDefaultFunc(uint64_t n, uint64_t q_size,
                                std::vector<T> &sorted, T *output_addr,
                                T *q_addrs) {
  std::sort(sorted.begin(), sorted.end());
  for (uint64_t i = 0; i < q_size; ++i) {
    T index = (n - 1) * q_addrs[i];
    int32_t idx = index;
    output_addr[i] =
        sorted[idx] + (sorted[idx + 1] - sorted[idx]) * (index - idx);
  }
}

void SetQuantileOutputShape(std::vector<int64_t> &out_shape, int64_t dim,
                            int64_t input_dim, bool keep_dims, int64_t q_size,
                            std::vector<int64_t> &input_shapesize,
                            int64_t q_dim) {
  if (dim != kQuantileDefaultDim && input_dim > 0) {
    out_shape = input_shapesize;
    if (keep_dims) {
      out_shape[dim] = 1;
    } else {
      out_shape.erase(out_shape.begin() + dim);
    }
  } else if (keep_dims) {
    out_shape = std::vector<int64_t>(input_dim, 1);
  }
  if (q_dim > 0) {
    out_shape.insert(out_shape.begin(), q_size);
  }
}

template <typename T>
bool QuantileCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> &workspace,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kQuantileInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kQuantileOutputsNum, kernel_name_);

  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto q = reinterpret_cast<T*>(inputs[1]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);
  auto input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  auto q_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  size_t input_dim = input_shape.size();
  size_t q_dim = q_shape_.size();
  size_t q_size = inputs[1]->size / sizeof(T);
  total_ = inputs[0]->size / sizeof(T);


  auto input_shape = inputs.at(kIndex0)->GetShapeVector();
  dim_ = MaybeWrapDim(dim_, input_shape.size());

  if(total <= 0) {
    MS_LOG(ERROR) << "For Quantile, input tensor must be non-empty";
  }

  for (size_t j = 0; j < q_size; ++j) {
    if(q[j] <0 || q > 1){
      MS_LOG(ERROR) << "For Quantile, q values must be in the range [0, 1].";
    }
  }

  std::vector<T> sorted;
  for (uint64_t i = 0; i < total; i++) {
    sorted.push_back(input[i]);
  }
  if (dim_ == kQuantileDefaultDim) {
    QuantileComputeDefaultFunc<T>(n, q_size, sorted, output_addr, q_addrs);
  } else if(dim == input_dim - 1) {
    int64_t last_shape_size = input_shape[input_shape.size() - 1];
    ParallelRun(last_shape_size, q_size,sorted, output,q)
  } else{
    input_shapesize.push_back(1);
      sorted = transpose<T>(sorted, input_shapesize, dim);

      int32_t m = input_shapesize.size();
      if (m != 0) {
        std::swap(input_shapesize[m - 1], input_shapesize[((dim + m) % m)]);
      }
      int64_t last_shape_size = input_shapesize[input_shapesize.size() - 1];
      ParallelRun(last_shape_size, q_size,sorted, output,q)
  }
     std::vector<T> out;
    if (q_dim > 0) {
        for (int i = 0; i < l; i++) {
          out.push_back(*(output_addr + i));
        }

        int64_t out_end_shape = out_shape[out_shape.size() - 1];
        out_shape.push_back(out_end_shape);
        std::swap(out_shape[0], out_shape[out_shape.size() - 1]);
        out_shape.erase(out_shape.begin());
        out_shape.insert(out_shape.begin(), 1);
        out = transpose<T>(out, out_shape, 0);
        for (int i = 0; i < l; i++) {
          output_addr[i] = out[i];
        }
  }
  return true;
}


template <typename T>
void TransposeFwdCpuKernelMod::ParallelRun(int64_t last_shape_size, uint64_t q_size,
                                 std::vector<T> &sorted, T *output_addr,
                                 T *q_addrs) const {
  auto max_thread_num = common::ThreadPool::GetInstance().GetSyncRunThreadNum();
  const float block_size = 128.0;
  const int64_t thread_num =
    SizeToLong(count < block_size * max_thread_num ? FloatToSize(std::ceil(count / block_size)) : max_thread_num);
  std::vector<common::Task> tasks;
  for (int64_t task_id = 0; task_id < thread_num && task_id * last_shape_size < total_; ++task_id) {
    auto task = [this, &input_addr, &output_addr, task_id, thread_num]() {
      DoQuantile(last_shape_size,q_size,sorted, output_addr,q_addrs, task_id);
      return common::SUCCESS;
    };
    (void)tasks.emplace_back(task);
  }
  ParallelLaunch(tasks);
}

template <typename T>
void DoQuantile(int64_t last_shape_size, uint64_t q_size,
                                 std::vector<T> &sorted, T *output_addr,
                                 T *q_addrs,int64_t task_id) {
  for (u_int64_t i = task_id * last_shape_size; i < (task_id + 1) * last_shape_size; i++) {
    sort(sorted.begin() + i * last_shape_size,
         sorted.begin() + (i + 1) * last_shape_size);
    for (uint64_t j = 0; j < q_size; ++j) {
      T index = (last_shape_size - 1) * q_addrs[j];
      int32_t idx = index;
      output_addr[i * q_size + j] = sorted[idx + i * last_shape_size] +
                                    (sorted[idx + 1 + i * last_shape_size] -
                                     sorted[idx + i * last_shape_size]) *
                                        (index - idx);
    }
  }
}


const std::vector<std::pair<KernelAttr, QuantileCpuKernelMod::KernelRunFunc>> &QuantileCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, QuantileCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<uint8_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<int8_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<uint16_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<int16_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<uint32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<uint64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchDiffKernel<int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &QuantileCpuKernelMod::LaunchSameKernel<float16>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchSameKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &QuantileCpuKernelMod::LaunchSameKernel<double>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
     &QuantileCpuKernelMod::LaunchSameKernel<std::complex<float>>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
     &QuantileCpuKernelMod::LaunchSameKernel<std::complex<double>>},
    {KernelAttr().AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeFloat32),
     &QuantileCpuKernelMod::LaunchBoolKernel<bool>}};
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Quantile, QuantileCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore