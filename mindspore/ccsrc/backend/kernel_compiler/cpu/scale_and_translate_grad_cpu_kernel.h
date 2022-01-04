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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SCALE_AND_TRANSLATE_GRAD_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SCALE_AND_TRANSLATE_GRAD_CPU_KERNEL_H_

#include <string>
#include <vector>

#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/sampling_kernels.h"

namespace mindspore {
namespace kernel {
template <typename T>
class ScaleAndTranslateGradCPUKernel : public CPUKernel {
 public:
  ScaleAndTranslateGradCPUKernel() = default;

  ~ScaleAndTranslateGradCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> input0_shape_;
  std::vector<size_t> input1_shape_;
  TypeId input1_dtype_{kTypeUnknown};
  TypeId input2_dtype_{kTypeUnknown};
  TypeId input3_dtype_{kTypeUnknown};
  std::string kernel_type_;
  bool antialias_;
};

struct Spans {
  // The maximum span size of any output pixel.
  int span_size;
  // int32 tensor of size [output_dim].
  Eigen::Tensor<int32_t, 1> *starts;
  // float tensor of size [output_dim, span_size].
  Eigen::Tensor<float, 1> *weights;
};

template <typename T>
struct GatherSpans {
  uint32_t operator()(const std::vector<AddressPtr> &inputs,
                      const std::vector<AddressPtr> &outputs, int row_span_size,
                      Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> row_starts,
                      Eigen::TensorMap<Eigen::Tensor<float, 1>> row_weights,
                      int col_span_size,
                      Eigen::TensorMap<Eigen::Tensor<int32_t, 1>> col_starts,
                      Eigen::TensorMap<Eigen::Tensor<float, 1>> col_weights,
                      typename TTypes<T, 4>::Tensor input_images,
                      Eigen::TensorMap<Eigen::Tensor<float, 4>> intermediate_buffer,
                      typename TTypes<float, 4>::Tensor output_images);
};

MS_REG_CPU_KERNEL_T(
  ScaleAndTranslateGrad,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32)
    .AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32), ScaleAndTranslateGradCPUKernel, float);
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_SCALE_AND_TRANSLATE_GRAD_CPU_KERNEL_H_

