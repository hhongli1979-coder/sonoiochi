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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EMBEDDING_BAG_DENSE_GRAD_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EMBEDDING_BAG_DENSE_GRAD_CPU_KERNEL_H_

#include <utility>
#include <vector>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class EmbeddingBagDenseGradCpuKernelMod : public NativeCpuKernelMod, public MatchKernelHelper<EmbeddingBagDenseGradCpuKernelMod> {
 public:
  EmbeddingBagDenseGradCpuKernelMod() = default;
  ~EmbeddingBagDenseGradCpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) {
    MS_EXCEPTION_IF_NULL(kernel_func_);
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  const std::vector<std::pair<KernelAttr, KernelRunFunc>> &GetFuncList() const override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }

 private:
  template <typename T_IN, typename T_IDX>
  int index_select0_nonzero(T_IN *input, T_IDX *indices, std::vector<std::vector<T_IN>> &output, size_t len_row,
                            size_t len_idx);

  template <typename scalar_t>
  void embedding_axpy(int64_t n, const scalar_t &_a, const void *_x, int64_t incx, void *_y, int64_t incy);

  template <typename index_t>
  std::vector<index_t> compute_counts(int64_t num_weights, index_t *indices_data, int64_t indices_length);

  template <typename index_t>
  std::vector<index_t> compute_counts_uniq(int64_t num_weights, index_t *indices_data, int64_t indices_length,
                                                  const std::vector<index_t> &counts);

  template <typename scalar_t, typename index_t>
  bool EmbeddingBagDenseGradSumMeanCompute(const std::vector<AddressPtr> &inputs,
                                               const std::vector<AddressPtr> &outputs,
                                               std::vector<index_t> offset2bag_datas);

  template <typename scalar_t, typename index_t>
  bool EmbeddingBagDenseGradCompute(const std::vector<AddressPtr> &inputs,
                                    const std::vector<AddressPtr> &outputs);

  template <typename DATA_T>
  bool EmbeddingBagDenseGrad_COMPUTE_CASE(const std::vector<AddressPtr> &inputs,
                                          const std::vector<AddressPtr> &outputs);

  template <typename T>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                    const std::vector<kernel::AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs);

  std::vector<int64_t> grad_shape;
  std::vector<int64_t> indices_shape;
  std::vector<int64_t> offset_shape;
  std::vector<int64_t> offset2bag_shape;
  std::vector<int64_t> psw_shape;
  std::vector<int64_t> bag_size_shape;
  std::vector<int64_t> maximum_indices_shape;
  std::vector<int64_t> output_shape;
  std::string mode = "mean";
  int32_t num_weights = 0;
  bool scale_grad_by_freq = false;
  TypeId grad_type{kTypeUnknown};
  TypeId indices_type{kTypeUnknown};
  TypeId offset_type{kTypeUnknown};
  TypeId offset2bag_type{kTypeUnknown};
  TypeId psw_type{kTypeUnknown};
  TypeId bag_size_type{kTypeUnknown};
  TypeId mi_type{kTypeUnknown};
  TypeId output_type{kTypeUnknown};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EMBEDDING_BAG_DENSE_GRAD_CPU_KERNEL_H_
