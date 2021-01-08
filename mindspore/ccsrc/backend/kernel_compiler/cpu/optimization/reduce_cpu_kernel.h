/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_REDUCE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_REDUCE_CPU_KERNEL_H_
#ifndef ENABLE_X86_SSE
#include <vector>
#include <memory>
#include <string>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
#include "backend/kernel_compiler/cpu/nnacl/reduce_fp32.h"
#include "backend/session/session_context.h"

namespace mindspore {
namespace kernel {
class ReduceCPUKernel : public CPUKernel {
  typedef int (*Reducer)(const int outer_size, const int inner_size, const int axis_size, const float *src_data,
                         float *dst_data, const int tid, const int thread_num);
  typedef int (*IntReducer)(const int outer_size, const int inner_size, const int axis_size, const int *src_data,
                            int *dst_data, const int tid, const int thread_num);
  typedef int (*BoolReducer)(const int outer_size, const int inner_size, const int axis_size, const bool *src_data,
                             bool *dst_data, const int tid, const int thread_num);
 public:
  ReduceCPUKernel() = default;
  ~ReduceCPUKernel() override {FreeTmpBuffer();};
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
  int CallReduceUnit(int task_id);

 private:
  int CheckParameter(const CNodePtr &kernel_node);
  int MallocTmpBuffer();
  void FreeTmpBuffer();
  void CalculateInnerOuterSize();
  void CalculateTmpBufferSize();
  void HandleASumAndSumSquare(void* data, int num);
  int CalculateCoeffOutput(void *output, int num);

 protected:
  ReduceParameter* reduce_param_ = nullptr;
  Reducer reducer_ = nullptr;
  BoolReducer bool_reducer_ = nullptr;
  IntReducer int_reducer_ = nullptr;
  std::vector<void *> data_buffers_;
  TypeId data_type_;
//  int num_axes_;
//  int mode_;
//  bool reduce_to_end_;
  void *src_data_ = nullptr;
  void *dst_data_ = nullptr;

  int reduce_type_ = 0;
  std::vector<size_t> axis_; //  int axes_[REDUCE_MAX_AXES_NUM];
  std::vector<size_t> shape_;
  size_t left_dims_ = 1;
  size_t stride_ = 1;

  std::vector<size_t> buffer_sizes_;
  std::vector<int> outer_sizes_;
  std::vector<int> inner_sizes_;
  std::vector<int> axis_sizes_;
  int outer_size_;
  int inner_size_;
  int axis_size_;

  int thread_count_ = 1;
  std::shared_ptr<session::Context> ctx_;
};

MS_REG_CPU_KERNEL(ReduceMean, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
                  ReduceCPUKernel);
MS_REG_CPU_KERNEL(ReduceMax, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
                  ReduceCPUKernel);
MS_REG_CPU_KERNEL(ReduceSum, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
                  ReduceCPUKernel);
MS_REG_CPU_KERNEL(ReduceMin, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
                  ReduceCPUKernel);
}  // namespace kernel
}  // namespace mindspore
#endif
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_REDUCE_CPU_KERNEL_H_
