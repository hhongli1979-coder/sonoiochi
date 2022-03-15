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
#include "random_poisson.h"
namespace mindspore {
namespace kernel {
namespace {
  const char *kRandomPoisson = "RandomPoissonV2";

#define RANDOM_POISSON_GENERATE_CASE(DTYPE, TYPE)   \
  case (DTYPE): {                                   \
      Generate<TYPE>(inputs, output);                  \
      break;                                        \
    }

#define RANDOM_POISSON_EIGEN_TENSOR_ASSIGN_CASE(ALIGNMENT_TYPE)       \
  Eigen::TensorMap<Eigen::Tensor<T, 1>, ALIGNMENT_TYPE> eigen_output( \
      static_cast<T *>(output->GetData()),                            \
      output->GetTensorShape()->NumElements());                       \
  PoissonRandomGenerator<T> m_generator(rate_flat[0], final_seed);    \
  for (int i = 0; i < num_of_rate; i++) {                             \
    m_generator.setRate(rate_flat[i]);                                \
    for (int j = i; j < num_of_output; j += num_of_rate) {            \
      eigen_output(j) = m_generator.gen();                            \
    }                                                                 \
  }
}

void RandomPoissonV2CPUKernelMod::InitKernel(const CNodePtr &kernel_node){
  	MS_EXCEPTION_IF_NULL(kernel_node);
  	kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  	cnode_ptr_ = kernel_node;

}





  bool RandomPoissonV2CPUKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs) {

    //Tensor *input_0 = ctx.Input(kFirstInputIndex);
    auto *input_0 = inputs[0]->addr;
    KERNEL_CHECK_NULLPTR(input_0, KERNEL_STATUS_PARAM_INVALID, "Get input_0 shape failed")

    //Tensor *input_1 = ctx.Input(kSecondInputIndex);
    auto *input_1 = inputs[1]->addr;
    KERNEL_CHECK_NULLPTR(input_1, KERNEL_STATUS_PARAM_INVALID, "Get input_1 rate failed")

    //Tensor *output = ctx.Output(kFirstOutputIndex);
    auto *output = outputs[0]->addr;
    KERNEL_CHECK_NULLPTR(output, KERNEL_STATUS_PARAM_INVALID, "Get output failed")
    auto data_type = static_cast<DataType>(output->GetDataType());
    switch (data_type) {
      RANDOM_POISSON_GENERATE_CASE(DT_FLOAT16, Eigen::half)
      RANDOM_POISSON_GENERATE_CASE(DT_FLOAT, float)
      RANDOM_POISSON_GENERATE_CASE(DT_DOUBLE, double)
      RANDOM_POISSON_GENERATE_CASE(DT_INT32, int)
      RANDOM_POISSON_GENERATE_CASE(DT_INT64, long)
    default:
      KERNEL_LOG_ERROR("RandomPoisson kernel data type [%s] not support.",
                       DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
  }

  	template <typename T>
	  void Generate(const std::vector<AddressPtr> &inputs,Tensor *output) {
    uint64_t final_seed = 0;
    auto attr_seed = common::AnfAlgo::GetNodeAttr<int64_t>(cnode_ptr_, "seed");
    if (attr_seed != nullptr) {
      final_seed = attr_seed->GetInt();
    }
    if (final_seed == 0) {
      auto attr_seed2 = common::AnfAlgo::GetNodeAttr<int64_t>(cnode_ptr_, "seed2");
      if (attr_seed2 != nullptr) {
        final_seed = attr_seed2->GetInt();
      }
    }

    //Tensor *input_1 = ctx.Input(kSecondInputIndex);
    auto *input_1 =inputs[1]->addr;
    double *rate_flat = static_cast<double *>(input_1->GetData());
    int64_t num_of_rate = input_1->NumElements();
    int64_t num_of_output = output->GetTensorShape()->NumElements();
    if (AddrAlignedCheck(output->GetData())) {
      RANDOM_POISSON_EIGEN_TENSOR_ASSIGN_CASE(Eigen::Aligned);
    }
    else {
      RANDOM_POISSON_EIGEN_TENSOR_ASSIGN_CASE(Eigen::Unaligned);
    }
  }

  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeFloat).AddOutputAttr(kNumberTypeFloat),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeFloat).AddOutputAttr(kNumberTypeFloat),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
  RandomPoissonV2CpuKernelMod);
  MS_REG_CPU_KERNEL(
  RandomPoissonV2,  
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  RandomPoissonV2CpuKernelMod);


}  // namespace kernel
}  // namespace mindspore