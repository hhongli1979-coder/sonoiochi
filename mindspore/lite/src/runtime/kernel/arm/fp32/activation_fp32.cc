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

#include "src/runtime/kernel/arm/fp32/activation_fp32.h"
#include <map>
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "nnacl/fp16/activation_fp16.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::ActivationType_ELU;
using mindspore::schema::ActivationType_GELU;
using mindspore::schema::ActivationType_HARD_TANH;
using mindspore::schema::ActivationType_HSIGMOID;
using mindspore::schema::ActivationType_HSWISH;
using mindspore::schema::ActivationType_LEAKY_RELU;
using mindspore::schema::ActivationType_RELU;
using mindspore::schema::ActivationType_RELU6;
using mindspore::schema::ActivationType_SIGMOID;
using mindspore::schema::ActivationType_SOFTPLUS;
using mindspore::schema::ActivationType_SWISH;
using mindspore::schema::ActivationType_TANH;
using mindspore::schema::PrimitiveType_Activation;

namespace mindspore::kernel {
int ActivationCPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), 1);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  CHECK_NULL_RETURN(in_tensors_[kInputIndex]);
  CHECK_NULL_RETURN(out_tensors_[kOutputIndex]);

  ACTIVATION_FUNC_INFO fun_table[] = {{ActivationType_RELU, ReluWithParam, Int32ReluWithParam},
                                      {ActivationType_RELU6, Relu6WithParam, nullptr},
                                      {ActivationType_LEAKY_RELU, LReluWithParam, nullptr},
                                      {ActivationType_SIGMOID, SigmoidWithParam, nullptr},
                                      {ActivationType_TANH, TanhWithParam, nullptr},
                                      {ActivationType_HSWISH, HSwishWithParam, nullptr},
                                      {ActivationType_SWISH, SwishWithParam, nullptr},
                                      {ActivationType_HSIGMOID, HSigmoidWithParam, nullptr},
                                      {ActivationType_HARD_TANH, HardTanhWithParam, nullptr},
                                      {ActivationType_GELU, GeluWithParam, nullptr},
                                      {ActivationType_SOFTPLUS, SoftplusWithParam, nullptr},
                                      {ActivationType_ELU, EluWithParam, nullptr}};

  size_t length = sizeof(fun_table) / sizeof(ACTIVATION_FUNC_INFO);
  for (size_t i = 0; i < length; i++) {
    if (fun_table[i].act_type_ == param_->type_) {
      act_fun_ = fun_table[i].func_;
      int_act_fun_ = fun_table[i].int_func_;
      break;
    }
  }

#ifdef ENABLE_FP16
  std::map<int, ActivationFunFp16> fp16_fun_table = {
    {ActivationType_RELU, ReluFp16WithParam},          {ActivationType_RELU6, Relu6Fp16WithParam},
    {ActivationType_LEAKY_RELU, LReluFp16WithParam},   {ActivationType_SIGMOID, SigmoidFp16WithParam},
    {ActivationType_TANH, TanhFp16WithParam},          {ActivationType_HSWISH, HSwishFp16WithParam},
    {ActivationType_SWISH, SwishFp16WithParam},        {ActivationType_HSIGMOID, HSigmoidFp16WithParam},
    {ActivationType_HARD_TANH, HardTanhFp16WithParam}, {ActivationType_GELU, GeluFp16WithParam},
    {ActivationType_SOFTPLUS, SoftplusFp16WithParam},  {ActivationType_ELU, EluFp16WithParam}};
  auto iter = std::find_if(fp16_fun_table.begin(), fp16_fun_table.end(),
                           [&](const auto &pair) { return pair.first == param_->type_; });
  if (iter != fp16_fun_table.end()) {
    fp16_act_fun_ = iter->second;
  }
#endif
  param_->approximate_ = true;
  return RET_OK;
}

int ActivationCPUKernel::ReSize() { return RET_OK; }

int ActivationCPUKernel::DoActivation(int task_id) {
  auto input = in_tensors_[kInputIndex]->data();
  auto output = out_tensors_[kOutputIndex]->data();
  CHECK_NULL_RETURN(input);
  CHECK_NULL_RETURN(output);
  auto length = in_tensors_[kInputIndex]->ElementsNum();
  int unit_per_thread = UP_DIV(length, op_parameter_->thread_num_);
  int begin = unit_per_thread * task_id;
  int end = MSMIN(begin + unit_per_thread, length);
  if (begin >= end) {
    return RET_OK;
  }
  auto data_type = in_tensors_[kInputIndex]->data_type();
  int ret = RET_OK;
  if (data_type == kNumberTypeFloat32) {
    CHECK_NULL_RETURN(act_fun_);
    ret = act_fun_(static_cast<float *>(input) + begin, end - begin, static_cast<float *>(output) + begin, param_);
  } else if (data_type == kNumberTypeInt32) {
    CHECK_NULL_RETURN(int_act_fun_);
    ret = int_act_fun_(static_cast<int *>(input) + begin, end - begin, static_cast<int *>(output) + begin, param_);
  } else {
#ifdef ENABLE_FP16
    CHECK_NULL_RETURN(fp16_act_fun_);
    ret = fp16_act_fun_(static_cast<float16_t *>(input) + begin, end - begin, static_cast<float16_t *>(output) + begin,
                        param_);
#endif
  }
  return ret;
}

int ActivationRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto kernel = static_cast<ActivationCPUKernel *>(cdata);
  CHECK_NULL_RETURN(kernel);
  return kernel->DoActivation(task_id);
}

int ActivationCPUKernel::Run() {
  int ret = ParallelLaunch(this->ms_context_, ActivationRun, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "ActivationRun failed, ret: " << ret;
  }
  return ret;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Activation, LiteKernelCreator<ActivationCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_Activation, LiteKernelCreator<ActivationCPUKernel>)
#ifdef ENABLE_FP16
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_Activation, LiteKernelCreator<ActivationCPUKernel>)
#endif
}  // namespace mindspore::kernel
