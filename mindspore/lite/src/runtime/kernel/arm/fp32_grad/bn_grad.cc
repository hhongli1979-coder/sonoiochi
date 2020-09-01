/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "src/runtime/kernel/arm/fp32_grad/bn_grad.h"
#include <algorithm>
#include <vector>
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/runtime/kernel/arm/nnacl/fp32_grad/batch_norm.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_BNGrad;

/* 
{dy}
{x }
{scale }
{save_mean }
{save_inv_variance }
*/
namespace mindspore::kernel {

OpParameter *PopulateBNGradParameter(const lite::Primitive *primitive) {
  BNGradParameter *param = new (std::nothrow) BNGradParameter();
  if (param == nullptr) {
    MS_LOG(ERROR) << "new Param for conv grad filter failed.";
    return nullptr;
  }
  param->op_parameter_.type_ = primitive->Type();

  auto bngrad_primitive = primitive->Value()->value_as_BNGrad();
  param->epsilon_ = bngrad_primitive->eps();
  param->momentum_ = bngrad_primitive->momentum();
  return reinterpret_cast<OpParameter *>(param);
}


int BNGradCPUKernel::Init() {
  auto *input_x = in_tensors_.at(1);
  int channels = input_x->shape().at(kNHWC_C);
  workspace_size = 5 * channels;
  workspace = new float[workspace_size];
  return RET_OK;
}

int BNGradCPUKernel::ReSize() { return RET_OK; }

int BNGradCPUKernel::Run() {
  // std::cout << "run succ" << std::endl;
  auto prepare_ret = Prepare();
  if (prepare_ret != RET_OK) {
    MS_LOG(ERROR) << "Prepare fail!ret: " << prepare_ret;
    return prepare_ret;
  }
  auto bn_param = reinterpret_cast<BNGradParameter *>(op_parameter_);
  auto *input_yt = in_tensors_.at(0);
  auto *input_x = in_tensors_.at(1);
  auto *input_scale = in_tensors_.at(2);
  auto *input_mean = in_tensors_.at(3);
  auto *input_var = in_tensors_.at(4);
  auto *output_dx = out_tensors_.at(0);
  auto *output_scale = out_tensors_.at(1);
  auto *output_bias = out_tensors_.at(2);
  // Tensor *bias = input[5];
  int batch = input_x->shape().at(kNHWC_N);
  int channels = input_x->shape().at(kNHWC_C);
  int spatial = input_x->shape().at(kNHWC_H) * input_x->shape().at(kNHWC_W);
  float eps = bn_param->epsilon_;
  std::fill(workspace, workspace + workspace_size, 0.f);
  float *mean = workspace;
  float *variance = mean + channels;
  float *mean_delta = variance + channels;
  float *variance_delta = mean_delta + channels;
  float *mean_add_delta = variance_delta + channels;

  float *x = reinterpret_cast<float *>(input_x->Data());
  float *yt = reinterpret_cast<float *>(input_yt->Data());
  float *scale = reinterpret_cast<float *>(input_scale->Data());
  float *sv_mean = reinterpret_cast<float *>(input_mean->Data());
  float *sv_variance = reinterpret_cast<float *>(input_var->Data());
  float *dx = reinterpret_cast<float *>(output_dx->Data());
  float *dscale = reinterpret_cast<float *>(output_scale->Data());
  float *dbias = reinterpret_cast<float *>(output_bias->Data());

  std::copy(yt, yt + batch * channels * spatial, dx);
  meanVar(x, batch, spatial, channels, mean, variance);
  scaleBias(scale, batch, channels, spatial, dx);
  meanDelta(dx, spatial, channels, eps, variance, mean_delta);
  varianceDelta(x, dx, mean, variance, batch, channels, spatial, eps, variance_delta);
  meanAdd(x, mean, variance_delta, batch, channels, spatial, mean_add_delta, mean_delta);
  NormalizeDelta(x, mean, variance, mean_delta, variance_delta, batch, channels, eps, spatial, dx);
  // dbias
  sumSpatialBatch(yt, spatial, channels, dbias);
  // dscale
  normalize(x, sv_mean, sv_variance, eps, batch, channels, spatial, workspace);
  backwardScale(workspace, yt, batch, channels, spatial, dscale);
  return RET_OK;
}

kernel::LiteKernel *CpuBNGradFp32KernelCreator(const std::vector<lite::tensor::Tensor *> &inputs,
                                                    const std::vector<lite::tensor::Tensor *> &outputs,
                                                    OpParameter *opParameter, const lite::Context *ctx,
                                                    const kernel::KernelKey &desc, const lite::Primitive *primitive) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_BNGrad);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new (std::nothrow) BNGradCPUKernel(opParameter, inputs, outputs, ctx, primitive);
  MS_ASSERT(kernel != nullptr);
  auto ret = kernel->Init();
  if (RET_OK != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_BNGrad, CpuBNGradFp32KernelCreator)
}  // namespace mindspore::kernel
