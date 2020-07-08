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
#include "src/backend/arm/fp32/cast.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/cast.h"

using mindspore::lite::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::schema::PrimitiveType_Cast;

namespace mindspore::kernel {
namespace {
constexpr int kInputNum = 1;
constexpr int kOutputNum = 1;
const std::vector<int> kSupportInputDataType = {kNumberTypeUInt8, kNumberTypeInt32};
}

int CastCPUKernel::Init() { return 0; }

int CastCPUKernel::InferShape() {
  if (inputs_.size() != kInputNum || outputs_.size() != kOutputNum) {
    MS_LOG(ERROR) << "input size:" << inputs_.size() << ",output size:" << outputs_.size();
    return -1;
  }
  auto input = inputs_.at(0);
  CastParameter *param = reinterpret_cast<CastParameter *>(opParameter);
  if (input->data_type() != param->src_type_) {
    MS_LOG(ERROR) << "Input data type: " << input->data_type() << ", parameter src datatype: " << param->src_type_;
    return -1;
  }
  auto iter = std::find(kSupportInputDataType.begin(), kSupportInputDataType.end(), input->data_type());
  if (iter == kSupportInputDataType.end()) {
    MS_LOG(ERROR) << "Unsupport input data type " << input->data_type();
    return -1;
  }
  if (param->dst_type_ != kNumberTypeFloat || param->dst_type_ != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "Invalid output datatype " << param->dst_type_;
  }

  outputs_[0]->set_shape(input->shape());
  outputs_[0]->set_data_type(static_cast<TypeId>(param->dst_type_));
  return 0;
}

int CastCPUKernel::Run() {
  auto input = inputs_.at(0);
  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());
  switch (input->data_type()) {
    case kNumberTypeUInt8:
      Uint8ToFloat(reinterpret_cast<uint8_t *>(input->Data()), output_data, input->ElementsNum());
      break;
    case kNumberTypeInt32:
      Int32ToFloat(reinterpret_cast<int32_t *>(input->Data()), output_data, input->ElementsNum());
      break;
    default:
      MS_LOG(ERROR) << "Unsupport input data type " << input->data_type();
      return -1;
  }
  return 0;
}

kernel::LiteKernel *CpuCastFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                  OpParameter *opParameter, const lite::Context *ctx,
=======
                                                  const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                  const kernel::KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(opParameter);
  auto *kernel = new CastCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Cast, CpuCastFp32KernelCreator)
}  // namespace mindspore::kernel