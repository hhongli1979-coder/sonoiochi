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

#include "mindspore/lite/src/kernel_factory.h"
#include "utils/log_adapter.h"
#include "src/populate_parameter.h"
#include "schema/model_generated.h"
#include "src/anf_importer/primitive_value.h"

using mindspore::kernel::KernelKey;
using mindspore::kernel::LiteKernel;
using mindspore::kernel::KERNEL_ARCH;

namespace mindspore::lite {
KernelFactory::KernelFactory() = default;

KernelFactory::~KernelFactory() = default;

KernelFactory *KernelFactory::GetInstance() {
  static KernelFactory instance;
  return &instance;
}

LiteKernel *KernelFactory::GetKernel(const std::vector<tensor::Tensor *> &inputs,
                                 const std::vector<tensor::Tensor *> &outputs, const schema::CNode *cNode,
                                 const Context *ctx) {
  MS_EXCEPTION_IF_NULL(cNode);
  KernelKey desc{};
  switch (ctx->deviceCtx.type) {
    case DeviceType::DT_CPU:
      desc.arch = KERNEL_ARCH::kCPU;
      break;
    case DeviceType::DT_GPU:
      desc.arch = KERNEL_ARCH::kGPU;
      break;
    case DeviceType::DT_NPU:
      desc.arch = KERNEL_ARCH::kNPU;
      break;
    default:
      MS_LOG(ERROR) << "Unsupported DeviceType: " << ctx->deviceCtx.type;
      return nullptr;
  }
  desc.type = cNode->primitive()->value_type();
  auto parameter = kernel::PopulateParameter(cNode->primitive());
  auto creator = KernelRegistry::GetInstance()->GetKernelCreator(desc);
  if (creator != nullptr) {
    auto *kernel = creator(inputs, outputs, parameter, ctx, desc);
    if (kernel != nullptr) {
      return kernel;
    } else {
      MS_LOG(ERROR) << "Creator kernel failed for " << schema::EnumNamePrimitiveType(desc.type);
      return nullptr;
    }
  } else {
    MS_LOG(ERROR) << "Can not find OpCreator for " << schema::EnumNamePrimitiveType(desc.type);
    return nullptr;
  }
}

LiteKernel *KernelFactory::GetKernel(const std::vector<tensor::Tensor *> &inputs,
                                 const std::vector<tensor::Tensor *> &outputs, const CNodePtr &cNode,
                                 const Context *ctx) {
  MS_EXCEPTION_IF_NULL(cNode);
  KernelKey desc{};
  switch (ctx->deviceCtx.type) {
    case DeviceType::DT_CPU:
      desc.arch = KERNEL_ARCH::kCPU;
      break;
    case DeviceType::DT_GPU:
      desc.arch = KERNEL_ARCH::kGPU;
      break;
    case DeviceType::DT_NPU:
      desc.arch = KERNEL_ARCH::kNPU;
      break;
    default:
      MS_LOG(ERROR) << "Unsupported DeviceType: " << ctx->deviceCtx.type;
      return nullptr;
  }

  if (!IsValueNode<lite::PrimitiveValue>(cNode->input(0))) {
    MS_LOG(EXCEPTION) << "Op node is not primitive_value: " << cNode->ToString();
  }
  auto prim = GetValueNode<std::shared_ptr<lite::PrimitiveValue>>(cNode->input(0));
  desc.type = prim->GetPrimitive()->Type();
  auto parameter = kernel::PopulateParameter(prim->GetPrimitive()->Value());
  auto creator = KernelRegistry::GetInstance()->GetKernelCreator(desc);
  if (creator != nullptr) {
    auto op = creator(inputs, outputs, parameter, ctx, desc);
    if (op != nullptr) {
      return op;
    } else {
      MS_LOG(ERROR) << "Creator kernel failed for " << schema::EnumNamePrimitiveType(desc.type);
      return nullptr;
    }
  } else {
    MS_LOG(ERROR) << "Can not find OpCreator for " << schema::EnumNamePrimitiveType(desc.type);
    return nullptr;
  }
}
}  // namespace mindspore::lite
