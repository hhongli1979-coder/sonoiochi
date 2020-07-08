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
#include <map>
#include <string>
#include "utils/log_adapter.h"
#include "src/populate_parameter.h"
#include "schema/anf_ir_generated.h"
#include "ir/primitive_base.h"

using mindspore::kernel::KernelKey;
using mindspore::kernel::LiteKernel;
using mindspore::kernel::OP_ARCH;

namespace mindspore::lite {
static std::map<std::string, schema::PrimitiveType> switch_map = {
  {"Conv2D", schema::PrimitiveType_Conv2D},
  {"Matmul", schema::PrimitiveType_MatMul},
};

KernelFactory::KernelFactory() = default;

KernelFactory::~KernelFactory() = default;

KernelFactory *KernelFactory::GetInstance() {
  static KernelFactory instance;
  return &instance;
}

LiteKernel *KernelFactory::GetOp(const std::vector<tensor::Tensor *> &inputs,
                                const std::vector<tensor::Tensor *> &outputs, const schema::CNode *cNode,
                                const Context *ctx) {
  MS_EXCEPTION_IF_NULL(cNode);
  KernelKey desc{};
  switch (ctx->deviceCtx.type) {
    case DeviceType::DT_CPU:
      desc.arch = OP_ARCH::kCPU;
      break;
    case DeviceType::DT_GPU:
      desc.arch = OP_ARCH::kGPU;
      break;
    case DeviceType::DT_NPU:
      desc.arch = OP_ARCH::kNPU;
      break;
    default:
      MS_LOG(ERROR) << "Unsupported DeviceType: " << ctx->deviceCtx.type;
      return nullptr;
  }
  desc.type = cNode->primitive()->value_type();
  auto parameter = kernel::PopulateParameter(cNode);
  auto creator = KernelRegistry::GetInstance()->GetOpCreator(desc);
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

LiteKernel *KernelFactory::GetOp(const std::vector<tensor::Tensor *> &inputs,
                                const std::vector<tensor::Tensor *> &outputs, const CNodePtr &cNode,
                                const Context *ctx) {
  MS_EXCEPTION_IF_NULL(cNode);
  KernelKey desc{};
  switch (ctx->deviceCtx.type) {
    case DeviceType::DT_CPU:
      desc.arch = OP_ARCH::kCPU;
      break;
    case DeviceType::DT_GPU:
      desc.arch = OP_ARCH::kGPU;
      break;
    case DeviceType::DT_NPU:
      desc.arch = OP_ARCH::kNPU;
      break;
    default:
      MS_LOG(ERROR) << "Unsupported DeviceType: " << ctx->deviceCtx.type;
      return nullptr;
  }

  if (!IsValueNode<mindspore::Primitive>(cNode->input(0))) {
    MS_LOG(EXCEPTION) << "Op node is not primitive: " << cNode->ToString();
  }
  const PrimitivePtr &prim = GetValueNode<PrimitivePtr>(cNode->input(0));
  desc.type = switch_map[prim->name()];
  auto *primitive = kernel::PopulateParameter(cNode);
  auto creator = KernelRegistry::GetInstance()->GetOpCreator(desc);
  if (creator != nullptr) {
    auto op = creator(inputs, outputs, primitive, ctx, desc);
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
