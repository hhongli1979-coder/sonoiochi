/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
<<<<<<< HEAD
#ifndef MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_DEFAULT_KERNEL_MOD_KERNEL_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_DEFAULT_KERNEL_MOD_KERNEL_H_
=======
<<<<<<< HEAD:mindspore/lite/src/extendrt/kernel/acl/acl_lite_kernel.h
#ifndef MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ACL_ACL_LITE_KERNEL_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ACL_ACL_LITE_KERNEL_H_
=======
#ifndef MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_DEFAULT_KERNEL_MOD_KERNEL_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_DEFAULT_KERNEL_MOD_KERNEL_H_
>>>>>>> add MSKernel and BaseKernel:mindspore/lite/src/extendrt/kernel/default/kernel_mod_kernel.h
>>>>>>> add MSKernel and BaseKernel

#include <memory>
#include <utility>
#include <vector>
#include <string>
#include "src/extendrt/kernel/base_kernel.h"
#include "kernel/kernel.h"
#include "ops/base_operator.h"

namespace mindspore::kernel {
<<<<<<< HEAD
=======
<<<<<<< HEAD:mindspore/lite/src/extendrt/kernel/acl/acl_lite_kernel.h
class AclLiteKernel : public LiteKernel {
 public:
  explicit AclLiteKernel(std::shared_ptr<mindspore::kernel::KernelMod> kernel_mod, BaseOperatorPtr base_operator,
                         std::vector<lite::Tensor *> in_tensors, std::vector<lite::Tensor *> out_tensors,
                         const lite::InnerContext *ctx);
  ~AclLiteKernel() override = default;
=======
>>>>>>> add MSKernel and BaseKernel
class KernelModKernel : public BaseKernel {
 public:
  KernelModKernel(std::shared_ptr<mindspore::kernel::KernelMod> kernel_mod, BaseOperatorPtr base_operator,
                  CNodePtr cnode, const std::vector<InferTensor *> &in_tensors,
                  const std::vector<InferTensor *> &out_tensors, const InferContext *ctx)
      : BaseKernel({base_operator, cnode}, ctx),
        kernel_mod_(std::move(kernel_mod)),
        base_operator_(std::move(base_operator)),
        cnode_(std::move(cnode)) {
    this->set_in_tensors(in_tensors);
    this->set_out_tensors(out_tensors);
  }
  ~KernelModKernel() override = default;
<<<<<<< HEAD

  int Prepare() override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;
=======
>>>>>>> add MSKernel and BaseKernel:mindspore/lite/src/extendrt/kernel/default/kernel_mod_kernel.h

  int Prepare() override;
  int ReSize() override;
  int Run() override;
  int InferShape();
>>>>>>> add MSKernel and BaseKernel

 private:
  KernelModPtr kernel_mod_;
  BaseOperatorPtr base_operator_;
<<<<<<< HEAD
  CNodePtr cnode_;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_DEFAULT_KERNEL_MOD_KERNEL_H_
=======
  std::vector<KernelTensorPtr> inputs_;
  std::vector<KernelTensorPtr> outputs_;
};
}  // namespace mindspore::kernel
<<<<<<< HEAD:mindspore/lite/src/extendrt/kernel/acl/acl_lite_kernel.h
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ACL_ACL_LITE_KERNEL_H_
=======
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_DEFAULT_KERNEL_MOD_KERNEL_H_
>>>>>>> add MSKernel and BaseKernel:mindspore/lite/src/extendrt/kernel/default/kernel_mod_kernel.h
>>>>>>> add MSKernel and BaseKernel
