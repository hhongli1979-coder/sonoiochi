/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
<<<<<<<< HEAD:mindspore/ccsrc/plugin/device/ascend/kernel/internal/quant_batch_matmul.h
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_QUANT_BATCH_MATMUL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_QUANT_BATCH_MATMUL_H_
========
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_MATMUL_ELEMWISE_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_MATMUL_ELEMWISE_H_
>>>>>>>> upstream/br_base:mindspore/ccsrc/plugin/device/ascend/kernel/internal/matmul_elemwise.h
=======
<<<<<<<< HEAD:mindspore/ccsrc/plugin/device/ascend/kernel/internal/matmul_elemwise.h
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_MATMUL_ELEMWISE_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_MATMUL_ELEMWISE_H_
========
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_QUANT_BATCH_MATMUL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_QUANT_BATCH_MATMUL_H_
>>>>>>>> upstream/br_base:mindspore/ccsrc/plugin/device/ascend/kernel/internal/quant_batch_matmul.h
>>>>>>> upstream/br_base

#include <string>
#include <utility>
#include <vector>

#include "plugin/device/ascend/kernel/internal/internal_kernel_mod.h"

namespace mindspore {
namespace kernel {
<<<<<<< HEAD
<<<<<<<< HEAD:mindspore/ccsrc/plugin/device/ascend/kernel/internal/quant_batch_matmul.h
class InternalQuantBatchMatmul : public InternalKernelMod {
 public:
  InternalQuantBatchMatmul() : InternalKernelMod("QuantBatchMatmul") {}
  ~InternalQuantBatchMatmul() = default;
========
=======
<<<<<<<< HEAD:mindspore/ccsrc/plugin/device/ascend/kernel/internal/matmul_elemwise.h
>>>>>>> upstream/br_base
class InternalMatmulElemBase : public InternalKernelMod {
 public:
  explicit InternalMatmulElemBase(std::string &&op_type) : InternalKernelMod(std::move(op_type)) {}
  ~InternalMatmulElemBase() = default;
<<<<<<< HEAD
>>>>>>>> upstream/br_base:mindspore/ccsrc/plugin/device/ascend/kernel/internal/matmul_elemwise.h
=======
========
class InternalQuantBatchMatmul : public InternalKernelMod {
 public:
  InternalQuantBatchMatmul() : InternalKernelMod("QuantBatchMatmul") {}
  ~InternalQuantBatchMatmul() = default;
>>>>>>>> upstream/br_base:mindspore/ccsrc/plugin/device/ascend/kernel/internal/quant_batch_matmul.h
>>>>>>> upstream/br_base

 protected:
  internal::OpParamPtr CreateOpParam(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs);
<<<<<<< HEAD
<<<<<<<< HEAD:mindspore/ccsrc/plugin/device/ascend/kernel/internal/quant_batch_matmul.h
  uint64_t GenTilingCacheKey(const std::vector<KernelTensor *> &inputs,
                             const std::vector<KernelTensor *> &outputs) override;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_QUANT_BATCH_MATMUL_H_
========
=======
<<<<<<<< HEAD:mindspore/ccsrc/plugin/device/ascend/kernel/internal/matmul_elemwise.h
>>>>>>> upstream/br_base
  virtual uint64_t GenTilingCacheKey(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) = 0;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_MATMUL_ELEMWISE_H_
<<<<<<< HEAD
>>>>>>>> upstream/br_base:mindspore/ccsrc/plugin/device/ascend/kernel/internal/matmul_elemwise.h
=======
========
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_INTERNAL_KERNEL_QUANT_BATCH_MATMUL_H_
>>>>>>>> upstream/br_base:mindspore/ccsrc/plugin/device/ascend/kernel/internal/quant_batch_matmul.h
>>>>>>> upstream/br_base
