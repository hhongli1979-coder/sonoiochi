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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_DVM_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_DVM_H_

#include <utility>
#include "plugin/device/ascend/kernel/dvm/dvm_kernel.h"
#include "kernel/ascend/pyboost/auto_generate/abs.h"
#include "kernel/ascend/pyboost/auto_generate/add.h"
#include "kernel/ascend/pyboost/auto_generate/cast.h"
#include "kernel/ascend/pyboost/auto_generate/mul.h"
#include "kernel/ascend/pyboost/auto_generate/sub.h"
#include "kernel/ascend/pyboost/auto_generate/exp.h"
#include "kernel/ascend/pyboost/auto_generate/div.h"
#include "kernel/ascend/pyboost/auto_generate/neg.h"
#include "kernel/ascend/pyboost/auto_generate/sqrt.h"
#include "kernel/ascend/pyboost/auto_generate/sigmoid.h"
#include "kernel/ascend/pyboost/auto_generate/sigmoid_grad.h"
#include "kernel/ascend/pyboost/auto_generate/silu.h"
#include "kernel/ascend/pyboost/auto_generate/silu_grad.h"
#include "kernel/ascend/pyboost/auto_generate/gelu.h"
#include "kernel/ascend/pyboost/auto_generate/gelu_grad.h"
#include "kernel/ascend/pyboost/auto_generate/sum_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class CastAscendDvm : public CastAscend {
 public:
  CastAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : CastAscend(std::move(primitive), device_context) {}
  ~CastAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor, const Int64ImmPtr &dtype) override;
};

class AbsAscendDvm : public AbsAscend {
 public:
  AbsAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : AbsAscend(std::move(primitive), device_context) {}
  ~AbsAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor) override;
};

class NegAscendDvm : public NegAscend {
 public:
  NegAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : NegAscend(std::move(primitive), device_context) {}
  ~NegAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor) override;
};

class ExpAscendDvm : public ExpAscend {
 public:
  ExpAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : ExpAscend(std::move(primitive), device_context) {}
  ~ExpAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor) override;
};

class SqrtAscendDvm : public SqrtAscend {
 public:
  SqrtAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : SqrtAscend(std::move(primitive), device_context) {}
  ~SqrtAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &x_tensor) override;
};

class AddAscendDvm : public AddAscend {
 public:
  AddAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : AddAscend(std::move(primitive), device_context) {}
  ~AddAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) override;
};

class MulAscendDvm : public MulAscend {
 public:
  MulAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : MulAscend(std::move(primitive), device_context) {}
  ~MulAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) override;
};

class SubAscendDvm : public SubAscend {
 public:
  SubAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : SubAscend(std::move(primitive), device_context) {}
  ~SubAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) override;
};

class DivAscendDvm : public DivAscend {
 public:
  DivAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : DivAscend(std::move(primitive), device_context) {}
  ~DivAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &other_tensor) override;
};

class SigmoidAscendDvm : public SigmoidAscend {
 public:
  SigmoidAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : SigmoidAscend(std::move(primitive), device_context) {}
  ~SigmoidAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor) override;
};

class SigmoidGradAscendDvm : public SigmoidGradAscend {
 public:
  SigmoidGradAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : SigmoidGradAscend(std::move(primitive), device_context) {}
  ~SigmoidGradAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &y_tensor, const BaseTensorPtr &dy_tensor) override;
};

class SiLUAscendDvm : public SiLUAscend {
 public:
  SiLUAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : SiLUAscend(std::move(primitive), device_context) {}
  ~SiLUAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor) override;
};

class SiLUGradAscendDvm : public SiLUGradAscend {
 public:
  SiLUGradAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : SiLUGradAscend(std::move(primitive), device_context) {}
  ~SiLUGradAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &dout_tensor, const BaseTensorPtr &x_tensor) override;
};

class GeLUAscendDvm : public GeLUAscend {
 public:
  GeLUAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : GeLUAscend(std::move(primitive), device_context) {}
  ~GeLUAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor) override;
};

class GeLUGradAscendDvm : public GeLUGradAscend {
 public:
  GeLUGradAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : GeLUGradAscend(std::move(primitive), device_context) {}
  ~GeLUGradAscendDvm() = default;

  tensor::BaseTensorPtr Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor, const BaseTensorPtr &y_tensor) override;
};

class SumExtAscendDvm : public SumExtAscend {
 public:
  SumExtAscendDvm(PrimitivePtr primitive, const DeviceContext *device_context)
      : SumExtAscend(std::move(primitive), device_context) {}
  ~SumExtAscendDvm() = default;
  ShapeRefPtr reduce_dim_;
  tensor::BaseTensorPtr Call(const BaseTensorPtr &input_tensor, const std::optional<ValueTuplePtr> &dim, const BoolImmPtr &keepdim, const std::optional<Int64ImmPtr> &dtype) override;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_DVM_H_
