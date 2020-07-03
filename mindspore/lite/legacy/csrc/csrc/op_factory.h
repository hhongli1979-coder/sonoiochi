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

#ifndef PREDICT_SRC_OP_FACTORY_H_
#define PREDICT_SRC_OP_FACTORY_H_

#include "cinclude/ms_collection.h"
#include "csrc/op.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
class OpFactory {
 public:
  OpFactory();
  virtual ~OpFactory();

  static OpFactory *GetInstance();
  OpBase *GetOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                const InnerContext *ctx, const OpDesc &desc);
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OP_FACTORY_H_
