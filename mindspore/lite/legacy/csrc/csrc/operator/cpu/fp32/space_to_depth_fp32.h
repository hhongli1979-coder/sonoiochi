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
#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_SPACE_TO_DEPTH_FP32_H
#define PREDICT_SRC_OPERATOR_CPU_FP32_SPACE_TO_DEPTH_FP32_H

#include <src/operator/cpu/creator/space_to_depth.h>

using namespace std;
namespace mindspore {
namespace predict_c {
class SpaceToDepthFp32 : public OpSpaceToDepth {
 public:
  SpaceToDepthFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc)
      : OpSpaceToDepth(inputs, outputs, opDef, ctx, desc){};
  virtual ~SpaceToDepthFp32() = default;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; };
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_SPACE_TO_DEPTH_FP32_H