/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_IR_KERNELS_AUDIO_IR_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_IR_KERNELS_AUDIO_IR_H_

#include "include/api/status.h"
<<<<<<< HEAD
#include "minddata/dataset/include/constants.h"
#include "minddata/dataset/include/transforms.h"
=======
#include "minddata/dataset/include/dataset/constants.h"
#include "minddata/dataset/include/dataset/transforms.h"
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
#include "minddata/dataset/kernels/ir/tensor_operation.h"

namespace mindspore {
namespace dataset {

namespace audio {

<<<<<<< HEAD

constexpr char kMagphaseOperation[] = "Magphase";


=======
// 定义中间表示类名称
constexpr char kMagphaseOperation[] = "Magphase";

// MagphaseOperation 的定义
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
class MagphaseOperation : public TensorOperation {
 public:
  explicit MagphaseOperation(float power);

  ~ MagphaseOperation() = default;
<<<<<<< HEAD

  std::shared_ptr<TensorOp> Build() override;

  Status ValidateParams() override;

=======
// （必选）通过重载 Build 函数，返回真正的 TensorOp -> MagphaseOp
  std::shared_ptr<TensorOp> Build() override;
// （必选）参数校验函数
  Status ValidateParams() override;
// （必选）中间表示类的名称
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  std::string Name() const override { return kMagphaseOperation; }
 private:
  float power_;
}; // class MagphaseOperation

}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_AUDIO_IR_KERNELS_AUDIO_IR_H_
