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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_AUDIO_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_AUDIO_H_

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "include/api/dual_abi_helper.h"
#include "include/api/status.h"
#include "minddata/dataset/include/dataset/constants.h"
#include "minddata/dataset/include/dataset/transforms.h"

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "include/api/dual_abi_helper.h"
#include "include/api/status.h"
#include "minddata/dataset/include/constants.h"
#include "minddata/dataset/include/transforms.h"

namespace mindspore {
namespace dataset {

class TensorOperation;

namespace audio {

<<<<<<< HEAD
class Magphase final : public TensorTransform {
 public:
  explicit Magphase(float power);

  ~ Magphase() = default;

 protected:
=======
// 添加 Magphase 的 API 接口类，其继承自 TensorTransform 基类，主要作用是通过 Parse 接口返回中间表示 MagphaseOperation
/// \brief Magphase TensorTransform.
/// \notes what does example op do.
class Magphase final : public TensorTransform {
 public:
  /// \brief Constructor.
  /// \param[in] arg1 xxxxxxxxxxxx.
  /// \param[in] arg2 xxxxxxxxxxxx.
  /// \param[in] arg3 xxxxxxxxxxxx.
//  explicit Magphase(std::vector<float> power);
  explicit Magphase(float power);

  /// \brief Destructor.
  ~ Magphase() = default;
  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.

 protected:
  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  std::shared_ptr<TensorOperation> Parse() override;

 private:
  struct Data;
  std::shared_ptr<Data> data_;
};

}  // namespace audio
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_AUDIO_H_
