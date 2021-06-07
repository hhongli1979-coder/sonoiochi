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

<<<<<<< HEAD
#include "minddata/dataset/include/audio.h"
#include "minddata/dataset/include/transforms.h"
=======
#include "minddata/dataset/include/dataset/audio.h"
<<<<<<< HEAD

>>>>>>> f526fcfe6a6111419fafeb8c4281aef5d1da0b1f
=======
#include "minddata/dataset/include/dataset/transforms.h"
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
#include "minddata/dataset/audio/ir/kernels/audio_ir.h"

namespace mindspore {
namespace dataset {

namespace audio {

struct Magphase::Data {
  Data(const float &power)
      : power_(power) {}
  float power_;
};
<<<<<<< HEAD

=======
// 构造函数，将参数赋值给私有变量
//Magphase::Magphase(std::vector<float> power)
//    : data_(std::make_shared<Data>(power)) {}
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
Magphase::Magphase(float power)
    : data_(std::make_shared<Data>(power)) {}

std::shared_ptr<TensorOperation> Magphase::Parse() {
<<<<<<< HEAD
=======
//  return std::make_shared<MagphaseOperation>(arg1_, arg2_, arg3_);
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
  return std::make_shared<MagphaseOperation>(data_->power_);
}

}  // namespace audio
}  // namespace dataset
}  // namespace mindspore
