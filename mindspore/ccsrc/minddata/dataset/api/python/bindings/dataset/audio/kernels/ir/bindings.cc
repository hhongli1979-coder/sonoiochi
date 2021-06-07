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

#include "pybind11/pybind11.h"

#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/api/python/pybind_register.h"

<<<<<<< HEAD
#include "minddata/dataset/include/audio.h"
=======
#include "minddata/dataset/include/dataset/audio.h"
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
#include "minddata/dataset/audio/ir/kernels/audio_ir.h"

namespace mindspore {
namespace dataset {

<<<<<<< HEAD

=======
// 使用 PYBIND_REGISTER 宏来构建 Pybind 类
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6
PYBIND_REGISTER(MagphaseOperation, 1, ([](const py::module *m) {
                  (void)py::class_<audio::MagphaseOperation, TensorOperation, std::shared_ptr<audio::MagphaseOperation>>(
                    *m, "MagphaseOperation")
                    .def(py::init([](float power) {
                      auto magphase = std::make_shared<audio::MagphaseOperation>(power);
                      THROW_IF_ERROR(magphase->ValidateParams());
                      return magphase;
                    }));
                }));

}  // namespace dataset
}  // namespace mindspore
