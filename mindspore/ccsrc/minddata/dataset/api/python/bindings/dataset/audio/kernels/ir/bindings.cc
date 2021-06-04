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

#include "minddata/dataset/audio/ir/kernels/detect_pitch_frequency_ir.h"
#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/api/python/pybind_register.h"
#include "minddata/dataset/include/dataset/transforms.h"

namespace mindspore {
namespace dataset {

PYBIND_REGISTER(DetectPitchFrequencyOperation, 1, ([](const py::module *m) {
                  (void)py::class_<audio::DetectPitchFrequencyOperation, TensorOperation,
                                   std::shared_ptr<audio::DetectPitchFrequencyOperation>>(
                    *m, "DetectPitchFrequencyOperation")
                    .def(py::init([](int32_t sample_rate, float frame_time, int32_t win_length, int32_t freq_low,
                                     int32_t freq_high) {
                      auto detect_pitch_frequency = std::make_shared<audio::DetectPitchFrequencyOperation>(
                        sample_rate, frame_time, win_length, freq_low, freq_high);
                      THROW_IF_ERROR(detect_pitch_frequency->ValidateParams());
                      return detect_pitch_frequency;
                    }));
                }));

}  // namespace dataset
}  // namespace mindspore
