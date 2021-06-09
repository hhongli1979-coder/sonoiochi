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

#include "minddata/dataset/api/python/pybind_register.h"
#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/audio/ir/kernels/audio_ir.h"
#include "minddata/dataset/include/dataset/transforms.h"



namespace mindspore {
namespace dataset {
    PYBIND_REGISTER(
        LowpassBiquadOperation, 1, ([](const py::module *m){
            (void)py::class_<audio::LowpassBiquadOperation, TensorOperation, std::shared_ptr<audio::LowpassBiquadOperation>>(
                *m, "LowpassBiquadOperation")
                .def(py::init([](int sample_rate, float cutoff_freq, float Q){
                    auto lowpass_biquad = std::make_shared<audio::LowpassBiquadOperation>(sample_rate, cutoff_freq, Q);
                THROW_IF_ERROR(lowpass_biquad->ValidateParams());
                return lowpass_biquad;
            }));
        }));
}  // namespace dataset
}  // namespace mindspore


