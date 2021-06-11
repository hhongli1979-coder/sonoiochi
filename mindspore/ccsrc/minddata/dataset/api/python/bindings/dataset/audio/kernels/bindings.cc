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

#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/api/python/pybind_register.h"
#include "minddata/dataset/include/dataset/transforms.h"
#include "minddata/dataset/audio/ir/kernels/audio_ir.h"
#include "minddata/dataset/audio/kernels/data_utils.h"
#include "pybind11/pybind11.h"
namespace mindspore {
namespace dataset {

PYBIND_REGISTER(CreateDct, 1, ([](py::module *m) {
                  m->def("CreateDct", ([](int n_mfcc, int n_mels, std::string norm) {
                           std::shared_ptr<Tensor> out;
                           CreateDctOp(&out, n_mfcc, n_mels, norm);
                           return out;
                         }));
                }));
}  // namespace dataset
}  // namespace mindspore
