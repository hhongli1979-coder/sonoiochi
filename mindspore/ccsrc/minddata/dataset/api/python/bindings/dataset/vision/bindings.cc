/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/vision/read_file.h"
#include "minddata/dataset/vision/read_image.h"
#include "minddata/dataset/vision/encode_jpeg.h"
#include "minddata/dataset/vision/encode_png.h"
#include "minddata/dataset/vision/write_file.h"
#include "minddata/dataset/vision/write_jpeg.h"
#include "minddata/dataset/vision/write_png.h"

namespace mindspore {
namespace dataset {
PYBIND_REGISTER(ReadFile, 0, ([](py::module *m) {
                  (void)m->def("read_file", ([](const std::string &filename) {
                                 std::shared_ptr<Tensor> out;
                                 THROW_IF_ERROR(read_file(filename, &out));
                                 return out;
                               }));
                }));

PYBIND_REGISTER(ReadImage, 0, ([](py::module *m) {
                  (void)m->def("read_image", ([](const std::string &filename, int mode) {
                                 std::shared_ptr<Tensor> out;
                                 THROW_IF_ERROR(read_image(filename, mode, &out));
                                 return out;
                               }));
                }));

PYBIND_REGISTER(EncodeJPEG, 0, ([](py::module *m) {
                  (void)m->def("encode_jpeg", ([](const std::shared_ptr<Tensor> &image, int quality) {
                                 std::shared_ptr<Tensor> out;
                                 THROW_IF_ERROR(encode_jpeg(image, &out, quality));
                                 return out;
                               }));
                }));

PYBIND_REGISTER(EncodePNG, 0, ([](py::module *m) {
                  (void)m->def("encode_png", ([](const std::shared_ptr<Tensor> &image, int compression_level) {
                                 std::shared_ptr<Tensor> out;
                                 THROW_IF_ERROR(encode_png(image, &out, compression_level));
                                 return out;
                               }));
                }));

PYBIND_REGISTER(WriteFile, 0, ([](py::module *m) {
                  (void)m->def("write_file", ([](const std::string &filename, std::shared_ptr<Tensor> data) {
                                 THROW_IF_ERROR(write_file(filename, data));
                               }));
                }));

PYBIND_REGISTER(WriteJPEG, 0, ([](py::module *m) {
                  (void)m->def("write_jpeg", ([](const std::string &filename, const std::shared_ptr<Tensor> &image, int quality) {
                                 THROW_IF_ERROR(write_jpeg(filename, image, quality));
                               }));
                }));

PYBIND_REGISTER(WritePNG, 0, ([](py::module *m) {
                  (void)m->def("write_png", ([](const std::string &filename, const std::shared_ptr<Tensor> &image, int compression_level) {
                                 THROW_IF_ERROR(write_png(filename, image, compression_level));
                               }));
                }));

}  // namespace dataset
}  // namespace mindspore


