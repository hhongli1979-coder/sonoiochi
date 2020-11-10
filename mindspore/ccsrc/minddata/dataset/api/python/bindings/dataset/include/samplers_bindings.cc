/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "pybind11/stl.h"
#include "pybind11/stl_bind.h"

#include "minddata/dataset/api/python/pybind_register.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/core/constants.h"
#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/include/samplers.h"

namespace mindspore {
namespace dataset {

PYBIND_REGISTER(SamplerObj, 0, ([](const py::module *m) {
                  (void)py::class_<SamplerObj, std::shared_ptr<SamplerObj>>(*m, "SamplerObj")
                    .def_static("DistributedSampler", [](int64_t num_shards, int64_t shard_id, bool shuffle,
                                                        int64_t num_samples, uint32_t seed) {
                        return DistributedSampler(num_shards, shard_id, shuffle, num_samples, seed);
                    }, py::arg("num_shards"), py::arg("shard_id"), py::arg("shuffle") = true, py::arg("num_samples") = 0, py::arg("seed") = 1)
                    .def_static("PKSampler", [](int64_t num_val, bool shuffle, int64_t num_samples) {
                        return PKSampler(num_val, shuffle, num_samples);
                    }, py::arg("num_val"), py::arg("shuffle") = false, py::arg("num_samples") = 0)
                    .def_static("RandomSampler", [](bool replacement, int64_t num_samples) {
                        return RandomSampler(replacement, num_samples);
                    }, py::arg("replacement") = false, py::arg("num_samples") = 0)
                    .def_static("SequentialSampler", [](int64_t start_index, int64_t num_samples) {
                        return SequentialSampler(start_index, num_samples);
                    }, py::arg("start_index") = 0, py::arg("num_samples") = 0)
                    .def_static("SubsetRandomSampler", [](std::vector<int64_t> indices, int64_t num_samples) {
                        return SubsetRandomSampler(std::move(indices), num_samples);
                    }, py::arg("indices"), py::arg("num_samples") = 0)
                    .def_static("WeightedRandomSampler", [](std::vector<double> weights, int64_t num_samples, bool replacement) {
                        return WeightedRandomSampler(std::move(weights), num_samples, replacement);
                    }, py::arg("weights"), py::arg("num_samples") = 0, py::arg("replacement") = true);
                }));

PYBIND_REGISTER(DistributedSamplerObj, 1, ([](const py::module *m) {
                  (void)py::class_<DistributedSamplerObj, SamplerObj, std::shared_ptr<DistributedSamplerObj>>(*m, "DistributedSamplerObj");
                }));

PYBIND_REGISTER(PKSamplerObj, 1, ([](const py::module *m) {
                  (void)py::class_<PKSamplerObj, SamplerObj, std::shared_ptr<PKSamplerObj>>(*m, "PKSamplerObj");
                }));

PYBIND_REGISTER(RandomSamplerObj, 1, ([](const py::module *m) {
                  (void)py::class_<RandomSamplerObj, SamplerObj, std::shared_ptr<RandomSamplerObj>>(*m, "RandomSamplerObj");
                }));

PYBIND_REGISTER(SequentialSamplerObj, 1, ([](const py::module *m) {
                  (void)py::class_<SequentialSamplerObj, SamplerObj, std::shared_ptr<SequentialSamplerObj>>(*m, "SequentialSamplerObj");
                }));

PYBIND_REGISTER(SubsetRandomSamplerObj, 1, ([](const py::module *m) {
                  (void)py::class_<SubsetRandomSamplerObj, SamplerObj, std::shared_ptr<SubsetRandomSamplerObj>>(*m, "SubsetRandomSamplerObj");
                }));

PYBIND_REGISTER(WeightedRandomSamplerObj, 1, ([](const py::module *m) {
                  (void)py::class_<WeightedRandomSamplerObj, SamplerObj, std::shared_ptr<WeightedRandomSamplerObj>>(*m, "WeightedRandomSamplerObj");
                }));

}  // namespace dataset
}  // namespace mindspore
