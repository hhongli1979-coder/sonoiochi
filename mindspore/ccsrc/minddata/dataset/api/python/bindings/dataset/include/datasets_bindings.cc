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
#include "minddata/dataset/include/datasets.h"
#include "minddata/dataset/api/python/pybind_conversion.h"

// IR non-leaf nodes
#include "minddata/dataset/engine/ir/datasetops/batch_node.h"
#include "minddata/dataset/engine/ir/datasetops/concat_node.h"
#include "minddata/dataset/engine/ir/datasetops/dataset_node.h"
#include "minddata/dataset/engine/ir/datasetops/map_node.h"
#include "minddata/dataset/engine/ir/datasetops/project_node.h"
#include "minddata/dataset/engine/ir/datasetops/rename_node.h"
#include "minddata/dataset/engine/ir/datasetops/repeat_node.h"
#include "minddata/dataset/engine/ir/datasetops/shuffle_node.h"
#include "minddata/dataset/engine/ir/datasetops/skip_node.h"
#include "minddata/dataset/engine/ir/datasetops/take_node.h"
#include "minddata/dataset/engine/ir/datasetops/transfer_node.h"
#include "minddata/dataset/engine/ir/datasetops/zip_node.h"

#ifndef ENABLE_ANDROID
#include "minddata/dataset/engine/ir/datasetops/bucket_batch_by_length_node.h"
#include "minddata/dataset/engine/ir/datasetops/build_vocab_node.h"
#endif

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/util/path.h"
#include "minddata/dataset/util/random.h"
#include "minddata/dataset/util/services.h"

// IR leaf nodes
#include "minddata/dataset/engine/ir/datasetops/source/album_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/celeba_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/cifar100_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/cifar10_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/clue_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/coco_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/csv_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/image_folder_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/mnist_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/random_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/text_file_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/generator_node.h"

// IR leaf nodes disabled for android
#ifndef ENABLE_ANDROID
#include "minddata/dataset/engine/ir/datasetops/source/manifest_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/minddata_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/tf_record_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/voc_node.h"
#endif

namespace mindspore {
namespace dataset {

PYBIND_REGISTER(DatasetNode, 1, ([](const py::module *m) {
                  (void)py::class_<DatasetNode, std::shared_ptr<DatasetNode>>(*m, "Dataset")
                    .def("SetNumWorkers",
                         [](std::shared_ptr<DatasetNode> self, std::optional<int32_t> num_workers) {
                           return num_workers ? self->SetNumWorkers(*num_workers) : self;
                         })
                    .def(
                      "Batch",
                      [](std::shared_ptr<DatasetNode> self, int32_t batch_size, bool drop_remainder) {
                        auto batch = std::make_shared<BatchNode>(self, batch_size, drop_remainder);
                        THROW_IF_ERROR(batch->ValidateParams());
                        return batch;
                      },
                      py::arg("batch_size"), py::arg("drop_remainder") = false)
                    .def(
                      "Concat",
                      [](std::shared_ptr<DatasetNode> self, py::list datasets) {
                        auto concat = std::make_shared<ConcatNode>(std::move(toDatasetNode(self, datasets)));
                        THROW_IF_ERROR(concat->ValidateParams());
                        return concat;
                      },
                      py::arg("datasets"))
                    .def(
                      "Map",
                      [](std::shared_ptr<DatasetNode> self, std::optional<py::list> operations,
                         std::optional<py::list> input_columns, std::optional<py::list> output_columns) {
                        std::vector<std::string> project_columns;
                        auto map = std::make_shared<MapNode>(self, std::move(toTensorOperations(operations)),
                                                             toStringVector(input_columns),
                                                             toStringVector(output_columns), project_columns, nullptr);
                        THROW_IF_ERROR(map->ValidateParams());
                        return map;
                      },
                      py::arg("operations"), py::arg("input_columns"), py::arg("output_columns"))
                    .def(
                      "Project",
                      [](std::shared_ptr<DatasetNode> self, py::list columns) {
                        auto project = std::make_shared<ProjectNode>(self, toStringVector(columns));
                        THROW_IF_ERROR(project->ValidateParams());
                        return project;
                      },
                      py::arg("columns"))
                    .def(
                      "Rename",
                      [](std::shared_ptr<DatasetNode> self, std::optional<py::list> input_columns,
                         std::optional<py::list> output_columns) {
                        auto rename = std::make_shared<RenameNode>(self, toStringVector(input_columns),
                                                                   toStringVector(output_columns));
                        THROW_IF_ERROR(rename->ValidateParams());
                        return rename;
                      },
                      py::arg("input_columns"), py::arg("output_columns"))
                    .def(
                      "Repeat",
                      [](std::shared_ptr<DatasetNode> self, std::optional<int32_t> count) {
                        if (!count) {
                          *count = -1;
                        }
                        auto repeat = std::make_shared<RepeatNode>(self, *count);
                        THROW_IF_ERROR(repeat->ValidateParams());
                        return repeat;
                      },
                      py::arg("count") = py::none())
                    .def(
                      "Shuffle",
                      [](std::shared_ptr<DatasetNode> self, int32_t shuffle_size) {
                        bool reset_every_epoch = true;
                        auto shuffle = std::make_shared<ShuffleNode>(self, shuffle_size, reset_every_epoch);
                        THROW_IF_ERROR(shuffle->ValidateParams());
                        return shuffle;
                      },
                      py::arg("shuffle_size"))
                    .def(
                      "Skip",
                      [](std::shared_ptr<DatasetNode> self, int32_t count) {
                        auto skip = std::make_shared<SkipNode>(self, count);
                        THROW_IF_ERROR(skip->ValidateParams());
                        return skip;
                      },
                      py::arg("count"))
                    .def(
                      "Take",
                      [](std::shared_ptr<DatasetNode> self, int32_t count) {
                        auto take = std::make_shared<TakeNode>(self, count);
                        THROW_IF_ERROR(take->ValidateParams());
                        return take;
                      },
                      py::arg("count") = -1)
                    .def(
                      "Zip",
                      [](std::shared_ptr<DatasetNode> self, py::list datasets) {
                        auto zip = std::make_shared<ZipNode>(std::move(toDatasetNode(self, datasets)));
                        THROW_IF_ERROR(zip->ValidateParams());
                        return zip;
                      },
                      py::arg("datasets"));
                }));

// PYBIND FOR LEAF NODES
// (In alphabetical order)
PYBIND_REGISTER(ImageFolderNode, 2, ([](const py::module *m) {
                  (void)py::class_<ImageFolderNode, DatasetNode, std::shared_ptr<ImageFolderNode>>(
                    *m, "ImageFolderNode", "to create an ImageFolderNode")
                    .def(py::init([](std::string dataset_dir, bool decode, std::optional<py::handle> sampler,
                                     std::optional<py::list> extensions, std::optional<py::dict> class_indexing) {
                      bool recursive = true;
                      auto node = std::make_shared<ImageFolderNode>(dataset_dir, decode, toSamplerObj(sampler),
                                                                    recursive, toStringSet(extensions),
                                                                    toStringMap(class_indexing), nullptr);
                      THROW_IF_ERROR(node->ValidateParams());
                      return node;
                    }));
                }));

PYBIND_REGISTER(CelebANode, 2, ([](const py::module *m) {
                  (void)py::class_<CelebANode, DatasetNode, std::shared_ptr<CelebANode>>(*m, "CelebANode",
                                                                                         "to create a CelebANode")
                    .def(py::init([](std::string dataset_dir, std::string usage, std::optional<py::handle> sampler,
                                     bool decode, std::optional<py::list> extensions) {
                      auto celebA = std::make_shared<CelebANode>(dataset_dir, usage, toSamplerObj(sampler), decode,
                                                                 toStringSet(extensions), nullptr);
                      THROW_IF_ERROR(celebA->ValidateParams());
                      return celebA;
                    }));
                }));

PYBIND_REGISTER(Cifar10Node, 2, ([](const py::module *m) {
                  (void)py::class_<Cifar10Node, DatasetNode, std::shared_ptr<Cifar10Node>>(*m, "Cifar10Node",
                                                                                           "to create a Cifar10Node")
                    .def(py::init([](std::string dataset_dir, std::string usage, std::optional<py::handle> sampler) {
                      auto cifar10 = std::make_shared<Cifar10Node>(dataset_dir, usage, toSamplerObj(sampler), nullptr);
                      THROW_IF_ERROR(cifar10->ValidateParams());
                      return cifar10;
                    }));
                }));

PYBIND_REGISTER(Cifar100Node, 2, ([](const py::module *m) {
                  (void)py::class_<Cifar100Node, DatasetNode, std::shared_ptr<Cifar100Node>>(*m, "Cifar100Node",
                                                                                             "to create a Cifar100Node")
                    .def(py::init([](std::string dataset_dir, std::string usage, std::optional<py::handle> sampler) {
                      auto cifar100 =
                        std::make_shared<Cifar100Node>(dataset_dir, usage, toSamplerObj(sampler), nullptr);
                      THROW_IF_ERROR(cifar100->ValidateParams());
                      return cifar100;
                    }));
                }));

PYBIND_REGISTER(CLUENode, 2, ([](const py::module *m) {
                  (void)py::class_<CLUENode, DatasetNode, std::shared_ptr<CLUENode>>(*m, "CLUENode",
                                                                                     "to create a CLUENode")
                    .def(py::init([](py::list files, std::string task, std::string usage, int64_t num_samples,
                                     int32_t shuffle, int32_t num_shards, int32_t shard_id) {
                      std::shared_ptr<CLUENode> clue_node =
                        std::make_shared<dataset::CLUENode>(toStringVector(files), task, usage, num_samples,
                                                            toShuffleMode(shuffle), num_shards, shard_id, nullptr);
                      THROW_IF_ERROR(clue_node->ValidateParams());
                      return clue_node;
                    }));
                }));

PYBIND_REGISTER(CocoNode, 2, ([](const py::module *m) {
                  (void)py::class_<CocoNode, DatasetNode, std::shared_ptr<CocoNode>>(*m, "CocoNode",
                                                                                     "to create a CocoNode")
                    .def(py::init([](std::string dataset_dir, std::string annotation_file, std::string task,
                                     bool decode, std::optional<py::handle> sampler) {
                      std::shared_ptr<CocoNode> coco = std::make_shared<CocoNode>(
                        dataset_dir, annotation_file, task, decode, toSamplerObj(sampler), nullptr);
                      THROW_IF_ERROR(coco->ValidateParams());
                      return coco;
                    }));
                }));

PYBIND_REGISTER(CSVNode, 2, ([](const py::module *m) {
                  (void)py::class_<CSVNode, DatasetNode, std::shared_ptr<CSVNode>>(*m, "CSVNode", "to create a CSVNode")
                    .def(py::init([](std::vector<std::string> csv_files, char field_delim, py::list column_defaults,
                                     std::vector<std::string> column_names, int64_t num_samples, int32_t shuffle,
                                     int32_t num_shards, int32_t shard_id) {
                      auto csv =
                        std::make_shared<CSVNode>(csv_files, field_delim, toCSVBase(column_defaults), column_names,
                                                  num_samples, toShuffleMode(shuffle), num_shards, shard_id, nullptr);
                      THROW_IF_ERROR(csv->ValidateParams());
                      return csv;
                    }));
                }));

PYBIND_REGISTER(GeneratorNode, 2, ([](const py::module *m) {
                  (void)py::class_<GeneratorNode, DatasetNode, std::shared_ptr<GeneratorNode>>(
                    *m, "GeneratorNode", "to create a GeneratorNode")
                    .def(py::init([](py::function generator_function, const std::vector<std::string> &column_names,
                                     const std::vector<DataType> &column_types) {
                      auto gen = std::make_shared<GeneratorNode>(generator_function, column_names, column_types);
                      THROW_IF_ERROR(gen->ValidateParams());
                      return gen;
                    }));
                }));

PYBIND_REGISTER(ManifestNode, 2, ([](const py::module *m) {
                  (void)py::class_<ManifestNode, DatasetNode, std::shared_ptr<ManifestNode>>(*m, "ManifestNode",
                                                                                             "to create a ManifestNode")
                    .def(py::init([](std::string dataset_file, std::string usage, std::optional<py::handle> sampler,
                                     std::optional<py::dict> class_indexing, bool decode) {
                      auto manifest = std::make_shared<ManifestNode>(dataset_file, usage, toSamplerObj(sampler),
                                                                     toStringMap(class_indexing), decode, nullptr);
                      THROW_IF_ERROR(manifest->ValidateParams());
                      return manifest;
                    }));
                }));

PYBIND_REGISTER(MindDataNode, 2, ([](const py::module *m) {
                  (void)py::class_<MindDataNode, DatasetNode, std::shared_ptr<MindDataNode>>(*m, "MindDataNode",
                                                                                             "to create a MindDataNode")
                    .def(py::init([](std::string dataset_file, std::optional<py::list> columns_list,
                                     std::optional<py::handle> sampler, py::dict padded_sample, int64_t num_padded) {
                      nlohmann::json padded_sample_json;
                      std::map<std::string, std::string> sample_bytes;
                      THROW_IF_ERROR(ToJson(padded_sample, &padded_sample_json, &sample_bytes));
                      auto minddata =
                        std::make_shared<MindDataNode>(dataset_file, toStringVector(columns_list),
                                                       toSamplerObj(sampler, true), padded_sample_json, num_padded);
                      minddata->SetSampleBytes(&sample_bytes);
                      THROW_IF_ERROR(minddata->ValidateParams());
                      return minddata;
                    }))
                    .def(py::init([](py::list dataset_file, std::optional<py::list> columns_list,
                                     std::optional<py::handle> sampler, py::dict padded_sample, int64_t num_padded) {
                      nlohmann::json padded_sample_json;
                      std::map<std::string, std::string> sample_bytes;
                      THROW_IF_ERROR(ToJson(padded_sample, &padded_sample_json, &sample_bytes));
                      auto minddata =
                        std::make_shared<MindDataNode>(toStringVector(dataset_file), toStringVector(columns_list),
                                                       toSamplerObj(sampler, true), padded_sample_json, num_padded);
                      minddata->SetSampleBytes(&sample_bytes);
                      THROW_IF_ERROR(minddata->ValidateParams());
                      return minddata;
                    }));
                }));

PYBIND_REGISTER(MnistNode, 2, ([](const py::module *m) {
                  (void)py::class_<MnistNode, DatasetNode, std::shared_ptr<MnistNode>>(*m, "MnistNode",
                                                                                       "to create an MnistNode")
                    .def(py::init([](std::string dataset_dir, std::string usage, std::optional<py::handle> sampler) {
                      auto mnist = std::make_shared<MnistNode>(dataset_dir, usage, toSamplerObj(sampler), nullptr);
                      THROW_IF_ERROR(mnist->ValidateParams());
                      return mnist;
                    }));
                }));

PYBIND_REGISTER(RandomNode, 2, ([](const py::module *m) {
                  (void)py::class_<RandomNode, DatasetNode, std::shared_ptr<RandomNode>>(*m, "RandomNode",
                                                                                         "to create a RandomDataset")
                    .def(py::init([](int32_t total_rows, std::shared_ptr<SchemaObj> schema,
                                     std::optional<py::list> columns_list, std::optional<py::handle> sampler) {
                      auto random_node = std::make_shared<RandomNode>(total_rows, schema, toStringVector(columns_list),
                                                                      toSamplerObj(sampler), nullptr);
                      THROW_IF_ERROR(random_node->ValidateParams());
                      return random_node;
                    }));
                }));

PYBIND_REGISTER(TextFileNode, 2, ([](const py::module *m) {
                  (void)py::class_<TextFileNode, DatasetNode, std::shared_ptr<TextFileNode>>(*m, "TextFileNode",
                                                                                             "to create a TextFileNode")
                    .def(py::init([](py::list dataset_files, int32_t num_samples,
                                     int32_t shuffle, int32_t num_shards, int32_t shard_id) {
                      std::shared_ptr<TextFileNode> textfile_node = std::make_shared<TextFileNode>(
                        toStringVector(dataset_files), num_samples, toShuffleMode(shuffle),
                        num_shards, shard_id, nullptr);
                      THROW_IF_ERROR(textfile_node->ValidateParams());
                      return textfile_node;
                    }));
                }));

PYBIND_REGISTER(TFRecordNode, 2, ([](const py::module *m) {
                  (void)py::class_<TFRecordNode, DatasetNode, std::shared_ptr<TFRecordNode>>(*m, "TFRecordNode",
                                                                                             "to create a TFRecordNode")
                    .def(py::init([](py::list dataset_files, std::shared_ptr<SchemaObj> schema,
                                     std::optional<py::list> columns_list, std::optional<int64_t> num_samples,
                                     int32_t shuffle, std::optional<int32_t> num_shards,
                                     std::optional<int32_t> shard_id, bool shard_equal_rows) {
                      if (!num_samples) {
                        *num_samples = 0;
                      }
                      if (!num_shards) {
                        *num_shards = 1;
                      }
                      if (!shard_id) {
                        *shard_id = 0;
                      }
                      std::shared_ptr<TFRecordNode> tfrecord = std::make_shared<TFRecordNode>(
                        toStringVector(dataset_files), schema, toStringVector(columns_list), *num_samples,
                        toShuffleMode(shuffle), *num_shards, *shard_id, shard_equal_rows, nullptr);
                      THROW_IF_ERROR(tfrecord->ValidateParams());
                      return tfrecord;
                    }));
                }));

PYBIND_REGISTER(VOCNode, 2, ([](const py::module *m) {
                  (void)py::class_<VOCNode, DatasetNode, std::shared_ptr<VOCNode>>(*m, "VOCNode", "to create a VOCNode")
                    .def(py::init([](std::string dataset_dir, std::string task, std::string usage,
                                     std::optional<py::dict> class_indexing, bool decode,
                                     std::optional<py::handle> sampler) {
                      std::shared_ptr<VOCNode> voc = std::make_shared<VOCNode>(
                        dataset_dir, task, usage, toStringMap(class_indexing), decode, toSamplerObj(sampler), nullptr);
                      THROW_IF_ERROR(voc->ValidateParams());
                      return voc;
                    }));
                }));

// PYBIND FOR NON-LEAF NODES
// (In alphabetical order)

PYBIND_REGISTER(BatchNode, 2, ([](const py::module *m) {
                  (void)py::class_<BatchNode, DatasetNode, std::shared_ptr<BatchNode>>(*m, "BatchNode",
                                                                                       "to create a BatchNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> self, int32_t batch_size, bool drop_remainder) {
                      auto batch = std::make_shared<BatchNode>(self, batch_size, drop_remainder);
                      THROW_IF_ERROR(batch->ValidateParams());
                      return batch;
                    }));
                }));

PYBIND_REGISTER(ConcatNode, 2, ([](const py::module *m) {
                  (void)py::class_<ConcatNode, DatasetNode, std::shared_ptr<ConcatNode>>(*m, "ConcatNode",
                                                                                         "to create a ConcatNode")
                    .def(py::init([](std::vector<std::shared_ptr<DatasetNode>> datasets) {
                      auto concat = std::make_shared<ConcatNode>(datasets);
                      THROW_IF_ERROR(concat->ValidateParams());
                      return concat;
                    }));
                }));

PYBIND_REGISTER(MapNode, 2, ([](const py::module *m) {
                  (void)py::class_<MapNode, DatasetNode, std::shared_ptr<MapNode>>(*m, "MapNode", "to create a MapNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> self, std::optional<py::list> operations,
                                     std::optional<py::list> input_columns, std::optional<py::list> output_columns) {
                      std::vector<std::string> project_columns;
                      auto map = std::make_shared<MapNode>(self, std::move(toTensorOperations(operations)),
                                                           toStringVector(input_columns),
                                                           toStringVector(output_columns), project_columns, nullptr);
                      THROW_IF_ERROR(map->ValidateParams());
                      return map;
                    }));
                }));

PYBIND_REGISTER(ProjectNode, 2, ([](const py::module *m) {
                  (void)py::class_<ProjectNode, DatasetNode, std::shared_ptr<ProjectNode>>(*m, "ProjectNode",
                                                                                           "to create a ProjectNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> self, py::list columns) {
                      auto project = std::make_shared<ProjectNode>(self, toStringVector(columns));
                      THROW_IF_ERROR(project->ValidateParams());
                      return project;
                    }));
                }));

PYBIND_REGISTER(RepeatNode, 2, ([](const py::module *m) {
                  (void)py::class_<RepeatNode, DatasetNode, std::shared_ptr<RepeatNode>>(*m, "RepeatNode",
                                                                                         "to create a RepeatNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> input, int32_t count) {
                      auto repeat = std::make_shared<RepeatNode>(input, count);
                      THROW_IF_ERROR(repeat->ValidateParams());
                      return repeat;
                    }));
                }));

PYBIND_REGISTER(RenameNode, 2, ([](const py::module *m) {
                  (void)py::class_<RenameNode, DatasetNode, std::shared_ptr<RenameNode>>(*m, "RenameNode",
                                                                                         "to create a RenameNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> self, std::optional<py::list> input_columns,
                                     std::optional<py::list> output_columns) {
                      auto rename = std::make_shared<RenameNode>(self, toStringVector(input_columns),
                                                                 toStringVector(output_columns));
                      THROW_IF_ERROR(rename->ValidateParams());
                      return rename;
                    }));
                }));

PYBIND_REGISTER(ShuffleNode, 2, ([](const py::module *m) {
                  (void)py::class_<ShuffleNode, DatasetNode, std::shared_ptr<ShuffleNode>>(*m, "ShuffleNode",
                                                                                           "to create a ShuffleNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> self, int32_t shuffle_size) {
                      bool reset_every_epoch = true;
                      auto shuffle = std::make_shared<ShuffleNode>(self, shuffle_size, reset_every_epoch);
                      THROW_IF_ERROR(shuffle->ValidateParams());
                      return shuffle;
                    }));
                }));

PYBIND_REGISTER(SkipNode, 2, ([](const py::module *m) {
                  (void)py::class_<SkipNode, DatasetNode, std::shared_ptr<SkipNode>>(*m, "SkipNode",
                                                                                     "to create a SkipNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> self, int32_t count) {
                      auto skip = std::make_shared<SkipNode>(self, count);
                      THROW_IF_ERROR(skip->ValidateParams());
                      return skip;
                    }));
                }));

PYBIND_REGISTER(TakeNode, 2, ([](const py::module *m) {
                  (void)py::class_<TakeNode, DatasetNode, std::shared_ptr<TakeNode>>(*m, "TakeNode",
                                                                                     "to create a TakeNode")
                    .def(py::init([](std::shared_ptr<DatasetNode> self, int32_t count) {
                      auto skip = std::make_shared<TakeNode>(self, count);
                      THROW_IF_ERROR(skip->ValidateParams());
                      return skip;
                    }));
                }));

PYBIND_REGISTER(ZipNode, 2, ([](const py::module *m) {
                  (void)py::class_<ZipNode, DatasetNode, std::shared_ptr<ZipNode>>(*m, "ZipNode", "to create a ZipNode")
                    .def(py::init([](std::vector<std::shared_ptr<DatasetNode>> datasets) {
                      auto concat = std::make_shared<ZipNode>(datasets);
                      THROW_IF_ERROR(concat->ValidateParams());
                      return concat;
                    }));
                }));

// PYBIND_REGISTER(ShuffleMode, 0, ([](const py::module *m) {
//  (void)py::enum_<ShuffleMode>(*m, "ShuffleMode", py::arithmetic())
//    .value("GLOBAL", ShuffleMode::kGlobal)
//    .value("FILES", ShuffleMode::kFiles)
//    .export_values();
//}));

}  // namespace dataset
}  // namespace mindspore
