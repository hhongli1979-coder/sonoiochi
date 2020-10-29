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
#include "minddata/dataset/engine/ir/datasetops/source/text_file_node.h"

// IR leaf nodes disabled for android
#ifndef ENABLE_ANDROID
#include "minddata/dataset/engine/ir/datasetops/source/manifest_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/minddata_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/tf_record_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/voc_node.h"
#endif

namespace mindspore {
namespace dataset {

PYBIND_REGISTER(
  BaseDataset, 1, ([](const py::module *m) {
    (void)py::class_<api::Dataset, std::shared_ptr<api::Dataset>>(*m, "Dataset")
      .def("CreateIterator", [](api::Dataset &self) { return self.CreateIterator(); })
      .def("SetNumWorkers",
           [](std::shared_ptr<api::Dataset> self, std::optional<int32_t> num_workers) {
             return num_workers ? self->SetNumWorkers(*num_workers) : self;
           })
      .def(
        "Batch",
        [](api::Dataset &self, int32_t batch_size, bool drop_remainder) {
          return self.Batch(batch_size, drop_remainder);
        },
        py::arg("batch_size"), py::arg("drop_remainder") = false)
      .def(
        "Repeat",
        [](api::Dataset &self, std::optional<int32_t> count) {
          if (!count) {
            *count = -1;
          }
          return self.Repeat(*count);
        },
        py::arg("count") = py::none())
      .def(
        "Rename",
        [](api::Dataset &self, std::optional<py::list> input_columns, std::optional<py::list> output_columns) {
          return self.Rename(toStringVector(input_columns), toStringVector(output_columns));
        },
        py::arg("input_columns"), py::arg("output_columns"))
      .def(
        "Concat", [](api::Dataset &self, py::list datasets) { return self.Concat(std::move(toDataset(datasets))); },
        py::arg("datasets"))
      .def(
        "Zip", [](api::Dataset &self, py::list datasets) { return self.Zip(std::move(toDataset(datasets))); },
        py::arg("datasets"))
      .def(
        "Map",
        [](api::Dataset &self, std::optional<py::list> operations, std::optional<py::list> input_columns,
           std::optional<py::list> output_columns) {
          return self.Map(std::move(toTensorOperations(operations)), toStringVector(input_columns),
                          toStringVector(output_columns));
        },
        py::arg("operations"), py::arg("input_columns"), py::arg("output_columns"))
      .def(
        "Shuffle", [](api::Dataset &self, int32_t shuffle_size) { return self.Shuffle(shuffle_size); },
        py::arg("shuffle_size"))
      .def(
        "Project", [](api::Dataset &self, py::list columns) {return self.Project(toStringVector(columns)); },
        py::arg("columns"))
      .def(
        "Skip", [](std::shared_ptr<api::Dataset> self, int32_t count) {
          auto skip = std::make_shared<api::SkipNode>(self, count);
          THROW_IF_ERROR(skip->ValidateParams());
          return skip; 
        },
        py::arg("count"))
      .def(
        "Take", [](api::Dataset &self, int32_t count) {return self.Take(count); },
        py::arg("count") = -1)
      .def_static(
        "ImageFolder",
        [](std::string dataset_dir, bool decode, std::shared_ptr<api::SamplerObj> sampler,
           std::optional<py::list> extensions, std::optional<py::dict> class_indexing) {
          return api::ImageFolder(dataset_dir, decode, sampler, toStringSet(extensions), toStringMap(class_indexing));
        },
        py::arg("dataset_dir"), py::arg("decode") = false, py::arg("sampler") = py::none(),
        py::arg("extensions") = py::none(), py::arg("class_indexing") = py::none())
      .def_static(
        "Manifest",
        [](std::string dataset_file, std::string usage, std::shared_ptr<api::SamplerObj> sampler,
           std::optional<py::dict> class_indexing,
           bool decode) { 
             auto manifest = std::make_shared<api::ManifestNode>(dataset_file, usage, sampler, toStringMap(class_indexing), decode, nullptr);
             THROW_IF_ERROR(manifest->ValidateParams());
             return manifest;
        },
        py::arg("dataset_file"), py::arg("usage") = "train", py::arg("sampler") = py::none(),
        py::arg("class_indexing") = py::none(), py::arg("decode") = false)
      .def_static(
        "Mnist",
        [](std::string dataset_dir, std::string usage, std::shared_ptr<api::SamplerObj> sampler) {
          return api::Mnist(dataset_dir, usage, sampler);
        },
        py::arg("dataset_dir"), py::arg("usage") = "all", py::arg("sampler") = py::none())
      .def_static(
        "Cifar10",
        [](std::string dataset_dir, std::string usage, std::shared_ptr<api::SamplerObj> sampler) {
          auto cifar10 = std::make_shared<api::Cifar10Node>(dataset_dir, usage, sampler, nullptr);
          THROW_IF_ERROR(cifar10->ValidateParams());
          return cifar10;
        },
        py::arg("dataset_dir"), py::arg("usage") = "all", py::arg("sampler") = py::none())
      .def_static(
        "Cifar100",
        [](std::string dataset_dir, std::string usage, std::shared_ptr<api::SamplerObj> sampler) {
          auto cifar100 = std::make_shared<api::Cifar100Node>(dataset_dir, usage, sampler, nullptr);
          THROW_IF_ERROR(cifar100->ValidateParams());
          return cifar100;
        },
        py::arg("dataset_dir"), py::arg("usage") = "all", py::arg("sampler") = py::none())
      .def_static(
        "CelebA",
        [](std::string dataset_dir, std::string usage, std::shared_ptr<api::SamplerObj> sampler, bool decode,
           std::optional<py::list> extensions) {
          return api::CelebA(dataset_dir, usage, sampler, decode, toStringSet(extensions));
        },
        py::arg("dataset_dir"), py::arg("usage") = "all", py::arg("sampler") = py::none(), py::arg("decode") = false,
        py::arg("extensions") = py::none())
      .def_static(
        "CLUE",
        [](py::list dataset_files, std::string task, std::string usage, std::optional<int64_t> num_samples,
           int32_t shuffle, std::optional<int32_t> num_shards, std::optional<int32_t> shard_id) {
          if (!num_samples) {
            *num_samples = 0;
          }
          if (!num_shards) {
            *num_shards = 1;
          }
          if (!shard_id) {
            *shard_id = 0;
          }
          return api::CLUE(toStringVector(dataset_files), task, usage, *num_samples, toShuffleMode(shuffle),
                           *num_shards, *shard_id);
        },
        py::arg("dataset_files"), py::arg("task") = "AFQMC", py::arg("usage") = "train", py::arg("num_samples") = 2,
        py::arg("shuffle") = 2, py::arg("num_shards") = 1, py::arg("shard_id") = 0)
      .def_static(
        "TFRecord",
        [](py::list dataset_files, std::shared_ptr<api::SchemaObj> schema, std::optional<py::list> columns_list, 
           std::optional<int64_t> num_samples, int32_t shuffle, std::optional<int32_t> num_shards, 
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
          return api::TFRecord(toStringVector(dataset_files), schema, toStringVector(columns_list), 
                                *num_samples, toShuffleMode(shuffle), *num_shards, *shard_id, shard_equal_rows);
        },
        py::arg("dataset_files"), py::arg("schema") = py::none(), py::arg("columns_list") = py::none(), 
        py::arg("num_samples") = py::none(), py::arg("shuffle") = 2, py::arg("num_shards") = py::none(), 
        py::arg("shard_id") = py::none(), py::arg("shard_equal_rows") = false)
      .def_static(
        "Coco",
        [](std::string dataset_dir, std::string annotation_file, std::string task, 
           bool decode, std::shared_ptr<api::SamplerObj> sampler) {
          return api::Coco(dataset_dir, annotation_file, task, decode, sampler);
        },
        py::arg("dataset_dir"), py::arg("annotation_file"), py::arg("task") = "Detection", 
        py::arg("decode") = false, py::arg("sampler") = py::none());
  }));

PYBIND_REGISTER(ImageFolderDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::ImageFolderNode, api::Dataset, std::shared_ptr<api::ImageFolderNode>>(
                    *m, "ImageFolderDataset", "to create an ImageFolderDataset");
                }));

PYBIND_REGISTER(ManifestDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::ManifestNode, api::Dataset, std::shared_ptr<api::ManifestNode>>(
                    *m, "ManifestDataset", "to create a ManifestDataset");
                }));

PYBIND_REGISTER(MnistDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::MnistNode, api::Dataset, std::shared_ptr<api::MnistNode>>(
                    *m, "MnistDataset", "to create an MnistDataset");
                }));

PYBIND_REGISTER(CelebADataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::CelebANode, api::Dataset, std::shared_ptr<api::CelebANode>>(
                    *m, "CelebADataset", "to create a CelebADataset");
                }));

PYBIND_REGISTER(Cifar10Dataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::Cifar10Node, api::Dataset, std::shared_ptr<api::Cifar10Node>>(
                    *m, "Cifar10Dataset", "to create a Cifar10Dataset");
                }));

PYBIND_REGISTER(Cifar100Dataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::Cifar100Node, api::Dataset, std::shared_ptr<api::Cifar100Node>>(
                    *m, "Cifar100Dataset", "to create a Cifar100Dataset");
                }));

PYBIND_REGISTER(TFRecordDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::TFRecordNode, api::Dataset, std::shared_ptr<api::TFRecordNode>>(
                    *m, "TFRecordDataset", "to create a TFRecordDataset");
                }));

PYBIND_REGISTER(CocoDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::CocoNode, api::Dataset, std::shared_ptr<api::CocoNode>>(
                    *m, "CocoDataset", "to create a CocoDataset");
                }));

PYBIND_REGISTER(CLUEDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::CLUENode, api::Dataset, std::shared_ptr<api::CLUENode>>(
                    *m, "CLUEDataset", "to create a CLUEDataset");
                }));

PYBIND_REGISTER(BatchDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::BatchNode, api::Dataset, std::shared_ptr<api::BatchNode>>(
                    *m, "BatchDataset", "to create a BatchDataset");
                }));

PYBIND_REGISTER(RepeatDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::RepeatNode, api::Dataset, std::shared_ptr<api::RepeatNode>>(
                    *m, "RepeatDataset", "to create a RepeatDataset");
                }));

PYBIND_REGISTER(RenameDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::RenameNode, api::Dataset, std::shared_ptr<api::RenameNode>>(
                    *m, "RenameDataset", "to create a RenameDataset");
                }));

PYBIND_REGISTER(MapDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::MapNode, api::Dataset, std::shared_ptr<api::MapNode>>(
                    *m, "MapDataset", "to create a MapDataset");
                }));

PYBIND_REGISTER(ConcatDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::ConcatNode, api::Dataset, std::shared_ptr<api::ConcatNode>>(
                    *m, "ConcatDataset", "to create a ConcatDataset");
                }));

PYBIND_REGISTER(ZipDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::ZipNode, api::Dataset, std::shared_ptr<api::ZipNode>>(
                    *m, "ZipDataset", "to create a ZipDataset");
                }));

PYBIND_REGISTER(ShuffleDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::ShuffleNode, api::Dataset, std::shared_ptr<api::ShuffleNode>>(
                    *m, "ShuffleDataset", "to create a ShuffleDataset");
                }));

PYBIND_REGISTER(ProjectDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::ProjectNode, api::Dataset, std::shared_ptr<api::ProjectNode>>(
                    *m, "ProjectDataset", "to create a ProjectDataset");
                }));

PYBIND_REGISTER(SkipDataset, 2, ([](const py::module *m) {
                  (void)py::class_<api::SkipNode, api::Dataset, std::shared_ptr<api::SkipNode>>(
                    *m, "SkipDataset", "to create a SkipDataset");
                }));


// PYBIND_REGISTER(ShuffleMode, 0, ([](const py::module *m) {
//  (void)py::enum_<ShuffleMode>(*m, "ShuffleMode", py::arithmetic())
//    .value("GLOBAL", ShuffleMode::kGlobal)
//    .value("FILES", ShuffleMode::kFiles)
//    .export_values();
//}));

}  // namespace dataset
}  // namespace mindspore
