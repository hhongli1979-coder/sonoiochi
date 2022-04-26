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

#ifndef MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_TRANSFORM_WRAPPER_H_
#define MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_TRANSFORM_WRAPPER_H_
#include <vector>
#include <string>
#include "include/transform/graph_ir/convert.h"
#include "include/transform/graph_ir/df_graph_manager.h"
#include "include/transform/graph_ir/graph_runner.h"
#include "include/transform/graph_ir/graph_builder.h"
#include "include/transform/graph_ir/op_adapter_map.h"
#include "include/transform/graph_ir/util.h"
#include "include/transform/graph_ir/types.h"
#ifndef EXPORT_WRAPPER
#define EXPORT_WRAPPER __attribute__((visibility("default")))
#endif

// utils
extern "C" EXPORT_WRAPPER size_t GetDataTypeSize(const mindspore::transform::MeDataType &type);

extern "C" EXPORT_WRAPPER mindspore::transform::GeDataType ConvertDataType(
  const mindspore::transform::MeDataType &type);

extern "C" EXPORT_WRAPPER void ConvertGeTensors(const std::vector<mindspore::transform::GeTensorPtr> &ge_tensors,
                                                const std::vector<ShapeVector> &request_dims,
                                                std::vector<mindspore::transform::MeTensorPtr> *me_tensors);

extern "C" EXPORT_WRAPPER void ConvertGeTensorsNoDim(const std::vector<mindspore::transform::GeTensorPtr> &ge_tensors,
                                                     std::vector<mindspore::transform::MeTensorPtr> *me_tensors);

extern "C" EXPORT_WRAPPER void ConvertGeTensor(const mindspore::transform::GeTensorPtr &ge_tensor,
                                               const ShapeVector &request_dims,
                                               mindspore::transform::MeTensorPtr *me_tensor);

extern "C" EXPORT_WRAPPER void ConvertSingleGeTensor(const mindspore::transform::GeTensorPtr &ge_tensor,
                                                     mindspore::transform::MeTensorPtr *me_tensor);

extern "C" EXPORT_WRAPPER void ConvertInputTensors(const std::vector<mindspore::transform::MeTensorPtr> &me_tensors,
                                                   const std::string &format,
                                                   std::vector<mindspore::transform::GeTensorPtr> *ge_tensors);

// df_graph_manger
extern "C" EXPORT_WRAPPER void ClearGraph();
extern "C" EXPORT_WRAPPER void EraseAnfGraph();
extern "C" EXPORT_WRAPPER void DeleteGeSession();
extern "C" EXPORT_WRAPPER void DeleteGraphRunner();
extern "C" EXPORT_WRAPPER void GetGeSession(mindspore::transform::GeSessionPtr *session);
extern "C" EXPORT_WRAPPER void GetGraphRunner(mindspore::transform::GrapgRunnerPtr *runner);

extern "C" EXPORT_WRAPPER void GetGraphByName(const std::string &name,
                                              mindspore::transform::DfGraphWrapperPtr *df_graph);

extern "C" EXPORT_WRAPPER void GetAnfGraph(uint32_t graph_id, mindspore::transform::AnfGraphPtr *anf_graph_ptr);

extern "C" EXPORT_WRAPPER void SetAnfGraph(const std::string &name,
                                           const mindspore::transform::AnfGraphPtr &anf_graph_ptr);

extern "C" EXPORT_WRAPPER void SetGraphRunner(
  const std::shared_ptr<mindspore::transform::GraphRunner> &graph_runner_ptr);

extern "C" EXPORT_WRAPPER mindspore::transform::Status AddGraph(const std::string &name,
                                                                const mindspore::transform::DfGraphPtr &graph,
                                                                const mindspore::transform::OptionMap &options = {});

extern "C" EXPORT_WRAPPER void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr);

// graph_builder
extern "C" EXPORT_WRAPPER mindspore::transform::Status BuildDatasetGraph(const mindspore::DatasetGraphParam &param,
                                                                         const std::string &phase = "dataset");

// graph_runner
extern "C" EXPORT_WRAPPER void NewSession(const mindspore::transform::SessionOptions &sess_options,
                                          mindspore::transform::GeSessionPtr *ge_session);

extern "C" EXPORT_WRAPPER void GraphRunner(const mindspore::transform::GraphRunnerOptions &options,
                                           mindspore::transform::GrapgRunnerPtr *runner);

//
extern "C" EXPORT_WRAPPER void get(
  mindspore::HashMap<std::string, std::shared_ptr<mindspore::transform::OpAdapterDesc>> *adapter_map);

// convert
extern "C" EXPORT_WRAPPER void *InitConvert(const mindspore::transform::AnfGraphPtr &anf_graph);

extern "C" EXPORT_WRAPPER void set_training(mindspore::transform::DfGraphConvertor *convert, bool train);
extern "C" EXPORT_WRAPPER void DrawComputeGraph(mindspore::transform::DfGraphConvertor *convert,
                                                const std::string &name);
extern "C" EXPORT_WRAPPER void DrawInitGraph(mindspore::transform::DfGraphConvertor *convert, const std::string &name);
extern "C" EXPORT_WRAPPER void DrawSaveCheckpointGraph(mindspore::transform::DfGraphConvertor *convert,
                                                       const std::string &name);
extern "C" EXPORT_WRAPPER int ErrCode(mindspore::transform::DfGraphConvertor *convert);

extern "C" EXPORT_WRAPPER void *ConvertAllNode(mindspore::transform::DfGraphConvertor *convert);
extern "C" EXPORT_WRAPPER void *InitParam(const mindspore::transform::TensorOrderMap &tensors,
                                          mindspore::transform::DfGraphConvertor *convert);
extern "C" EXPORT_WRAPPER void *BuildGraph(mindspore::transform::DfGraphConvertor *convert);
extern "C" EXPORT_WRAPPER void *GenerateCheckpointGraph(mindspore::transform::DfGraphConvertor *convert);
extern "C" EXPORT_WRAPPER void *GenerateBroadcastGraph(const mindspore::transform::TensorOrderMap &tensors,
                                                       mindspore::transform::DfGraphConvertor *convert);

// return DfGraphPtr
extern "C" EXPORT_WRAPPER void GetSaveCheckpointGraph(mindspore::transform::DfGraphConvertor *convert,
                                                      mindspore::transform::DfGraphPtr *df_ptr);
extern "C" EXPORT_WRAPPER void GetInitGraph(mindspore::transform::DfGraphConvertor *convert,
                                            mindspore::transform::DfGraphPtr *df_ptr);
extern "C" EXPORT_WRAPPER void GetBroadcastGraph(mindspore::transform::DfGraphConvertor *convert,
                                                 mindspore::transform::DfGraphPtr *df_ptr);
extern "C" EXPORT_WRAPPER void GetComputeGraph(mindspore::transform::DfGraphConvertor *convert,
                                               mindspore::transform::DfGraphPtr *df_ptr);

extern "C" EXPORT_WRAPPER void FindAdapter(const std::string &op_name, mindspore::transform::OpAdapterPtr *adapter,
                                           bool train = false);

#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_TRANSFORM_WRAPPER_H_
