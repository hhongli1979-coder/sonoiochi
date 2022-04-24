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
#ifndef TRANSFORM_EXPORT_WRAPPER
#define TRANSFORM_EXPORT_WRAPPER __attribute__((visibility("default")))
#endif

//extern "C" {
//struct mindspore::transform::GraphRunnerOptions;
//struct mindspore::transform::DfGraphWrapper;
//class mindspore::transform::DfGraphConvertor;
//class mindspore::transform::BaseOpAdapter;
//class mindspore::transform::OpAdapterDesc;
//class mindspore::transform::GraphRunner;
//}  // extern C

// utils
extern "C" TRANSFORM_EXPORT_WRAPPER size_t GetDataTypeSize(const mindspore::transform::MeDataType &type);
extern "C" TRANSFORM_EXPORT_WRAPPER GeDataType ConvertDataType(const mindspore::transform::MeDataType &type);
extern "C" TRANSFORM_EXPORT_WRAPPER std::vector<MeTensorPtr> ConvertGeTensors(
  const std::vector<mindspore::transform::GeTensorPtr> &ge_tensors, const std::vector<ShapeVector> &request_dims);
extern "C" TRANSFORM_EXPORT_WRAPPER std::vector<mindspore::transform::GeTensorPtr> ConvertInputTensors(
  const std::vector<mindspore::transform::MeTensorPtr> &me_tensors, const std::string &format);
// df_graph_manger
extern "C" TRANSFORM_EXPORT_WRAPPER void ClearGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER void EraseAnfGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER void DeleteGeSession();
extern "C" TRANSFORM_EXPORT_WRAPPER void DeleteGraphRunner();
extern "C" TRANSFORM_EXPORT_WRAPPER std::shared_ptr<ge::Session> GetGeSession();
extern "C" TRANSFORM_EXPORT_WRAPPER std::shared_ptr<mindspore::transform::GraphRunner> GetGraphRunner();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphWrapperPtr GetGraphByName(const std::string &name);
extern "C" TRANSFORM_EXPORT_WRAPPER void SetAnfGraph(const std::string &name,
                                                     const mindspore::transform::AnfGraphPtr &anf_graph_ptr);
extern "C" TRANSFORM_EXPORT_WRAPPER void SetGraphRunner(
  const std::shared_ptr<mindspore::transform::GraphRunner> &graph_runner_ptr);
extern "C" TRANSFORM_EXPORT_WRAPPER Status AddGraph(const std::string &name, const DfGraphPtr &graph,
                                                    const mindspore::transform::OptionMap &options = {});
extern "C" TRANSFORM_EXPORT_WRAPPER void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr);

// graph_builder
extern "C" TRANSFORM_EXPORT_WRAPPER Status BuildDatasetGraph(const mindspore::DatasetGraphParam &param,
                                                             const std::string &phase = "dataset");
// graph_runner
extern "C" TRANSFORM_EXPORT_WRAPPER std::shared_ptr<ge::Session> NewSession(
  const mindspore::transform::SessionOptions &sess_options);
extern "C" TRANSFORM_EXPORT_WRAPPER std::shared_ptr<mindspore::transform::GraphRunner> GraphRunner(
  const mindspore::transform::GraphRunnerOptions &options);
//
extern "C" TRANSFORM_EXPORT_WRAPPER
  mindspore::HashMap<std::string, std::shared_ptr<mindspore::transform::OpAdapterDesc>>
    &get();

// convert
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphPtr GetInitGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphPtr GetComputeGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphPtr GetBroadcastGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphConvertor &BuildGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphConvertor &ConvertAllNode();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphPtr &GetSaveCheckpointGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphConvertor &GenerateCheckpointGraph();
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphConvertor &InitParam(const mindspore::transform::TensorOrderMap &tensors);
extern "C" TRANSFORM_EXPORT_WRAPPER DfGraphConvertor &GenerateBroadcastGraph(
  const mindspore::transform::TensorOrderMap &tensors);
extern "C" TRANSFORM_EXPORT_WRAPPER OpAdapterPtr FindAdapter(const std::string &op_name, bool train = false);

#endif  // MINDSPORE_CCSRC_TRANSFORM_GRAPH_IR_TRANSFORM_WRAPPER_H_
