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

#include "transform/graph_ir/transform_wrapper.h"

extern "C" {
// utils
mindspore::transform::GeDataType ConvertDataType(const mindspore::transform::MeDataType &type) {
  return mindspore::transform::TransformUtil::ConvertDataType(type);
}

void ConvertGeTensor(const mindspore::transform::GeTensorPtr &ge_tensor, const ShapeVector &request_dims,
                     mindspore::transform::MeTensorPtr *me_tensor) {
  auto tensor = mindspore::transform::TransformUtil::ConvertGeTensor(ge_tensor, request_dims);
  *me_tensor = tensor;
}

void ConvertSingleGeTensor(const mindspore::transform::GeTensorPtr &ge_tensor,
                           mindspore::transform::MeTensorPtr *me_tensor) {
  auto tensor = mindspore::transform::TransformUtil::ConvertGeTensor(ge_tensor);
  *me_tensor = tensor;
}

void ConvertGeTensors(const std::vector<mindspore::transform::GeTensorPtr> &ge_tensors,
                      const std::vector<ShapeVector> &request_dims,
                      std::vector<mindspore::transform::MeTensorPtr> *me_tensors) {
  auto tensors = mindspore::transform::TransformUtil::ConvertGeTensors(ge_tensors, request_dims);
  *me_tensors = tensors;
}

void ConvertGeTensorsNoDim(const std::vector<mindspore::transform::GeTensorPtr> &ge_tensors,
                           std::vector<mindspore::transform::MeTensorPtr> *me_tensors) {
  auto tensors = mindspore::transform::TransformUtil::ConvertGeTensors(ge_tensors);
  *me_tensors = tensors;
}

void ConvertInputTensors(const std::vector<mindspore::transform::MeTensorPtr> &me_tensors, const std::string &format,
                         std::vector<mindspore::transform::GeTensorPtr> *ge_tensors) {
  auto tensors = mindspore::transform::TransformUtil::ConvertInputTensors(me_tensors, format);
  *ge_tensors = tensors;
}

size_t GetDataTypeSize(const mindspore::transform::MeDataType &type) {
  return mindspore::transform::TransformUtil::GetDataTypeSize(type);
}

// df_graph_manger
void GetGeSession(mindspore::transform::GeSessionPtr *session) {
  auto ge_session = mindspore::transform::DfGraphManager::GetInstance().GetGeSession();
  *session = ge_session;
}

void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetGeSession(sess_ptr);
}

void GetGraphRunner(mindspore::transform::GrapgRunnerPtr *runner) {
  auto graph_runner = mindspore::transform::DfGraphManager::GetInstance().GetGraphRunner();
  *runner = graph_runner;
}

void GetGraphByName(const std::string &name, mindspore::transform::DfGraphWrapperPtr *df_graph) {
  auto df_graph_wrap = mindspore::transform::DfGraphManager::GetInstance().GetGraphByName(name);
  *df_graph = df_graph_wrap;
}

void GetAnfGraph(uint32_t graph_id, mindspore::transform::AnfGraphPtr *anf_graph_ptr) {
  auto graph = mindspore::transform::DfGraphManager::GetInstance().GetAnfGraph(graph_id);
  *anf_graph_ptr = graph;
}

void SetAnfGraph(const std::string &name, const mindspore::transform::AnfGraphPtr &anf_graph_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetAnfGraph(name, anf_graph_ptr);
}

void SetGraphRunner(const std::shared_ptr<mindspore::transform::GraphRunner> &graph_runner_ptr) {
  mindspore::transform::DfGraphManager::GetInstance().SetGraphRunner(graph_runner_ptr);
}

void ClearGraph() { mindspore::transform::DfGraphManager::GetInstance().ClearGraph(); }

void EraseAnfGraph() { mindspore::transform::DfGraphManager::GetInstance().EraseAnfGraph(); }

void DeleteGeSession() { mindspore::transform::DfGraphManager::GetInstance().DeleteGeSession(); }

mindspore::transform::Status AddGraph(const std::string &name, const mindspore::transform::DfGraphPtr &graph,
                                      const mindspore::transform::OptionMap &options) {
  return mindspore::transform::DfGraphManager::GetInstance().AddGraph(name, graph, options);
}

void DeleteGraphRunner() { mindspore::transform::DfGraphManager::GetInstance().DeleteGraphRunner(); }

// graph_builder
mindspore::transform::Status BuildDatasetGraph(const mindspore::DatasetGraphParam &param, const std::string &phase) {
  return mindspore::transform::BuildDatasetGraph(param, phase);
}

// graph_runner
void NewSession(const mindspore::transform::SessionOptions &sess_options,
                mindspore::transform::GeSessionPtr *ge_session) {
  auto session = mindspore::transform::GraphRunner::NewSession(sess_options);
  *ge_session = session;
}

void GraphRunner(const mindspore::transform::GraphRunnerOptions &options,
                 mindspore::transform::GrapgRunnerPtr *runner) {
  auto graph_runner = std::make_shared<mindspore::transform::GraphRunner>(options);
  *runner = graph_runner;
}

//
void get(mindspore::HashMap<std::string, std::shared_ptr<mindspore::transform::OpAdapterDesc>> *adapter_map) {
  auto map = mindspore::transform::OpAdapterMap::get();
  *adapter_map = map;
}

// convert
void *InitConvert(const mindspore::transform::AnfGraphPtr &anf_graph) {
  void *df_convert = std::make_shared<mindspore::transform::DfGraphConvertor>(anf_graph).get();
  return df_convert;
}

void set_training(mindspore::transform::DfGraphConvertor *convert, bool train) { convert->set_training(train); }
void DrawComputeGraph(mindspore::transform::DfGraphConvertor *convert, const std::string &name) {
  convert->DrawComputeGraph(name);
}
void DrawInitGraph(mindspore::transform::DfGraphConvertor *convert, const std::string &name) {
  convert->DrawInitGraph(name);
}
void DrawSaveCheckpointGraph(mindspore::transform::DfGraphConvertor *convert, const std::string &name) {
  convert->DrawSaveCheckpointGraph(name);
}
int ErrCode(mindspore::transform::DfGraphConvertor *convert) { return convert->ErrCode(); }

void *ConvertAllNode(mindspore::transform::DfGraphConvertor *convert) {
  void *ptr = &(convert->ConvertAllNode());
  return ptr;
}

void *BuildGraph(mindspore::transform::DfGraphConvertor *convert) {
  void *ptr = &(convert->BuildGraph());
  return ptr;
}

void *GenerateCheckpointGraph(mindspore::transform::DfGraphConvertor *convert) {
  void *ptr = &(convert->GenerateCheckpointGraph());
  return ptr;
}

void *InitParam(const mindspore::transform::TensorOrderMap &tensors, mindspore::transform::DfGraphConvertor *convert) {
  void *ptr = &(convert->InitParam(tensors));
  return ptr;
}

void GenerateBroadcastGraph(const mindspore::transform::TensorOrderMap &tensors,
                            mindspore::transform::DfGraphConvertor *convert) {
  void *ptr = &(convert->GenerateBroadcastGraph(tensors));
  return ptr;
}

void GetComputeGraph(mindspore::transform::DfGraphConvertor *convert, mindspore::transform::DfGraphPtr *df_ptr) {
  *df_ptr = convert->GetComputeGraph();
}

void GetInitGraph(mindspore::transform::DfGraphConvertor *convert, mindspore::transform::DfGraphPtr *df_ptr) {
  *df_ptr = convert->GetInitGraph();
}

void GetBroadcastGraph(mindspore::transform::DfGraphConvertor *convert, mindspore::transform::DfGraphPtr *df_ptr) {
  *df_ptr = convert->GetBroadcastGraph();
}

void GetSaveCheckpointGraph(mindspore::transform::DfGraphConvertor *convert, mindspore::transform::DfGraphPtr *df_ptr) {
  *df_ptr = convert->GetSaveCheckpointGraph();
}

void FindAdapter(const std::string &op_name, mindspore::transform::OpAdapterPtr *adapter, bool train) {
  auto op_adapter = mindspore::transform::DfGraphConvertor::FindAdapter(op_name, train);
  *adapter = op_adapter;
}
}
