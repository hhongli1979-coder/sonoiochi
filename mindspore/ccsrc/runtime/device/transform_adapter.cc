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

#include <dlfcn.h>
#include <vector>
#include <map>
#include <string>
#include "runtime/device/transform_adapter.h"

namespace mindspore {
namespace transform_adapter {
static constexpr const char *kBackendLibFileName = "libmindspore_backend.so";
bool TransFormAdapter::init_ = false;

TransFormAdapter &TransFormAdapter::GetInstance() {
  static TransFormAdapter instance;
  instance.InitPlugin();
  return instance;
}

void TransFormAdapter::InitPlugin() {
  if (init_) {
    return;
  }
  void *handle = dlopen(kBackendLibFileName, RTLD_NOW);
  if (handle == nullptr) {
    MS_LOG(EXCEPTION) << "load error";
  }
  handle_ = handle;
  InitAllHandle();
  init_ = true;
}

/**=========utils.h=======*/
size_t TransFormAdapter::GetDataTypeSize(const transform::MeDataType &type) {
  MS_EXCEPTION_IF_NULL(get_data_type_size_);
  return get_data_type_size_(type);
}

ge::DataType TransFormAdapter::ConvertDataType(const transform::MeDataType &type) {
  MS_EXCEPTION_IF_NULL(convert_data_type_);
  return convert_data_type_(type);
}

transform::MeTensorPtr TransFormAdapter::ConvertGeTensor(const transform::GeTensorPtr &ge_tensors) {
  MS_EXCEPTION_IF_NULL(convert_single_ge_tensor_);
  transform::MeTensorPtr me_tensor = nullptr;
  convert_single_ge_tensor_(ge_tensors, &me_tensor);
  return me_tensor;
}

transform::MeTensorPtr TransFormAdapter::ConvertGeTensor(const transform::GeTensorPtr &ge_tensors,
                                                         const ShapeVector &request_dims) {
  MS_EXCEPTION_IF_NULL(convert_ge_tensor_);
  transform::MeTensorPtr me_tensor = nullptr;
  convert_ge_tensor_(ge_tensors, request_dims, &me_tensor);
  return me_tensor;
}

std::vector<transform::MeTensorPtr> TransFormAdapter::ConvertGeTensors(
  const std::vector<transform::GeTensorPtr> &ge_tensors) {
  MS_EXCEPTION_IF_NULL(convert_ge_tensors_no_dim_);
  std::vector<transform::MeTensorPtr> me_tensors;
  convert_ge_tensors_no_dim_(ge_tensors, &me_tensors);
  return me_tensors;
}

std::vector<transform::MeTensorPtr> TransFormAdapter::ConvertGeTensors(
  const std::vector<transform::GeTensorPtr> &ge_tensors, const std::vector<ShapeVector> &request_dims) {
  MS_EXCEPTION_IF_NULL(convert_ge_tensors_);
  std::vector<transform::MeTensorPtr> me_tensors;
  convert_ge_tensors_(ge_tensors, request_dims, &me_tensors);
  return me_tensors;
}

std::vector<transform::GeTensorPtr> TransFormAdapter::ConvertInputTensors(
  const std::vector<transform::MeTensorPtr> &me_tensors, const std::string &format) {
  MS_EXCEPTION_IF_NULL(convert_input_tensors_);
  std::vector<mindspore::transform::GeTensorPtr> ge_tensors;
  convert_input_tensors_(me_tensors, format, &ge_tensors);
  return ge_tensors;
}

/**=========df_graph_manger.h=======*/
void TransFormAdapter::ClearGraph() {
  MS_EXCEPTION_IF_NULL(clear_graph_);
  clear_graph_();
}

void TransFormAdapter::EraseAnfGraph() {
  MS_EXCEPTION_IF_NULL(erase_anf_graph_);
  erase_anf_graph_();
}

void TransFormAdapter::DeleteGeSession() {
  MS_EXCEPTION_IF_NULL(delete_ge_session_);
  delete_ge_session_();
}

void TransFormAdapter::DeleteGraphRunner() {
  MS_EXCEPTION_IF_NULL(delete_graph_runner_);
  delete_graph_runner_();
}

std::shared_ptr<ge::Session> TransFormAdapter::GetGeSession() {
  MS_EXCEPTION_IF_NULL(get_ge_session_);
  std::shared_ptr<ge::Session> ge_session;
  get_ge_session_(&ge_session);
  return ge_session;
}

transform::DfGraphWrapperPtr TransFormAdapter::GetGraphByName(const std::string &name) {
  MS_EXCEPTION_IF_NULL(get_graph_by_name_);
  transform::DfGraphWrapperPtr df_graph;
  get_graph_by_name_(name, &df_graph);
  return df_graph;
}

std::shared_ptr<transform::GraphRunner> TransFormAdapter::GetGraphRunner() {
  MS_EXCEPTION_IF_NULL(get_graph_runner_);
  transform::GrapgRunnerPtr runner;
  get_graph_runner_(&runner);
  return runner;
}

transform::AnfGraphPtr TransFormAdapter::GetAnfGraph(uint32_t graph_id) {
  MS_EXCEPTION_IF_NULL(get_anf_graph_);
  transform::AnfGraphPtr anf_graph;
  get_anf_graph_(graph_id, &anf_graph);
  return anf_graph;
}

void TransFormAdapter::SetAnfGraph(const std::string &name, const transform::AnfGraphPtr &anf_graph_ptr) {
  MS_EXCEPTION_IF_NULL(set_anf_graph_);
  set_anf_graph_(name, anf_graph_ptr);
}

void TransFormAdapter::SetGraphRunner(const std::shared_ptr<transform::GraphRunner> &graph_runner_ptr) {
  MS_EXCEPTION_IF_NULL(set_graph_runner_);
  set_graph_runner_(graph_runner_ptr);
}

transform::Status TransFormAdapter::AddGraph(const std::string &name, const transform::DfGraphPtr &graph,
                                             const transform::OptionMap &options) {
  MS_EXCEPTION_IF_NULL(add_graph_);
  return add_graph_(name, graph, options);
}

void TransFormAdapter::SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr) {
  MS_EXCEPTION_IF_NULL(set_ge_session_);
  set_ge_session_(sess_ptr);
}

/**=========df_graph_manger.h=======*/
// graph_builder
transform::Status TransFormAdapter::BuildDatasetGraph(const DatasetGraphParam &param, const std::string &phase) {
  MS_EXCEPTION_IF_NULL(build_dataset_graph_);
  return build_dataset_graph_(param, phase);
}

// graph_runner
std::shared_ptr<ge::Session> TransFormAdapter::NewSession(const transform::SessionOptions &sess_options) {
  MS_EXCEPTION_IF_NULL(new_session_);
  std::shared_ptr<ge::Session> ge_session;
  new_session_(sess_options, &ge_session);
  return ge_session;
}

std::shared_ptr<transform::GraphRunner> TransFormAdapter::GraphRunner(const transform::GraphRunnerOptions &options) {
  MS_EXCEPTION_IF_NULL(graph_runner_);
  mindspore::transform::GrapgRunnerPtr runner;
  graph_runner_(options, &runner);
  return runner;
}

mindspore::HashMap<std::string, std::shared_ptr<transform::OpAdapterDesc>> TransFormAdapter::get() {
  MS_EXCEPTION_IF_NULL(get_);
  mindspore::HashMap<std::string, std::shared_ptr<transform::OpAdapterDesc>> adapter_map;
  get_(&adapter_map);
  return adapter_map;
}

// convert
transform::DfGraphConvertorPtr TransFormAdapter::InitConvert(const transform::AnfGraphPtr &anf_graph) {
  MS_EXCEPTION_IF_NULL(init_convert_);
  init_convert_(anf_graph, &convert_);
  return convert_;
}

//transform::DfGraphPtr TransFormAdapter::GetInitGraph() {
//  MS_EXCEPTION_IF_NULL(get_init_graph_);
//  //  mindspore::transform::DfGraphPtr df_graph;
//  //  get_init_graph_(convert_, &df_graph);
//  //  return df_graph;
//  return convert_->GetInitGraph();
//}

//transform::DfGraphPtr TransFormAdapter::GetComputeGraph() {
//  MS_EXCEPTION_IF_NULL(get_compute_graph_);
//  //  mindspore::transform::DfGraphPtr df_graph;
//  //  get_compute_graph_(convert_, &df_graph);
//  //  return df_graph;
//  return convert_->GetComputeGraph();
//}

//transform::DfGraphPtr TransFormAdapter::GetBroadcastGraph() {
//  MS_EXCEPTION_IF_NULL(get_broadcast_graph_);
//  //  mindspore::transform::DfGraphPtr df_graph;
//  //  get_broadcast_graph_(convert_, &df_graph);
//  //  return df_graph;
//  return convert_->GetBroadcastGraph();
//}

//transform::DfGraphConvertor TransFormAdapter::BuildGraph() {
//  MS_EXCEPTION_IF_NULL(build_graph_);
//  //  mindspore::transform::DfGraphConvertorPtr df_graph;
//  //  build_graph_(convert_, &df_graph);
//  //  return df_graph.get();
//  return convert_->BuildGraph();
//}

//transform::DfGraphConvertor TransFormAdapter::ConvertAllNode() {
//  MS_EXCEPTION_IF_NULL(convert_all_node_);
//  //  mindspore::transform::DfGraphConvertorPtr df_graph;
//  //  convert_all_node_(convert_, &df_graph);
//  //  return df_graph.get();
//  return convert_->ConvertAllNode();
//}

//transform::DfGraphPtr TransFormAdapter::GetSaveCheckpointGraph() {
//  MS_EXCEPTION_IF_NULL(get_save_checkpoint_);
//  //  mindspore::transform::DfGraphPtr df_graph;
//  //  get_save_checkpoint_(convert_, &df_graph);
//  //  return df_graph;
//  return convert_->GetSaveCheckpointGraph();
//}

//transform::DfGraphConvertor TransFormAdapter::GenerateCheckpointGraph() {
//  MS_EXCEPTION_IF_NULL(generate_checkpoint_graph_);
//  //  mindspore::transform::DfGraphConvertor df_graph;
//  //  generate_checkpoint_graph_(convert_, &df_graph);
//  //  return df_graph.get();
//  return convert_->GenerateCheckpointGraph();
//}

//void TransFormAdapter::InitParam(const transform::TensorOrderMap &tensors) {
//  MS_EXCEPTION_IF_NULL(init_param_);
//  //  init_param_(convert_, tensors);
//  convert_->InitParam(tensors);
//}

//void TransFormAdapter::GenerateBroadcastGraph(const transform::TensorOrderMap &tensors) {
//  MS_EXCEPTION_IF_NULL(generate_broadcast_graph_);
//  //  generate_broadcast_graph_(convert_, tensors);
//  convert_->GenerateBroadcastGraph(tensors);
//}

transform::OpAdapterPtr TransFormAdapter::FindAdapter(const std::string &op_name, bool train) {
  MS_EXCEPTION_IF_NULL(find_adapter_);
  transform::OpAdapterPtr adpt;
  find_adapter_(op_name, &adpt, train);
  return adpt;
}

void TransFormAdapter::InitAllHandle() {
  // utils
  get_data_type_size_ = DlsymFuncObj(GetDataTypeSize, handle_);
  convert_data_type_ = DlsymFuncObj(ConvertDataType, handle_);
  convert_ge_tensors_ = DlsymFuncObj(ConvertGeTensors, handle_);
  convert_ge_tensors_no_dim_ = DlsymFuncObj(ConvertGeTensorsNoDim, handle_);
  convert_ge_tensor_ = DlsymFuncObj(ConvertGeTensor, handle_);
  convert_input_tensors_ = DlsymFuncObj(ConvertInputTensors, handle_);
  // df_graph_manger
  clear_graph_ = DlsymFuncObj(ClearGraph, handle_);
  erase_anf_graph_ = DlsymFuncObj(EraseAnfGraph, handle_);
  delete_ge_session_ = DlsymFuncObj(DeleteGeSession, handle_);
  delete_graph_runner_ = DlsymFuncObj(DeleteGraphRunner, handle_);
  get_ge_session_ = DlsymFuncObj(GetGeSession, handle_);
  get_graph_by_name_ = DlsymFuncObj(GetGraphByName, handle_);
  get_graph_runner_ = DlsymFuncObj(GetGraphRunner, handle_);
  set_anf_graph_ = DlsymFuncObj(SetAnfGraph, handle_);
  get_anf_graph_ = DlsymFuncObj(GetAnfGraph, handle_);
  set_graph_runner_ = DlsymFuncObj(SetGraphRunner, handle_);
  add_graph_ = DlsymFuncObj(AddGraph, handle_);
  set_ge_session_ = DlsymFuncObj(SetGeSession, handle_);
  // graph_builder
  build_dataset_graph_ = DlsymFuncObj(BuildDatasetGraph, handle_);
  // graph_runner
  new_session_ = DlsymFuncObj(NewSession, handle_);
  graph_runner_ = DlsymFuncObj(GraphRunner, handle_);
  // convert
  init_convert_ = DlsymFuncObj(InitConvert, handle_);
  //  get_init_graph_ = DlsymFuncObj(GetInitGraph, handle_);
  //  get_compute_graph_ = DlsymFuncObj(GetComputeGraph, handle_);
  //  get_broadcast_graph_ = DlsymFuncObj(GetBroadcastGraph, handle_);
  //  build_graph_ = DlsymFuncObj(BuildGraph, handle_);
  //  convert_all_node_ = DlsymFuncObj(ConvertAllNode, handle_);
  //  get_save_checkpoint_ = DlsymFuncObj(GetSaveCheckpointGraph, handle_);
  //  generate_checkpoint_graph_ = DlsymFuncObj(GenerateCheckpointGraph, handle_);
  //  init_param_ = DlsymFuncObj(InitParam, handle_);
  //  generate_broadcast_graph_ = DlsymFuncObj(GenerateBroadcastGraph, handle_);
  find_adapter_ = DlsymFuncObj(FindAdapter, handle_);
  get_ = DlsymFuncObj(getFunObj, handle_);
}
}  // namespace transform_adapter
}  // namespace mindspore
