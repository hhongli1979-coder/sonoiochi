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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_TRANSFORM_ADAPTER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_TRANSFORM_ADAPTER_H_
#include "utils/hash_map.h"
#include "ir/anf.h"
#include "ir/dtype.h"
#include "ir/tensor.h"
#include "utils/dlopen_macro.h"
#include "include/common/visible.h"
#include "include/backend/visible.h"
#include "ir/dtype/type_id.h"
#include "include/common/utils/config_manager.h"
#include "include/transform/graph_ir/convert.h"
#include "include/transform/graph_ir/df_graph_manager.h"
#include "include/transform/graph_ir/graph_runner.h"
#include "include/transform/graph_ir/graph_builder.h"
#include "include/transform/graph_ir/op_adapter_map.h"
#include "include/transform/graph_ir/util.h"
#include "include/transform/graph_ir/types.h"
#include "graph/tensor.h"
#include "external/ge/ge_api.h"
namespace mindspore {
namespace transform_adapter {
static constexpr const char *kBackendLibFileName = "libmindspore_backend.so";
// utils
ORIGIN_METHOD(GetDataTypeSize, size_t, const transform::MeDataType &);
ORIGIN_METHOD(ConvertDataType, ge::DataType, const transform::MeDataType &);
ORIGIN_METHOD(ConvertGeTensors, void, const std::vector<transform::GeTensorPtr> &, const std::vector<ShapeVector> &,
              std::vector<transform::MeTensorPtr> *);
ORIGIN_METHOD(ConvertGeTensor, void, const transform::GeTensorPtr &, const ShapeVector &, transform::MeTensorPtr *);
ORIGIN_METHOD(ConvertSingleGeTensor, void, const transform::GeTensorPtr &, transform::MeTensorPtr *);
ORIGIN_METHOD(ConvertInputTensors, void, const std::vector<transform::MeTensorPtr> &, const std::string &,
              std::vector<transform::GeTensorPtr> *);
ORIGIN_METHOD(ConvertGeTensorsNoDim, void, const std::vector<transform::GeTensorPtr> &,
              std::vector<transform::MeTensorPtr> *);

// df_graph_manger
ORIGIN_METHOD(ClearGraph, void);
ORIGIN_METHOD(EraseAnfGraph, void);
ORIGIN_METHOD(DeleteGeSession, void);
ORIGIN_METHOD(DeleteGraphRunner, void);
ORIGIN_METHOD(GetGeSession, void, std::shared_ptr<ge::Session> *);
ORIGIN_METHOD(GetGraphByName, void, const std::string &, transform::DfGraphWrapperPtr *);
ORIGIN_METHOD(GetGraphRunner, void, transform::GrapgRunnerPtr *);
ORIGIN_METHOD(GetAnfGraph, void, uint32_t, transform::AnfGraphPtr *);
ORIGIN_METHOD(SetAnfGraph, void, const std::string &, const transform::AnfGraphPtr &);
ORIGIN_METHOD(SetGraphRunner, void, const std::shared_ptr<transform::GraphRunner> &);
ORIGIN_METHOD(AddGraph, transform::Status, const std::string &, const transform::DfGraphPtr &,
              const transform::OptionMap &);
ORIGIN_METHOD(SetGeSession, void, const std::shared_ptr<ge::Session> &);

ORIGIN_METHOD(FindAdapter, void, const std::string &, transform::OpAdapterPtr *, bool train);

// graph_builder
ORIGIN_METHOD(BuildDatasetGraph, transform::Status, const DatasetGraphParam &, const std::string &);
// graph_runner
ORIGIN_METHOD(NewSession, void, const transform::SessionOptions &, std::shared_ptr<ge::Session> *);
ORIGIN_METHOD(GraphRunner, void, const transform::GraphRunnerOptions &, std::shared_ptr<transform::GraphRunner> *);

ORIGIN_METHOD(get, void, mindspore::HashMap<std::string, std::shared_ptr<transform::OpAdapterDesc>> *);
// convert
ORIGIN_METHOD(InitConvert, void *, const mindspore::transform::AnfGraphPtr &);
ORIGIN_METHOD(set_training, void, transform::DfGraphConvertor *, const bool &);
ORIGIN_METHOD(ConvertAllNode, void *, mindspore::transform::DfGraphConvertor *);
ORIGIN_METHOD(BuildGraph, void *, mindspore::transform::DfGraphConvertor *);
ORIGIN_METHOD(GenerateCheckpointGraph, void *, mindspore::transform::DfGraphConvertor *);
ORIGIN_METHOD(InitParam, void *, const transform::TensorOrderMap &, transform::DfGraphConvertor *);
ORIGIN_METHOD(GenerateBroadcastGraph, void *, const transform::TensorOrderMap &, transform::DfGraphConvertor *);

ORIGIN_METHOD(GetComputeGraph, void, mindspore::transform::DfGraphConvertor *, transform::DfGraphPtr *);
ORIGIN_METHOD(GetInitGraph, void, mindspore::transform::DfGraphConvertor *, transform::DfGraphPtr *);
ORIGIN_METHOD(GetBroadcastGraph, void, mindspore::transform::DfGraphConvertor *, transform::DfGraphPtr *);
ORIGIN_METHOD(GetSaveCheckpointGraph, void, mindspore::transform::DfGraphConvertor *, transform::DfGraphPtr *);
ORIGIN_METHOD(DrawComputeGraph, void, mindspore::transform::DfGraphConvertor *, const std::string &);
ORIGIN_METHOD(DrawInitGraph, void, mindspore::transform::DfGraphConvertor *, const std::string &);
ORIGIN_METHOD(DrawSaveCheckpointGraph, void, mindspore::transform::DfGraphConvertor *, const std::string &);
ORIGIN_METHOD(ErrCode, int, mindspore::transform::DfGraphConvertor *);

class BACKEND_EXPORT ConvertAdapter {
 public:
  explicit ConvertAdapter(const transform::AnfGraphPtr &anf_graph) : anf_graph_(anf_graph) {
    void *handle = dlopen(kBackendLibFileName, RTLD_NOW);
    if (handle == nullptr) {
      MS_LOG(EXCEPTION) << "load error";
    }
    handle_ = handle;
    Init(anf_graph_);
  }
  void set_training(bool is_training);

  ConvertAdapter &ConvertAllNode();
  ConvertAdapter &InitParam(const transform::TensorOrderMap &tensors);
  ConvertAdapter &BuildGraph();
  ConvertAdapter &GenerateBroadcastGraph(const transform::TensorOrderMap &tensors);
  ConvertAdapter &GenerateCheckpointGraph();

  transform::DfGraphPtr GetComputeGraph();
  transform::DfGraphPtr GetInitGraph();
  transform::DfGraphPtr GetSaveCheckpointGraph();
  transform::DfGraphPtr GetBroadcastGraph();

  void DrawComputeGraph(const std::string &name);
  void DrawInitGraph(const std::string &name);
  void DrawSaveCheckpointGraph(const std::string &name);
  int ErrCode();

 private:
  void Init(const transform::AnfGraphPtr &anf_graph);
  void *handle_ = nullptr;
  std::shared_ptr<transform::AnfGraph> anf_graph_{nullptr};
  transform::DfGraphConvertor *convert_handle_ = nullptr;
  InitConvertFunObj init_handle_ = nullptr;
  GetBroadcastGraphFunObj get_broadcast_graph_handle_ = nullptr;
  set_trainingFunObj set_train_handle_ = nullptr;
  ConvertAllNodeFunObj convert_all_node_handle_ = nullptr;
  BuildGraphFunObj build_graph_handle_ = nullptr;
  GenerateCheckpointGraphFunObj generate_checkpoint_handle_ = nullptr;
  GetComputeGraphFunObj get_compute_graph_handle_ = nullptr;
  GetInitGraphFunObj get_init_graph_handle_ = nullptr;
  GetSaveCheckpointGraphFunObj get_save_checkpoint_graph_handle_ = nullptr;
  InitParamFunObj init_param_handle_ = nullptr;
  GenerateBroadcastGraphFunObj generate_broadcast_graph_handle_ = nullptr;
  DrawComputeGraphFunObj draw_compute_graph_handle_ = nullptr;
  DrawInitGraphFunObj draw_init_graph_handle_ = nullptr;
  DrawSaveCheckpointGraphFunObj draw_save_checkpoint_graph_handle_ = nullptr;
  ErrCodeFunObj error_code_handle_ = nullptr;
};

class BACKEND_EXPORT TransFormAdapter {
 public:
  static TransFormAdapter &GetInstance();
  // utils
  size_t GetDataTypeSize(const transform::MeDataType &type);
  ge::DataType ConvertDataType(const transform::MeDataType &type);
  transform::MeTensorPtr ConvertGeTensor(const transform::GeTensorPtr &ge_tensors);
  transform::MeTensorPtr ConvertGeTensor(const transform::GeTensorPtr &ge_tensors, const ShapeVector &request_dims);
  std::vector<transform::MeTensorPtr> ConvertGeTensors(const std::vector<transform::GeTensorPtr> &ge_tensors,
                                                       const std::vector<ShapeVector> &request_dims);
  std::vector<transform::MeTensorPtr> ConvertGeTensors(const std::vector<transform::GeTensorPtr> &ge_tensors);

  std::vector<transform::GeTensorPtr> ConvertInputTensors(const std::vector<transform::MeTensorPtr> &me_tensors,
                                                          const std::string &format);

  // df_graph_manger
  void ClearGraph();
  void EraseAnfGraph();
  void DeleteGeSession();
  void DeleteGraphRunner();
  std::shared_ptr<ge::Session> GetGeSession();
  transform::DfGraphWrapperPtr GetGraphByName(const std::string &name);
  std::shared_ptr<transform::GraphRunner> GetGraphRunner();
  transform::AnfGraphPtr GetAnfGraph(uint32_t graph_id);
  void SetAnfGraph(const std::string &name, const transform::AnfGraphPtr &anf_graph_ptr);
  void SetGraphRunner(const std::shared_ptr<transform::GraphRunner> &graph_runner_ptr);
  transform::Status AddGraph(const std::string &name, const transform::DfGraphPtr &graph,
                             const transform::OptionMap &options = {});
  void SetGeSession(const std::shared_ptr<ge::Session> &sess_ptr);
  // graph_builder
  transform::Status BuildDatasetGraph(const DatasetGraphParam &param, const std::string &phase = "dataset");
  // graph_runner
  std::shared_ptr<ge::Session> NewSession(const transform::SessionOptions &sess_options);
  std::shared_ptr<transform::GraphRunner> GraphRunner(const transform::GraphRunnerOptions &options);
  //
  mindspore::HashMap<std::string, std::shared_ptr<transform::OpAdapterDesc>> get();
  transform::OpAdapterPtr FindAdapter(const std::string &op_name, bool train = false);

 private:
  TransFormAdapter() = default;
  ~TransFormAdapter() = default;
  void InitAllHandle();
  void InitPlugin();
  static bool init_;
  void *handle_ = nullptr;
  transform::DfGraphConvertorPtr convert_ = nullptr;
  // utils
  GetDataTypeSizeFunObj get_data_type_size_ = nullptr;
  ConvertDataTypeFunObj convert_data_type_ = nullptr;
  ConvertGeTensorsFunObj convert_ge_tensors_ = nullptr;
  ConvertGeTensorFunObj convert_ge_tensor_ = nullptr;
  ConvertGeTensorsNoDimFunObj convert_ge_tensors_no_dim_ = nullptr;
  ConvertSingleGeTensorFunObj convert_single_ge_tensor_ = nullptr;
  ConvertInputTensorsFunObj convert_input_tensors_ = nullptr;
  // df_graph_manger
  ClearGraphFunObj clear_graph_ = nullptr;
  EraseAnfGraphFunObj erase_anf_graph_ = nullptr;
  DeleteGeSessionFunObj delete_ge_session_ = nullptr;
  DeleteGraphRunnerFunObj delete_graph_runner_ = nullptr;
  GetGeSessionFunObj get_ge_session_ = nullptr;
  GetGraphByNameFunObj get_graph_by_name_ = nullptr;
  GetGraphRunnerFunObj get_graph_runner_ = nullptr;
  GetAnfGraphFunObj get_anf_graph_ = nullptr;
  SetAnfGraphFunObj set_anf_graph_ = nullptr;
  SetGraphRunnerFunObj set_graph_runner_ = nullptr;
  AddGraphFunObj add_graph_ = nullptr;
  SetGeSessionFunObj set_ge_session_ = nullptr;
  // graph_builder
  BuildDatasetGraphFunObj build_dataset_graph_ = nullptr;
  // graph_runner
  NewSessionFunObj new_session_ = nullptr;
  GraphRunnerFunObj graph_runner_ = nullptr;
  // convert
  FindAdapterFunObj find_adapter_ = nullptr;
  getFunObj get_ = nullptr;
};

}  // namespace transform_adapter
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_TRANSFORM_ADAPTER_H_
