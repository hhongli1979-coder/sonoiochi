/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "tools/mindir_exporter/mindir_serializer.h"
#include <sys/stat.h>
#include <dirent.h>
#include <fstream>
#include <set>
#include <algorithm>
#include "utils/crypto.h"
#include "mindspore/ccsrc/include/common/debug/dump_proto.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "src/common/file_utils.h"
#include "src/common/common.h"
#include "tools/converter/parser/parser_utils.h"
#include "tools/common/graph_util.h"
#include "mindspore/core/utils/file_utils.h"
#include "mindspore/core/ir/quantization_param.h"
#include "mindspore/lite/tools/converter/quantizer/quant_params.h"
#include "mindspore/lite/tools/converter/quantizer/quantize_util.h"

namespace mindspore::lite {
namespace {
// unit is byte. model size more than 1G need split.
constexpr size_t kEncMaxLen = 16;
}  // namespace

int MindIRSerializer::RemoveQuantParameterHolder(FuncGraphPtr func_graph) {
  std::set<FuncGraphPtr> all_func_graphs = {};
  GetAllFuncGraph(func_graph, &all_func_graphs);
  for (auto &graph : all_func_graphs) {
    auto node_list = TopoSort(graph->get_return());
    for (auto &node : node_list) {
      if (!utils::isa<CNodePtr>(node)) {
        continue;
      }
      auto cnode = node->cast<CNodePtr>();
      if (cnode->inputs().empty() || cnode->input(0) == nullptr) {
        MS_LOG(ERROR) << "the cnode is invalid.";
        return lite::RET_NULL_PTR;
      }
      if (utils::isa<CNodePtr>(cnode->input(0))) {
        MS_LOG(DEBUG) << "call cnode no need to convert primitive.";
        return lite::RET_NO_CHANGE;
      }
      auto value_node = cnode->input(0)->cast<ValueNodePtr>();
      if (value_node == nullptr || value_node->value() == nullptr) {
        MS_LOG(ERROR) << "value node is invalid.";
        return lite::RET_NULL_PTR;
      }
      auto primitive = value_node->value()->cast<PrimitivePtr>();
      if (primitive == nullptr) {
        if (utils::isa<FuncGraphPtr>(value_node->value())) {
          MS_LOG(DEBUG) << "is a funcgraph.";
          return lite::RET_NO_CHANGE;
        } else {
          MS_LOG(ERROR) << "the value is not primitive.";
          return lite::RET_ERROR;
        }
      }
      primitive->EraseAttr("quant_params");
    }
  }
  return RET_OK;
}

int MindIRSerializer::PreProcSaveTogether(const FuncGraphPtr &func_graph) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "func_graph is nullptr.";
    return RET_ERROR;
  }

  if (mindir_exporter_.UpdateParamCount(func_graph) != True) {
    MS_LOG(ERROR) << "Update parameter count failed.";
    return RET_ERROR;
  }

  auto ret = ConvertQuantHolderToQuantizationParam(func_graph);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "add quant parameter holder failed.";
    return ret;
  }

  ret = RemoveQuantParameterHolder(func_graph);
  if (ret != RET_OK && ret != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "remove quant parameter holder failed.";
    return ret;
  }

  // Parse func_graph as model proto
  std::string proto_string = GetBinaryProtoString(func_graph);
  if (proto_string.empty()) {
    MS_LOG(ERROR) << "parse proto string failed.";
    return RET_ERROR;
  }

  if (!model_proto_.ParseFromString(proto_string)) {
    MS_LOG(ERROR) << "parse model proto from string failed.";
    return RET_ERROR;
  }

  if (mindir_exporter_.ParamDict(func_graph) != True) {
    MS_LOG(ERROR) << "parse param form funcgraph failed.";
    return RET_ERROR;
  }

  ret = IfSaveTogether(&save_together_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "error occur when check condition of saving together.";
    return ret;
  }

  return RET_OK;
}

int MindIRSerializer::Save(const std::shared_ptr<ConverterPara> &param, const FuncGraphPtr &func_graph) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "func_graph is nullptr.";
    return RET_NULL_PTR;
  }
  if (param == nullptr) {
    MS_LOG(ERROR) << "param is nullptr.";
    return RET_NULL_PTR;
  }
  auto output_file = param->output_file;
  FileUtils::ParserPathAndModelName(output_file, &save_path_, &model_name_);
  save_model_path_ = mindir_exporter_.ParserPath(output_file);
  if (save_model_path_.empty()) {
    MS_LOG(ERROR) << "parse path failed.";
    return RET_ERROR;
  }

  // Serialize to protobuf using unique parameter name label.
  common::SetEnv("MS_DEV_TRACE_LABEL_WITH_UNIQUE_ID", "1", 0);

  // Do preprocess on func_graph and check conditions for saving together.
  auto ret = PreProcSaveTogether(func_graph);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "PreProcSaveTogether failed";
    return ret;
  }

  if (save_together_) {
    ret = SaveMindIRTogether(param);
  } else {
    ret = SplitSave(param);
  }
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "save mindir weight failed.";
    return ret;
  }
  return RET_OK;
}

int MindIRSerializer::ConvertInputQuantHolderToQuantizationParam(const CNodePtr &cnode,
                                                                 const QuantParamHolderPtr &quant_params_holder) {
  auto input_quant_params = quant_params_holder->get_input_quant_params();
  for (unsigned int index = 0; index < input_quant_params.size(); index++) {
    if (index + quant::kPrimOffset >= cnode->size()) {
      MS_LOG(DEBUG) << cnode->fullname_with_scope() << " quant_params index out of range, index: " << index
                    << " but cnode size: " << cnode->size();
      continue;
    }
    auto input = cnode->input(index + quant::kPrimOffset);
    if (input->isa<mindspore::Parameter>()) {
      auto ret = ConvertParameterNode(cnode, input->cast<ParameterPtr>(), index);
      if (ret == RET_NO_CHANGE) {
        continue;
      } else if (ret != RET_OK) {
        MS_LOG(ERROR) << input->fullname_with_scope() << " converter parameter node quant param failed.";
        return ret;
      }
    } else if (input->isa<mindspore::ValueNode>()) {
      auto ret = ConvertValueNode(cnode, input->cast<ValueNodePtr>(), index);
      if (ret == RET_NO_CHANGE) {
        continue;
      } else if (ret != RET_OK) {
        MS_LOG(ERROR) << input->fullname_with_scope() << " converter value node quant param failed.";
        return ret;
      }
    } else {
      MS_LOG(DEBUG) << input->fullname_with_scope() << " Not supported to convert quant param.";
    }
  }
  return RET_OK;
}

int MindIRSerializer::ConvertQuantHolderToQuantizationParam(const FuncGraphPtr &func_graph) {
  std::set<FuncGraphPtr> all_func_graphs = {};
  GetAllFuncGraph(func_graph, &all_func_graphs);
  for (auto &graph : all_func_graphs) {
    auto node_list = TopoSort(graph->get_return());
    for (auto &node : node_list) {
      if (!utils::isa<CNodePtr>(node)) {
        continue;
      }
      auto cnode = node->cast<CNodePtr>();
      if (cnode->inputs().empty() || cnode->input(0) == nullptr) {
        MS_LOG(ERROR) << "the cnode is invalid.";
        return lite::RET_NULL_PTR;
      }
      auto primitive = GetValueNode<std::shared_ptr<Primitive>>(cnode->input(0));
      if (primitive == nullptr) {
        MS_LOG(DEBUG) << cnode->fullname_with_scope() << " : primitive is nullptr";
        return RET_OK;
      }
      if (primitive->HasAttr(quant::kQuantType)) {
        MS_LOG(DEBUG) << cnode->fullname_with_scope() << " already set quant_param into tensor.";
        continue;
      }
      auto quant_params_holder = GetCNodeQuantHolder(primitive);
      if (quant_params_holder == nullptr) {
        MS_LOG(DEBUG) << cnode->fullname_with_scope() << " quant_params_holder not exist.";
        continue;
      }
      auto quant_type = MakeValue(static_cast<int>(quant_params_holder->quant_type()));
      MS_CHECK_TRUE_MSG(quant_type != nullptr, RET_ERROR, "quant_type is nullptr.");
      primitive->AddAttr(quant::kQuantType, quant_type);
      auto ret = ConvertInputQuantHolderToQuantizationParam(cnode, quant_params_holder);
      if (ret != RET_OK) {
        return ret;
      }
      auto output_quant_params = quant_params_holder->get_output_quant_params();
      std::vector<ValuePtr> quantization_param_list;
      for (unsigned int index = 0; index < output_quant_params.size(); index++) {
        if (quant_params_holder->CheckInit(index, false)) {
          auto quantization_ptr = ConvertQuantParamTToQuantizationParam(output_quant_params[index]);
          quantization_param_list.push_back(quantization_ptr);
        }
      }
      primitive->AddAttr(quant::kQuantParam, std::make_shared<ValueList>(quantization_param_list));
    }
  }
  return RET_OK;
}

int MindIRSerializer::ConvertParameterNode(const CNodePtr &cnode, const ParameterPtr &parameter_ptr, size_t index) {
  auto input = cnode->input(index + quant::kPrimOffset);
  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  CHECK_NULL_RETURN(primitive);
  auto quant_params_holder = GetCNodeQuantHolder(primitive);
  auto input_quant_params = quant_params_holder->get_input_quant_params();
  CHECK_NULL_RETURN(parameter_ptr);
  if (!parameter_ptr->has_default()) {
    MS_LOG(WARNING) << input->fullname_with_scope() << " is parameter but don't have default.";
    return RET_NO_CHANGE;
  }
  CHECK_NULL_RETURN(parameter_ptr->default_param());
  auto tensor = parameter_ptr->default_param()->cast<tensor::TensorPtr>();
  auto quant_cluster = quant_params_holder->GetQuantClusters(index);
  if (!quant_cluster.empty()) {
    QuantizationParam quantization(quant::kClusterQuant);
    quantization.AddAttr(quant::kClusterCentroidList, MakeValue(quant_cluster));
    tensor->set_quant_param(std::vector<std::shared_ptr<mindspore::QuantizationParam>>{
      std::make_shared<mindspore::QuantizationParam>(quantization)});
    return RET_NO_CHANGE;
  }
  if (quant_params_holder->CheckInit(index, true)) {
    auto quantization_ptr = ConvertQuantParamTToQuantizationParam(input_quant_params[index]);
    tensor->set_quant_param(std::vector<std::shared_ptr<mindspore::QuantizationParam>>{quantization_ptr});
  }
  return RET_OK;
}

int MindIRSerializer::ConvertValueNode(const CNodePtr &cnode, const ValueNodePtr &value_node_ptr, size_t index) {
  auto input = cnode->input(index + quant::kPrimOffset);
  auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
  CHECK_NULL_RETURN(primitive);
  auto quant_params_holder = GetCNodeQuantHolder(primitive);
  auto input_quant_params = quant_params_holder->get_input_quant_params();
  CHECK_NULL_RETURN(value_node_ptr);

  auto tensor = value_node_ptr->value()->cast<tensor::TensorPtr>();
  if (tensor == nullptr) {
    MS_LOG(WARNING) << input->fullname_with_scope() << " can't cast to tensor";
    return RET_NO_CHANGE;
  }
  auto quant_cluster = quant_params_holder->GetQuantClusters(index);
  if (!quant_cluster.empty()) {
    QuantizationParam quantization(quant::kClusterQuant);
    quantization.AddAttr(quant::kClusterCentroidList, MakeValue(quant_cluster));
    tensor->set_quant_param(std::vector<std::shared_ptr<mindspore::QuantizationParam>>{
      std::make_shared<mindspore::QuantizationParam>(quantization)});
    return RET_NO_CHANGE;
  }
  if (quant_params_holder->CheckInit(index, true)) {
    auto quantization_ptr = ConvertQuantParamTToQuantizationParam(input_quant_params[index]);
    tensor->set_quant_param(std::vector<std::shared_ptr<mindspore::QuantizationParam>>{quantization_ptr});
  }
  return RET_OK;
}

std::shared_ptr<mindspore::QuantizationParam> MindIRSerializer::ConvertQuantParamTToQuantizationParam(
  std::vector<schema::QuantParamT> quant_param) {
  QuantizationParam quantization(quant::kLinearQuant);
  std::vector<ValuePtr> scale_list;
  std::vector<ValuePtr> zeroPoint_list;
  std::vector<ValuePtr> min_list;
  std::vector<ValuePtr> max_list;
  std::vector<ValuePtr> varCorr_list;
  std::vector<ValuePtr> meanCorr_list;
  std::vector<ValuePtr> numBits_list;
  std::vector<ValuePtr> narrowRange_list;
  for (auto quant : quant_param) {
    scale_list.push_back(MakeValue(quant.scale));
    zeroPoint_list.push_back(MakeValue(quant.zeroPoint));
    min_list.push_back(MakeValue(quant.min));
    max_list.push_back(MakeValue(quant.max));
    varCorr_list.push_back(MakeValue(quant.varCorr));
    meanCorr_list.push_back(MakeValue(quant.meanCorr));
    numBits_list.push_back(MakeValue(quant.numBits));
    narrowRange_list.push_back(MakeValue(quant.narrowRange));
  }
  quantization.AddAttr(quant::kScaleList, std::make_shared<ValueList>(scale_list));
  quantization.AddAttr(quant::kZeroPointList, std::make_shared<ValueList>(zeroPoint_list));
  quantization.AddAttr(quant::kMinList, std::make_shared<ValueList>(min_list));
  quantization.AddAttr(quant::kMaxList, std::make_shared<ValueList>(max_list));
  quantization.AddAttr(quant::kVarCorrList, std::make_shared<ValueList>(varCorr_list));
  quantization.AddAttr(quant::kMeanCorrList, std::make_shared<ValueList>(meanCorr_list));
  quantization.AddAttr(quant::kNumBitList, std::make_shared<ValueList>(numBits_list));
  quantization.AddAttr(quant::kNarrowRangeList, std::make_shared<ValueList>(narrowRange_list));
  return std::make_shared<mindspore::QuantizationParam>(quantization);
}

int MindIRSerializer::SaveMindIRTogether(const std::shared_ptr<ConverterPara> &param) {
  for (auto &param_proto : *(model_proto_.mutable_graph()->mutable_parameter())) {
    std::string proto_name = param_proto.name();
    auto para = mindir_exporter_.GetFgParaAccordingToProtoName(proto_name);
    if (para == nullptr) {
      return RET_ERROR;
    }
    if (!para->has_default()) {
      continue;
    }
    auto data = para->default_param()->cast<tensor::TensorPtr>();
    param_proto.clear_raw_data();
    param_proto.set_raw_data(data->data_c(), static_cast<size_t>(data->data().nbytes()));
  }

  return SaveProtoToFile(&model_proto_, save_model_path_, param);
}

int MindIRSerializer::SplitSave(const std::shared_ptr<ConverterPara> &param) {
  MS_LOG(DEBUG) << "Parameters in the net capacity exceeds 1G, save MindIR model and parameters separately.";
  auto ret = mindir_exporter_.CreateParameterDir();
  if (ret != True) {
    MS_LOG(ERROR) << "create parameter dir failed.";
    return RET_ERROR;
  }

  int index = 0;
  std::string external_local = "data_" + std::to_string(index);
  auto external_local_path = mindir_exporter_.CreateExternalPath(external_local);
  if (fs_->FileExist(external_local_path)) {
    if (!fs_->DeleteFile(external_local_path)) {
      MS_LOG(ERROR) << "delete file failed.";
      return RET_ERROR;
    }
  }
  int64_t parameter_size = 0;
  int64_t offset = OFFSET;

  data_fs_ = OpenFile(external_local_path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (data_fs_ == nullptr) {
    MS_LOG(ERROR) << "Open " << external_local_path << " failed";
    return RET_ERROR;
  }
  ret = mindir_exporter_.ChangeParaDataFile(external_local);
  if (ret != True) {
    MS_LOG(ERROR) << "change parameter data file failed.";
    return RET_ERROR;
  }

  for (auto &param_proto : *(model_proto_.mutable_graph()->mutable_parameter())) {
    std::string proto_name = param_proto.name();
    auto para = mindir_exporter_.GetFgParaAccordingToProtoName(proto_name);
    if (para == nullptr) {
      return RET_ERROR;
    }
    if (!para->has_default()) {
      continue;
    }
    auto data = para->default_param()->cast<tensor::TensorPtr>();
    int64_t data_length = static_cast<int64_t>(data->data().nbytes());
    int64_t append_size = 0;
    if (data_length % OFFSET != 0) {
      append_size = OFFSET - (data_length % OFFSET);
    }
    parameter_size += ((append_size + data_length) / PARA_ROUND);
    if (parameter_size > static_cast<int64_t>(TOTAL_SAVE)) {
      index++;
      external_local = "data_" + std::to_string(index);
      data_fs_->close();
      delete data_fs_;
      ret = mindir_exporter_.ChangeParaDataFile(external_local);
      if (ret != True) {
        MS_LOG(ERROR) << "change parameter data file failed.";
        return RET_ERROR;
      }
      parameter_size = OFFSET / PARA_ROUND;
    }
    std::string external_local_data = model_name_ + "_variables/" + external_local;
    *(param_proto.mutable_external_data()->mutable_location()) = external_local_data;
    param_proto.mutable_external_data()->set_length(data_length);
    param_proto.mutable_external_data()->set_offset(offset);
    data_fs_->write(static_cast<const char *>(data->data_c()), data_length);
    auto append_data = new char[append_size];
    if (append_data == nullptr) {
      return RET_NULL_PTR;
    }
    data_fs_->write(append_data, append_size);
    offset += (data_length + append_size);
    delete[] append_data;
  }
  std::string split_model_file_name = "";
#ifdef _WIN32
  split_model_file_name = save_path_ + "\\" + model_name_ + "_graph.mindir";
#else
  split_model_file_name = save_path_ + "/" + model_name_ + "_graph.mindir";
#endif
  return SaveProtoToFile(&model_proto_, split_model_file_name, param);
}

int MindIRSerializer::IfSaveTogether(bool *save_together) {
  size_t data_total = model_proto_.ByteSizeLong();
  for (auto &param_proto : model_proto_.graph().parameter()) {
    std::string proto_name = param_proto.name();
    auto para = mindir_exporter_.GetFgParaAccordingToProtoName(proto_name);
    if (para == nullptr) {
      return RET_ERROR;
    }
    if (!para->has_default()) {
      continue;
    }
    auto tensor = std::dynamic_pointer_cast<tensor::Tensor>(para->default_param());
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "param node default_param is not tensor.";
      return RET_ERROR;
    }
    data_total += tensor->Size();
  }
  if (data_total > TOTAL_SAVE) {
    *save_together = false;
  } else {
    *save_together = true;
  }
  return RET_OK;
}

int MindIRSerializer::SaveProtoToFile(mind_ir::ModelProto *model_proto, const std::string &output_file,
                                      const std::shared_ptr<ConverterPara> &param) {
  if (!is_export_model_) {
    MS_LOG(INFO) << "No need to save proto to file";
    return RET_OK;
  }
  auto realpath = Common::CreatePrefixPath(output_file, true);
  if (!realpath.has_value()) {
    MS_LOG(ERROR) << "Get real path of file " << output_file << " failed.";
    return RET_ERROR;
  }

  ChangeFileMode(realpath.value(), S_IWUSR);
  std::ofstream fout(realpath.value());
  if (!fout.is_open()) {
    MS_LOG(ERROR) << "Open the file '" << realpath.value() << "' failed!" << ErrnoToString(errno);
    return RET_ERROR;
  }
  unsigned char enc_key[kEncMaxLen] = {0};
  size_t key_len = 0;
  auto ret = InitEncryptKey(param, enc_key, &key_len);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init encrypt key failed";
    fout.close();
    return ret;
  }
  if (key_len > 0) {
    void *buffer = nullptr;
    size_t size = 0;
    ret = GetBuffAndSize(&buffer, &size);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Get buffer and size failed";
      fout.close();
      return ret;
    }
    size_t encrypt_len = 0;
    auto encrypt_content =
      Encrypt(&encrypt_len, reinterpret_cast<Byte *>(buffer), size, enc_key, key_len, param->encrypt_mode);
    if (encrypt_content == nullptr || encrypt_len == 0) {
      MS_LOG(ERROR) << "Encrypt failed.";
      free(buffer);
      fout.close();
      return RET_ERROR;
    }
    fout.write(reinterpret_cast<const char *>(encrypt_content.get()), encrypt_len);
    if (fout.bad()) {
      MS_LOG(ERROR) << "Write model file failed: " << save_model_path_;
      free(buffer);
      fout.close();
      return RET_ERROR;
    }
    free(buffer);
  } else {
    if (!model_proto->SerializeToOstream(&fout)) {
      MS_LOG(ERROR) << "Failed to write the mindir proto to file " << realpath.value();
      fout.close();
      return RET_ERROR;
    }
  }

  fout.close();
  ChangeFileMode(realpath.value(), S_IRUSR);
  return RET_OK;
}

int MindIRSerializer::GetBuffAndSize(void **buff, size_t *size) {
  if (buff == nullptr || size == nullptr) {
    MS_LOG(ERROR) << "param is nullptr";
    return RET_ERROR;
  }
  *size = model_proto_.ByteSize();
  *buff = malloc(*size);
  if (*buff == nullptr) {
    MS_LOG(ERROR) << "Malloc fail";
    return RET_ERROR;
  }
  model_proto_.SerializeToArray(*buff, *size);
  return RET_OK;
}

int MindIRSerialize(const std::shared_ptr<ConverterPara> &param, const FuncGraphPtr &func_graph, bool need_buff,
                    void **buff, size_t *size) {
  mindspore::lite::MindIRSerializer serializer;
  auto ret = serializer.Save(param, func_graph);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "MindIR serialize fail";
    return ret;
  }
  if (need_buff) {
    return serializer.GetBuffAndSize(buff, size);
  }
  return RET_OK;
}
}  // namespace mindspore::lite
