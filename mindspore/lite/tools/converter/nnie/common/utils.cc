/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "common/utils.h"
#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#else
#include <direct.h>
#include <io.h>
#endif
#include <dirent.h>
#include <sys/stat.h>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <map>
#include <string>
#include <utility>
#include <climits>
#include "ops/custom.h"
#include "base/base_ref.h"
#include "include/errorcode.h"
#include "abstract/dshape.h"
#include "abstract/abstract_value.h"
#include "abstract/utils.h"
#include "base/core_ops.h"
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "google/protobuf/text_format.h"
#include "google/protobuf/io/coded_stream.h"
#include "ops/transpose.h"

#ifdef _WIN32
#define ACCESS(file_path, access_mode) _access(file_path, access_mode)
#else
#define ACCESS(file_path, accessMode) access(file_path, accessMode)
#endif

namespace nnie {
namespace {
constexpr size_t kMaxLineCount = 9999;
constexpr size_t kTupleGetItemInputSize = 3;
constexpr size_t kInputNodeOutputIndexInTupleGetItem = 2;
using PrimitiveCPtr = std::shared_ptr<mindspore::ops::PrimitiveC>;
}  // namespace
std::vector<std::string> GetStrFromWkConfigFile(const std::string &file, const std::string &key) {
  std::vector<std::string> res;
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return res;
  }

  std::string real_path = RealPath(file.c_str());
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return res;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return res;
  }
  size_t line_count = 0;
  std::string wk_file;
  while (!ifs.eof()) {
    if (line_count++ > kMaxLineCount) {
      MS_LOG(WARNING) << "the line count is exceeds the maximum range 9999.";
      return res;
    }
    std::string::size_type pos;
    getline(ifs, wk_file);
    pos = wk_file.find('\r');
    if (pos != std::string::npos) {
      wk_file.replace(pos, 1, "");
    }
    pos = wk_file.find("[" + key + "]");
    if (pos != std::string::npos) {
      if (key == "instruction_name") {
        res.push_back(wk_file.substr(pos + key.size() + 3) + ".wk");
        continue;
      } else if (key == "image_type" || key == "image_list" || key == "RGB_order" || key == "roi_coordinate_file") {
        res.push_back(wk_file.substr(pos + key.size() + 3));
        continue;
      }
    }
  }
  return res;
}

std::vector<std::map<std::string, std::string>> GetImageListFromWKConfigFile(const std::string &file) {
  std::vector<std::map<std::string, std::string>> res;
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return res;
  }

  std::string real_path = RealPath(file.c_str());
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return res;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return res;
  }
  std::vector<std::string> patterns = {"[image_type]", "[image_list]", "[mean_file]", "[norm_type]", "[data_scale]"};
  std::string attr_val;
  std::map<std::string, std::string> one_node;
  while (!ifs.eof()) {
    std::string::size_type pos;
    getline(ifs, attr_val);
    pos = attr_val.find('\r');
    if (pos != std::string::npos) {
      attr_val.replace(pos, 1, "");
    }
    for (auto const &pat : patterns) {
      pos = attr_val.find(pat);
      if (pos != std::string::npos) {
        if (one_node.find(pat) != one_node.end()) {
          res.push_back(one_node);
          one_node = std::map<std::string, std::string>();
        }
        one_node.insert(std::pair<std::string, std::string>(pat, attr_val.substr(pos + pat.size() + 1)));
        break;
      }
    }
  }
  if (!one_node.empty()) {
    res.push_back(one_node);
  }
  return res;
}

std::string GetAbsolutePathFromReferPath(const std::string &relative_path, const std::string &refer) {
  if (relative_path[0] == '/') {
    return relative_path;
  } else {
    return refer + "/" + relative_path;
  }
}
std::shared_ptr<std::vector<char>> ReadWkFile(const std::string &file) {
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return nullptr;
  }
  std::string real_path = RealPath(file.c_str());
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return nullptr;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return nullptr;
  }
  ifs.seekg(0, std::ios::end);
  size_t size = ifs.tellg();
  std::shared_ptr<std::vector<char>> buf(new (std::nothrow) std::vector<char>(size));
  if (buf == nullptr) {
    MS_LOG(ERROR) << "malloc buf failed, file: " << real_path;
    ifs.close();
    return nullptr;
  }
  ifs.seekg(0, std::ios::beg);
  ifs.read(buf->data(), size);
  ifs.close();

  return buf;
}

STATUS DeleteWkFile(const std::string &file) {
  if (file.empty()) {
    MS_LOG(ERROR) << "wk file path is empty.";
    return RET_ERROR;
  }
  std::string real_path = RealPath(file.c_str());
  if (ACCESS(real_path.c_str(), F_OK) != 0) {
    MS_LOG(ERROR) << "wk file is not existed.";
    return RET_ERROR;
  } else {
    if (remove(real_path.c_str()) != RET_OK) {
      MS_LOG(ERROR) << "delete wk file failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS GetPrimitiveType(const mindspore::AnfNodePtr &node, std::string *name) {
  if (node->isa<mindspore::CNode>()) {
    auto cnode = node->cast<mindspore::CNodePtr>();
    auto primitive = mindspore::GetValueNode<mindspore::PrimitivePtr>(cnode->input(0));
    if (primitive == nullptr) {
      MS_LOG(ERROR) << "primitive is nullptr. " << cnode->fullname_with_scope();
      return RET_ERROR;
    }
    if (nnie::CheckPrimitiveType(node, mindspore::prim::kPrimCustom)) {
      auto custom_prim = mindspore::utils::cast<std::shared_ptr<mindspore::ops::Custom>>(primitive);
      MS_ASSERT(custom_prim != nullptr);
      *name = custom_prim->get_type();
      return RET_OK;
    } else {
      auto fn_value = mindspore::GetValueNode<mindspore::PrimitivePtr>(cnode->input(0));
      *name = fn_value->name();
      return RET_OK;
    }
  } else if (node->isa<mindspore::ValueNode>()) {
    auto fn_value = mindspore::GetValueNode<mindspore::PrimitivePtr>(node);
    *name = fn_value->name();
    return RET_OK;
  }
  MS_LOG(ERROR) << "There is no name for this node";
  return RET_ERROR;
}

STATUS GetShapeVectorFromParameter(const mindspore::AnfNodePtr &weight, ShapeVector *shape_vector) {
  if (!mindspore::utils::isa<mindspore::ParameterPtr>(weight)) {
    MS_LOG(ERROR) << "weight should be parameter node. ";
    return RET_ERROR;
  }
  auto param_node = weight->cast<mindspore::ParameterPtr>();
  auto abstract_base = param_node->abstract();
  if (abstract_base == nullptr) {
    MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << param_node->name();
    return mindspore::lite::RET_PARAM_INVALID;
  }
  if (!mindspore::utils::isa<mindspore::abstract::AbstractTensorPtr>(abstract_base)) {
    MS_LOG(ERROR) << "Abstract of parameter should be anstract tensor, " << param_node->name();
    return mindspore::lite::RET_INPUT_TENSOR_ERROR;
  }
  auto abstract_tensor = mindspore::utils::cast<mindspore::abstract::AbstractTensorPtr>(abstract_base);
  if (!mindspore::utils::isa<mindspore::abstract::ShapePtr>(abstract_tensor->BuildShape())) {
    MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << param_node->name();
    return mindspore::lite::RET_PARAM_INVALID;
  }
  *shape_vector = mindspore::utils::cast<mindspore::abstract::ShapePtr>(abstract_tensor->BuildShape())->shape();
  return RET_OK;
}
std::vector<int> CastToInt(const mindspore::ValuePtr &value) {
  if (value == nullptr) {
    MS_LOG(WARNING) << "valueptr is nullptr.";
    return {};
  }
  std::vector<int> cur_value = {};
  if (mindspore::utils::isa<mindspore::ValueSequeuePtr>(value)) {
    if (!value->cast<mindspore::ValueSequeuePtr>()->value().empty()) {
      if (value->cast<mindspore::ValueSequeuePtr>()->value().front()->type()->number_type() ==
          mindspore::kNumberTypeInt64) {
        auto origin_value = mindspore::GetValue<std::vector<int64_t>>(value);
        for (size_t index = 0; index < origin_value.size(); ++index) {
          cur_value.push_back(static_cast<int>(origin_value[index]));
        }
      } else {
        cur_value = mindspore::GetValue<std::vector<int>>(value);
      }
    }
  } else {
    if (value->type()->number_type() == mindspore::kNumberTypeInt64) {
      cur_value.push_back(static_cast<int>(mindspore::GetValue<int64_t>(value)));
    } else {
      cur_value.push_back(mindspore::GetValue<int>(value));
    }
  }
  return cur_value;
}
size_t GetTupleGetItemOutIndex(const mindspore::CNodePtr &tuple_get_item) {
  MS_ASSERT(tuple_get_item != nullptr);
  if (tuple_get_item->size() != kTupleGetItemInputSize) {
    MS_LOG(ERROR) << "The node tuple_get_item must have 2 inputs!";
    return -1;
  }
  auto output_index_value_node = tuple_get_item->input(kInputNodeOutputIndexInTupleGetItem);
  MS_ASSERT(output_index_value_node != nullptr);
  auto value_node = output_index_value_node->cast<mindspore::ValueNodePtr>();
  MS_ASSERT(value_node != nullptr);
  return IntToSize(CastToInt(value_node->value()).front());
}
STATUS GetShapeVectorFromCNode(const mindspore::CNodePtr &cnode, std::vector<int64_t> *shape_vector) {
  mindspore::AbstractBasePtr cnode_abstract;
  if (CheckPrimitiveType(cnode, mindspore::prim::kPrimTupleGetItem)) {
    auto tuple_inputs = cnode->inputs();
    MS_ASSERT(tuple_inputs.size() == kTupleGetItemInputSize);
    auto get_item_input_cnode = tuple_inputs.at(1);
    MS_ASSERT(get_item_input_cnode != nullptr);
    auto idx = GetTupleGetItemOutIndex(cnode);
    if (!mindspore::utils::isa<mindspore::abstract::AbstractTuplePtr>(get_item_input_cnode->abstract())) {
      MS_LOG(ERROR) << "TupleGetItem's abstract is not AbstractTuple";
      return RET_ERROR;
    }
    auto abstract_tuple =
      mindspore::utils::cast<mindspore::abstract::AbstractTuplePtr>(get_item_input_cnode->abstract());
    auto abstract_list = abstract_tuple->elements();
    if (abstract_list.size() <= idx) {
      MS_LOG(ERROR) << "AbstractTuple's size is smaller than expect";
      return RET_ERROR;
    }
    cnode_abstract = abstract_list[idx];
  } else {
    cnode_abstract = cnode->abstract();
  }
  if (cnode_abstract == nullptr) {
    MS_LOG(ERROR) << "Abstract cnode is nullptr. " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  if (!mindspore::utils::isa<mindspore::abstract::AbstractTensorPtr>(cnode_abstract)) {
    MS_LOG(ERROR) << "abstract is not abstract tensor. " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  auto cnode_abstract_tensor = cnode_abstract->cast<mindspore::abstract::AbstractTensorPtr>();
  if (!mindspore::utils::isa<mindspore::abstract::ShapePtr>(cnode_abstract_tensor->BuildShape())) {
    MS_LOG(ERROR) << "shape of abstract tensor should be ShapePtr. " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  auto shape_ptr = mindspore::utils::cast<mindspore::abstract::ShapePtr>(cnode_abstract_tensor->BuildShape());

  if (shape_ptr->shape().empty()) {
    MS_LOG(ERROR) << "Shape is empty " << cnode->fullname_with_scope();
    return mindspore::lite::RET_PARAM_INVALID;
  }

  *shape_vector = shape_ptr->shape();
  return RET_OK;
}

std::vector<std::vector<int64_t>> DecodeShapeFromString(const std::string &encode_str) {
  std::vector<std::vector<int64_t>> shape_vectors;
  std::vector<int64_t> shape_vector;
  std::string::size_type last_pos = 0;
  auto cur_pos = encode_str.find(',');
  size_t dim_size = 0;
  while (cur_pos != std::string::npos) {
    int num = std::stoi(encode_str.substr(last_pos, cur_pos - last_pos));
    if (dim_size == 0) {
      dim_size = num;
    } else {
      shape_vector.push_back(num);
    }
    if (shape_vector.size() == dim_size) {
      dim_size = 0;
      shape_vectors.push_back(shape_vector);
    }
    cur_pos++;
    last_pos = cur_pos;
    cur_pos = encode_str.find(',', cur_pos);
  }
  return shape_vectors;
}

std::string RealPath(const char *path) {
  if (path == nullptr) {
    MS_LOG(ERROR) << "path is nullptr";
    return "";
  }
  if ((strlen(path)) >= PATH_MAX) {
    MS_LOG(ERROR) << "path is too long";
    return "";
  }
  auto resolved_path = std::make_unique<char[]>(PATH_MAX);
  if (resolved_path == nullptr) {
    MS_LOG(ERROR) << "new resolved_path failed";
    return "";
  }
#ifdef _WIN32
  char *real_path = _fullpath(resolved_path.get(), path, 1024);
#else
  char *real_path = realpath(path, resolved_path.get());
#endif
  if (real_path == nullptr || strlen(real_path) == 0) {
    MS_LOG(ERROR) << "file path is not valid : " << path;
    return "";
  }
  std::string res = resolved_path.get();
  return res;
}

STATUS ValidateFileStr(const std::string &modelFile, const std::string &fileType) {
  if (modelFile.size() > fileType.size() && modelFile.substr(modelFile.size() - fileType.size()) == fileType) {
    return RET_OK;
  } else {
    return RET_ERROR;
  }
}

bool ReadProtoFromCodedInputStream(google::protobuf::io::CodedInputStream *coded_stream,
                                   google::protobuf::Message *proto) {
  if (proto == nullptr) {
    MS_LOG(ERROR) << "incorrect parameter. nullptr == proto";
    return false;
  }
  coded_stream->SetTotalBytesLimit(INT_MAX, 536870912 * 2);
  return proto->ParseFromCodedStream(coded_stream);
}

bool CheckInputs(const mindspore::CNodePtr &cnode) {
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "cnode is nullptr.";
    return false;
  }
  if (std::any_of(cnode->inputs().begin(), cnode->inputs().end(),
                  [](const mindspore::AnfNodePtr &anf_node) { return anf_node == nullptr; })) {
    MS_LOG(ERROR) << "input is nullptr.";
    return false;
  }
  return true;
}

STATUS ReadProtoFromText(const char *file, google::protobuf::Message *message) {
  if (file == nullptr || message == nullptr) {
    return RET_ERROR;
  }

  std::string realPath = RealPath(file);
  if (realPath.empty()) {
    MS_LOG(ERROR) << "Proto file path " << file << " is  not valid";
    return RET_ERROR;
  }

  std::ifstream fs(realPath.c_str(), std::ifstream::in);

  if (!fs.is_open()) {
    MS_LOG(ERROR) << "Open proto file " << file << " failed.";
    return RET_ERROR;
  }

  google::protobuf::io::IstreamInputStream input(&fs);
  bool status = google::protobuf::TextFormat::Parse(&input, message);
  if (!status) {
    MS_LOG(ERROR) << "call [google::protobuf::TextFormat::Parse] func status fail, please check your text file.";
    fs.close();
    return RET_ERROR;
  }

  fs.close();
  return RET_OK;
}

STATUS ReadProtoFromBinaryFile(const char *file, google::protobuf::Message *message) {
  if (file == nullptr || message == nullptr) {
    return RET_ERROR;
  }

  std::string realPath = RealPath(file);
  if (realPath.empty()) {
    MS_LOG(ERROR) << "Binary proto file path " << file << " is not valid";
    return RET_ERROR;
  }

  std::ifstream fs(realPath, std::ifstream::in | std::ifstream::binary);
  if (!fs.is_open()) {
    MS_LOG(ERROR) << "Open binary proto file " << file << " failed.";
    return RET_ERROR;
  }

  google::protobuf::io::IstreamInputStream istream(&fs);
  google::protobuf::io::CodedInputStream coded_stream(&istream);

  bool success = ReadProtoFromCodedInputStream(&coded_stream, message);
  fs.close();

  if (!success) {
    MS_LOG(DEBUG) << "Parse " << file << " failed.";
    return RET_ERROR;
  }

  return RET_OK;
}

bool CheckPrimitiveType(const mindspore::AnfNodePtr &node, const mindspore::PrimitivePtr &primitive_type) {
  if (node == nullptr) {
    return false;
  }
  if (node->isa<mindspore::CNode>()) {
    auto cnode = node->cast<mindspore::CNodePtr>();
    return IsPrimitive(cnode->input(0), primitive_type);
  } else if (node->isa<mindspore::ValueNode>()) {
    return IsPrimitive(node, primitive_type);
  }
  return false;
}

mindspore::tensor::TensorPtr CreateTensorInfo(const void *data, size_t data_size, const std::vector<int64_t> &shape,
                                              mindspore::TypeId data_type) {
  mindspore::tensor::TensorPtr tensor_info = nullptr;
  if (shape.empty() && data_size == mindspore::abstract::TypeIdSize(data_type)) {
    ShapeVector scalar_shape = {1};
    tensor_info = std::make_shared<mindspore::tensor::Tensor>(data_type, scalar_shape);
    tensor_info->set_shape({});
  } else {
    tensor_info = std::make_shared<mindspore::tensor::Tensor>(data_type, shape);
  }
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "new tensor init failed";
    return nullptr;
  }
  if (data_size == 0) {
    return tensor_info;
  }
  if (data == nullptr) {
    MS_LOG(ERROR) << "input tensor data is nullptr";
    return nullptr;
  }
  auto ret = memcpy_s(tensor_info->data_c(), tensor_info->data().nbytes(), data, data_size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "memcpy_s error : " << ret;
    return nullptr;
  }
  return tensor_info;
}

mindspore::AbstractBasePtr CreateTensorAbstract(const std::vector<int64_t> &shape, mindspore::TypeId data_type) {
  auto tensor_info = nnie::CreateTensorInfo(nullptr, 0, shape, data_type);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Create tensor info failed";
    return nullptr;
  }
  auto abstract = tensor_info->ToAbstract();
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "Create tensor abstarct failed";
    return nullptr;
  }
  return abstract;
}

int InitParameterFromTensorInfo(const mindspore::ParameterPtr &param_node,
                                const mindspore::tensor::TensorPtr &tensor_info) {
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "tensor info is nullptr.";
    return RET_ERROR;
  }
  auto abstract_tensor = tensor_info->ToAbstract();
  if (abstract_tensor == nullptr) {
    MS_LOG(ERROR) << "Create abstract tensor failed.";
    return RET_ERROR;
  }
  param_node->set_abstract(abstract_tensor);
  param_node->set_default_param(tensor_info);
  return RET_OK;
}

mindspore::abstract::AbstractBasePtr GetCNodeInputAbstract(const mindspore::CNodePtr &cnode, size_t index) {
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "CNodePtr is nullptr";
    return nullptr;
  }
  auto inputs = cnode->inputs();
  if (!(0 < index && index < inputs.size())) {
    return nullptr;
  }
  auto input = inputs[index];
  if (input == nullptr) {
    MS_LOG(ERROR) << "CNode input is nullptr";
    return nullptr;
  }

  mindspore::abstract::AbstractBasePtr abstract = nullptr;
  if (mindspore::utils::isa<mindspore::ParameterPtr>(input)) {
    auto parameter = input->cast<mindspore::ParameterPtr>();
    abstract = parameter->abstract();
  } else if (mindspore::utils::isa<mindspore::CNodePtr>(input)) {
    auto input_cnode = input->cast<mindspore::CNodePtr>();
    if (CheckPrimitiveType(input_cnode, mindspore::prim::kPrimTupleGetItem)) {
      auto tuple_inputs = input_cnode->inputs();
      MS_ASSERT(tuple_inputs.size() == kTupleGetItemInputSize);
      auto get_item_input_cnode = tuple_inputs.at(1);
      MS_ASSERT(get_item_input_cnode != nullptr);
      auto idx = GetTupleGetItemOutIndex(input_cnode);
      if (!mindspore::utils::isa<mindspore::abstract::AbstractTuplePtr>(get_item_input_cnode->abstract())) {
        MS_LOG(ERROR) << "TupleGetItem's abstract is not AbstractTuple";
        return nullptr;
      }
      auto abstract_tuple =
        mindspore::utils::cast<mindspore::abstract::AbstractTuplePtr>(get_item_input_cnode->abstract());
      auto abstract_list = abstract_tuple->elements();
      if (abstract_list.size() <= idx) {
        MS_LOG(ERROR) << "AbstractTuple's size is smaller than expect";
        return nullptr;
      }
      abstract = abstract_list[idx];
    } else {
      abstract = input_cnode->abstract();
    }
  } else {
    MS_LOG(ERROR) << "unsupported input node type";
    return nullptr;
  }
  return abstract;
}

STATUS GetTransposePerm(const mindspore::CNodePtr &cnode, std::vector<int> *perm) {
  MS_ASSERT(cnode != nullptr && perm != nullptr);
  if (cnode->size() != 3) {
    MS_LOG(ERROR) << "transpose op input size must be three.";
    return RET_ERROR;
  }
  if (!mindspore::utils::isa<mindspore::ParameterPtr>(cnode->input(2))) {
    MS_LOG(ERROR) << "transpose second input is not parameter node.";
    return RET_ERROR;
  }
  auto param_node = cnode->input(2)->cast<mindspore::ParameterPtr>();
  if (!param_node->has_default()) {
    return RET_OK;
  }
  auto default_param = param_node->default_param();
  MS_ASSERT(default_param != nullptr);
  auto tensor_info = default_param->cast<mindspore::tensor::TensorPtr>();
  if (tensor_info == nullptr) {
    return RET_OK;
  }
  auto data_type = tensor_info->data_type_c();
  auto shape = tensor_info->shape_c();
  if (shape.empty()) {
    return RET_OK;
  }
  if (data_type == mindspore::kNumberTypeInt32 || data_type == mindspore::kNumberTypeInt) {
    perm->resize(shape[0]);
    if (EOK != memcpy_s(perm->data(), tensor_info->Size(), tensor_info->data_c(), tensor_info->Size())) {
      MS_LOG(ERROR) << "memcpy data failed";
      return RET_ERROR;
    }
    return RET_OK;
  } else if (data_type == mindspore::kNumberTypeInt64) {
    auto data_int64 = static_cast<int64_t *>(tensor_info->data_c());
    for (int i = 0; i < shape[0]; ++i) {
      perm->push_back(data_int64[i]);
    }
    return RET_OK;
  }
  MS_LOG(ERROR) << "data type is error.";
  return RET_ERROR;
}

mindspore::ParameterPtr BuildIntValueParameterNode(const mindspore::api::FuncGraphPtr &func_graph, const int32_t &data,
                                                   const std::string &node_name) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(data.size() != 0);
  auto param_node = func_graph->add_parameter();
  param_node->set_name(node_name);

  auto tensor_info = CreateTensorInfo(&data, sizeof(int32_t), {1}, mindspore::kNumberTypeInt32);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Create tensor info failed";
    return nullptr;
  }

  auto status = InitParameterFromTensorInfo(param_node, tensor_info);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "init parameter from tensor info failed";
    return nullptr;
  }
  return param_node;
}

mindspore::ParameterPtr BuildIntVecParameterNode(const mindspore::api::FuncGraphPtr &func_graph,
                                                 const std::vector<int32_t> &data, const std::string &node_name) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(data.size() != 0);
  auto param_node = func_graph->add_parameter();
  param_node->set_name(node_name);

  std::vector<int64_t> shape_vector{static_cast<int64_t>(data.size())};
  auto tensor_info =
    CreateTensorInfo(data.data(), data.size() * sizeof(int32_t), shape_vector, mindspore::kNumberTypeInt32);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Create tensor info failed";
    return nullptr;
  }

  auto status = InitParameterFromTensorInfo(param_node, tensor_info);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "init parameter from tensor info failed";
    return nullptr;
  }

  return param_node;
}

mindspore::ParameterPtr BuildIntVec2DParameterNode(const mindspore::api::FuncGraphPtr &func_graph,
                                                   const std::vector<std::vector<int32_t>> &data,
                                                   const std::string &node_name) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(data.size() != 0);
  auto param_node = func_graph->add_parameter();
  param_node->set_name(node_name);

  std::vector<int64_t> shape_vector;
  shape_vector.push_back(data.size());
  shape_vector.push_back(2);

  std::vector<int32_t> data_1d;
  for (auto pair : data) {
    data_1d.insert(data_1d.end(), pair.begin(), pair.end());
  }

  auto size = data_1d.size() * sizeof(int32_t);
  auto tensor_info = CreateTensorInfo(data_1d.data(), size, shape_vector, mindspore::kNumberTypeInt32);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Create tensor info failed";
    return nullptr;
  }
  auto status = InitParameterFromTensorInfo(param_node, tensor_info);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "init parameter from tensor info failed";
    return nullptr;
  }
  return param_node;
}

mindspore::ParameterPtr BuildFloatValueParameterNode(const mindspore::api::FuncGraphPtr &func_graph, const float &data,
                                                     const std::string &node_name) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(data.size() != 0);
  auto param_node = func_graph->add_parameter();
  param_node->set_name(node_name);

  auto tensor_info = CreateTensorInfo(&data, sizeof(float), {1}, mindspore::kNumberTypeFloat32);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Create tensor info failed";
    return nullptr;
  }
  auto status = InitParameterFromTensorInfo(param_node, tensor_info);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "init parameter from tensor info failed";
    return nullptr;
  }
  return param_node;
}

mindspore::CNodePtr GenTransposeNode(const mindspore::api::FuncGraphPtr &func_graph,
                                     const mindspore::AnfNodePtr &input_node, const std::vector<int> &perm,
                                     const std::string &cnode_name) {
  MS_ASSERT(func_graph != nullptr && input_node != nullptr);
  auto perm_node = BuildIntVecParameterNode(func_graph, perm, cnode_name + "_perm");
  MS_ASSERT(perm_node != nullptr);
  auto trans_prim = std::make_shared<mindspore::ops::Transpose>();
  MS_ASSERT(trans_prim != nullptr);
  auto cnode = func_graph->NewCNode(trans_prim, {input_node, perm_node});
  MS_ASSERT(cnode != nullptr);
  cnode->set_fullname_with_scope(cnode_name);
  return cnode;
}

mindspore::tensor::TensorPtr GetTensorInfo(const mindspore::AnfNodePtr &node) {
  MS_ASSERT(node != nullptr);
  if (!mindspore::utils::isa<mindspore::ParameterPtr>(node)) {
    if (mindspore::utils::isa<mindspore::ValueNodePtr>(node)) {
      auto valueNode = node->cast<mindspore::ValueNodePtr>();
      auto value = std::dynamic_pointer_cast<mindspore::tensor::Tensor>(valueNode->value());
      if (value != nullptr) {
        return value;
      }
    }
    MS_LOG(DEBUG) << "get lite param value node neither parameternode or valuenode";
    return nullptr;
  }
  auto param = node->cast<mindspore::ParameterPtr>();
  MS_ASSERT(param != nullptr);
  if (!param->has_default()) {
    return nullptr;
  }
  auto tensor_info = std::dynamic_pointer_cast<mindspore::tensor::Tensor>(param->default_param());
  return tensor_info;
}

std::string GetNameByAttr(const mindspore::CNodePtr &cnode, const std::string &attr_name) {
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "cnode is nullptr.";
    return "";
  }
  if (attr_name.empty()) {
    MS_LOG(ERROR) << "input attr name is empty.";
    return "";
  }
  auto primitive = mindspore::GetValueNode<mindspore::PrimitivePtr>(cnode->input(0));
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is nullptr:" << cnode->fullname_with_scope();
    return "";
  }
  std::string name;
  if (primitive->GetAttr(attr_name) != nullptr) {
    name = mindspore::GetValue<std::string>(primitive->GetAttr(attr_name));
  }
  return name;
}

STATUS GetInputCNodeNum(const mindspore::CNodePtr &cnode, size_t *input_cnode_num) {
  *input_cnode_num = 0;
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "cnode is nullptr.";
    return RET_ERROR;
  }
  for (const auto &node : cnode->inputs()) {
    if (node->cast<mindspore::CNodePtr>()) {
      (*input_cnode_num)++;
    }
  }
  return RET_OK;
}

std::vector<std::vector<int>> CastToVec2DInt(const mindspore::ValuePtr &value) {
  if (value == nullptr) {
    MS_LOG(WARNING) << "valueptr is nullptr.";
    return {};
  }

  std::vector<std::vector<int>> result_value;
  if (mindspore::utils::isa<mindspore::ValueSequeuePtr>(value)) {
    if (value->cast<mindspore::ValueSequeuePtr>()
          ->value()
          .front()
          ->cast<mindspore::ValueSequeuePtr>()
          ->value()
          .front()
          ->type()
          ->number_type() == mindspore::kNumberTypeInt64) {
      auto origin_value = mindspore::GetValue<std::vector<std::vector<int64_t>>>(value);
      for (size_t i = 0; i < origin_value.size(); ++i) {
        std::vector<int> cur_value;
        for (size_t j = 0; j < origin_value.at(i).size(); ++j) {
          cur_value.push_back(static_cast<int>(origin_value[i][j]));
        }
        result_value.push_back(cur_value);
      }
    } else {
      result_value = mindspore::GetValue<std::vector<std::vector<int>>>(value);
    }
  }
  return result_value;
}

bool GetBoolAttr(const mindspore::AnfNodePtr &node, const std::string &attr_name) {
  auto cnode = node->cast<mindspore::CNodePtr>();
  auto primitive_c = mindspore::GetValueNode<PrimitiveCPtr>(cnode->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr:" << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  std::string op_type_name;
  if (nnie::GetPrimitiveType(cnode, &op_type_name) != RET_OK) {
    MS_LOG(ERROR) << "get cnode primitive type failed:" << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  auto value_ptr = primitive_c->GetAttr(attr_name);
  if (value_ptr == nullptr) {
    MS_LOG(ERROR) << "There is no attr named " << attr_name << " for node " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  return mindspore::GetValue<bool>(value_ptr);
}

STATUS GetDataTypeAndShape(const mindspore::ParameterPtr &param_node, mindspore::TypeId *data_type,
                           ShapeVector *shape_vector) {
  MS_ASSERT(param_node != nullptr && data_type != nullptr && shape_vector != nullptr);
  auto abstract_base = param_node->abstract();
  if (abstract_base == nullptr) {
    MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << param_node->name();
    return RET_ERROR;
  }
  if (!mindspore::utils::isa<mindspore::abstract::AbstractTensorPtr>(abstract_base)) {
    MS_LOG(ERROR) << "Abstract of parameter should be abstract tensor, " << param_node->name();
    return RET_ERROR;
  }
  auto abstract_tensor = mindspore::utils::cast<mindspore::abstract::AbstractTensorPtr>(abstract_base);
  auto typePtr = abstract_tensor->element()->GetTypeTrack();
  MS_ASSERT(typePtr != nullptr);
  *data_type = typePtr->type_id();
  if (!mindspore::utils::isa<mindspore::abstract::ShapePtr>(abstract_tensor->BuildShape())) {
    MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << param_node->name();
    return RET_ERROR;
  }
  *shape_vector = mindspore::utils::cast<mindspore::abstract::ShapePtr>(abstract_tensor->BuildShape())->shape();
  return RET_OK;
}

STATUS GetShapeVectorFromStringTensor(const mindspore::tensor::TensorPtr &tensor_info, ShapeVector *shape_vector,
                                      size_t *offset) {
  MS_ASSERT(tensor_info != nullptr && shape_vector != nullptr && offset != nullptr);
  auto data_type = tensor_info->data_type();
  if (data_type != mindspore::kObjectTypeString) {
    MS_LOG(ERROR) << "This function only used for string tensor.";
    return RET_ERROR;
  }
  shape_vector->clear();
  auto tensor_data = reinterpret_cast<uint8_t *>(tensor_info->data_c());
  std::string shape_str;
  std::string shape_size_str;
  *offset = 0;
  size_t cnt = 0;
  for (; *offset < tensor_info->Size(); (*offset)++) {
    if (tensor_data[*offset] == ',') {
      (*offset)++;
      break;
    }
    shape_size_str.push_back(tensor_data[*offset]);
  }
  if (*offset == 0) {
    MS_LOG(ERROR) << "string tensor's dim size not found.";
    return RET_ERROR;
  }
  size_t shape_size = std::stoi(shape_size_str);
  for (; *offset < tensor_info->Size(); (*offset)++) {
    if (tensor_data[*offset] == ',') {
      cnt++;
      shape_vector->push_back(std::stoi(shape_str));
      shape_str.clear();
    } else {
      shape_str.push_back(tensor_data[*offset]);
    }
    if (cnt == shape_size) {
      (*offset)++;
      break;
    }
  }
  if (shape_vector->empty()) {
    MS_LOG(ERROR) << "string tensor's shape shouldn't be empty.";
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS GetParameterShape(const mindspore::ParameterPtr &param_node, std::vector<int64_t> *shape_vector) {
  mindspore::TypeId data_type;
  auto status = GetDataTypeAndShape(param_node, &data_type, shape_vector);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "get data type and shape from param node failed.";
    return RET_ERROR;
  }
  auto tensor_info = std::dynamic_pointer_cast<mindspore::tensor::Tensor>(param_node->default_param());
  size_t offset = 0;
  if (!shape_vector->empty() && data_type == mindspore::kObjectTypeString) {
    status = GetShapeVectorFromStringTensor(tensor_info, shape_vector, &offset);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "get shape vector from string tensor failed.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

std::string GetDynamicLibraryPathProvided() {
  char *cwd = getcwd(nullptr, 0);
  if (cwd == nullptr) {
    MS_LOG(ERROR) << "Get current work path failed.";
    return "";
  }
  std::string provider_path = std::string(cwd) + "/../providers/";
  free(cwd);

  DIR *dirp = opendir(provider_path.c_str());
  if (dirp == nullptr) {
    MS_LOG(ERROR) << "Open path failed: " << provider_path;
    return "";
  }
  struct dirent *filefind;
  while ((filefind = readdir(dirp)) != nullptr) {
    if (std::string(filefind->d_name) == "." || std::string(filefind->d_name) == "..") {
      continue;
    }
    std::string found_path = provider_path + std::string(filefind->d_name);
    struct stat s_buf;
    stat(found_path.c_str(), &s_buf);
    if (S_ISDIR(s_buf.st_mode)) {
      return found_path;
    }
  }
  MS_LOG(ERROR) << "There has no folder under path: " << provider_path;
  return "";
}

std::vector<std::string> StringSplit(std::string str, const std::string &pattern) {
  std::vector<std::string> result;
  if (str.empty()) {
    return result;
  }
  std::string::size_type pos;
  str += pattern;
  auto size = str.size();

  for (size_t i = 0; i < size; i++) {
    pos = str.find(pattern, i);
    if (pos < size) {
      std::string s = str.substr(i, pos - i);
      result.push_back(s);
      i = pos + pattern.size() - 1;
    }
  }
  return result;
}

std::string FormatEnumToString(mindspore::Format format) {
  static std::vector<std::string> names = {
    "NCHW", "NHWC", "NHWC4", "HWKC", "HWCK",   "KCHW",          "CKHW",  "KHWC", "CHWK",
    "HW",   "HW4",  "NC",    "NC4",  "NC4HW4", "NUM_OF_FORMAT", "NCDHW", "NWC",  "NCW",
  };
  if (format < mindspore::NCHW || format > mindspore::NCW) {
    return "";
  }
  return names[format];
}

STATUS FetchShapeFromAbstract(const mindspore::abstract::AbstractBasePtr &abstract, ShapeVector *shape) {
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "abstract of cnode is invalid.";
    return RET_ERROR;
  }
  if (!mindspore::utils::isa<mindspore::abstract::AbstractTensor>(abstract)) {
    MS_LOG(ERROR) << "abstract of cnode is invalid.";
    return RET_ERROR;
  }
  auto abstract_tensor = abstract->cast<mindspore::abstract::AbstractTensorPtr>();
  if (!mindspore::utils::isa<mindspore::abstract::ShapePtr>(abstract_tensor->BuildShape())) {
    MS_LOG(ERROR) << "shape of cnode's output is invalid.";
    return RET_ERROR;
  }
  *shape = mindspore::utils::cast<mindspore::abstract::ShapePtr>(abstract_tensor->BuildShape())->shape();
  return RET_OK;
}
}  // namespace nnie
