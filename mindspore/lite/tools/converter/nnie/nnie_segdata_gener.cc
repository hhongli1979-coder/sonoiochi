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
#include "tools/converter/nnie/nnie_segdata_gener.h"
#include <google/protobuf/io/coded_stream.h>
#include <memory>
#include <string>
#include <map>
#include <vector>
#include <sstream>
#include <algorithm>
#include <iomanip>
#include "ops/tuple_get_item.h"
#include "tools/converter/converter_context.h"
#include "tools/converter/nnie/utils.h"
#include "tools/converter/anf_transform.h"
#include "tools/anf_exporter/anf_exporter.h"
#include "tools/converter/graphdef_transform.h"
#include "include/version.h"
#include "include/model.h"
#include "include/context.h"
#include "include/lite_session.h"
#include "opencv2/opencv.hpp"
#include "tools/common/protobuf_utils.h"

using mindspore::lite::AnfTransform;
using mindspore::lite::Export;
using mindspore::lite::GetAbsolutePathFromReferPath;
using mindspore::lite::GraphDefTransform;
using mindspore::lite::ReadProtoFromBinaryFile;

namespace mindspore {
namespace opt {
STATUS GetInputsShape(const FuncGraphPtr &func_graph, std::vector<std::vector<int>> *inputs_shape) {
  MS_ASSERT(inputs_shape != nullptr);
  auto func_inputs = func_graph->get_inputs();
  if (func_inputs.size() == 0) {
    MS_LOG(ERROR) << "Can't Find Graph Inputs";
    return RET_ERROR;
  }
  for (auto const &anf_node : func_inputs) {
    if (!utils::isa<ParameterPtr>(anf_node)) {
      MS_LOG(ERROR) << "Input not a parameter node.";
      return RET_ERROR;
    }
    auto paramNode = anf_node->cast<ParameterPtr>();
    auto abstractBase = paramNode->abstract();
    if (abstractBase == nullptr) {
      MS_LOG(ERROR) << "Abstract of parameter is nullptr, " << paramNode->name();
      return RET_ERROR;
    }
    if (!utils::isa<abstract::AbstractTensorPtr>(abstractBase)) {
      MS_LOG(ERROR) << "Abstract of parameter should be anstract tensor, " << paramNode->name();
      return RET_ERROR;
    }
    auto abstractTensor = utils::cast<abstract::AbstractTensorPtr>(abstractBase);
    auto typePtr = abstractTensor->element()->GetTypeTrack();
    MS_ASSERT(typePtr != nullptr);
    // typePtr->type_id();
    if (!utils::isa<abstract::ShapePtr>(abstractTensor->BuildShape())) {
      MS_LOG(ERROR) << "Shape of Abstract of parameter should be ShapePtr, " << paramNode->name();
      return RET_ERROR;
    }
    auto shape_vector = utils::cast<abstract::ShapePtr>(abstractTensor->BuildShape())->shape();
    std::vector<int> dims;
    (void)std::transform(shape_vector.begin(), shape_vector.end(), std::back_inserter(dims),
                         [](const int64_t &value) { return static_cast<int32_t>(value); });
    inputs_shape->push_back(dims);
  }
  return RET_OK;
}

STATUS FloatInputsDataParser(const string &image_list, std::vector<std::vector<std::vector<float>>> *batch_inputs) {
  std::vector<std::vector<float>> batch_input;
  std::ifstream ifs(image_list);
  MS_ASSERT(batch_inputs != nullptr);

  if (!(ifs.good() && ifs.is_open())) {
    MS_LOG(ERROR) << "file: " << image_list << " open failed";
    return RET_ERROR;
  }

  std::string line;
  char *saveptr;
  while (!ifs.eof()) {
    std::vector<float> input;
    getline(ifs, line);
    char *p = strtok_r(line.data(), " ", &saveptr);
    while (p != nullptr) {
      input.push_back(strtod(p, nullptr));
      p = strtok_r(NULL, " ", &saveptr);
    }
    if (input.size() > 0) {
      batch_input.push_back(input);
    }
  }

  if (batch_input.size() > 0) {
    batch_inputs->push_back(batch_input);
  } else {
    MS_LOG(ERROR) << "no data in file.";
    return RET_ERROR;
  }

  return RET_OK;
}

STATUS ChannelMeanParser(std::vector<float> *channel_mean, char *mean_real_path, int norm_type) {
  MS_ASSERT(channel_mean != nullptr);
  MS_ASSERT(mean_real_path != nullptr);
  if (norm_type == MEAN_FILE || norm_type == MEAN_FILE_WITH_DATA_SCALE) {
    auto blob = caffe::BlobProto();
    auto status = mindspore::lite::ReadProtoFromBinaryFile(mean_real_path, &blob);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Read mean_file file failed";
      return RET_ERROR;
    }

    auto data_node = blob.data();
    auto mean_w = blob.width();
    auto mean_h = blob.height();
    auto mean_c = blob.channels();
    auto mean_n = blob.num();
    auto data_ptr = data_node.mutable_data();
    if ((data_node.size() != mean_c * mean_n * mean_h * mean_w) || (mean_n != 1) || (mean_c > 4)) {
      MS_LOG(ERROR) << "unsuport mean binaryproto";
      return RET_ERROR;
    }

    cv::Mat m_mat(mean_w, mean_h, CV_32FC(mean_c), reinterpret_cast<void *>(data_ptr));
    cv::Scalar mean_sc = cv::mean(m_mat);
    for (size_t i = 0; i < mean_c; i++) {
      channel_mean->push_back(mean_sc[i]);
    }
  } else if (norm_type == CHANNEL_MEAN_VALUE || norm_type == CHANNEL_MEAN_VALUE_WITH_DATA_SCALE) {
    std::ifstream ifs(mean_real_path);
    if (!(ifs.good() && ifs.is_open())) {
      MS_LOG(ERROR) << "file: " << mean_real_path << " open failed";
      return RET_ERROR;
    }

    std::string line;
    while (!ifs.eof()) {
      getline(ifs, line);
      if (line.size() > 0) {
        channel_mean->push_back(strtod(line.c_str(), nullptr));
      }
    }
    if (channel_mean->size() > 4) {
      MS_LOG(ERROR) << "mean channel >4.";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

STATUS GetImageFiles(std::vector<std::string> *image_files, const string &image_list) {
  MS_ASSERT(image_files != nullptr);
  std::ifstream ifs(image_list);

  if (!(ifs.good() && ifs.is_open())) {
    MS_LOG(ERROR) << "file: " << image_list << " open failed";
    return RET_ERROR;
  }

  std::string file_path;
  while (!ifs.eof()) {
    getline(ifs, file_path);
    if (file_path.size() != 0) {
      image_files->push_back(file_path);
    }
  }
  if (image_files->size() == 0) {
    MS_LOG(ERROR) << "image_list file is null.";
    return RET_ERROR;
  }

  return RET_OK;
}

STATUS ReadImagePrepro(std::vector<std::vector<std::vector<float>>> *batch_inputs,
                       const std::vector<std::string> &image_files, const string &wk_directory,
                       const std::vector<int> &input_shape, float data_scale, const std::vector<float> &channel_mean,
                       bool bgr_to_rgb, int norm_type) {
  char image_real_path[PATH_MAX] = {0};
  std::vector<std::vector<float>> batch_input;

  for (auto image_file : image_files) {
    image_file = mindspore::lite::GetAbsolutePathFromReferPath(image_file, wk_directory);
    if (realpath(image_file.c_str(), image_real_path) == nullptr) {
      MS_LOG(ERROR) << "Get image file failed, file is" << image_file;
      return RET_ERROR;
    }
    cv::Mat image;
    if (input_shape[1] == 3) {
      image = cv::imread(image_real_path, cv::IMREAD_COLOR);
      if (bgr_to_rgb) {
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
      }
    } else if (input_shape[1] == 1) {
      image = cv::imread(image_real_path, cv::IMREAD_GRAYSCALE);
    } else {
      MS_LOG(ERROR) << "unspport mean channel num:" << channel_mean.size();
      return RET_ERROR;
    }

    cv::Mat temp;
    cv::resize(image, temp, cv::Size(input_shape[2], input_shape[3]));
    cv::Mat floatMat;
    std::vector<float> mean_val(input_shape[1], 0);
    MS_ASSERT(mean_val.size() == channel_mean.size());
    if ((norm_type == MEAN_FILE_WITH_DATA_SCALE) || (norm_type == CHANNEL_MEAN_VALUE_WITH_DATA_SCALE)) {
      mean_val = channel_mean;
    } else if ((norm_type == MEAN_FILE) || (norm_type == CHANNEL_MEAN_VALUE)) {
      data_scale = 1;
      mean_val = channel_mean;
    } else if (norm_type == NO_PREPRO) {
      data_scale = 1;
    }

    if (mean_val.size() == 3) {
      temp.convertTo(floatMat, CV_32FC(mean_val.size()), data_scale);
      cv::Mat imgMean(floatMat.size(), CV_32FC3,
                      cv::Scalar(data_scale * mean_val[0], data_scale * mean_val[1], data_scale * mean_val[2]));
      floatMat = floatMat - imgMean;
    } else {
      temp.convertTo(floatMat, CV_32FC(mean_val.size()), data_scale, -data_scale * mean_val[0]);
    }

    batch_input.push_back(std::vector<float>());
    batch_input[batch_input.size() - 1].resize(floatMat.total() * floatMat.channels());
    auto dst = batch_input[batch_input.size() - 1].data();
    int nl = floatMat.rows;
    int nc = floatMat.cols * floatMat.channels();

    for (int j = 0; j < nl; j++) {
      float *data = floatMat.ptr<float>(j);
      memcpy(dst, data, nc * sizeof(float));
      dst += nc;
    }
  }
  if (batch_input.size() == 0) {
    MS_LOG(ERROR) << "no image file.";
    return RET_ERROR;
  }
  batch_inputs->push_back(batch_input);

  return RET_OK;
}

STATUS GetPreproAttr(const std::map<std::string, std::string> &cf_input, float *data_scale, int *norm_type,
                     std::string *mean_file) {
  if ((data_scale == nullptr) || (norm_type == nullptr) || (mean_file == nullptr)) {
    MS_LOG(ERROR) << "nullptr fail.";
    return RET_ERROR;
  }
  *data_scale = DATA_SCALE_DEFAULT;

  auto iter = cf_input.find("[data_scale]");
  if (iter != cf_input.end()) {
    *data_scale = strtod(iter->second.c_str(), nullptr);
  }

  iter = cf_input.find("[norm_type]");
  if (iter == cf_input.end()) {
    MS_LOG(ERROR) << "norm_type unset!";
    return RET_ERROR;
  }
  *norm_type = strtod(iter->second.c_str(), nullptr);

  iter = cf_input.find("[mean_file]");
  if (iter == cf_input.end()) {
    MS_LOG(ERROR) << "mean_file unset!";
    return RET_ERROR;
  }
  *mean_file = iter->second;
  return RET_OK;
}

STATUS InputsDataParser(std::vector<std::vector<std::vector<float>>> *batch_inputs,
                        const std::map<std::string, std::string> &cf_input, const std::vector<std::string> &RGB_order,
                        const string &wk_directory, const std::vector<int> &input_shape) {
  MS_ASSERT(batch_inputs != nullptr);
  int input_channel = input_shape[1];
  auto iter = cf_input.find("[image_list]");
  if (iter == cf_input.end()) {
    MS_LOG(ERROR) << "image_list unset!";
    return RET_ERROR;
  }
  auto image_list = mindspore::lite::GetAbsolutePathFromReferPath(iter->second, wk_directory);

  iter = cf_input.find("[image_type]");
  if (iter == cf_input.end()) {
    MS_LOG(ERROR) << "image_type unset!";
    return RET_ERROR;
  }
  if (iter->second == std::to_string(SVP_BLOB_TYPE_S32)) {
    if (FloatInputsDataParser(image_list, batch_inputs) != RET_OK) {
      MS_LOG(ERROR) << "Get Float InputData Fail.";
      return RET_ERROR;
    }
  } else {
    if (iter->second != std::to_string(SVP_BLOB_TYPE_U8) && iter->second != std::to_string(SVP_BLOB_TYPE_YUV420SP) &&
        iter->second != std::to_string(SVP_BLOB_TYPE_YUV422SP)) {
      MS_LOG(ERROR) << "image_type set error:" << iter->second;
      return RET_ERROR;
    }
    if ((input_channel != 3) && (input_channel != 1)) {
      MS_LOG(ERROR) << "image input channel only support 1 or 3.";
      return RET_ERROR;
    }

    float data_scale;
    int norm_type;
    std::string mean_file;
    if (GetPreproAttr(cf_input, &data_scale, &norm_type, &mean_file) != RET_OK) {
      MS_LOG(ERROR) << "get prepro attr fail.";
      return RET_ERROR;
    }
    mean_file = mindspore::lite::GetAbsolutePathFromReferPath(mean_file, wk_directory);
    char mean_real_path[PATH_MAX] = {0};
    if (realpath(mean_file.c_str(), mean_real_path) == nullptr) {
      MS_LOG(ERROR) << "Get realpath failed, mean file is" << mean_file;
      return RET_ERROR;
    }
    std::vector<float> channel_mean;
    if (ChannelMeanParser(&channel_mean, mean_real_path, norm_type) != RET_OK) {
      MS_LOG(ERROR) << "Parser channel mean failed";
      return RET_ERROR;
    }
    if ((channel_mean.size() != 0) && (input_channel != channel_mean.size())) {
      MS_LOG(ERROR) << "mean channel mast be equal to input channel:" << channel_mean.size() << "!=" << input_channel;
      return RET_ERROR;
    }

    std::vector<std::string> image_files;
    if (GetImageFiles(&image_files, image_list) != RET_OK) {
      MS_LOG(ERROR) << "Get image path failed";
      return RET_ERROR;
    }

    bool bgr_to_rgb = false;
    if ((RGB_order.size() != 0) && (RGB_order[0] == "RGB")) {
      bgr_to_rgb = true;
      if (channel_mean.size() == 3) {
        auto temp_m = channel_mean[0];
        channel_mean[0] = channel_mean[2];
        channel_mean[2] = temp_m;
      }
    }

    if (ReadImagePrepro(batch_inputs, image_files, wk_directory, input_shape, data_scale, channel_mean, bgr_to_rgb,
                        norm_type) != RET_OK) {
      MS_LOG(ERROR) << "Read image and prepro failed";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

void GenerNewWKConfig(const string &last_config, const string &new_config) {
  std::ofstream fout(new_config);
  std::ifstream fin(last_config);
  char c;

  fin >> std::noskipws;
  while (fin >> c) {
    if (c == '\n') {
      while (fin >> c) {
        if (c != '\n') {
          fout << "\n" << c;
          break;
        }
      }
    } else {
      fout << c;
    }
  }
  fout << "\n";
}

STATUS ConvertLoadModel(const FuncGraphPtr &func_graph, const Flags *config, session::LiteSession *session) {
  MS_ASSERT(config != nullptr);
  MS_ASSERT(session == nullptr);

  std::unique_ptr<AnfTransform> funcgraph_transform_ = std::make_unique<AnfTransform>();
  auto graph = funcgraph_transform_->TransformSingleFuncGraphForNnie(func_graph, config);
  auto meta_graph = Export(graph, true, true);
  if (meta_graph == nullptr) {
    MS_LOG(ERROR) << "Export to meta graph return nullptr";
    return RET_ERROR;
  }

  GraphDefTransform metagraph_transform;
  metagraph_transform.SetGraphDef(meta_graph);
  auto status = metagraph_transform.Transform(*config);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "FBTransform model failed";
    return RET_ERROR;
  }
  meta_graph->version = mindspore::lite::Version();

  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = schema::MetaGraph::Pack(builder, meta_graph);
  builder.Finish(offset);
  schema::FinishMetaGraphBuffer(builder, offset);
  auto size = builder.GetSize();
  auto *content = reinterpret_cast<const char *>(builder.GetBufferPointer());
  if (content == nullptr) {
    MS_LOG(ERROR) << "GetBufferPointer return null";
    return RET_ERROR;
  }
  auto model = lite::Model::Import(content, size);
  if (model == nullptr) {
    MS_LOG(ERROR) << "Import model failed";
    return RET_ERROR;
  }

  status = session->CompileGraph(model);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "CompileGraph error";
    return RET_ERROR;
  }
  model->Free();
  delete meta_graph;

  return RET_OK;
}

STATUS RunGenerCustomData(session::LiteSession *session, const std::vector<std::vector<std::string>> &custom_names,
                          const std::vector<std::vector<std::vector<float>>> &batch_inputs, const string &new_wkconfig,
                          const string &wk_directory) {
  MS_ASSERT(session == nullptr);
  std::vector<mindspore::tensor::MSTensor *> inputs = session->GetInputs();

  size_t batchnum = std::accumulate(batch_inputs.begin(), batch_inputs.end(), 0,
                                    [](size_t a, const std::vector<std::vector<float>> &b) -> size_t {
                                      if (b.size() > a) {
                                        return b.size();
                                      }
                                      return a;
                                    });

  if (batchnum == 0) {
    MS_LOG(ERROR) << "no inputs data.";
    return RET_ERROR;
  }

  if (batch_inputs.size() != inputs.size()) {
    MS_LOG(ERROR) << "config inputs num unequal model input num.";
    return RET_ERROR;
  }

  for (size_t input_index = 0; input_index < inputs.size(); input_index++) {
    if ((inputs[input_index]->data_type() != kNumberTypeFloat32) &&
        (inputs[input_index]->data_type() != kNumberTypeFloat)) {
      MS_LOG(ERROR) << "mode input datatype mast be float32";
      return RET_ERROR;
    }
  }

  KernelCallBack afterCallBack = [&](const std::vector<mindspore::tensor::MSTensor *> &afterInputs,
                                     const std::vector<mindspore::tensor::MSTensor *> &afterOutputs,
                                     const CallBackParam &callParam) -> bool {
    for (size_t seg_i = 0; seg_i < custom_names.size(); seg_i++) {
      for (auto const &name : custom_names[seg_i]) {
        if (name == callParam.node_name) {
          for (size_t tensor_i = 0; tensor_i < afterOutputs.size(); tensor_i++) {
            if ((afterOutputs[tensor_i]->data_type() != kNumberTypeFloat32) &&
                (afterOutputs[tensor_i]->data_type() != kNumberTypeFloat)) {
              MS_LOG(ERROR) << "custom output datatype mast be float32";
              return RET_ERROR;
            }
            std::string write_file =
              wk_directory + "seg_data." + std::to_string(seg_i + 1) + "." + std::to_string(tensor_i) + ".txt";
            std::ofstream fout(write_file);

            const auto *tensor_data = static_cast<const float *>(afterOutputs[tensor_i]->MutableData());
            size_t elem_count = afterOutputs[tensor_i]->ElementsNum();
            std ::ostringstream out;
            out << std::setprecision(10) << tensor_data[0];
            for (size_t index = 1; index < elem_count; index++) {
              out << " " << std::setprecision(10) << tensor_data[index];
            }
            fout << out.str();
            fout.close();
            fout = std::ofstream(new_wkconfig, std::ios::app);
            fout << "[image_list] " << write_file << "\n";
            fout << "[mean_file] NULL\n[image_type] 0\n[norm_type] 0\n";
            fout.close();
          }
        }
      }
    }
    return RET_OK;
  };

  for (size_t batch_i = 0; batch_i < batchnum; batch_i++) {
    for (size_t input_index = 0; input_index < inputs.size(); input_index++) {
      auto datap = inputs[input_index]->MutableData();
      int batch_index;
      if (batch_inputs[input_index].size() > batch_i) {
        batch_index = batch_i;
      } else {
        batch_index = batch_inputs[input_index].size() - 1;
      }
      if (batch_inputs[input_index][batch_index].size() != inputs[input_index]->ElementsNum()) {
        MS_LOG(ERROR) << "input size unequal:" << batch_inputs[input_index][batch_index].size()
                      << "!=" << inputs[input_index]->ElementsNum();
        return RET_ERROR;
      }
      memcpy(datap, batch_inputs[input_index][batch_index].data(), inputs[input_index]->ElementsNum() * sizeof(float));
    }

    auto status = session->RunGraph(nullptr, afterCallBack);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "run model failed!";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

STATUS GenerateCustomLayerOutputData(const FuncGraphPtr &func_graph,
                                     const std::vector<std::vector<std::string>> &custom_names, std::string *wk_config,
                                     const Flags *config) {
  MS_ASSERT(config != nullptr);
  MS_ASSERT(wk_config != nullptr);
  std::vector<std::vector<int>> inputs_shape;

  if (GetInputsShape(func_graph, &inputs_shape) != RET_OK) {
    MS_LOG(ERROR) << "Graph Inputs Shape.";
    return RET_ERROR;
  }

  std::cout << "begin auto get seg data.\n";
  std::cout << "config:" << (*wk_config);

  std::vector<std::vector<std::vector<float>>> batch_inputs;
  string wk_directory;
  const size_t last_slash_idx = (*wk_config).rfind('/');  // windows下得改为‘\\’
  if (std::string::npos != last_slash_idx) {
    wk_directory = (*wk_config).substr(0, last_slash_idx + 1);
  } else {
    wk_directory = "./";
  }

  auto config_inputs = mindspore::lite::GetImageListFromWKConfigFile(*wk_config);
  auto RGB_order = mindspore::lite::GetStrFromWkConfigFile((*wk_config), "RGB_order");
  int input_index = 0;

  if (std::accumulate(config_inputs.begin(), config_inputs.end(), RET_OK,
                      [&](int flag, const std::map<std::string, std::string> &cf_input) -> int {
                        if (flag == RET_OK) {
                          flag = InputsDataParser(&batch_inputs, cf_input, RGB_order, wk_directory,
                                                  inputs_shape[input_index++]);
                        }
                        return flag;
                      }) != RET_OK) {
    MS_LOG(ERROR) << "WKConfig Parser Inputs Data Fail.";
    return RET_ERROR;
  }

  string new_wkconfig = (*wk_config) + ".gener";
  GenerNewWKConfig((*wk_config), new_wkconfig);
  (*wk_config) = new_wkconfig;

  mindspore::lite::Context ctx;
  ctx.thread_num_ = 1;
  auto session = session::LiteSession::CreateSession(&ctx);
  if (ConvertLoadModel(func_graph, config, session) != RET_OK) {
    MS_LOG(ERROR) << "Convert to load model fail.";
    return RET_ERROR;
  }

  if (RunGenerCustomData(session, custom_names, batch_inputs, new_wkconfig, wk_directory) != RET_OK) {
    MS_LOG(ERROR) << "Run generate custom data fail.";
    return RET_ERROR;
  }

  return RET_OK;
}

}  // namespace opt
}  // namespace mindspore
