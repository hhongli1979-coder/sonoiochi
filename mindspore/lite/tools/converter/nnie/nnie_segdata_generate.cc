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
#include "./nnie_segdata_generate.h"
#include <stdio.h>
#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#else
#include <direct.h>
#include <io.h>
#endif
#include <dirent.h>
#include <sys/stat.h>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <functional>
#include "api/ir/func_graph.h"
#include "common/dynamic_library_loader.h"
#include "proto/nnie_caffe.pb.h"

#ifdef _WIN32
#define ACCESS _access
#define RMDIR(a) _rmdir((a))
#else
#define ACCESS access
#define RMDIR(a) rmdir((a))
#endif
static bool g_isFloatInput = false;
namespace mindspore {
namespace opt {
namespace {
constexpr size_t kMaxLineCount = 9999;
bool RemoveDir(const std::string &path) {
  std::string str_path = path;
#ifdef _WIN32
  struct _finddata_t fb;
  if (str_path.at(str_path.length() - 1) != '\\' || str_path.at(str_path.length() - 1) != '/') str_path.append("\\");
  std::string find_path = str_path + "*";
  intptr_t handle;
  handle = _findfirst(find_path.c_str(), &fb);
  if (handle != -1L) {
    std::string tmp_path;
    do {
      if (strcmp(fb.name, "..") != 0 && strcmp(fb.name, ".") != 0) {
        tmp_path.clear();
        tmp_path = str_path + std::string(fb.name);
        if (fb.attrib == _A_SUBDIR) {
          RemoveDir(tmp_path.c_str());
        } else {
          remove(tmp_path.c_str());
        }
      }
    } while (_findnext(handle, &fb) == 0);
    _findclose(handle);
  }
  return RMDIR(str_path.c_str()) == 0 ? true : false;

#else
  if (str_path.at(str_path.length() - 1) != '\\' || str_path.at(str_path.length() - 1) != '/') str_path.append("/");
  DIR *d = opendir(str_path.c_str());
  if (d != nullptr) {
    struct dirent *dt = nullptr;
    dt = readdir(d);
    while (dt) {
      if (strcmp(dt->d_name, "..") != 0 && strcmp(dt->d_name, ".") != 0) {
        struct stat st {};
        std::string file_name;
        file_name = str_path + std::string(dt->d_name);
        stat(file_name.c_str(), &st);
        if (S_ISDIR(st.st_mode)) {
          RemoveDir(file_name);
        } else {
          remove(file_name.c_str());
        }
      }
      dt = readdir(d);
    }
    closedir(d);
  }
  return rmdir(str_path.c_str()) == 0;
#endif
}
}  // namespace

STATUS GetInputsShape(const api::FuncGraphPtr &func_graph, std::vector<std::vector<int>> *inputs_shape) {
  MS_ASSERT(inputs_shape != nullptr);
  auto func_inputs = func_graph->get_inputs();
  if (func_inputs.empty()) {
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

STATUS FloatInputsDataGenerate(const std::string &image_list, const std::vector<int> &input_shape,
                               std::vector<std::vector<std::vector<float>>> *batch_inputs) {
  std::vector<std::vector<float>> batch_input;
  std::ifstream ifs(image_list);

  if (!(ifs.good() && ifs.is_open())) {
    MS_LOG(ERROR) << "file: " << image_list << " open failed";
    return RET_ERROR;
  }
  size_t ele_num = std::accumulate(input_shape.begin(), input_shape.end(), 1LL, std::multiplies<int>());
  size_t line_count = 0;
  std::string line;
  char *saveptr;
  while (!ifs.eof()) {
    if (line_count++ > kMaxLineCount) {
      std::cerr << "the line count is exceeds the maximum range 9999.";
      return RET_ERROR;
    }
    size_t ele_count = 0;
    std::vector<float> input;
    getline(ifs, line);
    char *p = strtok_r(line.data(), " ", &saveptr);
    while (p != nullptr) {
      if (ele_count++ > ele_num) {
        std::cerr << "the number count is exceeds the input size.";
        return RET_ERROR;
      }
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

STATUS ParseInputParameter(CaffeInputParameter *param, char *mean_real_path, int norm_type) {
  MS_ASSERT(mean_real_path != nullptr);
  if (norm_type == MEAN_FILE || norm_type == MEAN_FILE_WITH_DATA_SCALE) {
    auto blob = caffe::BlobProto();
    auto status = nnie::ReadProtoFromBinaryFile(mean_real_path, &blob);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Read mean_file failed.";
      return RET_ERROR;
    }
    auto data_node = blob.data();
    param->data_ptr = data_node.mutable_data();
    param->ele_size = data_node.size();
    param->mean_w = blob.width();
    param->mean_h = blob.height();
    param->mean_c = blob.channels();
    param->mean_n = blob.num();
  }
  return RET_OK;
}

STATUS GetPreprocessAttr(const std::map<std::string, std::string> &cf_input, float *data_scale, int *norm_type,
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

STATUS InputsDataGenerate(std::vector<std::vector<std::vector<float>>> *batch_inputs,
                          const std::map<std::string, std::string> &cf_input, const std::string &rgb_order,
                          const std::string &wk_directory, const std::vector<int> &input_shape) {
  int input_channel = input_shape[1];
  auto iter = cf_input.find("[image_list]");
  if (iter == cf_input.end()) {
    MS_LOG(ERROR) << "image_list unset!";
    return RET_ERROR;
  }
  auto image_list = nnie::GetAbsolutePathFromReferPath(iter->second, wk_directory);

  iter = cf_input.find("[image_type]");
  if (iter == cf_input.end()) {
    MS_LOG(ERROR) << "image_type unset!";
    return RET_ERROR;
  }
  if (iter->second == std::to_string(SVP_BLOB_TYPE_S32)) {
    g_isFloatInput = true;
    if (FloatInputsDataGenerate(image_list, input_shape, batch_inputs) != RET_OK) {
      MS_LOG(ERROR) << "Get Float InputData Fail.";
      return RET_ERROR;
    }
  } else {
    g_isFloatInput = false;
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
    if (GetPreprocessAttr(cf_input, &data_scale, &norm_type, &mean_file) != RET_OK) {
      MS_LOG(ERROR) << "get preprocess attr fail.";
      return RET_ERROR;
    }
    mean_file = nnie::GetAbsolutePathFromReferPath(mean_file, wk_directory);
    std::string mean_real_path = nnie::RealPath(mean_file.c_str());
    if (mean_real_path.empty()) {
      MS_LOG(ERROR) << "Get realpath failed, mean file is" << mean_file;
      return RET_ERROR;
    }

    // parse inputs data from image files.
    CaffeInputParameter param;
    if (ParseInputParameter(&param, const_cast<char *>(mean_real_path.c_str()), norm_type)) {
      MS_LOG(ERROR) << "parse parameter failed.";
      return RET_ERROR;
    }
    std::string nnie_data_process_so;
    auto nnie_data_process_path = std::getenv("NNIE_DATA_PROCESS_PATH");
    if (nnie_data_process_path == nullptr) {
      MS_LOG(DEBUG) << "No NNIE_DATA_PROCESS_PATH, please export NNIE_DATA_PROCESS_PATH or use the default one.";
      std::string library_path = nnie::GetDynamicLibraryPathProvided();
      if (library_path.empty()) {
        MS_LOG(ERROR) << "Get library path failed.";
        return RET_ERROR;
      }
      nnie_data_process_so = std::string(library_path) + "/libmslite_nnie_data_process.so";
    } else {
      nnie_data_process_so = nnie_data_process_path;
    }
    lite::DynamicLibraryLoader library_loader{};
    auto status = library_loader.Open(nnie_data_process_so.c_str());
    if (status != RET_OK) {
      MS_LOG(ERROR) << "open dynamic library failed. " << nnie_data_process_so;
      return RET_ERROR;
    }
    bool (*ProcessImageFiles)(std::vector<std::vector<std::vector<float>>> *, char *, int, const CaffeInputParameter &,
                              int, char *, char *, char *, const std::vector<int> &, float);
    ProcessImageFiles =
      (bool (*)(std::vector<std::vector<std::vector<float>>> *, char *, int, const CaffeInputParameter &, int, char *,
                char *, char *, const std::vector<int> &, float))(library_loader.GetFunc("ImageInputsDataGenerate"));
    auto ret =
      ProcessImageFiles(batch_inputs, const_cast<char *>(mean_real_path.c_str()), norm_type, param, input_channel,
                        const_cast<char *>(image_list.c_str()), const_cast<char *>(rgb_order.c_str()),
                        const_cast<char *>(wk_directory.c_str()), input_shape, data_scale);
    library_loader.Close();
    if (!ret) {
      MS_LOG(ERROR) << "Process image files failed.";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

STATUS ProcessInputsData(const std::vector<std::vector<int>> &input_shapes, const std::string &wk_config,
                         std::vector<std::vector<std::vector<float>>> *batch_inputs) {
  // generate input bin data files and input data path from images.
  auto config_inputs = nnie::GetImageListFromWKConfigFile(wk_config);
  std::string rgb_order;
  auto rgb_orders = nnie::GetStrFromWkConfigFile(wk_config, "RGB_order");
  if (!rgb_orders.empty()) {
    auto ele = rgb_orders.front();
    bool is_consistent =
      std::any_of(rgb_orders.begin(), rgb_orders.end(), [&ele](const std::string &str) { return str == ele; });
    if (!is_consistent) {
      MS_LOG(ERROR) << "The rgb_orders is not the same, check the config file.";
      return RET_ERROR;
    }
    rgb_order = rgb_orders.front();
  }
  std::string wk_directory;
  const size_t last_slash_idx = wk_config.rfind('/');  // should be "\\" in windows.
  if (std::string::npos != last_slash_idx) {
    wk_directory = wk_config.substr(0, last_slash_idx + 1);
  } else {
    wk_directory = "./";
  }
  int input_index = 0;

  if (std::accumulate(config_inputs.begin(), config_inputs.end(), RET_OK,
                      [&](int flag, const std::map<std::string, std::string> &cf_input) -> int {
                        if (flag == RET_OK) {
                          flag = InputsDataGenerate(batch_inputs, cf_input, rgb_order, wk_directory,
                                                    input_shapes[input_index++]);
                        }
                        return flag;
                      }) != RET_OK) {
    MS_LOG(ERROR) << "WKConfig Parser Inputs Data Fail.";
    return RET_ERROR;
  }

  return RET_OK;
}

STATUS GenerateInputData(const std::vector<std::vector<int>> &inputs_shape, int fmk,
                         const std::vector<std::vector<std::vector<float>>> &batch_inputs,
                         const std::string &model_name, const std::string &wk_directory,
                         std::vector<std::string> *in_data_files) {
  std::string input_data_path = wk_directory + "input_files/";
  if (ACCESS(input_data_path.c_str(), 0) == 0 && !RemoveDir(input_data_path)) {
    MS_LOG(ERROR) << "The input data path is exist and rmdir failed: " << input_data_path;
    return RET_ERROR;
  }
#ifndef _WIN32
  if (mkdir(input_data_path.c_str(), S_IRWXU | S_IRGRP | S_IROTH | S_IXOTH)) {
    MS_LOG(ERROR) << "mkdir input_files failed.";
    return RET_ERROR;
  }
#else
  if (mkdir(input_data_path.c_str())) {
    MS_LOG(ERROR) << "mkdir input_files failed.";
    return RET_ERROR;
  }
#endif
  for (size_t time = 0; time < batch_inputs.front().size(); time++) {
    std::string in_data_file;
    for (size_t idx = 0; idx < batch_inputs.size(); idx++) {
      auto input_shape = inputs_shape.at(idx);
      auto src_data = batch_inputs.at(idx).at(time);
      float *batch_input = new (std::nothrow) float[src_data.size()];
      if (batch_input == nullptr) {
        MS_LOG(ERROR) << "new float[] failed.";
        return RET_ERROR;
      }
      if (g_isFloatInput && fmk == nnie::FmkType_CAFFE && input_shape.size() == nnie::kInputSizeFour &&
          nnie::NCHW2NHWC<float>(src_data.data(), batch_input, input_shape) != RET_OK) {
        MS_LOG(ERROR) << "generate input data failed from txt file.";
        return RET_ERROR;
      } else if (memcpy_s(batch_input, src_data.size() * sizeof(float), src_data.data(),
                          src_data.size() * sizeof(float)) != RET_OK) {
        MS_LOG(ERROR) << "copy data failed from txt file.";
        return RET_ERROR;
      }
      std::string input_data_file =
        input_data_path + model_name + ".bin_" + std::to_string(idx) + ".time_" + std::to_string(time);
      std::ofstream ofs(input_data_file.c_str(), std::ios::binary);
      if (!ofs.good() || !ofs.is_open()) {
        MS_LOG(ERROR) << "open file failed: " << input_data_file;
        return RET_ERROR;
      }
      ofs.write(reinterpret_cast<char *>(batch_input), src_data.size() * sizeof(float));
      ofs.close();
      delete[] batch_input;
      in_data_file += (input_data_file + ",");
    }
    in_data_files->push_back(in_data_file.substr(0, in_data_file.length() - 1));
  }
  return RET_OK;
}

STATUS GenerateDumpDataByBenchmark(const std::string &model_name, const std::vector<std::string> &in_data_files,
                                   const std::map<std::string, std::vector<int>> &custom_names,
                                   const std::string &wk_directory) {
  std::string dump_data_path = wk_directory + "dump_data/";
  if (ACCESS(dump_data_path.c_str(), 0) == 0 && !RemoveDir(dump_data_path)) {
    MS_LOG(ERROR) << "The dump data path is exist and rmdir failed: " << strerror(errno) << " " << dump_data_path;
    return RET_ERROR;
  }
#ifndef _WIN32
  if (mkdir(dump_data_path.c_str(), S_IRWXU | S_IRGRP | S_IROTH | S_IXOTH)) {
    MS_LOG(ERROR) << "The dump data path is not exist and mkdir failed.";
    return RET_ERROR;
  }
#else
  if (mkdir(dump_data_path.c_str())) {
    MS_LOG(ERROR) << "The dump data path is not exist and mkdir failed.";
    return RET_ERROR;
  }
#endif
  // generate json file needed in running benchmark.
  int dump_mode = 1;
  int input_output_mode = 2;
  std::string kernels =
    std::accumulate(custom_names.begin(), custom_names.end(), std::string("["),
                    [](const std::string &init, const auto &pair) { return init + "\"" + pair.first + "\","; });
  kernels.replace(kernels.length() - 1, 1, "]");
  std::string json_file = wk_directory + "data_dump.json";
  std::ofstream fout(json_file);
  fout << "{\n"
       << "\t\"common_dump_settings\":{\n";
  fout << "\t\t\"dump_mode\":" << dump_mode << ",\n";
  fout << "\t\t\"path\":\"" << dump_data_path << "\",\n";
  fout << "\t\t\"net_name\":\"\",\n";
  fout << "\t\t\"input_output\":" << input_output_mode << ",\n";
  fout << "\t\t\"kernels\":" << kernels << "\n";
  fout << "\t}\n"
       << "}\n";
  fout.close();
#ifndef _WIN32
  if (setenv("MINDSPORE_DUMP_CONFIG", json_file.c_str(), 1)) {
    MS_LOG(ERROR) << "set env for dump config failed.";
    return RET_ERROR;
  }
#else
  if (putenv(("MINDSPORE_DUMP_CONFIG=" + json_file).c_str())) {
    MS_LOG(ERROR) << "set env for dump config failed.";
    return RET_ERROR;
  }
#endif
  std::string current_path;
  std::string benchmark_file;
  char *benchmark_path = std::getenv("BENCHMARK_PATH");
  if (benchmark_path == nullptr) {
    MS_LOG(DEBUG) << "No BENCHMARK_PATH, export BENCHMARK_PATH or use the default one.";
    auto cwd = getcwd(nullptr, 0);
    if (cwd == nullptr) {
      MS_LOG(ERROR) << "Get current work path failed.";
      return RET_ERROR;
    }
    current_path = std::string(cwd) + "/";
    std::string relative_path = "../../benchmark/benchmark";
    benchmark_file = current_path + relative_path;
  } else {
    benchmark_file = benchmark_path;
  }
  benchmark_file = nnie::RealPath(benchmark_file.c_str());
  if (benchmark_file.empty()) {
    MS_LOG(ERROR) << "Get realpath failed, benchmark path is" << benchmark_path;
    return RET_ERROR;
  }
  std::string model_file = current_path + model_name;
  char buf[1024] = {0};
  for (auto in_data_file : in_data_files) {
    std::string result;
    std::string cmd = benchmark_file + " --modelFile=" + model_file + " --inDataFile=" + in_data_file;
    MS_LOG(DEBUG) << "begin to run benchmark: " << cmd;
    auto fp = popen(cmd.c_str(), "r");
    if (fp != nullptr) {
      while (fgets(buf, 1024, fp) != nullptr) {
        result += buf;
      }
    }
    pclose(fp);
    if (result.find("Success") == std::string::npos) {
      MS_LOG(ERROR) << "Run benchmark failed." << result;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS ParseAttrFromFileName(const std::string &file_name, std::string *data_type, size_t *tensor_idx,
                             std::vector<int32_t> *shape, std::string *format) {
  // file_name = op_name + "_" + file_type + "_" + idx + "_shape_" + shape + "_" data_type + "_" + format + ".bin";
  std::string sub_str = file_name.substr(file_name.find("_output_") + 8);
  std::string idx_str = sub_str.substr(0, sub_str.find("_"));
  *tensor_idx = std::stoi(idx_str);
  sub_str = sub_str.substr(0, sub_str.rfind("_"));
  *data_type = sub_str.substr(sub_str.rfind("_") + 1);

  *format = file_name.substr(file_name.rfind("_") + 1, file_name.rfind(".bin") - file_name.rfind("_") - 1);
  std::string shape_str = sub_str.substr(sub_str.find("_shape_") + 7, sub_str.rfind("_") - sub_str.find("_shape_") - 7);
  while (!shape_str.empty()) {
    auto dim_pos = shape_str.find("_");
    if (dim_pos != std::string::npos) {
      shape->push_back(std::stoi(shape_str.substr(0, dim_pos)));
    } else {
      shape->push_back(std::stoi(shape_str));
      break;
    }
    shape_str = shape_str.substr(dim_pos + 1);
  }
  return RET_OK;
}

STATUS GenerateCustomData(const std::map<std::string, std::vector<int>> &custom_names,
                          const std::string &dump_data_path, const std::string &custom_data_path) {
  for (auto pair : custom_names) {
    std::string name = pair.first;
    std::vector<int> index = pair.second;
    for (auto idx : index) {
      bool found = false;
      DIR *dirp = opendir(dump_data_path.c_str());
      if (dirp == nullptr) {
        MS_LOG(ERROR) << "Find file failed in path " << dump_data_path;
        return RET_ERROR;
      }
      size_t file_count = 0;
      struct dirent *filefind;
      while ((filefind = readdir(dirp)) != nullptr) {
        if (file_count++ > kMaxLineCount) {
          std::cerr << "the file count is exceeds the maximum range 9999.";
          return RET_ERROR;
        }
        std::string file_name = filefind->d_name;
        if (file_name.find(name + "_") == std::string::npos ||
            file_name.find("_output_" + std::to_string(idx)) == std::string::npos) {
          continue;
        }
        found = true;
        std::string file_path = dump_data_path + file_name;
        std::ifstream fin(file_path, std::ifstream::in | std::ios::binary);
        if (!fin.good() || !fin.is_open()) {
          MS_LOG(ERROR) << "open file failed: " << file_path;
          return RET_ERROR;
        }
        fin.seekg(0, std::ios::end);
        auto size = fin.tellg();
        char *buf = new (std::nothrow) char[size];
        if (buf == nullptr) {
          MS_LOG(ERROR) << "new char[] failed.";
          return RET_ERROR;
        }
        fin.seekg(0, std::ios::beg);
        fin.read(buf, size);
        fin.close();
        // parse datatype and idx of tensor from file name.
        std::string data_type;
        size_t tensor_idx;
        std::vector<int32_t> shape;
        std::string format;
        if (ParseAttrFromFileName(file_name, &data_type, &tensor_idx, &shape, &format) != RET_OK) {
          MS_LOG(ERROR) << "Parse attr from file name failed.";
          return RET_ERROR;
        }
        int32_t ret = 0;
        replace(name.begin(), name.end(), '_', '-');
        if (data_type == "Float32") {
          ret = TransBinDataToTxt<float>(buf, size, format, shape, custom_data_path, name, tensor_idx);
        } else if (data_type == "Int32") {
          ret = TransBinDataToTxt<int32_t>(buf, size, format, shape, custom_data_path, name, tensor_idx);
        } else {
          MS_LOG(ERROR) << "Unsupported data type.";
          return RET_ERROR;
        }
        delete[] buf;
        if (ret != RET_OK) {
          MS_LOG(ERROR) << "generate custom data failed.";
          return RET_ERROR;
        }
      }
      if (!found) {
        MS_LOG(ERROR) << "Does not find output data file of node: " << name;
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

STATUS GenerateCustomLayerOutputData(const api::FuncGraphPtr &func_graph, const std::string &wk_config,
                                     const std::map<std::string, std::vector<int>> &custom_names) {
  string wk_directory;
  const size_t last_slash_idx = wk_config.rfind('/');  // windows下得改为‘\\’
  if (std::string::npos != last_slash_idx) {
    wk_directory = wk_config.substr(0, last_slash_idx + 1);
  } else {
    wk_directory = "./";
  }
  // generate input data from images.
  std::vector<std::vector<int>> inputs_shape;
  if (GetInputsShape(func_graph, &inputs_shape) != RET_OK) {
    MS_LOG(ERROR) << "Graph Inputs Shape.";
    return RET_ERROR;
  }
  std::vector<std::vector<std::vector<float>>> batch_inputs;
  auto ret = ProcessInputsData(inputs_shape, wk_config, &batch_inputs);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Generate input data failed from image list.";
    return RET_ERROR;
  }
  // generate input data files
  std::string model_name = "model.ms";
  auto nnie_model_name = std::getenv("NNIE_MODEL_NAME");
  if (nnie_model_name == nullptr) {
    MS_LOG(DEBUG) << "No NNIE_MODEL_NAME, please export NNIE_MODEL_NAME or use the default one.";
  } else {
    model_name = nnie_model_name;
  }
  auto fmk_ptr = func_graph->get_attr("fmk");
  if (fmk_ptr == nullptr) {
    MS_LOG(ERROR) << "fmk_ptr is nullptr.";
    return RET_ERROR;
  }
  int fmk = GetValue<int>(fmk_ptr);
  std::vector<std::string> in_data_files;
  if (GenerateInputData(inputs_shape, fmk, batch_inputs, model_name, wk_directory, &in_data_files) != RET_OK) {
    MS_LOG(ERROR) << "Generate input data failed.";
    return RET_ERROR;
  }
  // run benchmark
  if (GenerateDumpDataByBenchmark(model_name, in_data_files, custom_names, wk_directory) != RET_OK) {
    MS_LOG(ERROR) << "Generate dump data failed.";
    return RET_ERROR;
  }

  // generate custom data
  std::string custom_data_path = wk_directory + "custom_data/";
  if (ACCESS(custom_data_path.c_str(), 0) == 0 && !RemoveDir(custom_data_path)) {
    MS_LOG(ERROR) << "The custom data path is exist and rmdir failed: " << strerror(errno);
    return RET_ERROR;
  }
#ifndef _WIN32
  if (mkdir(custom_data_path.c_str(), S_IRWXU | S_IRGRP | S_IROTH | S_IXOTH)) {
    MS_LOG(ERROR) << "mkdir custom_data failed.";
    return RET_ERROR;
  }
#else
  if (mkdir(custom_data_path.c_str())) {
    MS_LOG(ERROR) << "mkdir custom_data failed.";
    return RET_ERROR;
  }
#endif
  std::string dump_data_path = wk_directory + "dump_data/";
  DIR *dirp = opendir(dump_data_path.c_str());
  if (dirp == nullptr) {
    MS_LOG(ERROR) << "Find file failed in path " << dump_data_path;
    return RET_ERROR;
  }
  struct dirent *filefind;
  while ((filefind = readdir(dirp)) != nullptr) {
    std::string data_path = dump_data_path + filefind->d_name;
    struct stat s_buf;
    stat(data_path.c_str(), &s_buf);
    if (S_ISDIR(s_buf.st_mode) && std::string(filefind->d_name) != "." && std::string(filefind->d_name) != "..") {
      data_path += "/";
      if (GenerateCustomData(custom_names, data_path, custom_data_path) != RET_OK) {
        MS_LOG(ERROR) << "Run generate custom data fail.";
        return RET_ERROR;
      }
    }
  }
  std::string input_data_path = wk_directory + "input_files/";
  if (!RemoveDir(input_data_path) || !RemoveDir(dump_data_path)) {
    MS_LOG(ERROR) << "remove input data or dumpt data failed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace opt
}  // namespace mindspore
