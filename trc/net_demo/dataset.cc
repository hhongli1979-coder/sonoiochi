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

#include "dataset.h"
#include <assert.h>
#include <string.h>
#include <arpa/inet.h>
#include <map>
#include <iostream>
#include <fstream>
#include <memory>
#include <filesystem>

using LabelId = std::map<std::string, int>;

char *ReadFile(const std::string &file, size_t *size) {
  assert(size != nullptr);
  std::string realPath(file);
  std::ifstream ifs(realPath);
  if (!ifs.good()) {
    std::cerr << "file: " << realPath << " does not exist";
    return nullptr;
  }

  if (!ifs.is_open()) {
    std::cerr << "file: " << realPath << " open failed";
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char[]> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    std::cerr << "malloc buf failed, file: " << realPath;
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

DataSet::~DataSet() {
  for (auto itr = train_data_.begin(); itr != train_data_.end(); ++itr) {
    auto ptr = std::get<0>(*itr);
    delete[] ptr;
  }
  for (auto itr = test_data_.begin(); itr != test_data_.end(); ++itr) {
    auto ptr = std::get<0>(*itr);
    delete[] ptr;
  }
}

int DataSet::Init(const std::string &data_base_directory, database_type type) {
  if (type == DS_CIFAR10_BINARY) {
    InitializeCifar10BinDatabase(data_base_directory);
  } else if (type == DS_MNIST_BINARY) {
    InitializeMNISTDatabase(data_base_directory);
  } else {  // DS_OTHER
    InitializeDatabase(data_base_directory + "/testing", &test_data_);
    InitializeDatabase(data_base_directory + "/training", &train_data_);
  }
  return 0;
}

void DataSet::InitializeDatabase(std::string dpath, std::vector<DataLabelTuple> *dataset) {
  size_t file_size = 0;
  auto vec = ReadFileList(dpath);
  if (vec.size() == 0) vec = ReadDir(dpath);
  for (const auto ft : vec) {
    int label;
    std::string file_name;
    std::tie(label, file_name) = ft;
    char *data = ReadFile(file_name, &file_size);
    DataLabelTuple data_entry = std::make_tuple(data, label);
    if ((data_size_ == 0) || (file_size == data_size_)) dataset->push_back(data_entry);
  }
}

void DataSet::InitializeCifar10BinDatabase(std::string dpath) {
  int total_data = 0;
  num_of_classes_ = 10;
  total_data += ReadCifar10File(dpath + "/data_batch_1.bin", &train_data_);
  total_data += ReadCifar10File(dpath + "/data_batch_2.bin", &train_data_);
  total_data += ReadCifar10File(dpath + "/data_batch_3.bin", &train_data_);
  total_data += ReadCifar10File(dpath + "/data_batch_4.bin", &train_data_);
  total_data += ReadCifar10File(dpath + "/data_batch_5.bin", &train_data_);

  total_data += ReadCifar10File(dpath + "/test_batch.bin", &test_data_);
}

void DataSet::InitializeMNISTDatabase(std::string dpath) {
  int total_data = 0;
  num_of_classes_ = 10;
  std::string train_pth = dpath + "/train";
  total_data += ReadMNISTFile(train_pth + "/train-images-idx3-ubyte",
                              train_pth + "/train-labels-idx1-ubyte", &train_data_);
  std::string test_pth = dpath + "/test";
  total_data += ReadMNISTFile(test_pth + "/t10k-images-idx3-ubyte", test_pth + "/t10k-labels-idx1-ubyte", &test_data_);
}

int DataSet::ReadCifar10File(const std::string &file, std::vector<DataLabelTuple> *dataset) {
  const size_t channels = 3;
  const size_t height = 32;
  const size_t width = 32;
  const size_t cStride = width * height;
  const size_t hStride = channels * width;

  std::string realPath(file);
  std::ifstream ifs(realPath);
  if (!ifs.good()) {
    std::cerr << "file: " << realPath << " does not exist";
    return 0;
  }

  if (!ifs.is_open()) {
    std::cerr << "file: " << realPath << " open failed";
    return 0;
  }

  ifs.seekg(0, std::ios::end);
  auto file_size = ifs.tellg();

  std::unique_ptr<unsigned char[]> chw_buffer(new unsigned char[file_size]);

  ifs.seekg(0, std::ios::beg);
  ifs.read(reinterpret_cast<char *>(chw_buffer.get()), file_size);
  ifs.close();

  auto data_size = file_size / 3073;

  for (std::size_t i = 0; i < data_size; ++i) {
    std::unique_ptr<float[]> hwc_bin_image(new (std::nothrow) float[height * width * channels]);

    int data_start = i * 3073;
    int label = static_cast<int>(chw_buffer[data_start]);

    data_start++;
    for (size_t h = 0; h < height; h++) {
      for (size_t w = 0; w < width; w++) {
        for (size_t c = 0; c < channels; c++) {
          hwc_bin_image[h * hStride + w * channels + c] =
            (static_cast<float>(chw_buffer[data_start + c * cStride + h * width + w])) / 255.0;
        }
      }
    }
    DataLabelTuple data_entry = std::make_tuple(reinterpret_cast<char *>(hwc_bin_image.release()), label);
    dataset->push_back(data_entry);
  }
  return data_size;
}

int DataSet::ReadMNISTFile(const std::string &ifile_name, const std::string &lfile_name,
                           std::vector<DataLabelTuple> *dataset) {
  std::ifstream lfile(lfile_name, std::ios::binary);
  assert(lfile.is_open());

  std::ifstream ifile(ifile_name, std::ios::binary);
  assert(ifile.is_open());

  int magic_number = 0;
  lfile.read(reinterpret_cast<char *>(&magic_number), sizeof(magic_number));
  magic_number = ntohl(magic_number);
  if (magic_number != 2049) {
    std::cout << "Invalid MNIST label file!" << std::endl;
    return 0;
  }

  int number_of_labels = 0;
  lfile.read(reinterpret_cast<char *>(&number_of_labels), sizeof(number_of_labels));
  number_of_labels = ntohl(number_of_labels);

  ifile.read(reinterpret_cast<char *>(&magic_number), sizeof(magic_number));
  magic_number = ntohl(magic_number);
  if (magic_number != 2051) {
    std::cout << "Invalid MNIST image file!" << std::endl;
    return 0;
  }

  int number_of_images = 0;
  ifile.read(reinterpret_cast<char *>(&number_of_images), sizeof(number_of_images));
  number_of_images = ntohl(number_of_images);

  int n_rows = 0;
  ifile.read(reinterpret_cast<char *>(&n_rows), sizeof(n_rows));
  n_rows = ntohl(n_rows);

  int n_cols = 0;
  ifile.read(reinterpret_cast<char *>(&n_cols), sizeof(n_cols));
  n_cols = ntohl(n_cols);

  if (number_of_labels != number_of_images) {
    std::cout << "number of records in labels and images files does not match" << std::endl;
    return 0;
  }

  int image_size = n_rows * n_cols;
  unsigned char labels[number_of_labels];
  unsigned char data[image_size];
  lfile.read(reinterpret_cast<char *>(labels), number_of_labels);

  for (int i = 0; i < number_of_labels; ++i) {
    std::unique_ptr<float[]> hwc_bin_image(new (std::nothrow) float[32 * 32]);
    ifile.read(reinterpret_cast<char *>(data), image_size);

    for (size_t r = 0; r < 32; r++) {
      for (size_t c = 0; c < 32; c++) {
        if (r < 2 || r > 29 || c < 2 || c > 29)
          hwc_bin_image[r * 32 + c] = 0.0;
        else
          hwc_bin_image[r * 32 + c] = (static_cast<float>(data[(r - 2) * 28 + (c - 2)])) / 255.0;
      }
    }
    DataLabelTuple data_entry = std::make_tuple(reinterpret_cast<char *>(hwc_bin_image.release()), labels[i]);
    dataset->push_back(data_entry);
  }
  return number_of_labels;
}

std::vector<FileTuple> DataSet::ReadFileList(std::string dpath) {
  std::vector<FileTuple> vec;
  std::ifstream ifs(dpath + "/file_list.txt");
  int label;
  std::string file_name;
  if (ifs.is_open()) {
    while (!ifs.eof()) {
      ifs >> label >> file_name;
      vec.push_back(make_tuple(label, file_name));
    }
  }
  return vec;
}

std::vector<FileTuple> DataSet::ReadDir(const std::string dpath) {
  std::vector<FileTuple> vec;
  LabelId label_id;
  int class_id = 0;
  int class_label = 0;
  bool base_label_on_dir_name = false;
  {
    int number_of_sub_dirs = 0;
    int max_sub_dir_name = 0;
    std::filesystem::directory_iterator dir(dpath);
    for (const auto p : dir) {
      if (p.is_directory()) {
        number_of_sub_dirs++;
        std::string path = p.path().stem().string();
        if (strspn(path.c_str(), "0123456789") != path.size()) break;
        int cid = atoi(path.c_str());
        if (cid > max_sub_dir_name) max_sub_dir_name = cid;
      }
    }
    if (max_sub_dir_name + 1 <= number_of_sub_dirs) {
      printf("Using dir name for labeling %d classes\n", number_of_sub_dirs);
      base_label_on_dir_name = true;
      ;
      num_of_classes_ = number_of_sub_dirs;
    }
  }
  std::filesystem::directory_iterator dir(dpath);
  for (const auto p : dir) {
    if (p.is_directory()) {
      std::string path = p.path().stem().string();
      auto label = label_id.find(path);
      if (label == label_id.end()) {
        if (base_label_on_dir_name) class_id = atoi(path.c_str());
        label_id[path] = class_id;
        class_label = class_id;
        if (!base_label_on_dir_name) num_of_classes_ = ++class_id;
      } else {
        class_label = label->second;
      }
      std::filesystem::directory_iterator ndir(dpath + "/" + path);
      for (const auto np : ndir) {
        if (np.path().extension().string() == ".bin" || np.path().extension().string() == ".fp32") {
          std::string entry =
            dpath + "/" + np.path().parent_path().stem().string() + "/" + np.path().filename().string();
          FileTuple ft = make_tuple(class_label, entry);
          vec.push_back(ft);
        }
      }
    }
  }
  return vec;
}
