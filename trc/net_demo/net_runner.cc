
#include <iostream>
#include <fstream>
#include <tuple>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <getopt.h>

#include "include/train_session.h"
#include "include/model.h"
#include "include/ms_tensor.h"
#include "include/context.h"

typedef std::tuple<char *, int> DataLabelTuple;
typedef std::tuple<int, std::string> FileTuple;

class NetRunner {
 public:
  int train();
  bool read_args(int argc, char *argv[]);

 private:
  void usage();
  char *ReadFile(const std::string &file, size_t *size);
  void InitializeDatabase();
  std::vector<mindspore::tensor::MSTensor *> SearchOutputs(
    const char *str, std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>> map);
  int FillTrainData(std::vector<mindspore::tensor::MSTensor *> inputs);
  int CheckAccuracy(mindspore::session::TrainSession *session);
  void FigureInputs(std::vector<mindspore::tensor::MSTensor *> inputs);
  std::vector<FileTuple> ReadFileList();
  std::vector<FileTuple> ReadDir();

  int epochs = 100;
  std::string fb_name = "hcdemo_train.fb";
  std::string data_dir;
  std::vector<DataLabelTuple> dataset;
  size_t data_size;
  size_t batch_size;
  int data_index;
  int label_index;
  float const_data;
  float const_flag = false;
  bool eval_mode = false;
};

char *NetRunner::ReadFile(const std::string &file, size_t *size) {
  assert(size != nullptr);
  std::string realPath(file);
  std::ifstream ifs(realPath);
  if (!ifs.good()) {
    std::cerr << "file: " << realPath << " is not exist";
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

void NetRunner::FigureInputs(std::vector<mindspore::tensor::MSTensor *> inputs) {
  assert(inputs.size() == 2);
  if (inputs[0]->Size() > inputs[1]->Size()) {
    data_index = 0;
    label_index = 1;
  } else {
    data_index = 1;
    label_index = 0;
  }
  batch_size = inputs[data_index]->shape()[0];
  data_size = inputs[data_index]->Size() / batch_size;  // in bytes
}

std::vector<FileTuple> NetRunner::ReadFileList() {
  std::vector<FileTuple> vec;
  std::ifstream ifs(data_dir + "/file_list.txt");
  int label;
  std::string file_name;
  if (ifs.is_open()) {
    while (!ifs.eof()) {
      ifs >> label >> file_name;
      std::cout << label << " " << file_name << "\n";
      vec.push_back(make_tuple(label, file_name));
    }
  }
  return vec;
}

std::vector<FileTuple> NetRunner::ReadDir() {
  int class_label = 0;
  std::vector<FileTuple> vec;
  struct dirent *class_folder, *file;
  DIR *dp = opendir(data_dir.c_str());
  assert(dp != nullptr);
  while ((class_folder = readdir(dp))) {
    if ((strcmp(".", class_folder->d_name) != 0) && (strcmp("..", class_folder->d_name) != 0) &&
        (class_folder->d_type == DT_DIR)) {
      std::string dir_name = class_folder->d_name;
      std::string path = data_dir + "/" + dir_name;
      DIR *ddp = opendir(path.c_str());
      assert(ddp != nullptr);
      while ((file = readdir(ddp))) {
        if (strstr(file->d_name, ".bin")) {
          std::string file_name = dir_name + "/" + file->d_name;
          FileTuple ft = make_tuple(class_label, file_name);
          vec.push_back(ft);
        }
      }
      closedir(ddp);
      class_label++;
    }
  }
  closedir(dp);
  return vec;
}

void NetRunner::InitializeDatabase() {
  size_t file_size = 0;
  struct dirent *class_folder, *file;
  std::string dir_name;
  std::vector<FileTuple> vec;
  vec = ReadFileList();
  if (vec.size() == 0) vec = ReadDir();
  for (auto ft : vec) {
    int label;
    std::string file_name;
    std::tie(label, file_name) = ft;
    DataLabelTuple data_entry = std::make_tuple(ReadFile(data_dir + "/" + file_name, &file_size), label);
    if (file_size == data_size) dataset.push_back(data_entry);
  }
}

std::vector<mindspore::tensor::MSTensor *> NetRunner::SearchOutputs(
  const char *str, std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>> map) {
  for (const auto tuple : map) {
    if ((tuple.first).find(str) != std::string::npos) return tuple.second;
  }
  std::vector<mindspore::tensor::MSTensor *> empty_ret;
  return empty_ret;
}

int NetRunner::FillTrainData(std::vector<mindspore::tensor::MSTensor *> inputs) {
  // mindspore::tensor::MSTensor* train_batch,
  // mindspore::tensor::MSTensor* train_labels) {
  static int idx = 1;

  char *data = reinterpret_cast<char *>(inputs.at(data_index)->MutableData());
  int *labels = reinterpret_cast<int *>(inputs.at(label_index)->MutableData());
  if (!const_flag) {
    int total_size = dataset.size();
    assert(total_size > 0);
    for (int i = 0; i < batch_size; i++) {
      // int idx = rand()%total_size;
      idx = (idx * 1111 + 773) % total_size;  // rand()%total_size;
      int label;
      char *data_;
      std::tie(data_, label) = dataset[idx];
      memcpy(data + i * data_size, data_, data_size);
      labels[i] = label;
    }
  } else {
    float *float_data = reinterpret_cast<float *>(data);
    std::fill(float_data, float_data + batch_size * data_size / sizeof(float), const_data);
    std::fill(labels, labels + batch_size, 0);
  }
  return 0;
}

int NetRunner::CheckAccuracy(mindspore::session::TrainSession *session) {
  float accuracy = 0.0;
  auto inputs = session->GetInputs();

  FillTrainData(inputs);
  session->eval();
  session->RunGraph();
  auto outputs = session->GetOutputs();
  // float* scores = nullptr;
  auto outputsv = (outputs.begin())->second;
  int num = outputsv.at(0)->ElementsNum() / batch_size;
  assert(outputsv.size() > 0);

  auto scores = reinterpret_cast<float *>(outputsv.at(0)->MutableData());
  auto labels = reinterpret_cast<int *>(inputs.at(label_index)->MutableData());
  for (int b = 0; b < batch_size; b++) {
    int max_idx = 0;
    float max_score = scores[0];
    for (int c = 0; c < num; c++) {
      if (scores[num * b + c] > max_score) {
        max_score = scores[num * b + c];
        max_idx = c;
      }
    }
    if (labels[b] == max_idx) accuracy += 1.0;
  }
  std::cout << "Accuracy is: " << accuracy / static_cast<float>(batch_size) << "\n";
  session->train();
  return 0;
}

int NetRunner::train() {
  size_t fb_size = 0;
  auto fb = ReadFile(fb_name, &fb_size);
  // auto fb = ReadFile("hcdemo_train.fb", &fb_size);
  assert(fb_size != 0);
  assert(fb != nullptr);

  auto model = mindspore::lite::Model::Import(fb, fb_size);
  assert(model != nullptr);

  auto context = new mindspore::lite::Context;
  context->device_ctx_.type = mindspore::lite::DT_CPU;
  context->cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context->thread_num_ = 1;
  auto session = new mindspore::session::TrainSession();
  assert(nullptr != session);
  session->Init(context);
  auto ret = session->CompileGraph(model);
  assert(ret == 0);
  auto inputs = session->GetInputs();
  FigureInputs(inputs);
  std::cout << "data size: " << data_size << "\nbatch size: " << batch_size << "\n";
  if (!const_flag) InitializeDatabase();
  if (eval_mode == false) {
    session->train();
    for (int i = 0; i < epochs; i++) {
      // auto inputs = session->GetInputs();
      FillTrainData(inputs);
      // Create Input Tensors -- Data And Labels
      session->RunGraph();
      auto outputs = session->GetOutputs();
      auto outputsv = SearchOutputs("SoftmaxCrossEntropy", outputs);
      if (outputsv.size() > 0) {
        auto loss = reinterpret_cast<float *>(outputsv.at(0)->MutableData());
        std::cout << "Loss is " << loss[0] << "\n";
      }
      // CheckAccuracy(session, database);
    }
  }
  session->eval();
  CheckAccuracy(session);
  if (!eval_mode) {
    if (epochs > 0) {
      char *buf = new char[fb_size + 1];
      assert(session->ExportToBuf(buf, &fb_size) != NULL);
      std::string path = fb_name.substr(0, fb_name.find_last_of('.') - 1) + "traind.fb";

      std::ofstream ofs(path);
      assert(true == ofs.good());
      assert(true == ofs.is_open());

      ofs.seekp(0, std::ios::beg);
      ofs.write(buf, fb_size);
      ofs.close();
    }
  }
  return 0;
}

void NetRunner::usage() {
  std::cout << "Usage: hcdemo -f<flatbuffer_file> -e <num_of_training_epochs>"
            << "-d <data_dir> -c <const value> -v (eval mode)\n";
}

bool NetRunner::read_args(int argc, char *argv[]) {
  int opt;
  while ((opt = getopt(argc, argv, "f:e:d:hc:v")) != -1) {
    switch (opt) {
      case 'f':
        fb_name = std::string(optarg);
        break;
      case 'e':
        epochs = atoi(optarg);
        break;
      case 'd':
        data_dir = std::string(optarg);
        break;
      case 'c':
        const_data = atof(optarg);
        const_flag = true;
        eval_mode = true;
        break;
      case 'v':
        eval_mode = true;
        break;
      case 'h':
      default:
        usage();
        return false;
    }
  }
  return true;
}

int main(int argc, char **argv) {
  NetRunner nr;

  if (nr.read_args(argc, argv))
    nr.train();
  else
    return -1;
  return 0;
}
