
#include <getopt.h>
#include <iostream>
#include <fstream>
#include <tuple>
#include <filesystem>
#include <map>
#include "include/train_session.h"
#include "include/train_model.h"
#include "include/ms_tensor.h"
#include "include/context.h"
#include "math.h"

using DataLabelTuple = std::tuple<char *, int>;
using FileTuple = std::tuple<int, std::string>;
using LabelId = std::map<std::string, int>;

class NetRunner {
 public:
  int train();
  bool read_args(int argc, char *argv[]);
  int train_ut();

 private:
  float RelativeErr(int data_size, float *correct_data, float *output_data);
  void usage();
  char *ReadFile(const std::string &file, size_t *size) const;
  int  ReadCifar10File(const std::string &file, std::vector<DataLabelTuple> &dataset);
  void InitializeDatabase(std::string dpath, std::vector<DataLabelTuple> &dataset);
  void InitializeCifar10BinDatabase(std::string dpath, 
		                    std::vector<DataLabelTuple> &train_dataset, 
		                    std::vector<DataLabelTuple> &test_dataset );
  std::vector<mindspore::tensor::MSTensor *> SearchOutputs(
    const char *str, std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>> map) const;
  mindspore::tensor::MSTensor *SearchOutputsForSize(mindspore::session::TrainSession *session, size_t size) const;
  std::vector<int> FillData(std::vector<mindspore::tensor::MSTensor *> inputs,
               const std::vector<DataLabelTuple> &dataset, bool is_train_set) const;
  float CheckAccuracy(mindspore::session::TrainSession *session) const;
  void FigureInputs(std::vector<mindspore::tensor::MSTensor *> inputs);
  std::vector<FileTuple> ReadFileList(std::string dpath);
  std::vector<FileTuple> ReadDir(const std::string dpath);
  
  const std::string test_path = "testing";
  const std::string train_path = "training";
  int epochs = 100;
  std::string fb_name = "hcdemo_train.fb";
  std::string data_dir;
  std::vector<DataLabelTuple> train_set;
  std::vector<DataLabelTuple> test_set;
  LabelId label_id;
  size_t data_size;
  size_t batch_size;
  int data_index = 0;
  int label_index = -1;
  int num_of_classes = 0;
  float const_data = 0;
  float const_flag = false;
  bool eval_mode = false;
};

char *NetRunner::ReadFile(const std::string &file, size_t *size) const {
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

int NetRunner::ReadCifar10File(const std::string &file, std::vector<DataLabelTuple> &dataset) {
  const size_t channels = 3;
  const size_t height   = 32;
  const size_t width    = 32;
  const size_t cStride = width * height;
  const size_t hStride = channels*width;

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
  ifs.read((char*)(chw_buffer.get()), file_size);
  ifs.close();

  auto data_size = file_size/3073;

  for(std::size_t i = 0; i < data_size; ++i){
    std::unique_ptr<float[]> hwc_bin_image(new (std::nothrow) float[height*width*channels]);

    int data_start = i * 3073;
    int label = int(chw_buffer[data_start]);

    data_start++;
    // memcpy((char*)chw_bin_image, &(buffer[i * 3073 + 1]), channels*height*width*sizeof(float));
    for(size_t h = 0; h < height; h++){
      for(size_t w = 0; w < width; w++){
        for(size_t c = 0; c < channels; c++){
          hwc_bin_image[h*hStride + w*channels + c] = ((float)(chw_buffer[data_start + c*cStride + h*width + w]))/255.0;
        }
      }
    }
    DataLabelTuple data_entry = std::make_tuple((char*)(hwc_bin_image.release()), label);
    dataset.push_back(data_entry);
  }
  return data_size;
}

void NetRunner::FigureInputs(std::vector<mindspore::tensor::MSTensor *> inputs) {
  assert(inputs.size() >= 1);
  if (inputs.size() == 2) {
    if (inputs[0]->Size() > inputs[1]->Size()) {
      data_index = 0;
      label_index = 1;
    } else {
      data_index = 1;
      label_index = 0;
    }
  }
  batch_size = inputs[data_index]->shape()[0];
  data_size = inputs[data_index]->Size() / batch_size;  // in bytes
}

std::vector<FileTuple> NetRunner::ReadFileList(std::string dpath) {
  std::vector<FileTuple> vec;
  std::string dir_path = data_dir + "/" + dpath;
  std::ifstream ifs(dir_path + "/file_list.txt");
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

std::vector<FileTuple> NetRunner::ReadDir(const std::string dpath) {
  std::string dir_path = data_dir + "/" + dpath;
  std::filesystem::directory_iterator dir(dir_path);
  std::vector<FileTuple> vec;
  int class_id = 0;
  int class_label = 0;
  for (const auto p : dir) {
    if (p.is_directory()) {
      std::string path = p.path().stem().string();
      auto label = label_id.find(path);
      if (label == label_id.end()) {
        label_id[path] = class_id;
        class_label = class_id;
        class_id++;
        num_of_classes = class_id;
      } else {
        class_label = label->second;
      }
      std::filesystem::directory_iterator ndir(dir_path + "/" + path);
      for (const auto np : ndir) {
        if (np.path().extension().string() == ".bin") {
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

void NetRunner::InitializeDatabase(std::string dpath, std::vector<DataLabelTuple> &dataset) {
  size_t file_size = 0;
  std::string dir_name;
  auto vec = ReadFileList(dpath);
  if (vec.size() == 0) vec = ReadDir(dpath);
  for (const auto ft : vec) {
    int label;
    std::string file_name;
    std::tie(label, file_name) = ft;
    char *data = ReadFile(data_dir + "/" + file_name, &file_size);
    DataLabelTuple data_entry = std::make_tuple(data, label);
    if (file_size == data_size) dataset.push_back(data_entry);
  }
}

void NetRunner::InitializeCifar10BinDatabase(std::string dpath, 
		                             std::vector<DataLabelTuple> &train_ds, 
					     std::vector<DataLabelTuple> &test_ds) {
  int total_data=0;
  num_of_classes = 10;
  total_data += ReadCifar10File(dpath + "/data_batch_1.bin", train_ds);
  total_data += ReadCifar10File(dpath + "/data_batch_2.bin", train_ds);
  total_data += ReadCifar10File(dpath + "/data_batch_3.bin", train_ds);
  total_data += ReadCifar10File(dpath + "/data_batch_4.bin", train_ds);
  total_data += ReadCifar10File(dpath + "/data_batch_5.bin", train_ds);

  total_data += ReadCifar10File(dpath + "/test_batch.bin", test_ds);
}

mindspore::tensor::MSTensor *NetRunner::SearchOutputsForSize(mindspore::session::TrainSession *session,
                                                             size_t size) const {
  auto outputs = session->GetOutputs();  // session->GetOutputs();session->GetOutputs();
  for (auto it = outputs.begin(); it != outputs.end(); ++it) {
    if (it->second->ElementsNum() == size) return it->second;
  }
  std::cout <<  "Model does not have an output tensor with size " << size << std::endl;
  return nullptr;
}

std::vector<mindspore::tensor::MSTensor *> NetRunner::SearchOutputs(
  const char *str, std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>> map) const {
  for (const auto tuple : map) {
    if ((tuple.first).find(str) != std::string::npos) return tuple.second;
  }
  std::vector<mindspore::tensor::MSTensor *> empty_ret;
  return empty_ret;
}

std::vector<int> NetRunner::FillData(std::vector<mindspore::tensor::MSTensor *> inputs,
                        const std::vector<DataLabelTuple> &dataset, bool is_train_set=false) const {
  std::vector<int> labels_vec;
  static unsigned int idx = 1;
  int total_size = dataset.size();
  char *data = reinterpret_cast<char *>(inputs.at(data_index)->MutableData());
  assert(total_size > 0);
  for (int i = 0; i < batch_size; i++) {
    if (is_train_set) {
      idx = (idx + i) % total_size;
    } else {
      idx = (idx * 61 + 773) % total_size;  // rand()%total_size;
    }
    int label = 0;
    char *data_ = nullptr;
    if (!const_flag) {
      std::tie(data_, label) = dataset[idx];
      memcpy(data + i * data_size, data_, data_size);
    } else {
      float *float_data = reinterpret_cast<float *>(data);
      std::fill(float_data, float_data + batch_size * data_size / sizeof(float), const_data);
    }
    labels_vec.push_back(label);
  }

  if (label_index != -1) {
    if (inputs.at(label_index)->ElementsNum() == batch_size) {  // sparse
      auto labels = reinterpret_cast<int *>(inputs.at(label_index)->MutableData());
      for (int i = 0; i < batch_size; i++)  labels[i] = labels_vec[i];
    } else {
      auto labels = reinterpret_cast<float *>(inputs.at(label_index)->MutableData());
      std::fill(labels, labels + inputs.at(label_index)->ElementsNum(), 0.f);
      for (int i = 0; i < batch_size; i++) labels[i * num_of_classes + labels_vec[i]] = 1.0;
    }
  }
  return labels_vec;
}

float NetRunner::CheckAccuracy(mindspore::session::TrainSession *session) const {
  float accuracy = 0.0;
  auto inputs = session->GetInputs();
  int tests = test_set.size() / batch_size;

  session->Eval();
  for (int i = 0; i < tests; i++) {
    auto labels = FillData(inputs, test_set, true);
    session->RunGraph();
    auto outputsv = SearchOutputsForSize(session, batch_size * num_of_classes);
    assert(outputsv != nullptr);
    auto scores = reinterpret_cast<float *>(outputsv->MutableData());
    for (int b = 0; b < batch_size; b++) {
      int max_idx = 0;
      float max_score = scores[num_of_classes * b];
      for (int c = 0; c < num_of_classes; c++) {
        if (scores[num_of_classes * b + c] > max_score) {
          max_score = scores[num_of_classes * b + c];
          max_idx = c;
        }
      }
      if (labels[b] == max_idx) accuracy += 1.0;
    }
  }
  accuracy /= static_cast<float>(batch_size * tests);
  session->Train();
  return accuracy;
}

int NetRunner::train() {
  size_t fb_size = 0;
  auto fb = ReadFile(fb_name, &fb_size);
  assert(fb_size != 0);
  assert(fb != nullptr);

  auto model = mindspore::lite::TrainModel::Import(fb, fb_size);
  assert(model != nullptr);

  auto context = new mindspore::lite::Context;
  context->device_type_ = mindspore::lite::DT_CPU;
  context->cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context->thread_num_ = 1;
  auto session = mindspore::session::TrainSession::CreateSession(context);
  assert(nullptr != session);
  auto ret = session->CompileTrainGraph(model);
  assert(ret == 0);
  auto inputs = session->GetInputs();
  FigureInputs(inputs);
  std::cout << "data size: " << data_size << "\nbatch size: " << batch_size << "\n";
  if (data_dir.find(std::string("cifar")) != std::string::npos)
    InitializeCifar10BinDatabase(data_dir, train_set, test_set);
  else if (!const_flag) {
    InitializeDatabase(test_path, test_set);
    if (eval_mode == false) 
      InitializeDatabase(train_path, train_set);
  }
  if (eval_mode == false) {
    session->Train();
    float min_loss = 2.;
    float max_acc = 0.;
    float last_loss_acc = min_loss;
    for (int i = 0; i < epochs; i++) {
      FillData(inputs, train_set);
      session->RunGraph();
      auto outputsv = SearchOutputsForSize(session, 1);  // Search for Loss which is a single value tensor

      if (outputsv != nullptr) {
        auto loss = reinterpret_cast<float *>(outputsv->MutableData());
        if (i%10 == 9)
          printf("%d: Loss is %f [min=%f] max_acc=%f\n", i + 1, loss[0], min_loss, max_acc);
        if (min_loss > loss[0]) {
          min_loss = loss[0];
          if ((i > 9*epochs / 10) || (last_loss_acc/min_loss >= 10)) {
            last_loss_acc = min_loss;

            float acc = CheckAccuracy(session);
            if (max_acc < acc) max_acc = acc;
            printf("accuracy = %f max accuracy=%f\n", acc, max_acc);
          }
        }
      }
      // CheckAccuracy(session, database);
    }
  }

  float acc = CheckAccuracy(session);
  printf("accuracy = %f\n", acc);
  if (!eval_mode) {
    if (epochs > 0) {
      char *buf = new char[fb_size + 1];
      assert(session->ExportToBuf(buf, &fb_size) != NULL);
      std::string path = fb_name.substr(0, fb_name.find_last_of('.')) + "_trained_" + std::to_string(epochs) + ".fb";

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
  std::cout << "Usage: net_runner -f<flatbuffer_file> -e <num_of_training_epochs>"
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



float NetRunner::RelativeErr(int data_size, float *correct_data, float *output_data) {
  float diffSum = 0.0f;
  float sum = 0.0f;
  for (int i = 0; i < data_size; i++) {
    sum += std::abs(correct_data[i]);
  }
  for (int i = 0; i < data_size; i++) {
    float diff = std::abs(output_data[i] - correct_data[i]);
    diffSum += diff;
  }
  float error = diffSum / sum;
  return error;
}

int NetRunner::train_ut() {
  size_t fb_size = 0;
  auto fb = ReadFile(fb_name, &fb_size);
  assert(fb_size != 0);
  assert(fb != nullptr);

  auto model = mindspore::lite::TrainModel::Import(fb, fb_size);
  assert(model != nullptr);

  auto context = new mindspore::lite::Context;
  context->device_type_ = mindspore::lite::DT_CPU;
  context->cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context->thread_num_ = 1;
  auto session = mindspore::session::TrainSession::CreateSession(context);
  assert(nullptr != session);
  auto ret = session->CompileTrainGraph(model);
  assert(ret == 0);
  auto inputs = session->GetInputs();
  
  
  num_of_classes=10;
  

#if 0
  size_t size_in1;
  char *in1 = ReadFile("/home/haim/git-proj/ut_ms/train_io/bn_input1.bin", &size_in1);
  size_t size_in2;
  char *in2 = ReadFile("/home/haim/git-proj/ut_ms/train_io/bn_input2.bin", &size_in2);
  size_t size_in3;
  char *in3 = ReadFile("/home/haim/git-proj/ut_ms/train_io/bn_input3.bin", &size_in3);
  size_t size_in4;
  char *in4 = ReadFile("/home/haim/git-proj/ut_ms/train_io/bn_input4.bin", &size_in4);
  size_t size_in5;
  char *in5 = ReadFile("/home/haim/git-proj/ut_ms/train_io/bn_input5.bin", &size_in5);

  inputs = session->GetInputs();
  session->Eval();
  char *data1 = reinterpret_cast<char *>(inputs.at(0)->MutableData());
  memcpy(data1, in1 , size_in1);

  char *data2 = reinterpret_cast<char *>(inputs.at(1)->MutableData());
  memcpy(data2, in2 , size_in2);

  char *data3 = reinterpret_cast<char *>(inputs.at(2)->MutableData());
  memcpy(data3, in3 , size_in3);

  char *data4 = reinterpret_cast<char *>(inputs.at(3)->MutableData());
  memcpy(data4, in4 , size_in4);

  char *data5 = reinterpret_cast<char *>(inputs.at(4)->MutableData());
  memcpy(data5, in5 , size_in5);

  session->RunGraph();

  

#else
FigureInputs(inputs);
  size_t size_in1;
  char *in1 = ReadFile("/home/haim/git-proj/ut_ms/train_io/resnet_input1.bin", &size_in1);
  size_t size_in2;
  char *in2 = ReadFile("/home/haim/git-proj/ut_ms/train_io/resnet_input2.bin", &size_in2);
  size_t size_out1;
  float *out1 = (float *)ReadFile("/home/haim/git-proj/ut_ms/train_io/resnet_output1.bin", &size_out1);
  size_t size_out2;
  float *out2 = (float *)ReadFile("/home/haim/git-proj/ut_ms/train_io/resnet_output2.bin", &size_out2);
 

  session->Eval();
  char *data = reinterpret_cast<char *>(inputs.at(data_index)->MutableData());
  inputs = session->GetInputs();
  data = reinterpret_cast<char *>(inputs.at(data_index)->MutableData());
  memcpy(data, in1 , size_in1);
  session->RunGraph();


  auto outputsv = session->GetOutputByTensorName("707");
  auto scores = reinterpret_cast<float *>(outputsv->MutableData());

  float err_eval = RelativeErr(batch_size * num_of_classes, out2, scores);

  session->Train();
  inputs = session->GetInputs();
  data = reinterpret_cast<char *>(inputs.at(data_index)->MutableData());
  memcpy(data, in1 , size_in1);
  char *data2 = reinterpret_cast<char *>(inputs.at(label_index)->MutableData());
  memcpy(data2, in2 , size_in2);
  session->RunGraph();

  session->Eval();
  inputs = session->GetInputs();
  data = reinterpret_cast<char *>(inputs.at(data_index)->MutableData());
  memcpy(data, in1 , size_in1);
  session->RunGraph();


  outputsv = session->GetOutputByTensorName("707");
  scores = reinterpret_cast<float *>(outputsv->MutableData());

  float err_train = RelativeErr(batch_size * num_of_classes, out1, scores);
  printf("err_eval=%f err_train=%f\n", err_eval, err_train);

   char *buf = new char[fb_size + 1];
      assert(session->ExportToBuf(buf, &fb_size) != NULL);
      std::string path = fb_name.substr(0, fb_name.find_last_of('.')) + "_device_" + std::to_string(epochs) + ".fb";

      std::ofstream ofs(path);
      assert(true == ofs.good());
      assert(true == ofs.is_open());

      ofs.seekp(0, std::ios::beg);
      ofs.write(buf, fb_size);
      ofs.close();
#endif      
  return 0;
}


int main(int argc, char **argv) {
  NetRunner nr;

  if (nr.read_args(argc, argv))
    nr.train();
    //nr.train_ut();
  else
    return -1;
  return 0;
}
