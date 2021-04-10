//
// Created by meng on 3/31/21.
//
#include <iostream>
#include "bert_train.h"
#include "lenet_train.h"
#include "util.h"
int main() {
//  std::cout << "----------begin train lenet-------" << std::endl;
//  std::string lenet_ms_file = "/home/meng/zj10/fl/mindspore/mindspore/lite/lenet_train.mindir.ms";
//  std::string lenet_data_input =
//    "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/test/resources/data_bin_new/f0049_32/"
//    "f0049_32_bn_11_train_data.bin";
//  std::string lenet_label_input =
//    "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/test/resources/data_bin_new/f0049_32/"
//    "f0049_32_bn_11_train_label.bin";
//
//  auto lenet_input_size = SetLenetInputs(lenet_data_input,lenet_label_input);
//  std::cout<< "total train size:"<< lenet_input_size<<std::endl;
//  auto session = CreateSession(lenet_ms_file);
//  auto status = TrainLenet(session, lenet_ms_file, 32, 2);
//  if (status != 0) {
//    std::cout << "train failed" << std::endl;
//  }
//  mindspore::session::TrainFeatureParam **feature;
//  int size = 0;
//  status = GetFeatures(session, &feature, &size);
//  if(status != 0) {
//    std::cout<< "get feature failed"<<std::endl;
//  }
//  std::cout << "get total features:" << size << std::endl;
//  for (int i = 0; i < size; i++) {
//    std::cout << "name:" << feature[i]->name << std::endl;
//  }
//  std::string lenet_test_data = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/test/resources/data_bin_new/f0049_32/f0049_32_bn_1_test_data.bin";
//  std::string lenet_test_label = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/test/resources/data_bin_new/f0049_32/f0049_32_bn_1_test_label.bin";
//
//  (void)SetLenetInputs(lenet_test_data,lenet_test_label);
//  std::cout<< "cal acc:"<< InferLenet(session) << std::endl;
//  auto infer_result = GetLenetInferRes(session);
//  for(auto infer_label:infer_result) {
//    std::cout<< "infer_label:"<< infer_label<<std::endl;
//  }
//  delete session;


  std::cout << "----------begin train bert-------" << std::endl;
  std::string vocab_file = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/vocab.txt";
  std::string train_file = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/0.tsv";
  std::string labels_file = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/label.tsv";
  auto train_data_size = SetBertInputs(train_file, vocab_file);
  std::cout << "total train data size:" << train_data_size << std::endl;
  if(train_data_size == -1) {
    std::cout<< "set bert inputs failed" << std::endl;
    return 0;
  }
  std::string ms_file = "/home/meng/zj10/fl/mindspore/mindspore/lite/albert.ms";
  int epoches = 2;
  int batch_size = 16;
  auto session = CreateSession(ms_file);
  auto status = TrainBert(session, ms_file, batch_size, epoches);
  if (status != 0) {
    std::cout << "train failed" << std::endl;
  }
//  auto size = 0;
//  status = GetFeatures(session, &feature, &size);
//  std::cout << "get total features:" << size << std::endl;
//  for (int i = 0; i < size; i++) {
//    std::cout << "name:" << feature[i]->name << std::endl;
//  }
  std::string input = "DI鎺у埗ME涓€鐩存槸鍚勭粍浠剁殑鏍囨潌鍟?;
  std::cout<<"infer result:"<< InferFromVocabFile(session,input,vocab_file) <<std::endl;
  delete session;
}