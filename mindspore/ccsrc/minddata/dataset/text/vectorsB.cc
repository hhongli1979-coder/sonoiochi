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

#include "minddata/dataset/text/vectorsB.h"
#include "minddata/dataset/core/tensor.h"

#include <fstream>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <algorithm>
#include <future>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <atomic>
#include <common.h>
#include <condition_variable>

//#include "debug/common.h"
//#ifndef ENABLE_ANDROID
//#include "utils/log_adapter.h"
//#else
//#include "mindspore/lite/src/common/log_adapter.h"
//#endif

namespace mindspore {
namespace dataset {

  // vectors的构造函数
  // 过程思路：是用BuildVectorsFromFile工具函数装载stoi，stovec，vectors
VectorsOp::VectorsOp(const std::string &file_path, std::function<MSTensorVec(MSTensorVec)> unknown_init = nullptr,
                 int64_t max_init) {
  BuildVectorsFromFile(file_path, max_init, '\n', 8, this->stoi, this->stovec, this->vectors);
  if (unknown_init != nullptr)
    this->unknown_init = unknown_init;
  else
    this->unknown_init = Tensor.empty(vec_dim);  // 根据张量维数来确定空的Tensor
}

// 根据单个str取出对应的张量
// 原理：stovec在一开始是空的，完全装载到内存里面的内容只有vectors和stoi。stovec会在调用GetTensorFrom的过程中被加入新的键值对
// 过程思路：
//      1. 检查token是否在stovec中，如果在就返回token对应的vector；否则token是以前从来没有访问过的，跳到（2）
//      2. 检查token是否在stoi中，如果在就根据下标从vectors里面找到token对应的vector，并将其组成键值对放入stovec中，然后返回vector；
//          否则就是token根本没有在本次加载的数据集子集中，跳到（3）
//      3. 返回unknown_init
Tensor VectorsOp::GetTensorFrom(const std::string token) {
  const auto &item = this->stovec.find(token);
  if (item != this->stovec.end()) {
    return item->second;
  }

  const auto &item_index = this->stoi.find(token);
  if (item_index != this->stoi.end()) {
    auto vector = this->vectors[item_index->second];
    this->stovec[token] = vector;
    return vector;
  }
  return this->unknown_init;
}

// 根据str向量获取二维张量，str向量里面的每一个字符串对应一个一维张量
// 过程思路：通过连续多次使用GetTensorFrom函数并将得到的张量组成二维张量达到`通过str向量寻找二维`张量的效果
static std::vector<Tensor> VectorsOp::GetVectors(const StringList &tokens) {
  std::vector<Tensor> vecs;
  for (const std::string item : tokens) {
    vecs.push_back(GetTensorFrom(item));
  }
  return vecs;
}

// 获取stovec的长度
size_t VectorsOp::Len() { return this->stovec.size(); }

// 获取stoi
// 原理：对stoi属性进行深拷贝
IndexMap VectorsOp::GetStoi() {
  IndexMap stoi_;
  stoi_.reserve(this->stoi.size());
  for (auto &item : this->stoi) {
    stoi_[item.first] = item.second;
  }
  return stoi_;
}

// 获得真正的数据行数，维数以及数据头的行数
// @para file_path：数据集的路径
// @para delimiter：分隔符
// @para max_vectors：本次加载的最大行数
// 原理：在没有获得张量维数时专注于获得张量维度：检查每一行的维度（如果为<=2表示是信息头，否则就是正常数据行。两者都可以获得维度）；
//           获得了维度后就专注于获得数据的行数。
std::tuple<int64_t, int64_t, int64_t> InferShape(const std::string &file_path, const char delimiter,
                                                 int64_t &max_vectors) {
  int64_t header_lines_counts = 0, lines_counts = 0, vec_dim = -1;
  int64_t word_counts = 0, real_lines_counts = 0;
  std::vector<std::string> str_vec;
  std::string line, word;

  std::ifstream file_in;
  file_in.open(file_path, std::ios::in);

  while (std::getline(file_in, line)) {
    str_vec.clear();
    word_counts = 0;

    if (vec_dim == -1) { // 说明还未获得张量维度，需要先遍历数据以便获得张量维度
      std::istringstream ss(line);
      std::getline(ss, word, delimiter); // 此时delimiter应该是'\n'，word是一行的所有字符串
      while (std::getline(ss, word, ' ')) { // 以空格为分隔符，将word中所有的数值以空格分隔的字符串分开
        str_vec.push_back(word);
        word_counts++;
      }
      if (str_vec.size() <= 2) { // 说明此行是信息头行，可以直接获得整个数据集的行数和列数
        header_lines_counts++;
        //////////////////
        // 此部分可能会有bug，如果信息头不只有一行的话
        lines_counts = (int64_t)std::stoi(str_vec[0].c_str());
        vec_dim = (int64_t)std::stoi(str_vec[1].c_str());
        real_lines_counts = std::min(max_vectors, lines_counts);  // 找到真正要取的行数
        return std::make_tuple(real_lines_counts, header_lines_counts, vec_dim);
        /////////////////
      } else if (str_vec.size() > 2) { // 说明此行是数据行，要将
        vec_dim = word_counts;
        lines_counts++;
      }
    } else { // 已获得张量的维度，现只需获得数据集的行数
      lines_counts++;
    }
    real_lines_counts = std::min(max_vectors, lines_counts);  // 找到真正要取的行数
    return std::make_tuple(real_lines_counts, header_lines_counts, vec_dim);
  }
}

// 找到每个数据段的分割点，便于多个线程取数据时能从分割点开始取
// @para unit_size：单位行数，每条线程至少处理的行数
// 过程思路：
//                1. 第一个while是先跳过所有的信息头部分
//                2. 在数值行中设置分割点
void InferOffsets(const std::string &file_path, int64_t real_lines_counts, int64_t header_lines_counts, int64_t unit_size,
                  std::vector<size_t> &offsets) {
  std::ifstream file_in;
  file_in.open(file_path, std::ios::in);

  while (header_lines_counts > 0) {
    file_in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    header_lines_counts--;
  }
  offsets.push_back(file_in.tellg());
  size_t offset = 0;
  while (file_in.ignore(std::numeric_limits<std::streamsize>::max(), '\n')) {
    offset++;
    if (offset % unit_size == 0) {
      offsets.push_back(file_in.tellg());
    }
  }
}

// 用于多线程里面每个线程取出部分数据
// 并且获取vectors
void GetTargetVectors(const std::string &file_path, size_t offset, const int64_t start_line, const int64_t end_line,
                      const int64_t vec_dim, const char delimiter, std::shared_ptr<StringList> tokens,
                      float *data_ptr) {
  std::ifstream file_in;
  file_in.open(file_path, std::ios::in);
  file_in.seekg(offset);

  // 取出所有行的token和vectors
  for (int64_t i = start_line; i < end_line; ++i) {
    std::string token;
    std::getline(file_in, token, ' ');  // 取出token
    tokens->push_back(token);
  }

  std::string vec_val;
  // int processed_characters_count;
  // 读取每一个张量的数值
  for (int64_t j = 0; j < vec_dim; j++) {
    file_in >> vec_val;
    // data_ptr[i * vector_dim + j] = converter.StringToFloat(tmp_str, strlen(tmp_str), &processed_characters_count);
    data_ptr[i * vec_dim + j] = atof(vec_val.c_str());
  }
  file_in >> std::ws;
}

// 用于装载stoi
void ConcatVectors(std::vector<std::shared_ptr<StringList>> units_tokens,
                                               const int64_t header_lines_counts, const int64_t real_lines_counts,
                                               IndexMap &stoi) {
  CHECK_FAIL_RETURN_UNEXPECTED(units_tokens.size() > 0, "There must be at least 1 chunk to concatenate!");
  stoi.reserve(real_lines_counts);

  int64_t count = header_lines_counts;
  for (size_t i = 0; i < units_tokens.size(); i++) {
    auto &subset_tokens = *units_tokens[i];
    for (size_t j = 0; j < subset_tokens.size(); j++) {
      const auto &token_index = stoi.find(subset_tokens[j]);
      if (token_index == stoi.end()) { // 如果没有找到就将它更新到stoi中
        stoi[std::move(subset_tokens[j])] = count;
      }
        //if (token_index != stoi_.end()) {
        //  dup_tokens.emplace_back(std::move(subset_tokens[j]));
        //} else {
        //  stoi_[std::move(subset_tokens[j])] = count;
        //}
      count++;
    }
  }
}

const int64_t THREAD_SIZE = 131072;
Status VectorsOp::BuildVectorsFromFile(const std::vector<std::string> &file_path, int64_t &max_init,
                                   const std::string delimiter_str, const int64_t cpu_counts, IndexMap &stoi,
                                   Tensor &vectors) {
  CHECK_FAIL_RETURN_UNEXPECTED(delimiter_str.size() == 1, "Only string delimeters of size 1 are supported.");
  std::cerr << "[INFO] Reading file " << file_path << std::endl;

  // 用InferShape完成对数据集的第一次处理：获得张量维数、信息头行数和要取的数据行数
  const char delimiter = delimiter.at(0);
  int64_t real_lines_counts, header_lines_counts, vec_dim;
  int64_t max_vectors_ = this->max_vectors;
  std::tie(real_lines_counts, header_lines_counts, vec_dim) = InferShape(file_path, delimiter, max_vectors_);
  if (real_lines_counts < this->max_vectors) {
    std::cerr << "[INFO] `max_vectors`: " << this->max_vectors << " is out of scope. `max_vectors` is modified to " << real_lines_counts << std::endl;
    this->max_vectors = real_lines_counts;
  }

  // 获取每个线程要处理的单位行数
  int64_t unit_size = [header_lines_counts, cpu_counts](int64_t x, int64_t y) -> int64_t { return (x + y - 1) / y; };
  unit_size = std::max(unit_size, THREAD_SIZE);

  // 根据单位行数并使用InferOffsets完成对数据集的第二次处理：获取每个线程的分割行数
  std::vector<size_t> offsets;
  InferOffsets(file_path, real_lines_counts, header_lines_counts, unit_size, offsets);

  // 声明与多线程相关的必要变量
  Tensor **data_tensor = Tensor.empty({lines_counts, vec_dim});  // 问题2：二维Tensor的声明
  float *data_ptr = data_tensor.data_ptr<float>();
  std::vector<std::shared_ptr<StringList>> units_tokens;  // 装了顺序不定的token_list（因为多线程）
  std::mutex m;
  std::condition_variable cv;
  std::atomic<int> counter(0);
  int64_t j = 0;

  // 开始进行多线程处理
  for (int64_t i = header_lines_counts; i < real_lines_counts; i += unit_size) {
    auto tokens_ptr = std::make_shared<StringList>();
    counter++;
    at::launch([&, file_path, real_lines_counts, unit_size, vec_dim, delimiter, j, i, tokens_ptr, data_ptr]() { // 问题4，可能是将线程放到流水线中
      // 通过多线程获得data_ptr（vectors）
      GetTargetVectors(file_path, offsets[j], i, std::min(real_lines_counts, i + unit_size), vec_dim, delimiter,
                       tokens_ptr, data_ptr);
      std::lock_guard<std::mutex> lk(m);
      counter--;
      cv.notify_all();
    });
    units_tokens.push_back(tokens_ptr);
    j++;
  }
  // 确保所有线程都结束了才进行接下来的运算。否则就阻塞（make sure every thread is ready）
  std::unique_lock<std::mutex> lock(m);
  cv.wait(lock, [&counter] { return counter == 0; });

  // 组建与加载stoi
  ConcatVectors(units_tokens, header_lines_counts, real_lines_counts, stoi);

  // 将data_ptr转换为二维Tensor
  vectors = SomeMethod(data_ptr);

  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore