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

#include "minddata/dataset/text/vectors.h"

namespace mindspore {
namespace dataset {

Vectors::Vectors(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_ms,
                 int max_vectors) {
    TensorPtr unknown_init = nullptr;
    if(unknown_ms != nullptr){
      Tensor::CreateFromMSTensor(*unknown_ms, &unknown_init);
    }
    try{
      if(max_vectors <= 0)
        throw "Division by zero condition!";
      VectorsOp::BuildFromFile(&(this->vectorsop), file_path, unknown_init, max_vectors);
    } catch (const char* msg) {
      std::cerr << msg << std::endl;
      exit(1);
    }
}
    
mindspore::MSTensor Vectors::Lookup(std::vector<std::string> &tokens, bool lower_case_backup) {
  if(lower_case_backup) {
		for (auto iter = tokens.begin(); iter != tokens.end(); iter++) {
			transform(iter->begin(), iter->end(), iter->begin(), ::tolower);
		}
  }		
  TensorPtr tensor = this->vectorsop->Lookup(tokens);
  auto t = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(tensor));
  return t;
}

mindspore::MSTensor Vectors::Lookup(std::string &token, bool lower_case_backup) {
  std::vector<std::string> tokens = {token};
  return Vectors::Lookup(tokens, lower_case_backup);
}

Glove::Glove(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init,
              int max_vectors)
  :Vectors(file_path, unknown_init, max_vectors){}

FastText::FastText(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init,
                    int max_vectors)
  :Vectors(file_path, unknown_init, max_vectors){}

CharNGram::CharNGram(const std::string &file_path, std::shared_ptr<mindspore::MSTensor> unknown_init,
                      int max_vectors)
  :Vectors(file_path, unknown_init, max_vectors){}

mindspore::MSTensor CharNGram::Lookup(std::vector<std::string>&tokens, bool lower_case_backup){
  std::shared_ptr<VectorsOp> vectorsop = this->GetOp();
  // 首先就转换大小写
  if(lower_case_backup) {
    for (auto iter = tokens.begin(); iter != tokens.end(); iter++) {
      transform(iter->begin(), iter->end(), iter->begin(), ::tolower);
    }
  }
  std::vector<double> res_vec; // 最终用来构造二维MSTensor的vector
  std::shared_ptr<mindspore::MSTensor> mst = vectorsop->GetUnknownInit(); // 获取unknown_init的MSTensor
  // 遍历每一个token
	for (auto t : tokens) {
		std::vector<std::string> chars;
		chars.push_back("#BEGIN#");
		for (int i = 0; i < t.length(); i++) {
			std::string s;
			s.push_back(t[i]); // 将char类型的字母转换为string类型
			chars.push_back(s);
		}
		chars.push_back("#END#");
    // 经过上述处理，chars中存储着单个字母 如the---> vector<string> chars={#BEGIN#, t, h, e, #END#}

    int len = chars.size();
    int num_vectors = 0; // 记录能查到的字符片，后续求平均值
    std::vector<double> sum_value(vectorsop->getDim(), 0); // 初始化一个全0的vector方便做加法 
    std::vector<double> res_value; // 以vector存储每个字符片的lookup结果
    // 依次切片，切2、3、4长度的字符片
		int slice_len[3] = { 2, 3, 4 };
		for (int i = 0; i < 3; i++) {
			int end = len - slice_len[i] + 1;
      // 该层for循环会将一个字符进行切片并查找。如the，当切2长度的字符时，得到#BEGIN#t, th, he, e#END#
			for (int pos = 0; pos < end; pos++) {
				std::vector<std::string>::const_iterator first = chars.begin() + pos;
				std::vector<std::string>::const_iterator second = first + slice_len[i];
				std::vector<std::string> gram_vec;
				gram_vec.assign(first, second); // 得到字符片
				std::string gram = "";
				for (auto c : gram_vec)
					gram += c;
				std::string gram_key = std::to_string(slice_len[i]) + "gram-" + gram; // 进行字符的拼接，如th ---> 2gram-th

        mindspore::MSTensor sum_mstensor = Vectors::Lookup(gram_key); // 调用lookup
        std::shared_ptr<mindspore::MSTensor> sum_mstensor_ptr = std::make_shared<mindspore::MSTensor>(sum_mstensor);
        if(!compare(mst, sum_mstensor_ptr)){ // 判断和mst不相等的时候，才进行累加
          sum_value = this->add(sum_value, sum_mstensor_ptr);
          num_vectors++; // 累加的同时记录累加了几次
        }
			}
		}
    if (num_vectors > 0) {
      res_value = mean(sum_value, num_vectors); // 查到了就求平均值
    } else {
      res_value = this->transfrom(mst); // 没查到返回mst
    }
    res_vec.insert(res_vec.end(), res_value.begin(), res_value.end()); // 将查到的每个vector进行扩充
	}

  TensorPtr res_ptr;
  std::vector<dsize_t> shape_ = {(dsize_t)tokens.size(), vectorsop->getDim()};
  TensorShape shape(shape_);
  Tensor::CreateFromVector(res_vec, shape, &res_ptr); // 根据res_vec构造二维mstensor
  auto res = mindspore::MSTensor(std::make_shared<mindspore::dataset::DETensor>(res_ptr));
  return res;
}

mindspore::MSTensor CharNGram::Lookup(std::string &token, bool lower_case_backup){
  std::vector<std::string> tokens = {token};
  return CharNGram::Lookup(tokens, lower_case_backup);
}
// 辅助函数
std::vector<double> CharNGram::add(std::vector<double> &a, std::shared_ptr<mindspore::MSTensor> b){
  TensorPtr b_tensor;
  Tensor::CreateFromMSTensor(*b, &b_tensor);
  auto a_iter = a.begin();
  auto b_iter = b_tensor->begin<double>();
  std::vector<double> res;
  double element = 0;
  for(; a_iter != a.end(); a_iter++, b_iter++){
    element = *a_iter + *b_iter;
    res.push_back(element);
  }
  return res;
}

std::vector<double> CharNGram::mean(std::vector<double> &sum, int &num_vectors){
  auto sum_iter = sum.begin();
  std::vector<double> res;
  double element = 0;
  for(; sum_iter != sum.end(); sum_iter++){
    element = *sum_iter / num_vectors;
    res.push_back(element);
  }
  return res;
}

std::vector<double> CharNGram::transfrom(std::shared_ptr<mindspore::MSTensor> x) {
  TensorPtr x_tensor;
  Tensor::CreateFromMSTensor(*x, &x_tensor);
  auto x_iter = x_tensor->begin<double>();
  std::vector<double> res;
  for(; x_iter != x_tensor->end<double>(); x_iter++){
    res.push_back(*x_iter);
  }
  return res;
  }
//Equal returns true
bool CharNGram::compare(std::shared_ptr<mindspore::MSTensor> a, std::shared_ptr<mindspore::MSTensor> b){
  TensorPtr a_tensor;
  TensorPtr b_tensor;
  Tensor::CreateFromMSTensor(*a, &a_tensor);
  Tensor::CreateFromMSTensor(*b, &b_tensor);
  auto a_iter = a_tensor->begin<double>();
  auto b_iter = b_tensor->begin<double>();
  bool flag = true;
  int count = 0, false_count = 0;
  for(; a_iter != a_tensor->end<double>(); a_iter++, b_iter++){
    count++;
    if(*a_iter != *b_iter){
      false_count++;    
    }
  }
  if(count == false_count){
    flag = false;
  }
  return flag;
}
} // namespace dataset
} // namespace mindspore
