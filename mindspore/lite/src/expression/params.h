#ifndef MINDSPORE_LITE_SRC_EXPRESSION_PARAMS_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_PARAMS_H_

#include <vector>
#include <iostream>
#include <fstream>

namespace mindspore {
namespace lite {

class Params {
 public:
  enum Mode { NORMAL, UNIFORM, ONES, ZEROS, NOT_SUPPORTED };
  std::vector<float> data_;
  int Fill(size_t size, Mode type);
  static Mode String2Enum(std::string);

  size_t Load(std::string file_name, size_t offset = 0) { return data_.size() * sizeof(float); }
  size_t Load(std::ifstream &s, int offset = 0) { return data_.size() * sizeof(float); }
  void Copy(std::vector<uint8_t> data);
};

}  // namespace expression
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXPRESSION_PARAMS_H_
