#ifndef __CFG_HPP__
#define __CFG_HPP__

#include <vector>
#include <string>


class ConvConfig {
    public:
  void Reset();
  int in_channel_=3;
  int out_channel_ = 3;
  std::vector<int> kernel_size_ = {3,3};
  std::vector<int> stride_ = {1,1};
  std::string pad_mode_ = "normal";
  std::vector<int> padding_ = {0,0,0,0};
  std::vector<int> diletion_ = {1,1};
  int group = 1;
  bool has_bias_ = false;
};

#endif // __CFG_HPP__
