#ifndef __CFG_HPP__
#define __CFG_HPP__

#include <vector>
#include <string>


class ConvConfig {
  
 public:
  void Reset();
  int in_channel_=3;
  int out_channel_ = 3;
  std::vector<int64_t> kernel_size_ = {3,3};
  std::vector<int64_t> stride_ = {1,1};
  std::string pad_mode_ = "normal";
  std::vector<int64_t> padding_ = {0,0,0,0};
  std::vector<int64_t> diletion_ = {1L,1L};
  int group_ = 1;
  std::string weight_init_ = "normal";
};

#endif // __CFG_HPP__
