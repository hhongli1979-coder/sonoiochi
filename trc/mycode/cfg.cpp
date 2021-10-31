#include "cfg.hpp"



void ConvConfig::Reset() { 
  in_channel_=3;
  out_channel_ = 3;
  kernel_size_ = {3,3};
  stride_={1,1};
  pad_mode_="same";
  padding_={0,0,0,0};
  diletion_={1,1};
  group_ = 1;
  weight_init_="normal";
}