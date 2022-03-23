#include "mobilenetv2.h"
#include <cmath>
#include "include/api/cfg.h"
#ifdef _API
#include "include/api/net.h"
#else
#include "src/expression/ops.h"
#endif

static int MakeDivisible(float v, int divisor, int min_value = 0) {
  if (min_value == 0) {
    min_value = divisor;
  }
  auto new_v = std::max(min_value, static_cast<int>(v + divisor / 2) / divisor * divisor);
  if (static_cast<float>(new_v) < 0.9 * v) {
    new_v += divisor;
  }
  return new_v;
}

GlobalAvgPooling::GlobalAvgPooling(): Net() {
  mean_ = NN::ReduceMean(false, {1, 2});
  REG(mean_);
}

std::vector<EXPR *> GlobalAvgPooling::construct(const std::vector<EXPR *> &input) {
  auto x = (*mean_)(input);
  return x;
}

ConvBNReLU::ConvBNReLU(int in_planes, int out_planes, int kernel_size, int stride, int groups) : Net() {
  mindspore::ConvConfig cfg;
  Node *conv;
  features_ = NN::Sequential();
  int padding = (kernel_size - 1) / 2;
  cfg.padding_ = {padding, padding, padding, padding};
  cfg.in_channel_ = in_planes;
  cfg.out_channel_ = out_planes;
  cfg.stride_ = {stride, stride};
  cfg.kernel_size_={kernel_size, kernel_size};
  cfg.pad_mode_ = "pad";
// #ifdef _API
//   cfg.pad_mode_ = "pad";
// #else
//   cfg.pad_mode_ = Pad_pad;
// #endif
  if (groups == 1) {
    conv = NN::Conv2D(cfg);
  } else {
    cfg.out_channel_ = in_planes;
    cfg.group_ = groups;
    conv = NN::Conv2D(cfg);
  }
  features_->Add(conv);
  features_->Add(NN::BatchNorm2D(out_planes));
  features_->Add(NN::ReLU6());
  REG(features_);
}

std::vector<EXPR *> ConvBNReLU::construct(const std::vector<EXPR *> &input) {
  auto x = (*features_)(input);
  return x;
}

InvertedResidual::InvertedResidual(int inp, int oup, int stride, int expand_ratio) : Net() {
  int hidden_dim = inp * expand_ratio;
  use_res_connect_ = (stride == 1) && (inp == oup);
  residual_ = NN::Sequential();
  if (expand_ratio != 1 ) {
    auto conv_relu = new ConvBNReLU(inp, hidden_dim, 1);
    residual_->Add(conv_relu);
  }
  auto conv_relu = new ConvBNReLU(hidden_dim, hidden_dim, 3, stride, hidden_dim);
  mindspore::ConvConfig cfg;
  cfg.in_channel_ = hidden_dim;
  cfg.out_channel_ = oup;
  cfg.kernel_size_ = {1, 1};
  residual_->Add(conv_relu);
  residual_->Add(NN::Conv2D(cfg));
  residual_->Add(NN::BatchNorm2D(oup));
  REG(residual_);
}

std::vector<EXPR *> InvertedResidual::construct(const std::vector<EXPR *> &input) {
  auto x = (*residual_)(input);
  if (use_res_connect_) {
    x = add({x[0], input[0]});
  }
  return x;
}

MobileNetV2Backbone::MobileNetV2Backbone(float width_mult, int round_nearest, int input_channel, int last_channel): Net() {
  const std::vector<std::vector<int>> cfg = {{1, 16, 1, 1}, {6, 24, 2, 2},  {6, 32, 3, 2}, {6, 64, 4, 2},
                                             {6, 96, 3, 1}, {6, 160, 3, 2}, {6, 320, 1, 1}};
  input_channel = MakeDivisible(input_channel * width_mult, round_nearest);
  auto convBNReLU = new ConvBNReLU(3, input_channel, 3, 2);
  int out_channels = MakeDivisible(last_channel * std::max(1.f, width_mult), round_nearest);
  features_ = NN::Sequential();
  features_->Add(convBNReLU);
  for (auto &itr : cfg) {
    int t = itr.at(0);
    int c = itr.at(1);
    int n = itr.at(2);
    int s = itr.at(3);
    int output_channel = MakeDivisible(c * width_mult, round_nearest);
    for (int i = 0; i < n; i++) {
      int stride = (i == 0) ? s : 1;
      auto block = new InvertedResidual(input_channel, output_channel, stride, t);
      features_->Add(block);
      input_channel = output_channel;
    }
  }
  convBNReLU = new ConvBNReLU(input_channel, out_channels, 1);
  out_channels_ = out_channels;
  features_->Add(convBNReLU);
  REG(features_);
}

std::vector<EXPR *> MobileNetV2Backbone::construct(const std::vector<EXPR *> &input) {
  auto x = (*features_)(input);
  return x;
}

MobileNetV2Head::MobileNetV2Head(int input_channel, int num_classes, bool has_dropout, std::string activation): Net() {
  auto head = NN::Sequential();
  auto global_avg_pooling = new GlobalAvgPooling();
  head->Add(global_avg_pooling);
  if (has_dropout) {
    head->Add(NN::DropOut());
  }
  head_ = head;
  mindspore::DenseConfig cfg;
  cfg.in_channels_ = input_channel;
  cfg.out_channels_ = num_classes;
  cfg.has_bias_ = true;
  dense_ = NN::Dense(cfg);
  need_activation_ = true;
  if (activation == "Sigmoid") {
    activation_ = NN::Sigmoid();
  } else if (activation == "Softmax") {
    activation_ = NN::Softmax();
  } else {
    need_activation_ = false;
  }
  REG(head_);
  REG(dense_);
  REG(activation_);
}

std::vector<EXPR *> MobileNetV2Head::construct(const std::vector<EXPR *> &input) {
  auto x = (*head_)(input);
  x = (*dense_)(x);
  if (need_activation_) x = (*activation_)(x);
  return x;
}

std::vector<EXPR *> MobileNetV2Combine::construct(const std::vector<EXPR *> &input) {
  auto x = (*backbone_)(input);
  x = (*head_)(x);
  return x;
}

Net *MobileNetV2() {
  auto backbone = new MobileNetV2Backbone();
  auto head = new MobileNetV2Head(backbone->out_channels_, 10, false, "None");
  auto mnv2 = new MobileNetV2Combine(backbone, head);
  return mnv2;
}