#ifdef _API
#include "include/api/net.h"
#else
#include "src/expression/net.h"
#endif

#ifdef _API
#define EXPR Expr
using namespace mindspore;
#else
using namespace mindspore::lite;
#endif


Net *MobileNetV2();

class GlobalAvgPooling : public Net {
 public:
  GlobalAvgPooling();
  std::vector<EXPR *> construct(const std::vector<EXPR *> &input) override;

 private:
  Node *mean_;
};

class ConvBNReLU : public Net {
 public:
  ConvBNReLU(int in_planes, int out_planes, int kernel_size = 3, int stride = 1, int groups = 1);
  std::vector<EXPR *> construct(const std::vector<EXPR *> &input) override;

 private:
  Net *features_=nullptr;
};

class InvertedResidual : public Net {
 public:
  InvertedResidual(int inp, int oup, int stride, int expand_ratio);
  std::vector<EXPR *> construct(const std::vector<EXPR *> &input) override;

 private:
  Net *residual_ = nullptr;
  bool use_res_connect_;
};

class MobileNetV2Backbone : public Net {
 public:
  MobileNetV2Backbone(float width_mult = 1., int round_nearest = 8, int input_channel = 32, int last_channel = 1280);
  std::vector<EXPR *> construct(const std::vector<EXPR *> &input) override;
  int out_channels_;
 private:
  Net *features_ = nullptr;
};

class MobileNetV2Head : public Net {
 public:
  MobileNetV2Head(int input_channel = 1280, int num_classes = 1000, bool has_dropout = false,
                  std::string activation = "None");
  std::vector<EXPR *> construct(const std::vector<EXPR *> &input) override;

 private:
  Net *head_ = nullptr;
  Node *dense_ = nullptr;
  Node *activation_ = nullptr;
  bool need_activation_;
};

class MobileNetV2Combine : public Net {
 public:
  MobileNetV2Combine(Net *backbone, Net *head) : Net("mobilenetv2"),backbone_(backbone), head_(head) {
    REG(head_);
    REG(backbone_);
  }
  std::vector<EXPR *> construct(const std::vector<EXPR *> &input) override;

 private:
  Net *head_;
  Net *backbone_;
};
