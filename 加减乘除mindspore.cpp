#include <iostream>
#include "include/api/types.h"
#include "include/api/model.h"
#include "include/api/context.h"
#include "include/api/generic/callback.h"

using namespace std;
using namespace mindspore;
using namespace mindspore::api;

void TestAdd() {
  MS_LOG(INFO) << "Test Add";
  float data1[] = {1.0, 2.0, 3.0, 4.0};
  float data2[] = {5.0, 6.0, 7.0, 8.0};
  float data3[4];

  auto context = std::make_shared<Context>();
  auto add = std::make_shared<Model>("add");
  auto x = Tensor(DType::Float32, Shape({2, 2}), data1, sizeof(data1));
  auto y = Tensor(DType::Float32, Shape({2, 2}), data2, sizeof(data2));
  auto out = Tensor(DType::Float32, Shape({2, 2}), data3, sizeof(data3));

  add->AddInput(x).AddInput(y).AddOutput(out);
  add->Compile(context);

  add->Run();

  for (int i = 0; i < 4; i++) {
    std::cout << data1[i] << " + " << data2[i] << " = " << data3[i] << std::endl;
  }
}

void TestSub() {
  MS_LOG(INFO) << "Test Sub";
  float data1[] = {10.0, 9.0, 8.0, 7.0};
  float data2[] = {6.0, 5.0, 4.0, 3.0};
  float data3[4];

  auto context = std::make_shared<Context>();
  auto sub = std::make_shared<Model>("sub");
  auto x = Tensor(DType::Float32, Shape({2, 2}), data1, sizeof(data1));
  auto y = Tensor(DType::Float32, Shape({2, 2}), data2, sizeof(data2));
  auto out = Tensor(DType::Float32, Shape({2, 2}), data3, sizeof(data3));

  sub->AddInput(x).AddInput(y).AddOutput(out);
  sub->Compile(context);

  sub->Run();

  for (int i = 0; i < 4; i++) {
    std::cout << data1[i] << " - " << data2[i] << " = " << data3[i] << std::endl;
  }
}

void TestMul() {
  MS_LOG(INFO) << "Test Mul";
  float data1[] = {1.0, 2.0, 3.0, 4.0};
  float data2[] = {5.0, 6.0, 7.0, 8.0};
  float data3[4];

  auto context = std::make_shared<Context>();
  auto mul = std::make_shared<Model>("mul");
  auto x = Tensor(DType::Float32, Shape({2, 2}), data1, sizeof(data1));
  auto y = Tensor(DType::Float32, Shape({2, 2}), data2, sizeof(data2));
  auto out = Tensor(DType::Float32, Shape({2, 2}), data3, sizeof(data3));

  mul->AddInput(x).AddInput(y).AddOutput(out);
  mul->Compile(context);

  mul->Run();

  for (int i = 0; i < 4; i++) {
    std::cout << data1[i] << " * " << data2[i] << " = " << data3[i] << std::endl;
  }
}
void TestDiv() {
  MS_LOG(INFO) << "Test Div";
  float data1[] = {10.0, 20.0, 30.0, 40.0};
  float data2[] = {5.0, 2.0, 5.0, 2.0};
  float data3[4];

  auto context = std::make_shared<Context>();
  auto div = std::make_shared<Model>("div");
  auto x = Tensor(DType::Float32, Shape({2, 2}), data1, sizeof(data1));
  auto y = Tensor(DType::Float32, Shape({2, 2}), data2, sizeof(data2));
  auto out = Tensor(DType::Float32, Shape({2, 2}), data3, sizeof(data3));

  div->AddInput(x).AddInput(y).AddOutput(out);
  div->Compile(context);

  div->Run();

  for (int i = 0; i < 4; i++) {
    std::cout << data1[i] << " / " << data2[i] << " = " << data3[i] << std::endl;
  }
}
