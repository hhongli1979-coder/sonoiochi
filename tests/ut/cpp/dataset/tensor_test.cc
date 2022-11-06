/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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
#include <chrono>
#include <memory>
#include <string>
#include "minddata/dataset/core/client.h"
#include "common/common.h"
#include "gtest/gtest.h"
#include "securec.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/cv_tensor.h"
#include "minddata/dataset/core/data_type.h"

using namespace mindspore::dataset;

namespace py = pybind11;

class MindDataTestTensorDE : public UT::Common {
 public:
  MindDataTestTensorDE() {}

  void SetUp() { GlobalInit(); }
};

/// Feature: Tensor
/// Description: Test Tensor basic usage
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, Basics) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2, 3}), DataType(DataType::DE_UINT64), &t);

  ASSERT_EQ(t->shape(), TensorShape({2, 3}));
  ASSERT_EQ(t->type(), DataType::DE_UINT64);
  ASSERT_EQ(t->SizeInBytes(), 2 * 3 * 8);
  ASSERT_EQ(t->Rank(), 2);
  t->SetItemAt<uint64_t>({0, 0}, 1);
  t->SetItemAt<uint64_t>({0, 1}, 2);
  t->SetItemAt<uint64_t>({0, 2}, 3);
  t->SetItemAt<uint64_t>({1, 0}, 4);
  t->SetItemAt<uint64_t>({1, 1}, 5);
  t->SetItemAt<uint64_t>({1, 2}, 6);
  Status rc = t->SetItemAt<uint64_t>({2, 3}, 7);
  ASSERT_TRUE(rc.IsError());
  uint64_t o;
  t->GetItemAt<uint64_t>(&o, {0, 0});
  ASSERT_EQ(o, 1);
  t->GetItemAt<uint64_t>(&o, {0, 1});
  ASSERT_EQ(o, 2);
  t->GetItemAt<uint64_t>(&o, {0, 2});
  ASSERT_EQ(o, 3);
  t->GetItemAt<uint64_t>(&o, {1, 0});
  ASSERT_EQ(o, 4);
  t->GetItemAt<uint64_t>(&o, {1, 1});
  ASSERT_EQ(o, 5);
  t->GetItemAt<uint64_t>(&o, {1, 2});
  ASSERT_EQ(o, 6);
  rc = t->GetItemAt<uint64_t>(&o, {2, 3});
  ASSERT_TRUE(rc.IsError());
  ASSERT_EQ(t->ToString(), "Tensor (shape: <2,3>, Type: uint64)\n[[1,2,3],[4,5,6]]");
  std::vector<uint64_t> x = {1, 2, 3, 4, 5, 6};
  std::shared_ptr<Tensor> t2;
  Tensor::CreateFromVector(x, TensorShape({2, 3}), &t2);

  ASSERT_EQ(*t == *t2, true);
  ASSERT_EQ(*t != *t2, false);
}

/// Feature: Tensor
/// Description: Test Fill on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, Fill) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_FLOAT32), &t);
  t->Fill<float>(2.5);
  std::vector<float> x = {2.5, 2.5, 2.5, 2.5};
  std::shared_ptr<Tensor> t2;
  Tensor::CreateFromVector(x, TensorShape({2, 2}), &t2);
  ASSERT_EQ(*t == *t2, true);
}

/// Feature: Tensor
/// Description: Test Reshape on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, Reshape) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_UINT8), &t);
  t->Fill<uint8_t>(254);
  t->Reshape(TensorShape({4}));
  std::vector<uint8_t> x = {254, 254, 254, 254};
  std::shared_ptr<Tensor> t2;
  Tensor::CreateFromVector(x, &t2);

  ASSERT_EQ(*t == *t2, true);
  Status rc = t->Reshape(TensorShape({5}));
  ASSERT_TRUE(rc.IsError());
  t2->ExpandDim(0);
  ASSERT_EQ(t2->shape(), TensorShape({1, 4}));
  t2->ExpandDim(2);
  ASSERT_EQ(t2->shape(), TensorShape({1, 4, 1}));
  rc = t2->ExpandDim(4);
  ASSERT_TRUE(rc.IsError());
}

/// Feature: Tensor
/// Description: Test copying a Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, CopyTensor) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({}), DataType(DataType::DE_INT16), &t);
  t->SetItemAt<int16_t>({}, -66);
  ASSERT_EQ(t->shape(), TensorShape({}));
  ASSERT_EQ(t->type(), DataType::DE_INT16);
  int16_t o;
  t->GetItemAt<int16_t>(&o, {});
  ASSERT_EQ(o, -66);
  const unsigned char *addr = t->GetBuffer();
  auto t2 = std::make_shared<Tensor>(std::move(*t));
  ASSERT_EQ(t2->shape(), TensorShape({}));
  ASSERT_EQ(t2->type(), DataType::DE_INT16);
  t2->GetItemAt<int16_t>(&o, {});
  ASSERT_EQ(o, -66);
  const unsigned char *new_addr = t2->GetBuffer();
  ASSERT_EQ(addr, new_addr);
  ASSERT_EQ(t->shape(), TensorShape::CreateUnknownRankShape());
  ASSERT_EQ(t->type(), DataType::DE_UNKNOWN);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  Status rc = t->GetItemAt<int16_t>(&o, {});
  ASSERT_TRUE(rc.IsError());
}

/// Feature: Tensor
/// Description: Test InsertTensor on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, InsertTensor) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2, 3}), DataType(DataType::DE_FLOAT64), &t);
  std::vector<double> x = {1.1, 2.1, 3.1};
  std::shared_ptr<Tensor> t2;
  Tensor::CreateFromVector(x, &t2);

  std::vector<double> y = {1.2, 2.2, 3.2};
  std::shared_ptr<Tensor> t3;
  Tensor::CreateFromVector(y, &t3);

  ASSERT_TRUE(t->InsertTensor({0}, t2).OK());
  ASSERT_TRUE(t->InsertTensor({1}, t3).OK());
  std::vector<double> z = {1.1, 2.1, 3.1, 1.2, 2.2, 3.2};

  std::shared_ptr<Tensor> t4;
  Tensor::CreateFromVector(z, TensorShape({2, 3}), &t4);
  ASSERT_EQ(*t == *t4, true);

  std::shared_ptr<Tensor> t5;
  Tensor::CreateScalar<double>(0, &t5);

  ASSERT_TRUE(t->InsertTensor({1, 2}, t5).OK());
  z[5] = 0;
  std::shared_ptr<Tensor> t6;
  Tensor::CreateFromVector(z, TensorShape({2, 3}), &t6);

  ASSERT_EQ(*t == *t6, true);
  ASSERT_EQ(t->InsertTensor({2}, t5).StatusCode(), StatusCode::kMDUnexpectedError);
  ASSERT_EQ(t->InsertTensor({1}, t5).StatusCode(), StatusCode::kMDUnexpectedError);
  ASSERT_EQ(t->InsertTensor({1, 2}, t6).StatusCode(), StatusCode::kMDUnexpectedError);
  t6->Fill<double>(-1);
  ASSERT_TRUE(t->InsertTensor({}, t6).OK());
  ASSERT_EQ(*t == *t6, true);
}

/// Feature: Tensor
/// Description: Test the bug of Tensor::ToString will exec failed for Tensor which store bool values
/// Expectation: Throw correct error and message
TEST_F(MindDataTestTensorDE, BoolTensor) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2}), DataType(DataType::DE_BOOL), &t);
  t->SetItemAt<bool>({0}, true);
  t->SetItemAt<bool>({1}, true);
  std::string out = t->ToString();
  ASSERT_TRUE(out.find("Template type and Tensor type are not compatible") == std::string::npos);
}

/// Feature: Tensor
/// Description: Test GetItemAt on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, GetItemAt) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_UINT8), &t);
  t->Fill<uint8_t>(254);
  uint64_t o1;
  t->GetItemAt<uint64_t>(&o1, {0, 0});
  ASSERT_EQ(o1, 254);
  uint32_t o2;
  t->GetItemAt<uint32_t>(&o2, {0, 1});
  ASSERT_EQ(o2, 254);
  uint16_t o3;
  t->GetItemAt<uint16_t>(&o3, {1, 0});
  ASSERT_EQ(o3, 254);
  uint8_t o4;
  t->GetItemAt<uint8_t>(&o4, {1, 1});
  ASSERT_EQ(o4, 254);
  std::shared_ptr<Tensor> t2;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_INT8), &t2);
  t2->Fill<int8_t>(-10);
  int64_t o5;
  t2->GetItemAt<int64_t>(&o5, {0, 0});
  ASSERT_EQ(o5, -10);
  int32_t o6;
  t2->GetItemAt<int32_t>(&o6, {0, 1});
  ASSERT_EQ(o6, -10);
  int16_t o7;
  t2->GetItemAt<int16_t>(&o7, {1, 0});
  ASSERT_EQ(o7, -10);
  int8_t o8;
  t2->GetItemAt<int8_t>(&o8, {1, 1});
  ASSERT_EQ(o8, -10);
  std::shared_ptr<Tensor> t3;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_FLOAT32), &t3);
  t3->Fill<float>(1.1);
  double o9;
  t3->GetItemAt<double>(&o9, {0, 0});
  ASSERT_FLOAT_EQ(o9, 1.1);
  float o10;
  t3->GetItemAt<float>(&o10, {0, 1});
  ASSERT_FLOAT_EQ(o10, 1.1);
}

/// Feature: Tensor
/// Description: Test assignment operator on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, OperatorAssign) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_UINT8), &t);
  t->Fill<uint8_t>(1);
  std::shared_ptr<Tensor> t2;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_UINT8), &t2);
  *t2 = std::move(*t);
  uint8_t o;
  t2->GetItemAt(&o, {0, 0});
  ASSERT_EQ(o, 1);
  t2->GetItemAt(&o, {0, 1});
  ASSERT_EQ(o, 1);
  t2->GetItemAt(&o, {1, 0});
  ASSERT_EQ(o, 1);
  t2->GetItemAt(&o, {1, 1});
  ASSERT_EQ(o, 1);
}

/// Feature: Tensor
/// Description: Test Strides on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, Strides) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({4, 2, 2}), DataType(DataType::DE_UINT8), &t);
  std::vector<dsize_t> x1 = t->Strides();
  std::vector<dsize_t> x2 = {4, 2, 1};
  ASSERT_EQ(x1, x2);
  Tensor::CreateEmpty(TensorShape({4, 2, 2}), DataType(DataType::DE_UINT32), &t);
  x1 = t->Strides();
  x2 = {16, 8, 4};
  ASSERT_EQ(x1, x2);
}

void checkCvMat(TensorShape shape, DataType type) {
  std::shared_ptr<CVTensor> t;
  CVTensor::CreateEmpty(shape, type, &t);
  cv::Mat m = t->mat();
  ASSERT_EQ(m.data, t->GetBuffer());
  ASSERT_EQ(static_cast<uchar>(m.type()) & static_cast<uchar>(CV_MAT_DEPTH_MASK), type.AsCVType());
  if (shape.Rank() < 4) {
    if (shape.Rank() > 1) {
      for (dsize_t i = 0; i < 2; i++) ASSERT_EQ(m.size[static_cast<int>(i)], shape[i]);
    } else if (shape.Rank() == 0) {
      ASSERT_EQ(m.size[0], 1);
      ASSERT_EQ(m.size[1], 1);
    } else {
      ASSERT_EQ(m.size[0], shape[0]);
    }
    if (shape.Rank() == 3) {
      ASSERT_EQ(m.channels(), shape[2]);
    }
    ASSERT_EQ(m.dims, 2);
    ASSERT_EQ(m.size.dims(), 2);
    if (shape.Rank() > 0) {
      ASSERT_EQ(m.rows, shape[0]);
    }
    if (shape.Rank() > 1) {
      ASSERT_EQ(m.cols, shape[1]);
    }
  } else {
    for (dsize_t i = 0; i < shape.Rank(); i++) ASSERT_EQ(m.size[static_cast<int>(i)], shape[i]);
    ASSERT_EQ(m.dims, shape.Rank());
    ASSERT_EQ(m.size.dims(), shape.Rank());
    ASSERT_EQ(m.rows, -1);
    ASSERT_EQ(m.cols, -1);
  }
}

/// Feature: CVTensor
/// Description: Test CVTensor basic usage
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, CVTensorBasics) {
  checkCvMat(TensorShape({4, 5}), DataType(DataType::DE_UINT8));
  checkCvMat(TensorShape({4, 5, 3}), DataType(DataType::DE_UINT8));
  checkCvMat(TensorShape({4, 5, 10}), DataType(DataType::DE_UINT8));
  checkCvMat(TensorShape({4, 5, 3, 2}), DataType(DataType::DE_UINT8));
  checkCvMat(TensorShape({4}), DataType(DataType::DE_UINT8));
  checkCvMat(TensorShape({}), DataType(DataType::DE_INT16));
  checkCvMat(TensorShape({4, 5}), DataType(DataType::DE_INT16));
  checkCvMat(TensorShape({4, 5, 3}), DataType(DataType::DE_INT16));
  checkCvMat(TensorShape({4, 5, 10}), DataType(DataType::DE_INT16));
  checkCvMat(TensorShape({4, 5, 3, 2}), DataType(DataType::DE_INT16));
  checkCvMat(TensorShape({4}), DataType(DataType::DE_INT16));
  checkCvMat(TensorShape({}), DataType(DataType::DE_INT16));
}

/// Feature: CVTensor
/// Description: Test CVTensor::CreateFromMat
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, CVTensorFromMat) {
  cv::Mat m(2, 2, CV_8U);
  m.at<uint8_t>(0, 0) = 10;
  m.at<uint8_t>(0, 1) = 20;
  m.at<uint8_t>(1, 0) = 30;
  m.at<uint8_t>(1, 1) = 40;
  std::shared_ptr<CVTensor> cvt;
  TensorShape shape{2, 2};
  CVTensor::CreateFromMat(m, 2, &cvt);
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({2, 2}), DataType(DataType::DE_UINT8), &t);
  t->SetItemAt<uint8_t>({0, 0}, 10);
  t->SetItemAt<uint8_t>({0, 1}, 20);
  t->SetItemAt<uint8_t>({1, 0}, 30);
  t->SetItemAt<uint8_t>({1, 1}, 40);
  ASSERT_TRUE(*t == *cvt);
  int size[] = {4};
  cv::Mat m2(1, size, CV_8U);
  m2.at<uint8_t>(0) = 10;
  m2.at<uint8_t>(1) = 20;
  m2.at<uint8_t>(2) = 30;
  m2.at<uint8_t>(3) = 40;
  std::shared_ptr<CVTensor> cvt2;
  CVTensor::CreateFromMat(m2, 2, &cvt2);
  std::shared_ptr<Tensor> t2;
  Tensor::CreateEmpty(TensorShape({4}), DataType(DataType::DE_UINT8), &t2);
  t2->SetItemAt<uint8_t>({0}, 10);
  t2->SetItemAt<uint8_t>({1}, 20);
  t2->SetItemAt<uint8_t>({2}, 30);
  t2->SetItemAt<uint8_t>({3}, 40);
  t2->ExpandDim(1);
  ASSERT_TRUE(*t2 == *cvt2);
}

/// Feature: CVTensor
/// Description: Test CVTensor::AsCVTensor using Tensor as input
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, CVTensorAs) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateEmpty(TensorShape({3, 2}), DataType(DataType::DE_FLOAT64), &t);
  t->Fill<double>(2.2);
  const unsigned char *addr = t->GetBuffer();
  std::shared_ptr<Tensor> t2;
  Tensor::CreateEmpty(TensorShape({3, 2}), DataType(DataType::DE_FLOAT64), &t2);
  t2->Fill<double>(4.4);
  std::shared_ptr<CVTensor> ctv = CVTensor::AsCVTensor(t);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_EQ(ctv->GetBuffer(), addr);
  cv::Mat m = ctv->mat();
  m = 2 * m;
  ASSERT_EQ(ctv->GetBuffer(), addr);
  ASSERT_TRUE(*t2 == *ctv);
  MS_LOG(DEBUG) << *t2 << std::endl << *ctv;
  cv::Mat m2 = ctv->matCopy();
  m2 = 2 * m2;
  ASSERT_EQ(ctv->GetBuffer(), addr);
  ASSERT_TRUE(*t2 == *ctv);
}

/// Feature: CVTensor
/// Description: Test CVTensor MatAtIndex
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, CVTensorMatSlice) {
  cv::Mat m(2, 3, CV_32S);
  m.at<int32_t>(0, 0) = 10;
  m.at<int32_t>(0, 1) = 20;
  m.at<int32_t>(0, 2) = 30;
  m.at<int32_t>(1, 0) = 40;
  m.at<int32_t>(1, 1) = 50;
  m.at<int32_t>(1, 2) = 60;
  std::shared_ptr<CVTensor> cvt;
  CVTensor::CreateFromMat(m, 2, &cvt);
  cv::Mat mat;
  cvt->MatAtIndex({1}, &mat);
  cv::Mat m2(3, 1, CV_32S);
  m2.at<int32_t>(0) = 40;
  m2.at<int32_t>(1) = 50;
  m2.at<int32_t>(2) = 60;
  std::shared_ptr<CVTensor> cvt2;
  CVTensor::CreateFromMat(mat, 2, &cvt2);
  std::shared_ptr<CVTensor> cvt3;
  CVTensor::CreateFromMat(m2, 2, &cvt3);

  ASSERT_TRUE(*cvt2 == *cvt3);
  cvt->MatAtIndex({0}, &mat);
  m2.at<int32_t>(0) = 10;
  m2.at<int32_t>(1) = 20;
  m2.at<int32_t>(2) = 30;
  CVTensor::CreateFromMat(mat, 2, &cvt2);
  CVTensor::CreateFromMat(m2, 2, &cvt3);
  ASSERT_TRUE(*cvt2 == *cvt3);
}

/// Feature: Tensor
/// Description: Test iterating on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, TensorIterator) {
  std::vector<uint32_t> values = {1, 2, 3, 4, 5, 6};
  std::vector<uint32_t> values2 = {2, 3, 4, 5, 6, 7};

  std::shared_ptr<Tensor> t;
  Tensor::CreateFromVector(values, &t);

  auto i = t->begin<uint32_t>();
  auto j = values.begin();
  uint32_t ctr = 0;
  for (; i != t->end<uint32_t>(); i++, j++) {
    ASSERT_TRUE(*i == *j);
    ctr++;
  }
  ASSERT_TRUE(ctr == 6);
  t->Reshape(TensorShape{2, 3});
  i = t->begin<uint32_t>();
  j = values.begin();
  ctr = 0;
  for (; i != t->end<uint32_t>(); i++, j++) {
    ASSERT_TRUE(*i == *j);
    ctr++;
  }
  ASSERT_TRUE(ctr == 6);
  for (auto it = t->begin<uint32_t>(); it != t->end<uint32_t>(); it++) {
    *it = *it + 1;
  }
  i = t->begin<uint32_t>();
  j = values2.begin();
  ctr = 0;
  for (; i != t->end<uint32_t>(); i++, j++) {
    ASSERT_TRUE(*i == *j);
    ctr++;
  }
  ASSERT_TRUE(ctr == 6);
}

/// Feature: Tensor
/// Description: Test Slice on Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, TensorSlice) {
  std::shared_ptr<Tensor> t;
  Tensor::CreateFromVector(std::vector<dsize_t>{0, 1, 2, 3, 4}, &t);
  std::shared_ptr<Tensor> t2;
  auto x = std::vector<dsize_t>{0, 3, 4};
  std::vector<SliceOption> slice_options = {SliceOption(x)};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(x, &expected);
  t->Slice(&t2, slice_options);
  ASSERT_EQ(*t2, *expected);
}

/// Feature: Tensor
/// Description: Test partial InsertTensor on Tensor
/// Expectation: Output is equal to the expected output and throw correct error if concatenated vector is too large
TEST_F(MindDataTestTensorDE, TensorPartialInsert) {
  std::vector<uint32_t> values1 = {1, 2, 3, 0, 0, 0};
  std::vector<uint32_t> values2 = {4, 5, 6};
  std::vector<uint32_t> expected = {1, 2, 3, 4, 5, 6};

  std::shared_ptr<Tensor> t1;
  Tensor::CreateFromVector(values1, &t1);

  std::shared_ptr<Tensor> t2;
  Tensor::CreateFromVector(values2, &t2);

  std::shared_ptr<Tensor> out;
  Tensor::CreateFromVector(expected, &out);
  Status s = t1->InsertTensor({3}, t2, true);
  EXPECT_TRUE(s.IsOk());

  auto i = out->begin<uint32_t>();
  auto j = t1->begin<uint32_t>();
  for (; i != out->end<uint32_t>(); i++, j++) {
    ASSERT_TRUE(*i == *j);
  }

  // should fail if the concatenated vector is too large
  s = t1->InsertTensor({5}, t2, true);
  EXPECT_FALSE(s.IsOk());
}

/// Feature: Tensor
/// Description: Test creating an empty Tensor
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, TensorEmpty) {
  TensorPtr t;
  Status rc = Tensor::CreateEmpty(TensorShape({0}), DataType(DataType::DE_UINT64), &t);
  ASSERT_TRUE(rc.IsOk());

  ASSERT_EQ(t->shape(), TensorShape({0}));
  ASSERT_EQ(t->type(), DataType::DE_UINT64);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = t->SetItemAt<uint64_t>({0}, 7);
  ASSERT_TRUE(rc.IsError());

  rc = Tensor::CreateEmpty(TensorShape({1, 0}), DataType(DataType::DE_STRING), &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({1, 0}));
  ASSERT_EQ(t->type(), DataType::DE_STRING);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = Tensor::CreateEmpty(TensorShape({1, 0}), DataType(DataType::DE_BYTES), &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({1, 0}));
  ASSERT_EQ(t->type(), DataType::DE_BYTES);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  std::vector<uint16_t> data;
  rc = Tensor::CreateFromVector(data, &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0}));
  ASSERT_EQ(t->type(), DataType::DE_UINT16);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  std::vector<std::string> data2;
  rc = Tensor::CreateFromVector(data2, &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0}));
  ASSERT_EQ(t->type(), DataType::DE_STRING);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = Tensor::CreateFromVector(data, TensorShape({0, 2}), &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0, 2}));
  ASSERT_EQ(t->type(), DataType::DE_UINT16);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = Tensor::CreateFromVector(data2, TensorShape({0, 0, 6}), &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0, 0, 6}));
  ASSERT_EQ(t->type(), DataType::DE_STRING);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = Tensor::CreateFromVector(data2, TensorShape({0, 2, 3}), DataType(DataType::DE_STRING), &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0, 2, 3}));
  ASSERT_EQ(t->type(), DataType::DE_STRING);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = Tensor::CreateFromVector(data2, TensorShape({3, 2, 0}), DataType(DataType::DE_BYTES), &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({3, 2, 0}));
  ASSERT_EQ(t->type(), DataType::DE_BYTES);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = Tensor::CreateFromMemory(TensorShape({0}), DataType(DataType::DE_INT8), nullptr, &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0}));
  ASSERT_EQ(t->type(), DataType::DE_INT8);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);
  ASSERT_TRUE(!t->HasData());

  rc = Tensor::CreateFromMemory(TensorShape({0}), DataType(DataType::DE_STRING), nullptr, &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0}));
  ASSERT_EQ(t->type(), DataType::DE_STRING);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);

  rc = Tensor::CreateFromMemory(TensorShape({0}), DataType(DataType::DE_BYTES), nullptr, &t);
  ASSERT_TRUE(rc.IsOk());
  ASSERT_EQ(t->shape(), TensorShape({0}));
  ASSERT_EQ(t->type(), DataType::DE_BYTES);
  ASSERT_EQ(t->SizeInBytes(), 0);
  ASSERT_EQ(t->GetBuffer(), nullptr);

  std::vector<uint32_t> values = {1, 2, 3, 0, 0, 0};
  std::shared_ptr<Tensor> t2;
  Tensor::CreateFromVector(values, &t2);
  ASSERT_TRUE(t2->HasData());
  t2->Invalidate();
  ASSERT_TRUE(!t2->HasData());
}

/// Feature: TensorSubscript
/// Description: Test TensorSubscript basic operator functions
/// Expectation: Output is equal to the expected output
TEST_F(MindDataTestTensorDE, Subscript) {
  std::shared_ptr<Tensor> tp1, tp2, tp3, tp4;
  Tensor::CreateEmpty(TensorShape({2, 3}), DataType(DataType::DE_UINT8), &tp1);
  Tensor::CreateEmpty(TensorShape({2, 3}), DataType(DataType::DE_INT64), &tp2);
  Tensor::CreateEmpty(TensorShape({2, 3}), DataType(DataType::DE_FLOAT16), &tp3);
  Tensor::CreateEmpty(TensorShape({2, 3}), DataType(DataType::DE_FLOAT64), &tp4);

  Tensor &t1 = *tp1, &t2 = *tp2, &t3 = *tp3, &t4 = *tp4;

  uint8_t d1[2][3];
  int64_t d2[2][3];
  float16 d3[2][3];
  double d4[2][3];
  bool c11[2][3], c12[2][3], c13[2][3], c14[2][3], c15[2][3], c16[2][3], c17[2][3], c18[2][3];
  bool dc11[2][3], dc12[2][3], dc13[2][3], dc14[2][3], dc15[2][3], dc16[2][3], dc17[2][3], dc18[2][3];
  bool c21[2][3], c22[2][3], c23[2][3], c24[2][3], c25[2][3], c26[2][3], c27[2][3], c28[2][3];
  bool dc21[2][3], dc22[2][3], dc23[2][3], dc24[2][3], dc25[2][3], dc26[2][3], dc27[2][3], dc28[2][3];
  bool c31[2][3], c32[2][3], c33[2][3], c34[2][3], c35[2][3], c36[2][3], c37[2][3], c38[2][3];
  bool dc31[2][3], dc32[2][3], dc33[2][3], dc34[2][3], dc35[2][3], dc36[2][3], dc37[2][3], dc38[2][3];
  bool c41[2][3], c42[2][3], c43[2][3], c44[2][3], c45[2][3], c46[2][3], c47[2][3], c48[2][3];
  bool dc41[2][3], dc42[2][3], dc43[2][3], dc44[2][3], dc45[2][3], dc46[2][3], dc47[2][3], dc48[2][3];

  // data input
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      t1[i][j] = i * 3 + j + 1;
      d1[i][j] = i * 3 + j + 1;

      t2[i][j] = i * 3 + j + 1;
      d2[i][j] = i * 3 + j + 1;

      t3[i][j] = float16(i * 3 + j + 1);
      d3[i][j] = float16(i * 3 + j + 1);

      t4[i][j] = i * 3 + j + 1;
      d4[i][j] = i * 3 + j + 1;
    }
  }

  // data process
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      t1[i][j] = (i > 0 && j > 0) ? ((t1[i][j] * 2 - 3) * 2) / 2 + t1[i - 1][j - 1] + 1 : 3 - 10 / (3 * t1[i][j]) + 2;
      d1[i][j] = (i > 0 && j > 0) ? ((d1[i][j] * 2 - 3) * 2) / 2 + d1[i - 1][j - 1] + 1 : 3 - 10 / (3 * d1[i][j]) + 2;
      c11[i][j] = (t1[i][j] == d1[i][j]);
      c12[i][j] = (t1[i][j] < 10) && (10 > t1[i][j]);
      c13[i][j] = (t1[i][j] > 0) && (0 < t1[i][j]);
      c14[i][j] = (t1[i][j] <= 5) && (5 >= t1[i][j]);
      c15[i][j] = (t1[i][j] >= 2) && (2 <= t1[i][j]);
      c16[i][j] = (t1[i][j] != 4) && (4 != t1[i][j]);
      c17[i][j] = (1 + t1[i][j] - 1) <= (2 + t1[i][j] - 2);
      c18[i][j] = (abs(t1[i][j] - 66) == abs(66 - t1[i][j]));
      dc11[i][j] = (d1[i][j] == t1[i][j]);
      dc12[i][j] = d1[i][j] < 10;
      dc13[i][j] = d1[i][j] > 0;
      dc14[i][j] = d1[i][j] <= 5;
      dc15[i][j] = d1[i][j] >= 2;
      dc16[i][j] = d1[i][j] != 4;
      dc17[i][j] = (1 + d1[i][j] - 1) <= (2 + d1[i][j] - 2);
      dc18[i][j] = (abs(d1[i][j] - 66) == abs(66 - d1[i][j]));

      t2[i][j] = (i > 0 && j > 0) ? ((2 * t2[i][j] - 3) * 2) / 3 + 1 + t2[i - 1][j - 1] : 3 - 5 / (t2[i][j] * 3) + 2;
      d2[i][j] = (i > 0 && j > 0) ? ((2 * d2[i][j] - 3) * 2) / 3 + 1 + d2[i - 1][j - 1] : 3 - 5 / (d2[i][j] * 3) + 2;
      c21[i][j] = (t2[i][j] == d2[i][j]);
      c22[i][j] = (t2[i][j] < 10) && (10 > t2[i][j]);
      c23[i][j] = (t2[i][j] > 0) && (0 < t2[i][j]);
      c24[i][j] = (t2[i][j] <= 5) && (5 >= t2[i][j]);
      c25[i][j] = (t2[i][j] >= 2) && (2 <= t2[i][j]);
      c26[i][j] = (t2[i][j] != 4) && (4 != t2[i][j]);
      c27[i][j] = (1 + t2[i][j] - 1) <= (2 + t2[i][j] - 2);
      c28[i][j] = (abs(t2[i][j] - 66) == abs(66 - t2[i][j]));
      dc21[i][j] = (d2[i][j] == t2[i][j]);
      dc22[i][j] = d2[i][j] < 10;
      dc23[i][j] = d2[i][j] > 0;
      dc24[i][j] = d2[i][j] <= 5;
      dc25[i][j] = d2[i][j] >= 2;
      dc26[i][j] = d2[i][j] != 4;
      dc27[i][j] = (1 + d2[i][j] - 1) <= (2 + d2[i][j] - 2);
      dc28[i][j] = (abs(d2[i][j] - 66) == abs(66 - d2[i][j]));

      t3[i][j] = (i > 0 && j > 0) ? ((float16(4.31) * t3[i][j] - float16(1.43)) * float16(4.31)) / 5.31 +
                                      t3[i - 1][j - 1] + float16(3.14)
                                  : float16(1.34) - 8.8 / (3.41 * t3[i][j]) + float16(4.13);
      d3[i][j] = (i > 0 && j > 0) ? ((float16(4.31) * d3[i][j] - float16(1.43)) * float16(4.31)) / float16(5.31) +
                                      d3[i - 1][j - 1] + float16(3.14)
                                  : float16(1.34) - float16(8.8) / (float16(3.41) * d3[i][j]) + float16(4.13);
      c31[i][j] = (t3[i][j] == d3[i][j]);
      c32[i][j] = (t3[i][j] < float16(10)) && (float16(10) > t3[i][j]);
      c33[i][j] = (t3[i][j] > float16(0)) && (float16(0) < t3[i][j]);
      c34[i][j] = (t3[i][j] <= 5) && (5 >= t3[i][j]);
      c35[i][j] = (t3[i][j] >= 2) && (2 <= t3[i][j]);
      c36[i][j] = (t3[i][j] != 4) && (4 != t3[i][j]);
      c37[i][j] = (1 + t3[i][j] - 1) <= (2 + t3[i][j] - 2);
      c38[i][j] = (abs(t3[i][j] - 66) == abs(66 - t3[i][j]));
      dc31[i][j] = (d3[i][j] == t3[i][j]);
      dc32[i][j] = d3[i][j] < float16(10);
      dc33[i][j] = d3[i][j] > float16(0);
      dc34[i][j] = d3[i][j] <= float16(5);
      dc35[i][j] = d3[i][j] >= float16(2);
      dc36[i][j] = d3[i][j] != float16(4);
      dc37[i][j] = (float16(1) + d3[i][j] - float16(1)) <= (float16(2) + d3[i][j] - float16(2));
      dc38[i][j] = (abs(d3[i][j] - float16(66)) == abs(float16(66) - d3[i][j]));

      t4[i][j] = (i > 0 && j > 0) ? ((1.1 * t4[i][j] - 1.3) * 2.2) / 9.18 + t4[i - 1][j - 1] + 1
                                  : 3.1 - 11.11 / (t4[i][j] * 3.3 + 2);
      d4[i][j] = (i > 0 && j > 0) ? ((1.1 * d4[i][j] - 1.3) * 2.2) / 9.18 + d4[i - 1][j - 1] + 1
                                  : 3.1 - 11.11 / (d4[i][j] * 3.3 + 2);
      c41[i][j] = (t4[i][j] == d4[i][j]);
      c42[i][j] = (t4[i][j] < 10) && (10 > t4[i][j]);
      c43[i][j] = (t4[i][j] > 0) && (0 < t4[i][j]);
      c44[i][j] = (t4[i][j] <= 5.2) && (5.2 >= t4[i][j]);
      c45[i][j] = (t4[i][j] >= 2.2) && (2.2 <= t4[i][j]);
      c46[i][j] = (t4[i][j] != 4.4) && (4.4 != t4[i][j]);
      c47[i][j] = (1 + t4[i][j] - 1) <= (2 + t4[i][j] - 2);
      c48[i][j] = (abs(t4[i][j] - 66) == abs(66 - t4[i][j]));
      dc41[i][j] = (d4[i][j] == t4[i][j]);
      dc42[i][j] = d4[i][j] < 10;
      dc43[i][j] = d4[i][j] > 0;
      dc44[i][j] = d4[i][j] <= 5.2;
      dc45[i][j] = d4[i][j] >= 2.2;
      dc46[i][j] = d4[i][j] != 4.4;
      dc47[i][j] = (1 + d4[i][j] - 1) <= (2 + d4[i][j] - 2);
      dc48[i][j] = (abs(d4[i][j] - 66) == abs(66 - d4[i][j]));
    }
  }

  // data assert
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      ASSERT_EQ(c11[i][j], dc11[i][j]);
      ASSERT_EQ(c12[i][j], dc12[i][j]);
      ASSERT_EQ(c13[i][j], dc13[i][j]);
      ASSERT_EQ(c14[i][j], dc14[i][j]);
      ASSERT_EQ(c15[i][j], dc15[i][j]);
      ASSERT_EQ(c16[i][j], dc16[i][j]);
      ASSERT_EQ(c17[i][j], dc17[i][j]);
      ASSERT_EQ(c18[i][j], dc18[i][j]);

      ASSERT_EQ(c21[i][j], dc21[i][j]);
      ASSERT_EQ(c22[i][j], dc22[i][j]);
      ASSERT_EQ(c23[i][j], dc23[i][j]);
      ASSERT_EQ(c24[i][j], dc24[i][j]);
      ASSERT_EQ(c25[i][j], dc25[i][j]);
      ASSERT_EQ(c26[i][j], dc26[i][j]);
      ASSERT_EQ(c27[i][j], dc27[i][j]);
      ASSERT_EQ(c28[i][j], dc28[i][j]);

      ASSERT_EQ(c31[i][j], dc31[i][j]);
      ASSERT_EQ(c32[i][j], dc32[i][j]);
      ASSERT_EQ(c33[i][j], dc33[i][j]);
      ASSERT_EQ(c34[i][j], dc34[i][j]);
      ASSERT_EQ(c35[i][j], dc35[i][j]);
      ASSERT_EQ(c36[i][j], dc36[i][j]);
      ASSERT_EQ(c37[i][j], dc37[i][j]);
      ASSERT_EQ(c38[i][j], dc38[i][j]);

      ASSERT_EQ(c41[i][j], dc41[i][j]);
      ASSERT_EQ(c42[i][j], dc42[i][j]);
      ASSERT_EQ(c43[i][j], dc43[i][j]);
      ASSERT_EQ(c44[i][j], dc44[i][j]);
      ASSERT_EQ(c45[i][j], dc45[i][j]);
      ASSERT_EQ(c46[i][j], dc46[i][j]);
      ASSERT_EQ(c47[i][j], dc47[i][j]);
      ASSERT_EQ(c48[i][j], dc48[i][j]);
    }
  }
}

/// Feature: TensorSubscript
/// Description: Test TensorSubscript basic operator time consumption
/// Expectation: time consumption
TEST_F(MindDataTestTensorDE, SubscriptTime) {
  std::shared_ptr<Tensor> tp1, tp2, tp3, tp4, tp5, tp6;
  Tensor::CreateEmpty(TensorShape({10000000}), DataType(DataType::DE_INT32), &tp1);
  Tensor::CreateEmpty(TensorShape({3162, 3162}), DataType(DataType::DE_INT32), &tp2);
  Tensor::CreateEmpty(TensorShape({215, 215, 215}), DataType(DataType::DE_INT32), &tp3);
  Tensor::CreateEmpty(TensorShape({56, 56, 56, 56}), DataType(DataType::DE_INT32), &tp4);
  Tensor::CreateEmpty(TensorShape({25, 25, 25, 25, 25}), DataType(DataType::DE_INT32), &tp5);
  Tensor::CreateEmpty(TensorShape({14, 14, 14, 15, 15, 15}), DataType(DataType::DE_INT32), &tp6);
  Tensor &t1 = *tp1, &t2 = *tp2, &t3 = *tp3, &t4 = *tp4, &t5 = *tp5, &t6 = *tp6;
  int32_t tmp;

  std::cout << "Tensor shape: " << tp1->shape() << std::endl;
  //// start-subscript
  auto startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 10000000; i++) {
    t1[i] = 12345;
  }
  // end-subscript
  auto endTime = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript set time usage: " << fp_ms.count() << std::endl;
  //// start-setitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 10000000; i++) {
    tp1->SetItemAt<int32_t>({i}, 12345);
  }
  // end-setitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tSetItemAt time usage: " << fp_ms.count() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 10000000; i++) {
    tmp = t1[i];
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript get time usage: " << fp_ms.count() << std::endl;
  //// start-getitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 10000000; i++) {
    tp1->GetItemAt<int32_t>(&tmp, {i});
  }
  // end-getitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tGetItemAt time usage: " << fp_ms.count() << std::endl;

  std::cout << "Tensor shape: " << tp2->shape() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 3162; i++) {
    for (int j = 0; j < 3162; j++) {
      t2[i][j] = 12345;
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript set time usage: " << fp_ms.count() << std::endl;
  //// start-setitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 3162; i++) {
    for (int j = 0; j < 3162; j++) {
      tp2->SetItemAt<int32_t>({i, j}, 12345);
    }
  }
  // end-setitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tSetItemAt time usage: " << fp_ms.count() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 3162; i++) {
    for (int j = 0; j < 3162; j++) {
      tmp = t2[i][j];
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript get time usage: " << fp_ms.count() << std::endl;
  //// start-getitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 3162; i++) {
    for (int j = 0; j < 3162; j++) {
      tp2->GetItemAt<int32_t>(&tmp, {i, j});
    }
  }
  // end-getitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tGetItemAt time usage: " << fp_ms.count() << std::endl;

  std::cout << "Tensor shape: " << tp3->shape() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 215; i++) {
    for (int j = 0; j < 215; j++) {
      for (int k = 0; k < 215; k++) {
        t3[i][j][k] = 12345;
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript set time usage: " << fp_ms.count() << std::endl;
  //// start-setitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 215; i++) {
    for (int j = 0; j < 215; j++) {
      for (int k = 0; k < 215; k++) {
        tp3->SetItemAt<int32_t>({i, j, k}, 12345);
      }
    }
  }
  // end-setitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tSetItemAt time usage: " << fp_ms.count() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 215; i++) {
    for (int j = 0; j < 215; j++) {
      for (int k = 0; k < 215; k++) {
        tmp = t3[i][j][k];
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript get time usage: " << fp_ms.count() << std::endl;
  //// start-getitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 215; i++) {
    for (int j = 0; j < 215; j++) {
      for (int k = 0; k < 215; k++) {
        tp3->GetItemAt<int32_t>(&tmp, {i, j, k});
      }
    }
  }
  // end-getitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tGetItemAt time usage: " << fp_ms.count() << std::endl;

  std::cout << "Tensor shape: " << tp4->shape() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 56; i++) {
    for (int j = 0; j < 56; j++) {
      for (int k = 0; k < 56; k++) {
        for (int o = 0; o < 56; o++) {
          t4[i][j][k][o] = 12345;
        }
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript set time usage: " << fp_ms.count() << std::endl;
  //// start-setitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 56; i++) {
    for (int j = 0; j < 56; j++) {
      for (int k = 0; k < 56; k++) {
        for (int o = 0; o < 56; o++) {
          tp4->SetItemAt<int32_t>({i, j, k, o}, 12345);
        }
      }
    }
  }
  // end-setitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tSetItemAt time usage: " << fp_ms.count() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 56; i++) {
    for (int j = 0; j < 56; j++) {
      for (int k = 0; k < 56; k++) {
        for (int o = 0; o < 56; o++) {
          tmp = t4[i][j][k][o];
        }
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript get time usage: " << fp_ms.count() << std::endl;
  //// start-getitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 56; i++) {
    for (int j = 0; j < 56; j++) {
      for (int k = 0; k < 56; k++) {
        for (int o = 0; o < 56; o++) {
          tp4->GetItemAt<int32_t>(&tmp, {i, j, k, o});
        }
      }
    }
  }
  // end-getitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tGetItemAt time usage: " << fp_ms.count() << std::endl;

  std::cout << "Tensor shape: " << tp5->shape() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 25; i++) {
    for (int j = 0; j < 25; j++) {
      for (int k = 0; k < 25; k++) {
        for (int o = 0; o < 25; o++) {
          for (int p = 0; p < 25; p++) {
            t5[i][j][k][o][p] = 12345;
          }
        }
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript set time usage: " << fp_ms.count() << std::endl;
  //// start-setitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 25; i++) {
    for (int j = 0; j < 25; j++) {
      for (int k = 0; k < 25; k++) {
        for (int o = 0; o < 25; o++) {
          for (int p = 0; p < 25; p++) {
            tp5->SetItemAt<int32_t>({i, j, k, o, p}, 12345);
          }
        }
      }
    }
  }
  // end-setitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tSetItemAt time usage: " << fp_ms.count() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 25; i++) {
    for (int j = 0; j < 25; j++) {
      for (int k = 0; k < 25; k++) {
        for (int o = 0; o < 25; o++) {
          for (int p = 0; p < 25; p++) {
            tmp = t5[i][j][k][o][p];
          }
        }
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript get time usage: " << fp_ms.count() << std::endl;
  //// start-getitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 25; i++) {
    for (int j = 0; j < 25; j++) {
      for (int k = 0; k < 25; k++) {
        for (int o = 0; o < 25; o++) {
          for (int p = 0; p < 25; p++) {
            tp5->GetItemAt<int32_t>(&tmp, {i, j, k, o, p});
          }
        }
      }
    }
  }
  // end-getitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tGetItemAt time usage: " << fp_ms.count() << std::endl;

  std::cout << "Tensor shape: " << tp6->shape() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 14; i++) {
    for (int j = 0; j < 14; j++) {
      for (int k = 0; k < 14; k++) {
        for (int o = 0; o < 15; o++) {
          for (int p = 0; p < 15; p++) {
            for (int q = 0; q < 15; q++) {
              t6[i][j][k][o][p][q] = 12345;
            }
          }
        }
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript set time usage: " << fp_ms.count() << std::endl;
  //// start-setitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 14; i++) {
    for (int j = 0; j < 14; j++) {
      for (int k = 0; k < 14; k++) {
        for (int o = 0; o < 15; o++) {
          for (int p = 0; p < 15; p++) {
            for (int q = 0; q < 15; q++) {
              tp6->SetItemAt<int32_t>({i, j, k, o, p, q}, 12345);
            }
          }
        }
      }
    }
  }
  // end-setitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tSetItemAt time usage: " << fp_ms.count() << std::endl;
  //// start-subscript
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 14; i++) {
    for (int j = 0; j < 14; j++) {
      for (int k = 0; k < 14; k++) {
        for (int o = 0; o < 15; o++) {
          for (int p = 0; p < 15; p++) {
            for (int q = 0; q < 15; q++) {
              tmp = t6[i][j][k][o][p][q];
            }
          }
        }
      }
    }
  }
  // end-subscript
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tTensorSubscript get time usage: " << fp_ms.count() << std::endl;
  //// start-getitem
  startTime = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < 14; i++) {
    for (int j = 0; j < 14; j++) {
      for (int k = 0; k < 14; k++) {
        for (int o = 0; o < 15; o++) {
          for (int p = 0; p < 15; p++) {
            for (int q = 0; q < 15; q++) {
              tp6->GetItemAt<int32_t>(&tmp, {i, j, k, o, p, q});
            }
          }
        }
      }
    }
  }
  // end-getitem
  endTime = std::chrono::high_resolution_clock::now();
  fp_ms = endTime - startTime;
  std::cout << "\tGetItemAt time usage: " << fp_ms.count() << std::endl;
}
