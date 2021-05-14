#include <iostream>
#include <memory>
#include <string>

//#include "common/common.h"
#include "include/dataset/datasets.h"
#include "include/dataset/transforms.h"
#include "include/dataset/vision_lite.h"

using namespace mindspore::dataset;
using mindspore::dataset::BorderType;
using mindspore::dataset::Tensor;


void test_1() {
  std::cout << "User code running ..." << std::endl;

  // Create an MNist Dataset
  std::string folder_path = "/home/mohammad/mindspore/mindspore/lite/tools/dataset/cropper/data/dataset/testMnistData";
  std::shared_ptr<Dataset> ds = Mnist(folder_path, "all", std::make_shared<RandomSampler>(false, 20));
//  EXPECT_NE(ds, nullptr);

  // Create objects for the tensor ops
  std::shared_ptr<TensorTransform> resize_op1(new vision::Resize({777, 777}));
  std::shared_ptr<TensorTransform> resize_op2(new vision::Resize({777, 777}));
  transforms::Compose compose({ resize_op1, resize_op2});

  // Create a Map operation on ds
  ds = ds->Map({compose}, {"image"});
//  EXPECT_NE(ds, nullptr);

  // Create an iterator over the result of the above dataset
  // This will trigger the creation of the Execution Tree and launch it.
  std::shared_ptr<Iterator> iter = ds->CreateIterator();
//  EXPECT_NE(iter, nullptr);

  // Iterate the dataset and get each row
  std::unordered_map<std::string, mindspore::MSTensor> row;
  iter->GetNextRow(&row);

  uint64_t i = 0;
  while (row.size() != 0) {
    i++;
    auto image = row["image"];
    auto label = row["label"];
//    MS_LOG(INFO) << "Tensor image shape: " << image.Shape();
//    MS_LOG(INFO) << "Label shape: " << label.Shape();
//    EXPECT_EQ(image.Shape()[0], 777);
//    EXPECT_EQ(image.Shape()[1], 777);
    iter->GetNextRow(&row);
  }

//  EXPECT_EQ(i, 3);

  // Manually terminate the pipeline
  iter->Stop();
  std::cout << "User code finished." << std::endl;
}

int main(){
  test_1();
  return 0;
}