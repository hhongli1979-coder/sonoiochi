#include "common/common.h"
#include "include/api/types.h"
#include "minddata/dataset/include/dataset/datasets.h"
#include "minddata/dataset/include/dataset/audio.h"
#include "minddata/dataset/include/dataset/execute.h"
#include "minddata/dataset/include/dataset/transforms.h"
#include "utils/log_adapter.h"
using mindspore::dataset::CVTensor;
using namespace mindspore::dataset;
using mindspore::dataset::BorderType;
using mindspore::dataset::Tensor;
class AudioCreateDctTest : public UT::DatasetOpTesting {
 protected:
};

TEST_F(AudioCreateDctTest, TestCreateDct01) {
  MS_LOG(INFO) << "Basic Function Test";
  mindspore::MSTensor output;
  Status s01 = audio::CreateDct(&output, 200, 400, "None");
  EXPECT_TRUE(s01.IsOk());
}

TEST_F(AudioCreateDctTest, TestCreateDct02) {
  MS_LOG(INFO) << "Basic Function Test";
  mindspore::MSTensor output;
  Status s02 = audio::CreateDct(&output, 200, 400, "ortho");
  EXPECT_TRUE(s02.IsOk());
}
// 2.1.2 参数完备性验证
TEST_F(AudioCreateDctTest, TestCreateDctWithWrongArg) {
  MS_LOG(INFO) << "Wrong Arg.";
  mindspore::MSTensor output;
  // Check n_mfcc
  MS_LOG(INFO) << "n_mfcc is negtive.";
  Status s03 = audio::CreateDct(&output, -200, 400, "None");
  EXPECT_FALSE(s03.IsOk());
  // Check n_mels
  MS_LOG(INFO) << "n_mels is negtive.";
  Status s04 = audio::CreateDct(&output, 200, -400, "ortho");
  EXPECT_FALSE(s04.IsOk());
  // Check norm
  MS_LOG(INFO) << "norm should be None or ortho.";
  Status s05 = audio::CreateDct(&output, 200, 400, "test");
  EXPECT_FALSE(s05.IsOk());
}
