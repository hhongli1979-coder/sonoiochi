/**
* Copyright 2022 Huawei Technologies Co., Ltd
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
#include <sys/mman.h>

#include "common/common_test.h"
#include "utils/system/file_aio_utils.h"
#include "utils/system/env.h"

namespace mindspore {
namespace system {
constexpr size_t kBlockSize = 1024 * 1024;
constexpr size_t kQueueDepth = 8;
constexpr size_t kAlignSize = 512;
constexpr char file_name[] = "./test_aio.txt";
constexpr char file_name_second[] = "./test_aio_second.txt";
class TestFileAIOUtils : public UT::Common {
 public:
  TestFileAIOUtils() = default;

  void SetUp() override {
    FileAIOConf config{kBlockSize, kQueueDepth};
    file_aio_utils_ = std::make_shared<FileAIOUtils>(config);
    const auto fp = Env::GetFileSystem()->CreateWriteFile(file_name);
    fp->Close();
  }

  void TearDown() override {
    Env::GetFileSystem()->DeleteFile(file_name);
  }

  void TestFileAIOWrite(size_t byte_size) {
    char *data = nullptr;
    ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&data), kAlignSize, byte_size), 0);
    InitData(data, byte_size);
    ASSERT_NE(file_aio_utils_, nullptr);
    ASSERT_TRUE(file_aio_utils_->Write(file_name, data, byte_size));
    size_t read_size = 0;
    char *read_data = nullptr;
    ReadFile(file_name, &read_size, &read_data);
    ASSERT_EQ(byte_size, read_size);
    for (size_t i = 0; i < byte_size; ++i) {
      ASSERT_EQ(data[i], read_data[i]);
    }
    delete[] read_data;
    free(data);
  }

  void TestFileAIORead(size_t byte_size) {
    char *data = nullptr;
    const auto fp = Env::GetFileSystem()->CreateWriteFile(file_name);
    ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&data), kAlignSize, byte_size), 0);
    InitData(data, byte_size);
    fp->PWrite(data, byte_size, 0);
    fp->Close();
    ASSERT_NE(file_aio_utils_, nullptr);
    char *read_data = nullptr;
    ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&read_data), kAlignSize, byte_size), 0);
    ASSERT_TRUE(file_aio_utils_->Read(file_name, read_data, byte_size));
    for (size_t i = 0; i < byte_size; ++i) {
      ASSERT_EQ(data[i], read_data[i]);
    }
    free(data);
    free(read_data);
  }

  void TestFileAIOWriteAsync(size_t byte_size) {
    char *data = nullptr;
    ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&data), kAlignSize, byte_size), 0);
    InitData(data, byte_size);
    ASSERT_NE(file_aio_utils_, nullptr);
    const auto sync_key = file_aio_utils_->GetNextSyncKey();
    ASSERT_TRUE(file_aio_utils_->WriteAsync(file_name, data, byte_size, sync_key));
    ASSERT_TRUE(file_aio_utils_->Wait(sync_key));
    size_t read_size = 0;
    char *read_data = nullptr;
    ReadFile(file_name, &read_size, &read_data);
    ASSERT_EQ(byte_size, read_size);
    for (size_t i = 0; i < byte_size; ++i) {
      ASSERT_EQ(data[i], read_data[i]);
    }
    delete[] read_data;
    free(data);
  }

  void TestFileAIOReadAsync(size_t byte_size) {
    char *data = nullptr;
    const auto fp = Env::GetFileSystem()->CreateWriteFile(file_name);
    ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&data), kAlignSize, byte_size), 0);
    InitData(data, byte_size);
    fp->PWrite(data, byte_size, 0);
    fp->Close();
    ASSERT_NE(file_aio_utils_, nullptr);
    char *read_data = nullptr;
    ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&read_data), kAlignSize, byte_size), 0);
    const auto sync_key = file_aio_utils_->GetNextSyncKey();
    ASSERT_TRUE(file_aio_utils_->ReadAsync(file_name, read_data, byte_size, sync_key));
    ASSERT_TRUE(file_aio_utils_->Wait(sync_key));
    for (size_t i = 0; i < byte_size; ++i) {
      ASSERT_EQ(data[i], read_data[i]);
    }
    free(data);
    free(read_data);
  }

  void InitData(char *data, size_t byte_size) {
    ASSERT_EQ(memset_s(data, byte_size, 'O', byte_size), EOK);
    char spy = 'a';
    while (spy <= 'z') {
      const size_t i = pow(spy, 2);
      if (i >= byte_size) {
        break;
      }
      data[i] = spy;
      spy += 1;
    }
  }

 public:
  std::shared_ptr<FileAIOUtils> file_aio_utils_{nullptr};
};

TEST_F(TestFileAIOUtils, TestFileAIOWriteExactBatch) {
  TestFileAIOWrite(kBlockSize * kQueueDepth * 3);
}

TEST_F(TestFileAIOUtils, TestFileAIOWriteExactBlock) {
  TestFileAIOWrite(kBlockSize * 11);
}

TEST_F(TestFileAIOUtils, TestFileAIOWrite) {
  TestFileAIOWrite(kBlockSize * 11 + kAlignSize * 17);
}

TEST_F(TestFileAIOUtils, TestFileAIOReadExactBatch) {
  TestFileAIORead(kBlockSize * kQueueDepth * 2);
}

TEST_F(TestFileAIOUtils, TestFileAIOReadExactBlock) {
  TestFileAIORead(kBlockSize * 11);
}

TEST_F(TestFileAIOUtils, TestFileAIORead) {
  TestFileAIORead(kBlockSize * 7 + kAlignSize * 17);
}

TEST_F(TestFileAIOUtils, TestFileAIOWriteAsyncExactBatch) {
  TestFileAIOWriteAsync(kBlockSize * kQueueDepth * 3);
}

TEST_F(TestFileAIOUtils, TestFileAIOWriteAsyncExactBlock) {
  TestFileAIOWriteAsync(kBlockSize * 11);
}

TEST_F(TestFileAIOUtils, TestFileAIOWriteAsync) {
  TestFileAIOWriteAsync(kBlockSize * 11 + kAlignSize * 17);
}

TEST_F(TestFileAIOUtils, TestFileAIOReadAsyncExactBatch) {
  TestFileAIOReadAsync(kBlockSize * kQueueDepth * 2);
}

TEST_F(TestFileAIOUtils, TestFileAIOReadAsyncExactBlock) {
  TestFileAIOReadAsync(kBlockSize * 11);
}

TEST_F(TestFileAIOUtils, TestFileAIOReadAsync) {
  TestFileAIOReadAsync(kBlockSize * 7 + kAlignSize * 17);
}

TEST_F(TestFileAIOUtils, TestFileAIOReadWrite) {
  const size_t byte_size = (kBlockSize * 5 + kAlignSize * 11);
  char *data = nullptr;
  ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&data), kAlignSize, byte_size), 0);
  InitData(data, byte_size);
  ASSERT_NE(file_aio_utils_, nullptr);
  ASSERT_TRUE(file_aio_utils_->Write(file_name, data, byte_size));

  char *read_data = nullptr;
  ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&read_data), kAlignSize, byte_size), 0);
  ASSERT_TRUE(file_aio_utils_->Read(file_name, read_data, byte_size));
  for (size_t i = 0; i < byte_size; ++i) {
    ASSERT_EQ(data[i], read_data[i]);
  }
  free(data);
  free(read_data);
}

TEST_F(TestFileAIOUtils, TestFileAIOReadWriteAsync) {
  const size_t byte_size = (kBlockSize * 9 + kAlignSize * 11);
  const size_t byte_size_second = (kAlignSize * 101);
  ASSERT_NE(file_aio_utils_, nullptr);
  const auto fp = Env::GetFileSystem()->CreateWriteFile(file_name_second);

  char *data = nullptr;
  ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&data), kAlignSize, byte_size), 0);
  InitData(data, byte_size);
  const auto write_sync_key = file_aio_utils_->GetNextSyncKey();
  ASSERT_TRUE(file_aio_utils_->WriteAsync(file_name, data, byte_size, write_sync_key));

  char *data_second = nullptr;
  ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&data_second), kAlignSize, byte_size_second), 0);
  InitData(data_second, byte_size_second);
  const auto write_sync_key_second = file_aio_utils_->GetNextSyncKey();
  ASSERT_TRUE(file_aio_utils_->WriteAsync(file_name_second, data_second, byte_size_second, write_sync_key_second));

  char *read_data_second = nullptr;
  ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&read_data_second), kAlignSize, byte_size_second), 0);
  const auto read_sync_key_second = file_aio_utils_->GetNextSyncKey();
  ASSERT_TRUE(file_aio_utils_->Wait(write_sync_key_second));
  ASSERT_TRUE(file_aio_utils_->ReadAsync(file_name_second, read_data_second, byte_size_second, read_sync_key_second));
  ASSERT_TRUE(file_aio_utils_->Wait(read_sync_key_second));
  for (size_t i = 0; i < byte_size_second; ++i) {
    ASSERT_EQ(data_second[i], read_data_second[i]);
  }

  char *read_data = nullptr;
  ASSERT_EQ(posix_memalign(reinterpret_cast<void **>(&read_data), kAlignSize, byte_size), 0);
  const auto read_sync_key = file_aio_utils_->GetNextSyncKey();
  ASSERT_TRUE(file_aio_utils_->Wait(write_sync_key));
  ASSERT_TRUE(file_aio_utils_->ReadAsync(file_name, read_data, byte_size, read_sync_key));
  ASSERT_TRUE(file_aio_utils_->Wait(read_sync_key));
  for (size_t i = 0; i < byte_size; ++i) {
    ASSERT_EQ(data[i], read_data[i]);
  }
  free(data);
  free(read_data);
  free(data_second);
  free(read_data_second);
  fp->Close();
}
}
}