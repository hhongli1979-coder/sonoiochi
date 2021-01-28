//
// Created by jojo on 1/26/21.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_BUCKET_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_BUCKET_H_

#include "runtime/device/data_parallel/bucket.h"

namespace mindspore::device::ascend {
class AscendBucket : public Bucket {
 public:
  AscendBucket(uint32_t id, uint32_t bucket_size) : Bucket(id, bucket_size) {}
  ~AscendBucket() override;

 private:
  void FreeDeviceMem() override;
  void CopyTensorToContiguousMemory() override;
  void LaunchAllReduce() override;
  void LaunchWaitEvent() override;
  void LaunchRecordEvent() override;
};
}  // namespace mindspore::device::ascend
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_BUCKET_H_
