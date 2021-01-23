//
// Created by jojo on 1/23/21.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_

#include <vector>
#include "ir/anf.h"

namespace mindspore::device {
class Bucket {
 public:
  Bucket() = default;
  ~Bucket() = default;

  void Init(const std::vector<CNodePtr> &nodes);

 private:
  void DoAllReduce();

};
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_
