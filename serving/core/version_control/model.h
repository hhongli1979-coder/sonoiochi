#ifndef MINDSPORE_SERVING_MODEL_H_
#define MINDSPORE_SERVING_MODEL_H_

#include <string>
#include <ctime>
#include <memory>

namespace mindspore {
namespace serving {
class MindSporeModel {
 public:
  MindSporeModel(const std::string &model_name, const std::string &model_path, const std::string &model_version,
                 const time_t &last_update_time);
  ~MindSporeModel() = default;
  std::string GetModelName() { return model_name_; }
  std::string GetModelPath() { return model_path_; }
  std::string GetModelVersion() { return model_version_; }
  time_t GetLastUpdateTime() { return last_update_time_; }
  void SetLastUpdateTime(const time_t &last_update_time) { last_update_time_ = last_update_time; }

 private:
  std::string model_name_;
  std::string model_path_;
  std::string model_version_;
  time_t last_update_time_;
};

using MindSporeModelPtr = std::shared_ptr<MindSporeModel>;
}  // namespace serving
}  // namespace mindspore

#endif  // !MINDSPORE_SERVING_MODEL_H_