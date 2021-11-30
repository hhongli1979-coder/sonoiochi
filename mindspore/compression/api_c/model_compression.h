//
// Created by hgq on 2021/11/5.
//

#ifndef LITE_MODEL_COMPRESSION_H
#define LITE_MODEL_COMPRESSION_H
class ModelCompression {
 public:
  ModelCompression() = default;
  bool Prepare(std::vector<PolicyId> policy_ids, Config config) {
    for (auto policy_id : policy_ids) {
      auto policy = policies_[policy_id];
      policy->Prepare(config);
    }
  }

  Model Optimize(Net net) {
    for (auto policy : policies_) {
      policy->OnNetPrepare(net);
    }
    auto model = ModelOpt(net, optimizer, loss_fn);
    model.AddTrainBeginCallBack();
    model.AddTrainEndCallBack();
    return model;
  }

  bool RegCustomPolicy(PolicyId, Policy);

 private:
  std::vector<Policy> policies_;
};
#endif  // LITE_MODEL_COMPRESSION_H
