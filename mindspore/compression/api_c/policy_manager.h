//
// Created by hgq on 2021/11/5.
//

#ifndef LITE_POLICY_MANAGER_H
#define LITE_POLICY_MANAGER_H
enum PolicyType { kQuantization, kSparse, kCustom };

struct PolicyId {
  PolicyType type;
  int id;

  bool operator<(const PolicyId &other) const {
    if (type != other.type) {
      return type < other.type;
    } else {
      return id < other.id;
    }
  }
};

class PolicyManager {
 public:
  static PolicyManager &GetInstance();
  bool RegPolicy(PolicyId, Policy);
  Policy GetPolicy(PolicyId);

 private:
  std::map<PolicyId, Policy> policies_;
};
#endif  // LITE_POLICY_MANAGER_H
