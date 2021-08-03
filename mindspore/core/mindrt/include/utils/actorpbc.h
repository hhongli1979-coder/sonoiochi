/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: Actor Protobuf_c
 * Author: L00435391
 * Create: 2019-2-14
 */

#ifndef __ACTOR_PBC_HPP__
#define __ACTOR_PBC_HPP__

#include "actor/actor.h"
#include "utils/protoc_utils.h"
namespace mindspore {
class ActorPBC : public ActorBase {
 public:
  ActorPBC(const std::string &name);
  ~ActorPBC();

  template <typename M>
  inline int SendMsg(const AID &to, const M *message, const std::string &msgName = "", bool remoteLink = false) {
    return SendMsg(to, (const ProtobufCMessage *)message, msgName, remoteLink);
  }
  int SendMsg(const AID &to, const ProtobufCMessage *message, const std::string &msgName = "", bool remoteLink = false);

  inline int SendMsg(const AID &to, std::string &&name, std::string &&msg, bool remoteLink = false) {
    return Send(to, std::move(name), std::move(msg), remoteLink);
  }

 protected:
  using ActorPbFunction = std::function<void(const std::unique_ptr<MessageBase> &msg)>;

  // register the message handle
  template <typename T, typename M>
  void Install(const std::string &msgName, void (T::*method)(const mindspore::AID &, const M *),
               const ProtobufCMessageDescriptor *descriptor) {
    ActorPbFunction func = std::bind(&BehaviorBasePBC<T, M>, static_cast<T *>(this), method,
                                     (const ProtobufCMessageDescriptor *)descriptor, std::placeholders::_1);

    Receive(msgName, std::move(func));
  }

 private:
  template <typename T, typename M>
  static void BehaviorBasePBC(T *t, void (T::*method)(const AID &, const M *),
                              const ProtobufCMessageDescriptor *descriptor, std::unique_ptr<MessageBase> &msg) {
    // unpack
    std::string &body = msg->Body();
    M *pbMsg = (M *)protobuf_c_message_unpack(descriptor, nullptr, body.size(),
                                              reinterpret_cast<uint8_t *>(const_cast<char *>((body.data()))));

    // callback
    (t->*method)(msg->From(), pbMsg);

    // free unpack
    protobuf_c_message_free_unpacked((ProtobufCMessage *)pbMsg, nullptr);
    return;
  }
};

}  // namespace mindspore

#endif
