/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "mindarmour/cipher/cipher_mgr.h"
#include <utility>
#include <algorithm>
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "openssl/rand.h"
#include "mindarmour/secure_protocol/random.h"
#include "mindarmour/secure_protocol/key_agreement.h"
#include "ps/server/meta_storage.h"
#include "proto/ps.pb.h"
#include "ps/common/common.h"
#include "ps/server/model_storage.h"
#include "ps/server/kernel/round/round_kernel.h"
#include "ps/server/kernel/round/round_kernel_factory.h"

namespace mindspore {
namespace mindarmour {

bool CipherMgr::Init(const CipherPublicPara &param, size_t time_out_mutex, size_t client_num_need,
                     size_t share_clients_num_need, size_t reconstruct_clients_num_need, size_t get_model_num_need) {
  MS_LOG(INFO) << "CipherMgr::Init START";
  int return_num = 0;
  return_num = memcpy_s(publicparam_.prime, PRIME_MAX_LEN, param.prime, PRIME_MAX_LEN);
  if (return_num != 0) {
    return false;
  }
  return_num = memcpy_s(publicparam_.p, SECRET_MAX_LEN, publicparam_.p, SECRET_MAX_LEN);
  if (return_num != 0) {
    return false;
  }
  publicparam_.g = param.g;
  publicparam_.t = param.t;
  secrets_minnums_ = param.t;
  client_num_need_ = client_num_need;
  featuremap_ = ps::ModelStorage::GetInstance().model_size() / sizeof(float);
  share_clients_num_need_ = share_clients_num_need;
  reconstruct_clients_num_need_ = reconstruct_clients_num_need;
  get_model_num_need_ = get_model_num_need;
  time_out_mutex_ = time_out_mutex;
  publicparam_.dp_eps = param.dp_eps;
  publicparam_.dp_delta = param.dp_delta;
  publicparam_.dp_norm_clip = param.dp_norm_clip;
  publicparam_.encrypt_type = param.encrypt_type;

  if (Check_Parames() == false) {
    MS_LOG(ERROR) << "Cipher parameters are illegal.";
    return false;
  }

  RegisterClass();
  MS_LOG(INFO) << " CipherMgr client_num_need_ : " << client_num_need_;
  MS_LOG(INFO) << " CipherMgr share_clients_num_need_ : " << share_clients_num_need_;
  MS_LOG(INFO) << " CipherMgr reconstruct_clients_num_need_ : " << reconstruct_clients_num_need_;
  MS_LOG(INFO) << " CipherMgr featuremap_ : " << featuremap_;

  MS_LOG(INFO) << " CipherMgr::Init Success";
  return true;
}

void CipherMgr::RegisterClass() {
  ps::ClusterStoredValue exchange_kyes_client_list;
  ps::MetaStorage::GetInstance().RegisterValue(ps::kCtxExChangeKeysClientList, exchange_kyes_client_list);
  ps::ClusterStoredValue clients_keys;
  ps::MetaStorage::GetInstance().RegisterValue(ps::kCtxClientsKeys, clients_keys);
  ps::ClusterStoredValue reconstruct_client_list;
  ps::MetaStorage::GetInstance().RegisterValue(ps::kCtxReconstructClientList, reconstruct_client_list);
  ps::ClusterStoredValue clients_reconstruct_shares;
  ps::MetaStorage::GetInstance().RegisterValue(ps::kCtxClientsReconstructShares, clients_reconstruct_shares);
  ps::ClusterStoredValue share_secretes_client_list;
  ps::MetaStorage::GetInstance().RegisterValue(ps::kCtxShareSecretsClientList, share_secretes_client_list);
  ps::ClusterStoredValue clients_encrypt_shares;
  ps::MetaStorage::GetInstance().RegisterValue(ps::kCtxClientsEncryptedShares, clients_encrypt_shares);
}

bool CipherMgr::Check_Parames() {
  bool flag = true;
  if (featuremap_ < 1) {
    MS_LOG(ERROR) << "Cipher parameter featuremap_ " << featuremap_ << " is illegal.";
    flag = false;
  }
  if (secrets_minnums_ < 1) {
    MS_LOG(ERROR) << "Cipher parameter secrets_minnums_ " << secrets_minnums_ << " is illegal.";
    flag = false;
  }
  if (share_clients_num_need_ <= secrets_minnums_) {
    MS_LOG(ERROR) << "Cipher parameter share_clients_num_need_ and secrets_minnums_ are illegal.";
    MS_LOG(ERROR) << "Cipher parameter share_clients_num_need_ " << share_clients_num_need_ << " and "
                  << "secrets_minnums_ " << secrets_minnums_;
    return false;
  }
  if (share_clients_num_need_ < reconstruct_clients_num_need_) {
    MS_LOG(ERROR) << "Cipher parameter share_clients_num_need_ and reconstruct_clients_num_need_ are illegal.";
    MS_LOG(ERROR) << "Cipher parameter share_clients_num_need_ " << share_clients_num_need_ << " and "
                  << "reconstruct_clients_num_need_ " << reconstruct_clients_num_need_;
    return false;
  }
  if (client_num_need_ < share_clients_num_need_) {
    MS_LOG(ERROR) << "Cipher parameter client_num_need_  and share_clients_num_need_ are illegal.";
    MS_LOG(ERROR) << "Cipher parameter client_num_need_ " << client_num_need_ << " and "
                  << "share_clients_num_need_ " << share_clients_num_need_;
    return false;
  }

  return flag;
}

void CipherMgr::Cipher(const std::string &uri) {
  MS_LOG(INFO) << "Cipher " << uri;
  sleep(3);
  return;
}

void CipherMgr::BuildShareSecretsRsp(std::shared_ptr<ps::FBBuilder> share_secrets_resp_builder,
                                     const schema::ResponseCode retcode, const string &reason,
                                     const string &next_req_time, const int iteration) {
  const int rsp_retcode = retcode;
  auto rsp_reason = share_secrets_resp_builder->CreateString(reason);
  auto rsp_next_req_time = share_secrets_resp_builder->CreateString(next_req_time);
  int rsp_iteration = iteration;
  auto share_secrets_rsp = schema::CreateResponseShareSecrets(*share_secrets_resp_builder, rsp_retcode, rsp_reason,
                                                              rsp_next_req_time, rsp_iteration);
  share_secrets_resp_builder->Finish(share_secrets_rsp);

  return;
}

void CipherMgr::ClearShareSecrets() {
  ps::MetaStorage::GetInstance().ResetValue(ps::kCtxShareSecretsClientList);
  ps::MetaStorage::GetInstance().ResetValue(ps::kCtxClientsEncryptedShares);
}

void CipherMgr::GetClientSharesFromServer(const char *list_name,
                                          std::map<std::string, std::vector<clientshare_str>> *clients_shares_list) {
  const ps::ClusterStoredValue &clients_shares_pb_out = ps::MetaStorage::GetInstance().GetValue(list_name);
  const ps::ClientShares &clients_shares_pb = clients_shares_pb_out.client_shares();
  auto iter = clients_shares_pb.client_secret_shares().begin();
  for (; iter != clients_shares_pb.client_secret_shares().end(); ++iter) {
    // const PairClientShares & pair_client_encrypt_shares_pb = clients_shares_pb.client_secret_shares();
    std::string fl_id = iter->first;
    const ps::SharesPb &shares_pb = iter->second;
    std::vector<clientshare_str> encrpted_shares_new;
    for (int index_shares = 0; index_shares < shares_pb.clientsharestrs_size(); ++index_shares) {
      const ps::ClientShareStr &client_share_str_pb = shares_pb.clientsharestrs(index_shares);
      clientshare_str new_clientshare;
      new_clientshare.fl_id = client_share_str_pb.fl_id();
      new_clientshare.index = client_share_str_pb.index();
      new_clientshare.share.assign(client_share_str_pb.share().begin(), client_share_str_pb.share().end());
      encrpted_shares_new.push_back(new_clientshare);
    }
    clients_shares_list->insert(std::pair<std::string, std::vector<clientshare_str>>(fl_id, encrpted_shares_new));
  }
}

void CipherMgr::GetClientListFromServer(const char *list_name, std::vector<std::string> *clients_list) {
  const ps::ClusterStoredValue &client_list_pb_out = ps::MetaStorage::GetInstance().GetValue(list_name);
  const ps::UpdateModelClientList &client_list_pb = client_list_pb_out.client_list();
  for (int i = 0; i < client_list_pb.fl_id_size(); ++i) {
    std::string fl_id = client_list_pb.fl_id(i);
    clients_list->push_back(fl_id);
  }
}

void CipherMgr::GetClientKeysFromServer(
  const char *list_name, std::map<std::string, std::vector<std::vector<unsigned char>>> *clients_keys_list) {
  const ps::ClusterStoredValue &clients_keys_pb_out = ps::MetaStorage::GetInstance().GetValue(list_name);
  const ps::ClientKeys &clients_keys_pb = clients_keys_pb_out.client_keys();

  for (auto iter = clients_keys_pb.client_keys().begin(); iter != clients_keys_pb.client_keys().end(); ++iter) {
    // const PairClientKeys & pair_client_keys_pb = clients_keys_pb.client_keys(i);
    std::string fl_id = iter->first;
    ps::KeysPb keys_pb = iter->second;
    std::vector<unsigned char> cpk(keys_pb.key(0).begin(), keys_pb.key(0).end());
    std::vector<unsigned char> spk(keys_pb.key(1).begin(), keys_pb.key(1).end());
    std::vector<std::vector<unsigned char>> cur_keys;
    cur_keys.push_back(cpk);
    cur_keys.push_back(spk);
    clients_keys_list->insert(std::pair<std::string, std::vector<std::vector<unsigned char>>>(fl_id, cur_keys));
  }
}

bool CipherMgr::GetClientNoisesFromServer(const char *list_name, std::vector<float> *cur_public_noise) {
  const ps::ClusterStoredValue &clients_noises_pb_out = ps::MetaStorage::GetInstance().GetValue(list_name);
  const ps::ClientNoises &clients_noises_pb = clients_noises_pb_out.client_noises();
  if (clients_noises_pb.has_one_client_noises() == false) {
    return false;
  }
  cur_public_noise->assign(clients_noises_pb.one_client_noises().noise().begin(),
                           clients_noises_pb.one_client_noises().noise().end());
  return true;
}

void CipherMgr::UpdateClientToServer(const char *list_name, const std::string &fl_id) {
  ps::FLId fl_id_pb;
  fl_id_pb.set_fl_id(fl_id);
  ps::ClusterTransValue client_pb;
  client_pb.set_name(list_name);
  client_pb.mutable_fl_id()->MergeFrom(fl_id_pb);
  ps::MetaStorage::GetInstance().UpdateValue(client_pb);
}

void CipherMgr::UpdateClientKeyToServer(const char *list_name, const std::string &fl_id,
                                        const std::vector<std::vector<unsigned char>> &cur_public_key) {
  // update new item to memory server.
  ps::KeysPb keys;
  keys.add_key()->assign(cur_public_key[0].begin(), cur_public_key[0].end());
  keys.add_key()->assign(cur_public_key[1].begin(), cur_public_key[1].end());
  ps::PairClientKeys pair_client_keys_pb;
  pair_client_keys_pb.set_fl_id(fl_id);
  pair_client_keys_pb.mutable_client_keys()->MergeFrom(keys);
  ps::ClusterTransValue client_and_keys_pb;
  client_and_keys_pb.set_name(list_name);
  client_and_keys_pb.mutable_pair_client_keys()->MergeFrom(pair_client_keys_pb);
  ps::MetaStorage::GetInstance().UpdateValue(client_and_keys_pb);
}

void CipherMgr::UpdateClientNoiseToServer(const char *list_name, const std::vector<float> &cur_public_noise) {
  // update new item to memory server.
  ps::OneClientNoises noises_pb;
  *noises_pb.mutable_noise() = {cur_public_noise.begin(), cur_public_noise.end()};
  ps::ClusterTransValue client_noises_pb;
  client_noises_pb.set_name(list_name);
  client_noises_pb.mutable_one_client_noises()->MergeFrom(noises_pb);
  ps::MetaStorage::GetInstance().UpdateValue(client_noises_pb);
}

void CipherMgr::UpdateClientShareToServer(
  const char *list_name, const std::string &fl_id,
  const flatbuffers::Vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *shares) {
  int size_shares = shares->size();
  ps::SharesPb shares_pb;
  for (int index = 0; index < size_shares; ++index) {
    // new item
    ps::ClientShareStr *client_share_str_new_p = shares_pb.add_clientsharestrs();
    std::string fl_id_new = (*shares)[index]->fl_id()->str();
    int index_new = (*shares)[index]->index();
    auto share = (*shares)[index]->share();
    client_share_str_new_p->set_share(reinterpret_cast<const char *>(share->data()), share->size());
    client_share_str_new_p->set_fl_id(fl_id_new);
    client_share_str_new_p->set_index(index_new);
  }
  ps::PairClientShares pair_client_shares_pb;
  pair_client_shares_pb.set_fl_id(fl_id);
  pair_client_shares_pb.mutable_client_shares()->MergeFrom(shares_pb);
  ps::ClusterTransValue client_and_shares_pb;
  client_and_shares_pb.set_name(list_name);
  client_and_shares_pb.mutable_pair_client_shares()->MergeFrom(pair_client_shares_pb);
  ps::MetaStorage::GetInstance().UpdateValue(client_and_shares_pb);
}

bool CipherMgr::ShareSecrets(const int cur_iterator, const schema::RequestShareSecrets *share_secrets_req,
                             std::shared_ptr<ps::FBBuilder> share_secrets_resp_builder, const string next_req_time) {
  MS_LOG(INFO) << "CipherMgr::ShareSecrets START";
  // step 0: check whether the parameters are legal.
  if (share_secrets_req == nullptr) {
    MS_LOG(ERROR) << "Request is nullptr or Response builder is nullptr.";
    std::string reason = "Request is nullptr or Response builder is nullptr.";
    BuildShareSecretsRsp(share_secrets_resp_builder, schema::ResponseCode_RequestError, reason, next_req_time,
                         cur_iterator);
    return false;
  }

  // step 1: get client list and share secrets from memory server.
  std::vector<std::string> clients_share_list;
  GetClientListFromServer(ps::kCtxShareSecretsClientList, &clients_share_list);
  std::vector<std::string> clients_exchange_list;
  GetClientListFromServer(ps::kCtxExChangeKeysClientList, &clients_exchange_list);
  std::map<std::string, std::vector<clientshare_str>> encrypted_shares_all;
  GetClientSharesFromServer(ps::kCtxClientsEncryptedShares, &encrypted_shares_all);

  // step 2: update new item to memory server. serialise: update pb struct to memory server.
  int iteration = share_secrets_req->iteration();
  std::string fl_id_src = share_secrets_req->fl_id()->str();
  if (find(clients_exchange_list.begin(), clients_exchange_list.end(), fl_id_src) ==
      clients_exchange_list.end()) {  // the client not in clients_exchange_list, return false.
    BuildShareSecretsRsp(share_secrets_resp_builder, schema::ResponseCode_RequestError,
                         ("client share seceret is not in clients_exchange list. && client is illegal"), next_req_time,
                         iteration);
    return false;
  }
  if (find(clients_share_list.begin(), clients_share_list.end(), fl_id_src) !=
      clients_share_list.end()) {  // the client is already exists, return false.
    BuildShareSecretsRsp(share_secrets_resp_builder, schema::ResponseCode_RepeatRequest,
                         ("client sharesecret already exists."), next_req_time, iteration);
    return false;
  }
  {  // update new item to memory server.
    const flatbuffers::Vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *encrypted_shares =
      (share_secrets_req->encrypted_shares());
    UpdateClientShareToServer(ps::kCtxClientsEncryptedShares, fl_id_src, encrypted_shares);
    UpdateClientToServer(ps::kCtxShareSecretsClientList, fl_id_src);
    BuildShareSecretsRsp(share_secrets_resp_builder, schema::ResponseCode_SucNotReady, ("OK"), next_req_time,
                         iteration);
    MS_LOG(INFO) << "CipherMgr::ShareSecrets Success";
    return true;
  }
}

void CipherMgr::BuildGetSecretsRsp(std::shared_ptr<ps::FBBuilder> get_secrets_resp_builder,
                                   schema::ResponseCode retcode, int iteration, std::string next_req_time,
                                   std::vector<flatbuffers::Offset<mindspore::schema::ClientShare>> *encrypted_shares) {
  int rsp_retcode = retcode;
  int rsp_iteration = iteration;
  auto rsp_next_req_time = get_secrets_resp_builder->CreateString(next_req_time);
  if (encrypted_shares == 0) {
    auto get_secrets_rsp =
      schema::CreateReturnShareSecrets(*get_secrets_resp_builder, rsp_retcode, rsp_iteration, 0, rsp_next_req_time);
    get_secrets_resp_builder->Finish(get_secrets_rsp);
  } else {
    auto encrypted_shares_rsp = get_secrets_resp_builder->CreateVector(*encrypted_shares);
    auto get_secrets_rsp = CreateReturnShareSecrets(*get_secrets_resp_builder, rsp_retcode, rsp_iteration,
                                                    encrypted_shares_rsp, rsp_next_req_time);
    get_secrets_resp_builder->Finish(get_secrets_rsp);
  }

  return;
}

bool CipherMgr::GetSecrets(const schema::GetShareSecrets *get_secrets_req,
                           std::shared_ptr<ps::FBBuilder> get_secrets_resp_builder, const std::string &next_req_time) {
  MS_LOG(INFO) << "CipherMgr::GetSecrets START";
  // step 0: check whether the parameters are legal.
  if (get_secrets_req == nullptr) {
    BuildGetSecretsRsp(get_secrets_resp_builder, schema::ResponseCode_SystemError, 0, next_req_time, 0);
    MS_LOG(ERROR) << "GetSecrets: get_secrets_req is nullptr.";
    return false;
  }

  // step 1: get client list and client shares list from memory server.
  std::vector<std::string> clients_share_list;
  GetClientListFromServer(ps::kCtxShareSecretsClientList, &clients_share_list);
  std::map<std::string, std::vector<clientshare_str>> encrypted_shares_all;
  GetClientSharesFromServer(ps::kCtxClientsEncryptedShares, &encrypted_shares_all);
  int iteration = get_secrets_req->iteration();
  size_t share_clients_num = clients_share_list.size();
  if (share_clients_num_need_ > share_clients_num) {  // the client num is not enough, return false.
    BuildGetSecretsRsp(get_secrets_resp_builder, schema::ResponseCode_SucNotReady, iteration, next_req_time, 0);
    MS_LOG(INFO) << "GetSecrets: the client num is not enough: share_clients_num < share_clients_num_need_";
    return false;
  }
  std::string fl_id = get_secrets_req->fl_id()->str();
  if (find(clients_share_list.begin(), clients_share_list.end(), fl_id) ==
      clients_share_list.end()) {  // the client is not in client list, return false.
    BuildGetSecretsRsp(get_secrets_resp_builder, schema::ResponseCode_RequestError, iteration, next_req_time, 0);
    MS_LOG(ERROR) << "GetSecrets: client is not in client list.";
  }

  // get the result client shares.
  std::vector<clientshare_str> encrypted_shares_add;
  for (auto encrypted_shares_iterator = encrypted_shares_all.begin();
       encrypted_shares_iterator != encrypted_shares_all.end(); ++encrypted_shares_iterator) {
    std::string fl_id_src_now = encrypted_shares_iterator->first;
    std::vector<clientshare_str> &clientshare_str_now = encrypted_shares_iterator->second;
    clientshare_str client_share_str_new;
    bool find_flag = false;
    for (size_t index_clientshare = 0; index_clientshare < clientshare_str_now.size(); ++index_clientshare) {
      std::string fl_id_des = clientshare_str_now[index_clientshare].fl_id;
      if (fl_id_des == fl_id) {
        client_share_str_new.fl_id = fl_id_src_now;
        client_share_str_new.index = clientshare_str_now[index_clientshare].index;
        client_share_str_new.share = clientshare_str_now[index_clientshare].share;
        find_flag = true;
        break;
      }
    }
    if (find_flag) {
      encrypted_shares_add.push_back(client_share_str_new);
    }
  }

  // check encrypted_shares_add is ready.
  size_t size_shares = encrypted_shares_add.size();
  if (size_shares < (share_clients_num_need_ - 1)) {
    BuildGetSecretsRsp(get_secrets_resp_builder, schema::ResponseCode_SucNotReady, iteration, next_req_time, 0);
    return false;
  }

  // serialise clientshares
  std::vector<flatbuffers::Offset<mindspore::schema::ClientShare>> encrypted_shares;
  std::vector<clientshare_str>::iterator ptr_start = encrypted_shares_add.begin();
  std::vector<clientshare_str>::iterator ptr_end = ptr_start + size_shares;
  for (std::vector<clientshare_str>::iterator ptr = ptr_start; ptr < ptr_end; ++ptr) {
    auto one_fl_id = get_secrets_resp_builder->CreateString(ptr->fl_id);
    auto two_share = get_secrets_resp_builder->CreateVector(ptr->share.data(), ptr->share.size());
    auto third_index = ptr->index;
    auto one_clientshare = schema::CreateClientShare(*get_secrets_resp_builder, one_fl_id, two_share, third_index);
    encrypted_shares.push_back(one_clientshare);
  }

  BuildGetSecretsRsp(get_secrets_resp_builder, schema::ResponseCode_SUCCEED, iteration, next_req_time,
                     &encrypted_shares);

  // log
  MS_LOG(INFO) << "fl_id client src : " << fl_id;
  MS_LOG(INFO) << "GetSecrets: client list: ";
  for (size_t i = 0; i < clients_share_list.size(); ++i) {
    MS_LOG(INFO) << "fl_id : " << clients_share_list[i];
  }

  MS_LOG(INFO) << "CipherMgr::GetSecrets encrypted shares";
  for (auto iter = encrypted_shares_all.begin(); iter != encrypted_shares_all.end(); ++iter) {
    MS_LOG(INFO) << "fl_id first(des): " << iter->first;
    auto encrypted_shares_in = iter->second;
    for (size_t i = 0; i < encrypted_shares_in.size(); ++i) {
      MS_LOG(INFO) << "fl_id second(src): " << encrypted_shares_in[i].fl_id;
      MS_LOG(INFO) << "encrypted share : " << encrypted_shares_in[i].share;
      MS_LOG(INFO) << "index : " << encrypted_shares_in[i].index;
    }
  }

  MS_LOG(INFO) << "CipherMgr::GetSecrets Success";
  return true;
}

// about exchange keys
bool CipherMgr::ExchangeKeys(const int cur_iterator, const std::string &next_req_time,
                             const schema::RequestExchangeKeys *exchange_keys_req,
                             std::shared_ptr<ps::FBBuilder> exchange_keys_resp_builder) {
  MS_LOG(INFO) << "CipherMgr::ExchangeKeys START";
  // step 0: judge if the input param is legal.
  if (exchange_keys_req == nullptr || exchange_keys_resp_builder == nullptr) {
    MS_LOG(ERROR) << "Request is nullptr or Response builder is nullptr.";
    std::string reason = "Request is nullptr or Response builder is nullptr.";
    BuildExchangeKeysRsp(exchange_keys_resp_builder, schema::ResponseCode_RequestError, reason, next_req_time,
                         cur_iterator);
    return false;
  }

  // step 1: get clientlist and client keys from memory server.
  std::map<std::string, std::vector<std::vector<unsigned char>>> record_public_keys;
  std::vector<std::string> client_list;
  GetClientListFromServer(ps::kCtxExChangeKeysClientList, &client_list);
  GetClientKeysFromServer(ps::kCtxClientsKeys, &record_public_keys);

  // step2: process new item data. and update new item data to memory server.
  size_t cur_clients_num_list = client_list.size();
  MS_LOG(INFO) << "000 cur_clients_num_list " << cur_clients_num_list;
  size_t cur_clients_num = record_public_keys.size();
  MS_LOG(INFO) << "000 client_num_need_ " << client_num_need_;
  MS_LOG(INFO) << "000 cur_clients_num " << cur_clients_num;
  // int iterator = exchange_keys_req->iteration();
  std::string fl_id = exchange_keys_req->fl_id()->str();
  if (cur_clients_num >= client_num_need_) {  // the client num is enough, return false.
    BuildExchangeKeysRsp(exchange_keys_resp_builder, schema::ResponseCode_OutOfTime,
                         "The server has received enough requests and refuse this request.", next_req_time,
                         cur_iterator);
    MS_LOG(ERROR) << "The server has received enough requests and refuse this request.";
    return false;
  }
  if (record_public_keys.find(fl_id) != record_public_keys.end()) {  // the client already exists, return fasle.
    BuildExchangeKeysRsp(exchange_keys_resp_builder, schema::ResponseCode_RepeatRequest,
                         "The server has received the request, please do not request again.", next_req_time,
                         cur_iterator);
    MS_LOG(ERROR) << "The server has received the request, please do not request again.";
    return false;
  }

  // Gets the members of the deserialized data ： exchange_keys_req
  auto fbs_cpk = exchange_keys_req->c_pk();
  size_t cpk_len = fbs_cpk->size();
  auto fbs_spk = exchange_keys_req->s_pk();
  size_t spk_len = fbs_spk->size();

  // transform fbs (fbs_cpk & fbs_spk) to a vector: public_key
  std::vector<std::vector<unsigned char>> cur_public_key;
  std::vector<unsigned char> cpk(cpk_len);
  std::vector<unsigned char> spk(spk_len);
  CreateArray<unsigned char>(&cpk, *fbs_cpk);
  CreateArray<unsigned char>(&spk, *fbs_spk);
  cur_public_key.push_back(cpk);
  cur_public_key.push_back(spk);

  UpdateClientKeyToServer(ps::kCtxClientsKeys, fl_id, cur_public_key);
  UpdateClientToServer(ps::kCtxExChangeKeysClientList, fl_id);
  BuildExchangeKeysRsp(exchange_keys_resp_builder, schema::ResponseCode_SucNotReady,
                       "Success, but the server is not ready yet.", next_req_time, cur_iterator);
  // MS_LOG(INFO) << "Success, but the server is not ready yet.";

  MS_LOG(INFO) << "The client " << fl_id << " CipherMgr::ExchangeKeys Success";
  return true;
}

void CipherMgr::BuildExchangeKeysRsp(std::shared_ptr<ps::FBBuilder> exchange_keys_resp_builder,
                                     const schema::ResponseCode retcode, const std::string &reason,
                                     const std::string &next_req_time, const int iteration) {
  auto rsp_reason = exchange_keys_resp_builder->CreateString(reason);
  auto rsp_next_req_time = exchange_keys_resp_builder->CreateString(next_req_time);
  schema::ResponseExchangeKeysBuilder rsp_builder(*(exchange_keys_resp_builder.get()));
  rsp_builder.add_retcode(retcode);
  rsp_builder.add_reason(rsp_reason);
  rsp_builder.add_next_req_time(rsp_next_req_time);
  rsp_builder.add_iteration(iteration);
  auto rsp_exchange_keys = rsp_builder.Finish();
  exchange_keys_resp_builder->Finish(rsp_exchange_keys);
  return;
}

// about get keys
bool CipherMgr::GetKeys(const int cur_iterator, const std::string &next_req_time,
                        const schema::GetExchangeKeys *get_exchange_keys_req,
                        std::shared_ptr<ps::FBBuilder> get_exchange_keys_resp_builder) {
  MS_LOG(INFO) << "CipherMgr::GetKeys START";
  if (get_exchange_keys_req == nullptr || get_exchange_keys_resp_builder == nullptr) {
    MS_LOG(ERROR) << "Request is nullptr or Response builder is nullptr.";
    BuildGetKeys(get_exchange_keys_resp_builder, schema::ResponseCode_SystemError, cur_iterator, next_req_time, false);
    return false;
  }

  // get clientlist from memory server.
  std::vector<std::string> clients;
  GetClientListFromServer(ps::kCtxExChangeKeysClientList, &clients);

  size_t cur_clients_num = clients.size();
  // int iterator = get_exchange_keys_req->iteration();
  std::string fl_id = get_exchange_keys_req->fl_id()->str();

  std::vector<std::string>::iterator it_client = find(clients.begin(), clients.end(), fl_id);
  if (it_client == clients.end()) {
    BuildGetKeys(get_exchange_keys_resp_builder, schema::ResponseCode_RequestError, cur_iterator, next_req_time, false);
    MS_LOG(INFO) << "The fl_id is not in clients.";
    return false;
  }
  if (cur_clients_num < client_num_need_) {
    BuildGetKeys(get_exchange_keys_resp_builder, schema::ResponseCode_SucNotReady, cur_iterator, next_req_time, false);
    MS_LOG(INFO) << "The server is not ready yet: cur_clients_num < client_num_need";
    return false;
  }

  MS_LOG(INFO) << "GetKeys client list: ";
  for (size_t i = 0; i < clients.size(); i++) {
    MS_LOG(INFO) << "fl_id: " << clients[i];
  }

  BuildGetKeys(get_exchange_keys_resp_builder, schema::ResponseCode_SUCCEED, cur_iterator, next_req_time, true);
  MS_LOG(INFO) << "CipherMgr::GetKeys Success";
  return true;
}

void CipherMgr::BuildGetKeys(std::shared_ptr<ps::FBBuilder> fbb, const schema::ResponseCode retcode,
                             const int iteration, const std::string &next_req_time, bool is_good) {
  if (is_good) {
    // get client keys from server.
    std::map<std::string, std::vector<std::vector<unsigned char>>> record_public_keys;
    GetClientKeysFromServer(ps::kCtxClientsKeys, &record_public_keys);

    // convert client keys to standard keys list.
    std::vector<flatbuffers::Offset<schema::ClientPublicKeys>> public_keys_list;
    MS_LOG(INFO) << "Get Keys: ";
    for (auto iter = record_public_keys.begin(); iter != record_public_keys.end(); ++iter) {
      // read (fl_id, c_pk, s_pk) from the map: record_public_keys_
      std::string fl_id = iter->first;
      MS_LOG(INFO) << "fl_id : " << fl_id;
      MS_LOG(INFO) << "c_pk : " << std::string(iter->second[0].begin(), iter->second[0].end());
      MS_LOG(INFO) << "s_pk : " << std::string(iter->second[1].begin(), iter->second[1].end());

      //   To serialize the members to a new Table：ClientPublicKeys
      auto fbs_fl_id = fbb->CreateString(fl_id);
      auto fbs_c_pk = fbb->CreateVector(iter->second[0].data(), iter->second[0].size());
      auto fbs_s_pk = fbb->CreateVector(iter->second[1].data(), iter->second[1].size());
      auto cur_public_key = schema::CreateClientPublicKeys(*fbb, fbs_fl_id, fbs_c_pk, fbs_s_pk);
      public_keys_list.push_back(cur_public_key);
    }
    auto remote_publickeys = fbb->CreateVector(public_keys_list);
    auto fbs_next_req_time = fbb->CreateString(next_req_time);
    schema::ReturnExchangeKeysBuilder rsp_buider(*(fbb.get()));
    rsp_buider.add_retcode(retcode);
    rsp_buider.add_iteration(iteration);
    rsp_buider.add_remote_publickeys(remote_publickeys);
    rsp_buider.add_next_req_time(fbs_next_req_time);
    auto rsp_get_keys = rsp_buider.Finish();
    fbb->Finish(rsp_get_keys);
  } else {
    auto fbs_next_req_time = fbb->CreateString(next_req_time);
    schema::ReturnExchangeKeysBuilder rsp_buider(*(fbb.get()));
    rsp_buider.add_retcode(retcode);
    rsp_buider.add_iteration(iteration);
    rsp_buider.add_next_req_time(fbs_next_req_time);
    auto rsp_get_keys = rsp_buider.Finish();
    fbb->Finish(rsp_get_keys);
  }
  return;
}

// size_t CipherMgr::getGetKeysNum() {return suc_get_keys_client_num;}
void CipherMgr::ClearKeys() {
  ps::MetaStorage::GetInstance().ResetValue(ps::kCtxExChangeKeysClientList);
  ps::MetaStorage::GetInstance().ResetValue(ps::kCtxClientsKeys);
}

bool CipherMgr::GetSymbol(const std::string &str1, const std::string &str2) {
  if (str1 > str2) {
    return true;
  } else {
    return false;
  }
}

bool CipherMgr::MallocShares(std::vector<Share *> *shares_tmp) {  // memory leak
  for (size_t i = 0; i < secrets_minnums_; ++i) {
    Share *share_i = new Share;
    if (share_i == nullptr) {
      MS_LOG(ERROR) << "shares_tmp " << i << " memory to cipher is invalid.";
      return false;
    }
    share_i->data = new unsigned char[SHARE_MAX_SIZE];
    if (share_i->data == nullptr) {
      MS_LOG(ERROR) << "shares_tmp's data " << i << " memory to cipher is invalid.";
      return false;
    }
    share_i->index = 0;
    share_i->len = SHARE_MAX_SIZE;
    shares_tmp->push_back(share_i);
  }
  return true;
}

void CipherMgr::DeleteShares(std::vector<Share *> *shares_tmp) {
  if (shares_tmp->size() != 0) {
    for (size_t i = 0; i < shares_tmp->size(); ++i) {
      if (shares_tmp->at(i) != nullptr) {
        if (shares_tmp->at(i)->data != nullptr) {
          delete[](shares_tmp->at(i)->data);
          shares_tmp->at(i)->data = NULL;
        }
      }
      delete shares_tmp->at(i);
      shares_tmp->at(i) = nullptr;
    }
  }
  return;
}

void CipherMgr::ConvertSharesToShares(const std::map<std::string, std::vector<clientshare_str>> &src,
                                      std::map<std::string, std::vector<clientshare_str>> *des) {
  for (auto iter_ori = src.begin(); iter_ori != src.end(); ++iter_ori) {
    std::string fl_des = iter_ori->first;
    auto &cur_clientshare_str = iter_ori->second;
    for (size_t index_clientshare = 0; index_clientshare < cur_clientshare_str.size(); ++index_clientshare) {
      std::string fl_src = cur_clientshare_str[index_clientshare].fl_id;
      clientshare_str value;
      value.fl_id = fl_des;
      value.share = cur_clientshare_str[index_clientshare].share;
      value.index = cur_clientshare_str[index_clientshare].index;
      if (des->find(fl_src) == des->end()) {  // fl_id_des is not in reconstruct_secret_list_
        std::vector<clientshare_str> value_list;
        value_list.push_back(value);
        des->insert(std::pair<std::string, std::vector<clientshare_str>>(fl_src, value_list));
      } else {  // fl_id_des is in reconstruct_secret_list_
        des->at(fl_src).push_back(value);
      }
    }
  }
}

void CipherMgr::GetSuvNoise(const std::vector<std::string> &clients_share_list,
                            const std::map<std::string, std::vector<std::vector<unsigned char>>> &record_public_keys,
                            const string &fl_id, std::vector<float> *noise, char *secret, int length) {
  for (auto p_key = clients_share_list.begin(); p_key != clients_share_list.end(); ++p_key) {
    if (*p_key != fl_id) {
      PrivateKey *privKey1 = KeyAgreement::FromPrivateBytes((unsigned char *)secret, length);
      if (privKey1 == NULL) {
        MS_LOG(ERROR) << "create privKey1 success\n";
      }
      std::vector<unsigned char> public_key = record_public_keys.at(*p_key)[1];
      PublicKey *pubKey1 = KeyAgreement::FromPublicBytes(public_key.data(), public_key.size());
      if (pubKey1 == NULL) {
        // std::cout <<flag_str<<"error create"<<std::endl;
        MS_LOG(ERROR) << "create pubKey1 success\n";
      }
      unsigned char secret1[SECRET_MAX_LEN] = {0};
      unsigned char salt[SECRET_MAX_LEN] = {0};
      KeyAgreement::ComputeSharedKey(privKey1, pubKey1, SECRET_MAX_LEN, salt, SECRET_MAX_LEN, secret1);

      MS_LOG(INFO) << "fl_id : " << fl_id << "other id : " << *p_key;
      char secret_printf[SECRET_MAX_LEN] = {0};  // print log
      MS_LOG(INFO) << "secret sk: ";
      for (int i = 0; i < SECRET_MAX_LEN; ++i) {
        snprintf(secret_printf + i, SECRET_MAX_LEN - i, "%.2x ", secret1[i]);
      }
      MS_LOG(INFO) << "secret sk: " << std::string(secret_printf);

      std::vector<float> noise_tmp;
      Random::RandomAESCTR(&noise_tmp, featuremap_, (const unsigned char *)secret1, SECRET_MAX_LEN);
      bool symbol_noise = GetSymbol(fl_id, *p_key);
      size_t index = 0;
      size_t size_noise = noise_tmp.size();
      if (symbol_noise == false) {
        for (; index < size_noise; ++index) {
          noise_tmp[index] = noise_tmp[index] * -1;
          noise->at(index) += noise_tmp[index];
        }
      } else {
        for (; index < size_noise; ++index) {
          noise->at(index) += noise_tmp[index];
        }
      }
    }
  }
}

// definition a null vector
void CipherMgr::GetNoiseMasksSum(std::vector<float> *result,
                                 const std::map<std::string, std::vector<float>> &client_keys) {
  float sum[featuremap_] = {0.0};
  for (auto iter = client_keys.begin(); iter != client_keys.end(); iter++) {
    for (size_t i = 0; i < featuremap_; i++) {
      sum[i] += iter->second[i];
    }
  }
  for (size_t i = 0; i < featuremap_; i++) {
    result->push_back(sum[i]);
  }
}

bool CipherMgr::UnMask(const std::map<std::string, AddressPtr> &data) {
  MS_LOG(INFO) << "CipherMgr::UnMask START";
  std::vector<float> noise;

  if (GetClientNoisesFromServer(ps::kCtxClientNoises, &noise) == false) {
    MS_LOG(ERROR) << " CipherMgr UnMask ERROR";
  }

  size_t data_size = ps::KernelContext::GetInstance().value<size_t>(ps::kCtxFedAvgTotalDataSize);
  int sum_size = 0;
  for (auto iter = data.begin(); iter != data.end(); ++iter) {
    int size_data = iter->second->size / sizeof(float);
    float *in_data = reinterpret_cast<float *>(iter->second->addr);
    MS_LOG(INFO) << " weight name : " << iter->first;
    for (size_t i = 0; i < data.size(); ++i) {
      MS_LOG(INFO) << " index : " << i << " in_data has mask: " << in_data[i] * data_size;
    }
    for (int i = 0; i < size_data; ++i) {
      in_data[i] = in_data[i] + noise[i + sum_size] / data_size;
    }
    sum_size += size_data;
    for (size_t i = 0; i < data.size(); ++i) {
      MS_LOG(INFO) << " index : " << i << " in_data unmask: " << in_data[i] * data_size;
    }
  }

  MS_LOG(INFO) << "CipherMgr::UnMask sum_size : " << sum_size;
  MS_LOG(INFO) << "CipherMgr::UnMask feature_map : " << featuremap_;
  MS_LOG(INFO) << "CipherMgr::UnMask END";
  return true;
}

bool CipherMgr::ReconstructSecretsGenNoise(const std::vector<string> &client_list) {
  // get reconstruct_secret_list_ori from memory server
  MS_LOG(INFO) << "CipherMgr::ReconstructSecretsGenNoise START";
  std::map<std::string, std::vector<clientshare_str>> reconstruct_secret_list_ori;
  GetClientSharesFromServer(ps::kCtxClientsReconstructShares, &reconstruct_secret_list_ori);
  std::map<std::string, std::vector<std::vector<unsigned char>>> record_public_keys;
  GetClientKeysFromServer(ps::kCtxClientsKeys, &record_public_keys);
  std::vector<std::string> clients_reconstruct_list;
  GetClientListFromServer(ps::kCtxReconstructClientList, &clients_reconstruct_list);
  std::vector<std::string> clients_share_list;
  GetClientListFromServer(ps::kCtxShareSecretsClientList, &clients_share_list);

  std::map<std::string, std::vector<clientshare_str>> reconstruct_secret_list;
  ConvertSharesToShares(reconstruct_secret_list_ori, &reconstruct_secret_list);

  std::vector<Share *> shares_tmp;
  if (MallocShares(&shares_tmp) == false) {
    MS_LOG(ERROR) << "Reconstruct malloc shares_tmp invalid.";
    return false;
  }

  MS_LOG(INFO) << "Reconstruct secrets shares: ";
  std::map<std::string, std::vector<float>> client_keys;
  for (auto iter = reconstruct_secret_list.begin(); iter != reconstruct_secret_list.end(); ++iter) {
    // define flag_share: judge we need b or s
    bool flag_share = true;
    const std::string fl_id = iter->first;
    std::vector<std::string>::const_iterator ptr = client_list.begin();
    for (; ptr < client_list.end(); ++ptr) {
      if (*ptr == fl_id) {
        flag_share = false;
        break;
      }
    }
    MS_LOG(INFO) << "fl_id_src : " << fl_id;
    mpz_t prime;
    mpz_init(prime);
    mpz_import(prime, PRIME_MAX_LEN, 1, 1, 0, 0, publicparam_.prime);
    if (iter->second.size() >= secrets_minnums_) {  // combine private key seed.
      MS_LOG(INFO) << "start assign secrets shares to public shares ";
      for (int i = 0; i < static_cast<int>(secrets_minnums_); ++i) {
        shares_tmp[i]->index = (iter->second)[i].index;
        shares_tmp[i]->len = (iter->second)[i].share.size();
        memcpy(shares_tmp[i]->data, (iter->second)[i].share.data(), shares_tmp[i]->len);
        MS_LOG(INFO) << "fl_id_des : " << (iter->second)[i].fl_id;
        std::string print_share_data(reinterpret_cast<const char *>(shares_tmp[i]->data), shares_tmp[i]->len);
        MS_LOG(INFO) << "secret sk: " << print_share_data;
      }
      MS_LOG(INFO) << "end assign secrets shares to public shares ";

      size_t length;
      char secret[SECRET_MAX_LEN] = {0};
      SecretSharing combine(prime);
      combine.Combine(static_cast<int>(secrets_minnums_), shares_tmp, secret, &length);
      length = SECRET_MAX_LEN;
      MS_LOG(INFO) << "combine secrets shares Success.";

      if (flag_share) {
        MS_LOG(INFO) << "start get complete s_uv.";
        std::vector<float> noise(featuremap_, 0.0);
        GetSuvNoise(clients_share_list, record_public_keys, fl_id, &noise, secret, length);
        client_keys[fl_id] = noise;
        MS_LOG(INFO) << " fl_id : " << fl_id;
        for (size_t i = 0; i < 10; ++i) {
          MS_LOG(INFO) << " mask index : " << i << " noise_suv: " << noise[i];
        }
        MS_LOG(INFO) << "end get complete s_uv.";
      } else {
        std::vector<float> noise;
        Random::RandomAESCTR(&noise, featuremap_, (const unsigned char *)secret, SECRET_MAX_LEN);
        for (size_t index_noise = 0; index_noise < featuremap_; index_noise++) {
          noise[index_noise] *= -1;
        }
        client_keys[fl_id] = noise;
        MS_LOG(INFO) << " fl_id : " << fl_id;
        for (size_t i = 0; i < 10; ++i) {
          MS_LOG(INFO) << " index : " << i << " noise_bu: " << noise[i];
        }
      }
    }
  }
  DeleteShares(&shares_tmp);
  std::vector<float> noise;
  GetNoiseMasksSum(&noise, client_keys);
  client_keys.clear();
  MS_LOG(INFO) << " ReconstructSecretsGenNoise updata noise to server";
  UpdateClientNoiseToServer(ps::kCtxClientNoises, noise);
  MS_LOG(INFO) << " ReconstructSecretsGenNoise Success";
  return true;
}

// about reconstruct secrets
bool CipherMgr::ReconstructSecrets(const int cur_iterator, const std::string &next_req_time,
                                   const schema::SendReconstructSecret *reconstruct_secret_req,
                                   std::shared_ptr<ps::FBBuilder> reconstruct_secret_resp_builder,
                                   const std::vector<std::string> &client_list) {
  MS_LOG(INFO) << "CipherMgr::ReconstructSecrets START";
  if (reconstruct_secret_req == nullptr || reconstruct_secret_resp_builder == nullptr) {
    MS_LOG(ERROR) << "Request is nullptr or Response builder is nullptr. ";
    std::string reason = "Request is nullptr or Response builder is nullptr.";
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_RequestError, reason, cur_iterator,
                               next_req_time);
    return false;
  }
  if (client_list.size() < reconstruct_clients_num_need_) {
    MS_LOG(ERROR) << "illegal parameters. ";
    MS_LOG(ERROR) << "update model client_list size: " << client_list.size();
    MS_LOG(ERROR) << "reconstruct_clients_num_need_: " << reconstruct_clients_num_need_;
    std::string reason =
      "illegal parameters: update model client_list size must larger than reconstruct_clients_num_need";
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_RequestError, reason, cur_iterator,
                               next_req_time);
    return false;
  }

  // get client list and client shares
  std::vector<std::string> clients_reconstruct_list;
  GetClientListFromServer(ps::kCtxReconstructClientList, &clients_reconstruct_list);
  std::map<std::string, std::vector<clientshare_str>> clients_shares_all;
  GetClientSharesFromServer(ps::kCtxClientsReconstructShares, &clients_shares_all);

  size_t count_client_num = clients_reconstruct_list.size();
  int iterator = reconstruct_secret_req->iteration();
  std::string fl_id = reconstruct_secret_req->fl_id()->str();

  // iterator is not same.
  if (iterator != cur_iterator) {
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_OutOfTime,
                               "The iteration round of the client does not match the current iteration.", cur_iterator,
                               next_req_time);
    MS_LOG(ERROR) << "The client " << fl_id
                  << " The iteration round of the client does not match the current iteration.";
    return false;
  }
  // client not in update model client list.
  if (find(client_list.begin(), client_list.end(), fl_id) == client_list.end()) {
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_OutOfTime,
                               "The client is not in update model client list.", cur_iterator, next_req_time);
    MS_LOG(ERROR) << "The client " << fl_id << " is not in update model client list.";
    return false;
  }

  // not match fl_id_des, push new item into clients_reconstruct_
  if (find(clients_reconstruct_list.begin(), clients_reconstruct_list.end(), fl_id) != clients_reconstruct_list.end()) {
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_RepeatRequest,
                               "Client has sended messages.", cur_iterator, next_req_time);
    MS_LOG(INFO) << "Error, client " << fl_id << " has sended messages.";
    return false;
  }

  // update new item to memory server
  // add secret to map: reconstruct_secret_list_
  UpdateClientToServer(ps::kCtxReconstructClientList, fl_id);
  auto reconstruct_secret_shares = reconstruct_secret_req->reconstruct_secret_shares();
  UpdateClientShareToServer(ps::kCtxClientsReconstructShares, fl_id, reconstruct_secret_shares);
  count_client_num = count_client_num + 1;

  if (count_client_num == reconstruct_clients_num_need_) {
    ReconstructSecretsGenNoise(client_list);
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_SUCCEED,
                               "Success,the secret will be reconstructed.", cur_iterator, next_req_time);
    MS_LOG(INFO) << "Success,the secret will be reconstructed.";
    MS_LOG(INFO) << "CipherMgr::ReconstructSecrets" << fl_id << " Success";
    return true;
  } else if (count_client_num < reconstruct_clients_num_need_) {
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_SucNotReady,
                               "Success,but the server is not ready to reconstruct secret yet.", cur_iterator,
                               next_req_time);
    MS_LOG(INFO) << "Success,but the server is not ready to reconstruct secret yet.cur client num" << count_client_num;
    MS_LOG(INFO) << "CipherMgr::ReconstructSecrets" << fl_id << " Success";
    return true;
  } else {
    BuildReconstructSecretsRsp(reconstruct_secret_resp_builder, schema::ResponseCode_SUCCEED,
                               "Clients' number is full.", cur_iterator, next_req_time);
    MS_LOG(INFO) << "Success,the secret has been reconstructed.";
    MS_LOG(INFO) << "CipherMgr::ReconstructSecrets" << fl_id << " Success : no need reconstruct.";
    return true;
  }
}

void CipherMgr::BuildReconstructSecretsRsp(std::shared_ptr<ps::FBBuilder> fbb, const schema::ResponseCode retcode,
                                           const std::string &reason, const int iteration,
                                           const std::string &next_req_time) {
  auto fbs_reason = fbb->CreateString(reason);
  auto fbs_next_req_time = fbb->CreateString(next_req_time);
  schema::ReconstructSecretBuilder rsp_reconstruct_secret_builder(*(fbb.get()));
  rsp_reconstruct_secret_builder.add_retcode(retcode);
  rsp_reconstruct_secret_builder.add_reason(fbs_reason);
  rsp_reconstruct_secret_builder.add_iteration(iteration);
  rsp_reconstruct_secret_builder.add_next_req_time(fbs_next_req_time);
  auto rsp_reconstruct_secret = rsp_reconstruct_secret_builder.Finish();
  fbb->Finish(rsp_reconstruct_secret);
  return;
}

void CipherMgr::ClearReconstructSecrets() {
  MS_LOG(INFO) << "CipherMgr::ClearReconstructSecrets START";
  ps::MetaStorage::GetInstance().ResetValue(ps::kCtxReconstructClientList);
  ps::MetaStorage::GetInstance().ResetValue(ps::kCtxClientsReconstructShares);
  ps::MetaStorage::GetInstance().ResetValue(ps::kCtxClientNoises);
  MS_LOG(INFO) << "CipherMgr::ClearReconstructSecrets Success";
}

}  // namespace mindarmour
}  // namespace mindspore
