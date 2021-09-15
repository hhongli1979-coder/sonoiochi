# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# matlab code: https://github.com/hellbell/ADNet/blob/master/train/adnet_train_RL.m
# policy gradient in pytorch: https://medium.com/@ts1829/policy-gradient-reinforcement-learning-in-pytorch-df1383ea0baf
import sys
if '/opt/ros/kinetic/lib/python2.7/dist-packages' in sys.path:
    sys.path.remove('/opt/ros/kinetic/lib/python2.7/dist-packages')
import time
import numpy as np
from utils.get_video_infos import get_video_infos
import cv2
from utils.augmentations import ADNet_Augmentation
import os
from trainers.RL_tools import TrackingEnvironment
from trainers.RL_tools import TrackingPolicyLoss
from utils.display import display_result

import copy
from datasets.rl_dataset import RLDataset
#from tensorboardX import SummaryWriter
from models.ADNet import adnet
from mindspore import nn,Tensor,context,ops
from mindspore import dataset as ds
from mindspore import load_checkpoint,load_param_into_net,save_checkpoint
from mindspore import dtype as mstype
from mindspore.communication.management import get_rank, get_group_size
from models.CustomizedCell import WithLossCell,TrainOneStepCell


def adnet_train_rl(net, domain_specific_nets, train_videos, opts, args):
    if args.run_online == 'True':
        save_path = '/cache/train_out'
    else:
        save_path = ''
    if not os.path.exists(os.path.join(save_path,args.save_folder, args.save_domain_dir)):
        os.makedirs(os.path.join(save_path,args.save_folder, args.save_domain_dir))

    # if args.visualize:
    #     writer = SummaryWriter(log_dir=os.path.join('tensorboardx_log', args.save_file_RL))

    net.set_phase('test')

    optimizer = nn.SGD([
            {'params': net.base_network.trainable_params(), 'lr': 1e-4},
            {'params': net.fc4_5.trainable_params()},
            {'params': net.fc6.trainable_params()},
            {'params': net.fc7.trainable_params(), 'lr': 0}],
            learning_rate=1e-3, momentum=opts['train']['momentum'], weight_decay=opts['train']['weightDecay'])
    criterion = TrackingPolicyLoss()

    ###########################################################
    clip_idx_epoch = 0
    prev_net = copy.deepcopy(net)
    dataset = RLDataset(prev_net, domain_specific_nets, train_videos, opts, args)
    rlnet_with_criterion = WithLossCell(net, criterion)
    net_rl = TrainOneStepCell(rlnet_with_criterion, optimizer)
    for epoch in range(args.start_epoch, opts['numEpoch']):
        if epoch != args.start_epoch:
            #prev_net = copy.deepcopy(net)  # save the not updated net for generating data
            dataset.reset(prev_net, domain_specific_nets, train_videos, opts, args)

        if not args.distributed :
            data_loader = ds.GeneratorDataset(source=dataset,
                                              column_names=["log_probs_list", "reward_list", "vid_idx_list", 'patch'],
                                              num_parallel_workers=args.num_workers, shuffle=True)
            data_loader = data_loader.batch(batch_size=opts['minibatch_size'], drop_remainder=True)
        else:
            rank_id = get_rank()
            rank_size = get_group_size()
            data_loader = ds.GeneratorDataset(source=dataset,
                                              column_names=["log_probs_list", "reward_list", "vid_idx_list", 'patch'],
                                              num_parallel_workers=args.num_workers, shuffle=True,
                                              num_shards=rank_size, shard_id=rank_id)
            data_loader = data_loader.batch(batch_size=opts['minibatch_size'], drop_remainder=True)

        # create batch iterator
        batch_iterator = iter(data_loader)

        epoch_size = len(dataset) // opts['minibatch_size']   # 1 epoch, how many iterations
        if args.distributed:
            epoch_size = epoch_size // rank_size
        total_loss_epoch = 0
        total_reward_epoch = 0

        for iteration in range(epoch_size):
            # load train data
            # action, action_prob, log_probs, reward, patch, action_dynamic, result_box = next(batch_iterator)
            log_probs, reward, vid_idx, patch = next(batch_iterator)

            # train
            tic = time.time()
            patch = patch.transpose(0, 3, 1, 2)
            # find out the unique value in vid_idx
            # reward_sum = 0.
            # separate the batch with each video idx
            if args.multidomain:
                vid_idx_unique = ops.Unique()(vid_idx)[0]
                for i in range(len(vid_idx_unique)):
                    choice_list = (vid_idx_unique[i] == vid_idx).asnumpy().nonzero()[0].tolist()
                    if len(choice_list) == 1:
                        continue
                    tmp_patch = patch[choice_list]
                    tmp_reward = reward[choice_list]
                    net_rl(tmp_patch, tmp_reward)
                    # save the ADNetDomainSpecific back to their module
                    idx = np.asscalar(vid_idx_unique[i].asnumpy())
                    domain_specific_nets[idx].load_weights_from_adnet(net)
            else:
                net_rl(patch, reward)


            # reward_sum = reward_sum/len(vid_idx_unique)

            toc = time.time() - tic
            print('epoch ' + str(epoch) + ' - iteration ' + str(iteration) + ' - train time: ' + str(toc) + " s")

            # if args.visualize:
            #     writer.add_scalar('data/iter_reward_sum', reward_sum, iteration)
            #     writer.add_scalar('data/iter_loss', loss, iteration)

            if iteration % 1000 == 0:
                if not args.distributed or rank_id == 0:
                    save_checkpoint(net, os.path.join(save_path, args.save_folder, args.save_file_RL) +
                                    '_epoch' + repr(epoch) + '_iter' + repr(iteration) + '.ckpt')
                    if args.multidomain:
                        for curr_domain, domain_specific_net in enumerate(domain_specific_nets):
                            save_checkpoint(domain_specific_net,
                                            os.path.join(save_path, args.save_folder, args.save_domain_dir,
                                                         'RL_epoch' + repr(epoch) + '_iter' + repr(
                                                             iteration) + '_' + str(curr_domain) + '.ckpt'))
            # total_loss_epoch += loss
            # total_reward_epoch += reward_sum
            clip_idx_epoch += 1

        # if args.visualize:
        #     writer.add_scalar('data/epoch_reward_ave', total_reward_epoch/epoch_size, epoch)
        #     writer.add_scalar('data/epoch_loss', total_loss_epoch/epoch_size, epoch)

        if not args.distributed or rank_id == 0:
            save_checkpoint(net, os.path.join(save_path, args.save_folder, args.save_file_RL) + 'epoch' + repr(epoch) + '.ckpt')
            if args.multidomain:
                for curr_domain, domain_specific_net in enumerate(domain_specific_nets):
                    save_checkpoint(domain_specific_net,
                                    os.path.join(save_path, args.save_folder, args.save_domain_dir,
                                                 'RL_epoch' + repr(epoch) + '_' + str(curr_domain) + '.ckpt'))

    if not args.distributed or rank_id == 0:
        save_checkpoint(net, os.path.join(os.path.join(save_path, args.save_folder, args.save_file_RL) + '.ckpt'))
        if args.multidomain:
            for curr_domain, domain_specific_net in enumerate(domain_specific_nets):
                save_checkpoint(domain_specific_net,
                                os.path.join(save_path, args.save_folder, args.save_domain_dir,
                                             '_' + str(curr_domain) + '.ckpt'))
    if args.run_online == 'True':
        import moxing
        moxing.file.copy_parallel('/cache/train_out/weights', args.train_url)
    return net


