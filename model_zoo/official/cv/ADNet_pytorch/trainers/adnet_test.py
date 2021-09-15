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
#ADNet/adnet_test.m
import sys
if '/opt/ros/kinetic/lib/python2.7/dist-packages' in sys.path:
    sys.path.remove('/opt/ros/kinetic/lib/python2.7/dist-packages')
import cv2
import os
import numpy as np
from models.ADNet import adnet
from options.general import opts
from models.ADNet import SoftmaxCrossEntropyExpand,WithLossCell_ADNET
import glob
from datasets.online_adaptation_dataset import OnlineAdaptationDataset, OnlineAdaptationDatasetStorage
from utils.augmentations import ADNet_Augmentation
from utils.do_action import do_action
import time
from utils.display import display_result, draw_box
from utils.gen_samples import gen_samples
from utils.precision_plot import distance_precision_plot, iou_precision_plot
from random import shuffle

from mindspore import dtype as mstype
from mindspore import dataset as ds
from mindspore import Tensor,nn,ops
from mindspore.nn import TrainOneStepCell
from mindspore.communication.management import get_rank, get_group_size

def adnet_test(net, vid_path, opts, args):
    transform = ADNet_Augmentation(opts)

    print('Testing sequences in ' + str(vid_path) + '...')
    t_sum = 0

    # if args.visualize:
    #     writer = SummaryWriter(log_dir=os.path.join('tensorboardx_log', 'online_adapatation_' + args.save_result_npy))

    ################################
    # Load video sequences
    ################################

    vid_info={
        'gt' : [],
        'img_files' : [],
        'nframes' : 0
    }

    vid_info['img_files'] = glob.glob(os.path.join(vid_path, 'img', '*.jpg'))
    vid_info['img_files'].sort(key=str.lower)

    gt_path = os.path.join(vid_path, 'groundtruth_rect.txt')

    if not os.path.exists(gt_path):
        bboxes = []
        t = 0
        return bboxes, t_sum

    # parse gt
    gtFile = open(gt_path, 'r')
    gt = gtFile.read().split('\n')
    for i in range(len(gt)):
        if gt[i] == '' or gt[i] is None:
            continue

        if ',' in gt[i]:
            separator = ','
        elif '\t' in gt[i]:
            separator = '\t'
        elif ' ' in gt[i]:
            separator = ' '
        else:
            separator = ','

        gt[i] = gt[i].split(separator)
        gt[i] = list(map(float, gt[i]))
    gtFile.close()

    if len(gt[0]) >= 6:
        for gtidx in range(len(gt)):
            if gt[gtidx] == "":
                continue
            x = gt[gtidx][0:len(gt[gtidx]):2]
            y = gt[gtidx][1:len(gt[gtidx]):2]
            gt[gtidx] = [min(x),
                         min(y),
                         max(x) - min(x),
                         max(y) - min(y)]

    vid_info['gt'] = gt
    if vid_info['gt'][-1] == '':  # small hack
        vid_info['gt'] = vid_info['gt'][:-1]
    vid_info['nframes'] = min(len(vid_info['img_files']), len(vid_info['gt']))

    # catch the first box
    curr_bbox = vid_info['gt'][0]

    # init containers
    bboxes = np.zeros(np.array(vid_info['gt']).shape)  # tracking result containers

    ntraining = 0

    # setup training
    optimizer = nn.SGD([
        {'params': net.base_network.trainable_params(), 'lr': 0},
        {'params': net.fc4_5.trainable_params()},
        {'params': net.fc6.trainable_params()},
        {'params': net.fc7.trainable_params(), 'lr': 1e-3}],
        learning_rate=1e-3, momentum=opts['train']['momentum'], weight_decay=opts['train']['weightDecay'])


    action_criterion = ops.SparseSoftmaxCrossEntropyWithLogits()
    score_criterion = ops.SparseSoftmaxCrossEntropyWithLogits()

    net_action_with_criterion = WithLossCell_ADNET(net, action_criterion, 'action')
    net_score_with_criterion = WithLossCell_ADNET(net, score_criterion, 'score')
    net_action = TrainOneStepCell(net_action_with_criterion, optimizer)
    net_score = TrainOneStepCell(net_score_with_criterion, optimizer)
    dataset_storage_pos = None
    dataset_storage_neg = None
    is_negative = False  # is_negative = True if the tracking failed
    target_score = 0
    all_iteration = 0
    t = 0

    for idx in range(vid_info['nframes']):
    # for frame_idx, frame_path in enumerate(vid_info['img_files']):
        frame_idx = idx
        frame_path = vid_info['img_files'][idx]
        t0_wholetracking = time.time()
        frame = cv2.imread(frame_path)

        # draw box or with display, then save
        if args.display_images:
            im_with_bb = display_result(frame, curr_bbox)  # draw box and display
        else:
            im_with_bb = draw_box(frame, curr_bbox)

        if args.save_result_images:
            filename = os.path.join(args.save_result_images, str(frame_idx) + '-' + str(t) + '.jpg')
            cv2.imwrite(filename, im_with_bb)

        curr_bbox_old = curr_bbox
        cont_negatives = 0

        if frame_idx > 0:

            net.set_phase('test')
            t = 0
            while True:
                curr_patch, curr_bbox, _, _ = transform(frame, curr_bbox, None, None)
                curr_patch = Tensor(np.expand_dims(curr_patch, 0), mstype.float32).transpose(0, 3, 1, 2)
                fc6_out, fc7_out = net.construct(curr_patch)

                curr_score = fc7_out.asnumpy()[0][1]

                if ntraining > args.believe_score_result:
                    if curr_score < opts['failedThre']:
                        cont_negatives += 1

                action = np.argmax(fc6_out.asnumpy())

                # do action
                curr_bbox = do_action(curr_bbox, opts, action, frame.shape)

                # bound the curr_bbox size
                if curr_bbox[2] < 10:
                    curr_bbox[0] = min(0, curr_bbox[0] + curr_bbox[2] / 2 - 10 / 2)
                    curr_bbox[2] = 10
                if curr_bbox[3] < 10:
                    curr_bbox[1] = min(0, curr_bbox[1] + curr_bbox[3] / 2 - 10 / 2)
                    curr_bbox[3] = 10

                t += 1

                # draw box or with display, then save
                if args.display_images:
                    im_with_bb = display_result(frame, curr_bbox)  # draw box and display
                else:
                    im_with_bb = draw_box(frame, curr_bbox)

                if args.save_result_images:
                    filename = os.path.join(args.save_result_images, str(frame_idx) + '-' + str(t) + '.jpg')
                    cv2.imwrite(filename, im_with_bb)

                if action == opts['stop_action'] or t >= opts['num_action_step_max']:
                    break

            print('final curr_score: %.4f' % curr_score)

            # redetection when confidence < threshold 0.5. But when fc7 is already reliable. Else, just trust the ADNet
            if ntraining > args.believe_score_result:
                if curr_score < 0.5:
                    print('redetection')
                    is_negative = True

                    # redetection process
                    redet_samples = gen_samples('gaussian', curr_bbox_old, opts['redet_samples'], opts, min(1.5, 0.6 * 1.15 ** cont_negatives), opts['redet_scale_factor'])
                    score_samples = []

                    for redet_sample in redet_samples:
                        temp_patch, temp_bbox, _, _ = transform(frame, redet_sample, None, None)
                        temp_patch = Tensor(np.expand_dims(temp_patch, 0), mstype.float32).transpose(0, 3, 1, 2)

                        # 1 batch input [1, curr_patch.shape]
                        fc6_out_temp, fc7_out_temp = net.construct(temp_patch, -1, False)
                        score_samples.append(fc7_out_temp.asnumpy()[0][1])

                    score_samples = np.array(score_samples)
                    max_score_samples_idx = np.argmax(score_samples)

                    # replace the curr_box with the samples with maximum score
                    curr_bbox = redet_samples[max_score_samples_idx]

                    # update the final result image
                    if args.display_images:
                        im_with_bb = display_result(frame, curr_bbox)  # draw box and display
                    else:
                        im_with_bb = draw_box(frame, curr_bbox)

                    if args.save_result_images:
                        filename = os.path.join(args.save_result_images, str(frame_idx) + '-redet.jpg')
                        cv2.imwrite(filename, im_with_bb)
                else:
                    is_negative = False
            else:
                is_negative = False

        if args.save_result_images:
            filename = os.path.join(args.save_result_images, 'final-' + str(frame_idx) + '.jpg')
            cv2.imwrite(filename, im_with_bb)

        # record the curr_bbox result
        bboxes[frame_idx] = curr_bbox

        # create or update storage + set iteration_range for training
        if frame_idx == 0:
            dataset_storage_pos = OnlineAdaptationDatasetStorage(initial_frame=frame, first_box=curr_bbox, opts=opts, args=args, positive=True)
            if opts['nNeg_init'] != 0:  # (thanks to small hack in adnet_test) the nNeg_online is also 0
                dataset_storage_neg = OnlineAdaptationDatasetStorage(initial_frame=frame, first_box=curr_bbox, opts=opts, args=args, positive=False)

            iteration_range = range(opts['finetune_iters'])
        else:
            assert dataset_storage_pos is not None
            if opts['nNeg_init'] != 0:  # (thanks to small hack in adnet_test) the nNeg_online is also 0
                assert dataset_storage_neg is not None

            # if confident or when always generate samples, generate new samples
            if ntraining < args.believe_score_result:
                always_generate_samples = True  # as FC7 wasn't trained, it is better to wait for some time to believe its confidence result to decide whether to generate samples or not.. Before believe it, better to just generate sample always
            else:
                always_generate_samples = False

            if always_generate_samples or (not is_negative or target_score > opts['successThre']):
                dataset_storage_pos.add_frame_then_generate_samples(frame, curr_bbox)

            iteration_range = range(opts['finetune_iters_online'])

        # training when depend on the frequency.. else, don't run the training code...
        if frame_idx % args.online_adaptation_every_I_frames == 0:
            ntraining += 1
            # generate dataset just before training
            dataset_pos = OnlineAdaptationDataset(dataset_storage_pos)
            if not args.distributed:
                data_loader_pos = ds.GeneratorDataset(source=dataset_pos,
                                                      column_names=["im", "bbox", "action_label", "score_label", ],
                                                      num_parallel_workers=args.num_workers, shuffle=True)
                data_loader_pos = data_loader_pos.batch(batch_size=opts['minibatch_size'])
            else:
                rank_id = get_rank()
                rank_size = get_group_size()

                data_loader_pos = ds.GeneratorDataset(source=dataset_pos,
                                              column_names=["im", "bbox", "action_label", "score_label",],
                                              num_parallel_workers=args.num_workers, shuffle=True,
                                              num_shards=rank_size,
                                              shard_id=rank_id)
                data_loader_pos = data_loader_pos.batch(batch_size=opts['minibatch_size'])
            batch_iterator_pos = None


            if opts['nNeg_init'] != 0:  # (thanks to small hack in adnet_test) the nNeg_online is also 0
                dataset_neg = OnlineAdaptationDataset(dataset_storage_neg)
                if not args.distributed:
                    data_loader_neg = ds.GeneratorDataset(source=dataset_neg,
                                                          column_names=["im", "bbox", "action_label", "score_label", ],
                                                          num_parallel_workers=args.num_workers, shuffle=True)
                    data_loader_neg = data_loader_neg.batch(batch_size=opts['minibatch_size'])
                else:
                    data_loader_neg = ds.GeneratorDataset(source=dataset_neg,
                                                  column_names=["im", "bbox", "action_label", "score_label", ],
                                                  num_parallel_workers=args.num_workers, shuffle=True,
                                                  num_shards=rank_size,
                                                  shard_id=rank_id)
                    data_loader_neg = data_loader_neg.batch(batch_size=opts['minibatch_size'])
                batch_iterator_neg = None
            else:
                dataset_neg = []

            epoch_size_pos = len(dataset_pos) // opts['minibatch_size']
            epoch_size_neg = len(dataset_neg) // opts['minibatch_size']
            if args.distributed:
                epoch_size_pos = epoch_size_pos // rank_size
                epoch_size_neg = epoch_size_neg // rank_size
            epoch_size = epoch_size_pos + epoch_size_neg  # 1 epoch, how many iterations

            which_dataset = list(np.full(epoch_size_pos, fill_value=1))
            which_dataset.extend(np.zeros(epoch_size_neg, dtype=int))
            shuffle(which_dataset)

            print("1 epoch = " + str(epoch_size) + " iterations")

            net.set_phase('train')

            # training loop
            for iteration in iteration_range:
                all_iteration += 1  # use this for update the visualization
                # create batch iterator
                if (not batch_iterator_pos):
                    batch_iterator_pos = iter(data_loader_pos)

                if opts['nNeg_init'] != 0:
                    if (not batch_iterator_neg):
                        batch_iterator_neg = iter(data_loader_neg)

                # load train data
                if which_dataset[iteration % len(which_dataset)]:  # if positive
                    try:
                        images, bbox, action_label, score_label = next(batch_iterator_pos)
                    except StopIteration:
                        batch_iterator_pos = iter(data_loader_pos)
                        images, bbox, action_label, score_label = next(batch_iterator_pos)

                else:
                    try:
                        images, bbox, action_label, score_label = next(batch_iterator_neg)
                    except StopIteration:
                        batch_iterator_neg = iter(data_loader_neg)
                        images, bbox, action_label, score_label = next(batch_iterator_neg)

                images = images.transpose(0, 3, 1, 2)

                # forward
                t0 = time.time()
                if which_dataset[iteration % len(which_dataset)]:  # if positive
                    action_l = net_action(images, ops.Argmax(1, output_type=mstype.int32)(action_label))
                else:
                    action_l = Tensor([0])
                score_l = net_score(images, score_label)
                loss = action_l + score_l
                t1 = time.time()

                if all_iteration % 10 == 0:
                    print('Timer: %.4f sec.' % (t1 - t0))
                    print('iter ' + repr(all_iteration) + ' || Loss: %.4f ||' % (loss.asnumpy()), end=' ')
                    # if args.visualize and args.send_images_to_visualization:
                    #     random_batch_index = np.random.randint(images.size(0))
                    #     writer.add_image('image', images.data[random_batch_index].cpu().numpy(), random_batch_index)

                # if args.visualize:
                #     writer.add_scalars('data/iter_loss', {'action_loss': action_l.item(),
                #                                           'score_loss': score_l.item(),
                #                                           'total': (action_l.item() + score_l.item())},
                #                        global_step=all_iteration)

        t1_wholetracking = time.time()
        t_sum += t1_wholetracking - t0_wholetracking
        print('whole tracking time = %.4f sec.' % (t1_wholetracking - t0_wholetracking))

    # evaluate the precision
    if not args.distributed or rank_id == 0:
        bboxes = np.array(bboxes)
        vid_info['gt'] = np.array(vid_info['gt'])

    # iou_precisions = iou_precision_plot(bboxes, vid_info['gt'], vid_path, show=args.display_images, save_plot=args.save_result_images)
    #
    # distance_precisions = distance_precision_plot(bboxes, vid_info['gt'], vid_path, show=args.display_images, save_plot=args.save_result_images)
    #
    # precisions = [distance_precisions, iou_precisions]
        if args.run_online == 'True':
            import moxing
            np.save(args.save_result_npy + '-bboxes.npy', bboxes)
            np.save(args.save_result_npy + '-ground_truth.npy', vid_info['gt'])
            moxing.file.copy_parallel('/cache/result', args.train_url)
        else:
            np.save(args.save_result_npy + '-bboxes.npy', bboxes)
            np.save(args.save_result_npy + '-ground_truth.npy', vid_info['gt'])

    # return bboxes, t_sum, precisions
    return bboxes, t_sum
