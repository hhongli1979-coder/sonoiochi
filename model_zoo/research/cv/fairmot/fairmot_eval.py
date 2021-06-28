<<<<<<< HEAD
=======
# Copyright 2020 Huawei Technologies Co., Ltd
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
"""eval fairmot."""
>>>>>>> fcdb695dcc... fix
import os
import os.path as osp
import logging
from src.opts import opts
from src.tracking_utils import visualization as vis
from src.tracker.multitracker import JDETracker
from src.tracking_utils.log import logger
from src.tracking_utils.utils import mkdir_if_missing
<<<<<<< HEAD
import src.utils.jde as datasets
from src.tracking_utils.timer import Timer
from mindspore import Tensor, ops, context
from mindspore import dtype as mstype
from src.tracking_utils.evaluation import Evaluator
=======
from src.tracking_utils.evaluation import Evaluator
from src.tracking_utils.timer import Timer
import src.utils.jde as datasets
from mindspore import Tensor, ops, context
from mindspore import dtype as mstype
>>>>>>> fcdb695dcc... fix
import cv2
import motmetrics as mm
import numpy as np


def write_results(filename, results, data_type):
<<<<<<< HEAD
=======
    """write eval results."""
>>>>>>> fcdb695dcc... fix
    if data_type == 'mot':
        save_format = '{frame},{id},{x1},{y1},{w},{h},1,-1,-1,-1\n'
    elif data_type == 'kitti':
        save_format = '{frame} {id} pedestrian 0 0 -10 {x1} {y1} {x2} {y2} -10 -10 -10 -1000 -1000 -1000 -10\n'
    else:
        raise ValueError(data_type)

    with open(filename, 'w') as f:
        for frame_id, tlwhs, track_ids in results:
            if data_type == 'kitti':
                frame_id -= 1
            for tlwh, track_id in zip(tlwhs, track_ids):
                if track_id < 0:
                    continue
                x1, y1, w, h = tlwh
                x2, y2 = x1 + w, y1 + h
                line = save_format.format(frame=frame_id, id=track_id, x1=x1, y1=y1, x2=x2, y2=y2, w=w, h=h)
                f.write(line)
    logger.info('save results to %s', filename)


<<<<<<< HEAD
def eval_seq(opt, dataloader, data_type, result_filename, save_dir=None, show_image=True, frame_rate=30,
             use_cuda=False):
=======
def eval_seq(opt, dataloader, data_type, result_filename, save_dir=None, show_image=True, frame_rate=30):
    """evaluation sequence."""
>>>>>>> fcdb695dcc... fix
    if save_dir:
        mkdir_if_missing(save_dir)
    tracker = JDETracker(opt, frame_rate=frame_rate)
    timer = Timer()
    results = []
    frame_id = 0
    # for path, img, img0 in dataloader:
    for i, (path, img, img0) in enumerate(dataloader):
        print(i, path)
        if frame_id % 20 == 0:
            logger.info('Processing frame {} ({:.2f} fps)'.format(frame_id, 1. / max(1e-5, timer.average_time)))
        # run tracking
        timer.tic()
        blob = Tensor(img, mstype.float32)
        expand_dims = ops.ExpandDims()
        blob = expand_dims(blob, 0)
        online_targets = tracker.update(blob, img0)
        online_tlwhs = []
        online_ids = []
        for t in online_targets:
            tlwh = t.tlwh
            tid = t.track_id
            vertical = tlwh[2] / tlwh[3] > 1.6
            if tlwh[2] * tlwh[3] > opt.min_box_area and not vertical:
                online_tlwhs.append(tlwh)
                online_ids.append(tid)
        timer.toc()
        results.append((frame_id + 1, online_tlwhs, online_ids))
        if show_image or save_dir is not None:
            online_im = vis.plot_tracking(img0, online_tlwhs, online_ids, frame_id=frame_id,
                                          fps=1. / timer.average_time)
        if show_image:
            cv2.imshow('online_im', online_im)
        if save_dir is not None:
            cv2.imwrite(os.path.join(save_dir, '{:05d}.jpg'.format(frame_id)), online_im)
        frame_id += 1
    write_results(result_filename, results, data_type)
    return frame_id, timer.average_time, timer.calls


<<<<<<< HEAD
def main(opt, data_root, det_root=None, seqs=('MOT17-01-SDP',), exp_name='MOT17_test_public_dla34',
=======
def main(opt, data_root, seqs=('MOT17-01-SDP',), exp_name='MOT17_test_public_dla34',
>>>>>>> fcdb695dcc... fix
         save_images=True, save_videos=False, show_image=False):
    logger.setLevel(logging.INFO)
    result_root = os.path.join(data_root, '..', 'results', exp_name)
    mkdir_if_missing(result_root)
    data_type = 'mot'
    # run tracking
    accs = []
    n_frame = 0
    timer_avgs, timer_calls = [], []
<<<<<<< HEAD
    for seq in seqs:
        output_dir = os.path.join(data_root, '..', 'outputs', exp_name, seq) if save_images or save_videos else None
        logger.info('start seq: %s',seq)
        dataloader = datasets.LoadImages(osp.join(data_root, seq, 'img1'), (1088, 608))
        result_filename = os.path.join(result_root, '{}.txt'.format(seq))
        meta_info = open(os.path.join(data_root, seq, 'seqinfo.ini')).read()
=======
    for sequence in seqs:
        output_dir = os.path.join(data_root, '..', 'outputs', exp_name, sequence) if save_images or save_videos else None
        logger.info('start seq: %s', sequence)
        dataloader = datasets.LoadImages(osp.join(data_root, sequence, 'img1'), (1088, 608))
        result_filename = os.path.join(result_root, '{}.txt'.format(sequence))
        meta_info = open(os.path.join(data_root, sequence, 'seqinfo.ini')).read()
>>>>>>> fcdb695dcc... fix
        frame_rate = int(meta_info[meta_info.find('frameRate') + 10:meta_info.find('\nseqLength')])
        nf, ta, tc = eval_seq(opt, dataloader, data_type, result_filename,
                              save_dir=output_dir, show_image=show_image, frame_rate=frame_rate)
        n_frame += nf
        timer_avgs.append(ta)
        timer_calls.append(tc)
<<<<<<< HEAD
        logger.info('Evaluate seq: %s',seq)
        evaluator = Evaluator(data_root, seq, data_type)
        accs.append(evaluator.eval_file(result_filename))
        if save_videos:
            print(output_dir)
            output_video_path = osp.join(output_dir, '{}.mp4'.format(seq))
=======
        logger.info('Evaluate seq: %s', sequence)
        evaluator = Evaluator(data_root, sequence, data_type)
        accs.append(evaluator.eval_file(result_filename))
        if save_videos:
            print(output_dir)
            output_video_path = osp.join(output_dir, '{}.mp4'.format(sequence))
>>>>>>> fcdb695dcc... fix
            cmd_str = 'ffmpeg -f image2 -i {}/%05d.jpg -c:v copy {}'.format(output_dir, output_video_path)
            os.system(cmd_str)
        break
    timer_avgs = np.asarray(timer_avgs)
    timer_calls = np.asarray(timer_calls)
    all_time = np.dot(timer_avgs, timer_calls)
    avg_time = all_time / np.sum(timer_calls)
    logger.info('Time elapsed: {:.2f} seconds, FPS: {:.2f}'.format(all_time, 1.0 / avg_time))

    # get summary
    metrics = mm.metrics.motchallenge_metrics
    mh = mm.metrics.create()
    summary = Evaluator.get_summary(accs, seqs, metrics)
    strsummary = mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap=mm.io.motchallenge_metric_names
    )
    print(strsummary)
    Evaluator.save_summary(summary, os.path.join(result_root, 'summary_{}.xlsx'.format(exp_name)))


if __name__ == '__main__':
    opts = opts().init()
    context.set_context(
        mode=context.GRAPH_MODE,
        # mode=context.PYNATIVE_MODE,
        device_target="Ascend",
        device_id=opts.id,
        save_graphs=False)
    seqs_str = '''  MOT20-01'''

    data_roots = os.path.join(opts.data_dir, 'MOT20/train')
    seq = [seq.strip() for seq in seqs_str.split()]
    main(opts,
         data_root=data_roots,
         seqs=seq,
         exp_name='MOT20_distribute_dla34_conv',
         show_image=False,
         save_images=False,
         save_videos=False)
