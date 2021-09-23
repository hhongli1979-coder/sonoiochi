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
import os
import argparse
import numpy as np

from src.config import ConfigCenterface

from dependency.centernet.src.lib.detectors.base_detector import CenterFaceDetector
from dependency.evaluate.eval import evaluation

dct_map = {'33': '33--Running', '52': '52--Photographers', '32': '32--Worker_Laborer', '22': '22--Picnic',
           '45': '45--Balloonist', '39': '39--Ice_Skating', '59': '59--people--driving--car',
           '26': '26--Soldier_Drilling', '53': '53--Raid', '12': '12--Group', '1': '1--Handshaking',
           '25': '25--Soldier_Patrol', '3': '3--Riot', '8': '8--Election_Campain', '28': '28--Sports_Fan',
           '38': '38--Tennis', '47': '47--Matador_Bullfighter', '4': '4--Dancing', '58': '58--Hockey',
           '17': '17--Ceremony', '29': '29--Students_Schoolkids', '6': '6--Funeral', '30': '30--Surgeons',
           '44': '44--Aerobics', '48': '48--Parachutist_Paratrooper', '35': '35--Basketball', '61': '61--Street_Battle',
           '16': '16--Award_Ceremony', '14': '14--Traffic', '51': '51--Dresses', '34': '34--Baseball',
           '11': '11--Meeting', '57': '57--Angler', '42': '42--Car_Racing', '19': '19--Couple',
           '15': '15--Stock_Market', '2': '2--Demonstration', '40': '40--Gymnastics', '49': '49--Greeting',
           '46': '46--Jockey', '23': '23--Shoppers', '43': '43--Row_Boat', '24': '24--Soldier_Firing',
           '5': '5--Car_Accident', '55': '55--Sports_Coach_Trainer', '9': '9--Press_Conference', '36': '36--Football',
           '54': '54--Rescue', '7': '7--Cheering', '18': '18--Concerts', '56': '56--Voter', '0': '0--Parade',
           '10': '10--People_Marching', '31': '31--Waiter_Waitress', '37': '37--Soccer', '21': '21--Festival',
           '50': '50--Celebration_Or_Party', '41': '41--Swimming', '27': '27--Spa', '20': '20--Family_Group',
           '13': '13--Interview'}

parser = argparse.ArgumentParser('mindspore coco training')
parser.add_argument('--data_dir', type=str, default='', help='train data dir')
parser.add_argument('--result_dir', type=str, default='', help='train data dir')
parser.add_argument('--save_dir', type=str, default='./output', help='save_path for evaluate')
parser.add_argument('--ground_truth_path', type=str, default='', help='ground_truth path, contain all mat file')

args, _ = parser.parse_known_args()


if __name__ == '__main__':
    config = ConfigCenterface()
    network = None
    save_path = args.save_dir

    if not os.path.exists(save_path):
        for im_dir in dct_map.values():
            out_path = os.path.join(save_path, im_dir)
            if not os.path.exists(out_path):
                os.makedirs(out_path)

    name_list = np.load(args.data_dir + '/name_list.npy', allow_pickle=True)
    meta_list = np.load(args.data_dir + '/meta_list.npy', allow_pickle=True)

    detector = CenterFaceDetector(config, network)


    for num, im_name in enumerate(name_list):
        meta = meta_list[num]
        rst_path = args.result_dir

        output_hm = np.fromfile(os.path.join(rst_path, 'output_0_in_' + im_name + '.bin'), np.float32).reshape((1, 200))
        output_wh = np.fromfile(os.path.join(rst_path, 'output_1_in_' + im_name + '.bin'), np.float32).reshape((1, 2, 208, 208))
        output_off = np.fromfile(os.path.join(rst_path, 'output_2_in_' + im_name + '.bin'), np.float32).reshape((1, 2, 208, 208))
        output_kps = np.fromfile(os.path.join(rst_path, 'output_3_in_' + im_name + '.bin'), np.float32).reshape((1, 10, 208, 208))
        topk_inds =  np.fromfile(os.path.join(rst_path, 'output_4_in_' + im_name + '.bin'), np.int32).reshape((1, 200))

        reg = output_off if config.reg_offset else None
        detections = []
        for scale in config.test_scales:
            dets = detector.centerface_decode(output_hm, output_wh, output_kps, reg=reg, opt_k=config.K, topk_inds=topk_inds)
            dets = detector.post_process(dets, meta, scale)
            detections.append(dets)

            dets = detector.merge_outputs(detections)
            index = im_name.split('_')[0]
            im_dir = dct_map.get(index)

            f = open(save_path + '/' + im_dir + '/' + im_name + '.txt', 'w')
            f.write('{:s}\n'.format('%s/%s.jpg' % (im_dir, im_name)))
            f.write('{:d}\n'.format(len(dets)))
            for b in dets[1]:
                x1, y1, x2, y2, s = b[0], b[1], b[2], b[3], b[4]
                f.write('{:.1f} {:.1f} {:.1f} {:.1f} {:.3f}\n'.format(x1, y1, (x2 - x1 + 1), (y2 - y1 + 1), s))
            f.close()

    if os.path.isdir(save_path):
        evaluation(save_path, args.ground_truth_path)

