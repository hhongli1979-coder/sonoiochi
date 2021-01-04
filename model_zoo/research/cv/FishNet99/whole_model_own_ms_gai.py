from __future__ import division
import mindspore
import math
import numpy as np
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.common.tensor import Tensor


def fishnet99(num_class=1000):
    # ///////////////////////////////////////////////////////////////////
    return FishNet(Bottleneck,
                   [64, 128, 256, 512, 512, 512, 384, 256, 320, 832, 1600],  # network_planes
                   [2, 2, 6, 2, 1, 1, 1, 1, 2, 2],  # num_res_blks [2, 2, 6, 2, 1, 1, 1, 1, 2, 2]
                   [1, 1, 1, 1, 1, 4],  # num_trans_blks
                   num_class,  # num_cls
                   3,  # num_down_sample
                   3,)  # num_up_sample


# =================================================================================================
class Fish(nn.Cell):
    def __init__(self, block, num_cls=1000, num_down_sample=5, num_up_sample=3, trans_map=(2, 1, 0, 6, 5, 4),
                 network_planes=None, num_res_blks=None, num_trans_blks=None):
        """
        :param block:
                    {'network_planes': [64, 128, 256, 512, 512, 512, 384, 256, 320, 832, 1600],
                    'num_res_blks': [2, 2, 6, 2, 1, 1, 1, 1, 2, 2], 'num_trans_blks': [1, 1, 1, 1, 1, 4],
                    'num_cls': 1000, 'num_down_sample': 3, 'num_up_sample': 3}
        :param num_cls: 1000
        :param num_down_sample: 3
        :param num_up_sample: 3
        :param trans_map: (2, 1, 0, 6, 5, 4)
        :param network_planes: [64, 128, 256, 512, 512, 512, 384, 256, 320, 832, 1600]
        :param num_res_blks: [2, 2, 6, 2, 1, 1, 1, 1, 2, 2]
        :param num_trans_blks: [1, 1, 1, 1, 1, 4]
        """
        super(Fish, self).__init__()
        self.block = block
        self.trans_map = trans_map  # (2, 1, 0, 6, 5, 4)
        # self.upsample_1 = P.ResizeBilinear((14, 14))  # mistake////////////////////////////////////
        # self.upsample_2 = P.ResizeBilinear((28, 28))  # mistake////////////////////////////////////
        # self.upsample_3 = P.ResizeBilinear((56, 56))  # mistake////////////////////////////////////
        self.upsample_1 = nn.Conv2dTranspose(512, 512, 2, 2, has_bias=False, weight_init='One')  # repalce//////////////
        self.upsample_2 = nn.Conv2dTranspose(384, 384, 2, 2, has_bias=False, weight_init='One')  # repalce//////////////
        self.upsample_3 = nn.Conv2dTranspose(256, 256, 2, 2, has_bias=False, weight_init='One')  # repalce//////////////
        self.down_sample = nn.MaxPool2d(kernel_size=2, stride=2, pad_mode='valid')
        self.num_cls = num_cls  # 1000
        self.num_down = num_down_sample  # 3
        self.num_up = num_up_sample  # 3
        self.network_planes = network_planes[1:]  # [128, 256, 512, 512, 512, 384, 256, 320, 832, 1600]
        self.depth = len(self.network_planes)  # 10
        self.num_trans_blks = num_trans_blks  # [1, 1, 1, 1, 1, 4]
        self.num_res_blks = num_res_blks  # [2, 2, 6, 2, 1, 1, 1, 1, 2, 2]
        self.fish = self._make_fish(network_planes[0])  # network_planes[0] = 64

    def _make_score(self, in_ch, out_ch=1000, has_pool=False):
        bn = nn.BatchNorm2d(num_features=in_ch, momentum=0.9)
        relu = nn.ReLU()
        conv_trans = nn.Conv2d(in_channels=in_ch, out_channels=in_ch // 2, kernel_size=1, pad_mode='pad',
                               has_bias=False)
        bn_out = nn.BatchNorm2d(num_features=in_ch // 2, momentum=0.9)
        conv = nn.SequentialCell([bn, relu, conv_trans, bn_out, relu])
        if has_pool:
            fc = nn.SequentialCell([
                # P.AvgPool(padding="VALID", ksize=7),  # repalce///////////////////////////////
                nn.AvgPool2d(kernel_size=7, stride=1),  # /////////////////////////==========///////////////
                nn.Conv2d(in_channels=in_ch // 2, out_channels=out_ch, kernel_size=1, pad_mode='pad', has_bias=True)])
        else:
            fc = nn.Conv2d(in_channels=in_ch // 2, out_channels=out_ch, kernel_size=1, pad_mode='pad', has_bias=True)
        return [conv, fc]

    def _make_se_block(self, in_ch, out_ch):
        bn = nn.BatchNorm2d(num_features=in_ch, momentum=0.9)
        relu = nn.ReLU()  # /////////////////////////
        # Adaptive_avg_pool = P.AvgPool(padding="VALID", ksize=7)  # repalce/////////////////////////
        Adaptive_avg_pool = nn.AvgPool2d(kernel_size=7, stride=1)  # /////////////////////////==========///////////////
        sq_conv = nn.Conv2d(in_channels=in_ch, out_channels=out_ch // 16, kernel_size=1, pad_mode='pad', has_bias=True)
        ex_conv = nn.Conv2d(in_channels=out_ch // 16, out_channels=out_ch, kernel_size=1, pad_mode='pad', has_bias=True)
        sig = nn.Sigmoid()  # /////////////////////////
        # ///////////////////////////////////////////
        return nn.SequentialCell([bn,
                                  relu,
                                  Adaptive_avg_pool,
                                  sq_conv,
                                  relu,
                                  ex_conv,
                                  sig])

    def _make_residual_block(self, inplanes, outplanes, nstage, is_up=False, k=1, dilation=1):
        layers = []

        if is_up:
            layers.append(self.block(inplanes, outplanes, mode='UP', dilation=dilation, k=k))
        else:
            layers.append(self.block(inplanes, outplanes, stride=1))
        for i in range(1, nstage):
            layers.append(self.block(outplanes, outplanes, stride=1, dilation=dilation))
        return nn.SequentialCell(layers)  # //////////////////////////////////////

    # def _make_stage(self, is_down_sample, inplanes, outplanes, n_blk, has_trans=True,
    #                 has_score=False, trans_planes=0, no_sampling=False, num_trans=2, now_up_sample_num=0, **kwargs):  # ////////////////
    def _make_stage(self, is_down_sample, inplanes, outplanes, n_blk, has_trans=True,
                    has_score=False, trans_planes=0, no_sampling=False, num_trans=2, now_up_sample_num=0, k=1, dilation=1):  # ////////////////
        sample_block = []
        if has_score:
            sample_block.extend(self._make_score(outplanes, outplanes * 2, has_pool=False))

        if no_sampling or is_down_sample:
            # res_block = self._make_residual_block(inplanes, outplanes, n_blk, **kwargs)
            res_block = self._make_residual_block(inplanes, outplanes, n_blk, k=k, dilation=dilation)  # ////////////
        else:
            # res_block = self._make_residual_block(inplanes, outplanes, n_blk, is_up=True, **kwargs)
            res_block = self._make_residual_block(inplanes, outplanes, n_blk, is_up=True, k=k, dilation=dilation)  # //////////

        sample_block.append(res_block)

        if has_trans:
            trans_in_planes = self.in_planes if trans_planes == 0 else trans_planes
            sample_block.append(self._make_residual_block(trans_in_planes, trans_in_planes, num_trans))

        if not no_sampling and is_down_sample:
            sample_block.append(self.down_sample)
        elif not no_sampling:  # Up-Sample
            if now_up_sample_num == 1:  # /////////////////////////
                sample_block.append(self.upsample_1)  # /////////////////////////
            elif now_up_sample_num == 2:  # /////////////////////////
                sample_block.append(self.upsample_2)  # /////////////////////////
            elif now_up_sample_num == 3:  # /////////////////////////
                sample_block.append(self.upsample_3)  # /////////////////////////
            now_up_sample_num += 1

        return nn.CellList(sample_block), now_up_sample_num  # /////////////////////////

    def _make_fish(self, in_planes):  # in_planes = 64
        def get_trans_planes(index):
            map_id = self.trans_map[index-self.num_down-1] - 1
            p = in_planes if map_id == -1 else cated_planes[map_id]
            return p

        def get_trans_blk(index):
            return self.num_trans_blks[index-self.num_down-1]

        def get_cur_planes(index):
            return self.network_planes[index]

        def get_blk_num(index):
            return self.num_res_blks[index]

        cated_planes, fish = [in_planes] * self.depth, []  # [64, 64, …, 64], []
        up_sample_num = 1  # //////////////////////////////////////////
        for i in range(self.depth):  # 10
            # even num for down-sample, odd for up-sample
            is_down, has_trans, no_sampling = i not in range(self.num_down, self.num_down+self.num_up+1),\
                                              i > self.num_down, i == self.num_down
            cur_planes, trans_planes, cur_blocks, num_trans =\
                get_cur_planes(i), get_trans_planes(i), get_blk_num(i), get_trans_blk(i)

            if is_down or no_sampling:
                k, dilation = 1, 1
            else:
                k, dilation = cated_planes[i - 1] // cur_planes, 2 ** (i-self.num_down-1)

            sample_block, add_up_sample_num = self._make_stage(is_down_sample=is_down, inplanes=cated_planes[i - 1],
                                                               outplanes=cur_planes, n_blk=cur_blocks,
                                                               has_trans=has_trans, trans_planes=trans_planes,
                                                               has_score=(i == self.num_down), num_trans=num_trans,
                                                               k=k, dilation=dilation,  no_sampling=no_sampling,
                                                               now_up_sample_num=up_sample_num)  # /////////////
            #print(sample_block)
            up_sample_num = add_up_sample_num  # ////////////////////////////////
            if i == self.depth - 1:
                sample_block.extend(self._make_score(cur_planes + trans_planes, out_ch=self.num_cls, has_pool=True))
            elif i == self.num_down:
                # ////////////////////////////////////////////////
                sample_block.append(nn.SequentialCell([self._make_se_block(cur_planes*2, cur_planes)]))

            if i == self.num_down-1:
                cated_planes[i] = cur_planes * 2
            elif has_trans:
                cated_planes[i] = cur_planes + trans_planes
            else:
                cated_planes[i] = cur_planes
            fish.append(sample_block)
        return nn.CellList(fish)  # ///////////////////////////

    def _fish_forward(self, all_feat):
        def _concat(a, b):
            return P.Concat(1)((a, b))  # //////////////////////////////

        def stage_factory(*blks):
            def stage_forward(*inputs):
                if stg_id < self.num_down:  # tail
                    tail_blk = nn.SequentialCell([*blks[:2]])
                    return tail_blk(*inputs)
                elif stg_id == self.num_down:
                    score_blks = nn.SequentialCell([*blks[:2]])
                    score_feat = score_blks(inputs[0])
                    att_feat = blks[3](score_feat)
                    return blks[2](score_feat) * att_feat + att_feat
                else:  # refine
                    feat_trunk = blks[2](blks[0](inputs[0]))
                    feat_branch = blks[1](inputs[1])
                return _concat(feat_trunk, feat_branch)
            return stage_forward

        stg_id = 0
        # tail:
        while stg_id < self.depth:
            stg_blk = stage_factory(*self.fish[stg_id])
            if stg_id <= self.num_down:
                in_feat = [all_feat[stg_id]]
            else:
                trans_id = self.trans_map[stg_id-self.num_down-1]
                in_feat = [all_feat[stg_id], all_feat[trans_id]]

            all_feat[stg_id + 1] = stg_blk(*in_feat)
            stg_id += 1
            # loop exit
            if stg_id == self.depth:
                score_feat = self.fish[self.depth-1][-2](all_feat[-1])
                score = self.fish[self.depth-1][-1](score_feat)
                return score

    def construct(self, x):
        all_feat = [None] * (self.depth + 1)
        all_feat[0] = x
        return self._fish_forward(all_feat)


class FishNet(nn.Cell):
    def __init__(self, block, network_planes, num_res_blks, num_trans_blks, num_cls, num_down_sample, num_up_sample):
        """
        :param block:
        :param network_planes: [64, 128, 256, 512, 512, 512, 384, 256, 320, 832, 1600]
        :param num_res_blks: [2, 2, 6, 2, 1, 1, 1, 1, 2, 2]
        :param num_trans_blks: [1, 1, 1, 1, 1, 4]
        :param num_cls: 1000
        :param num_down_sample: 3
        :param num_up_sample: 3
        """
        super(FishNet, self).__init__()

        inplanes = network_planes[0]  # 64
        # resolution: 224x224
        self.conv1 = self._conv_bn_relu(3, inplanes // 2, stride=2)
        self.conv2 = self._conv_bn_relu(inplanes // 2, inplanes // 2)
        self.conv3 = self._conv_bn_relu(inplanes // 2, inplanes)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='same')
        # construct fish, resolution 56x56
        self.fish = Fish(block, num_cls, num_down_sample, num_up_sample, (2, 1, 0, 6, 5, 4), network_planes,
                         num_res_blks, num_trans_blks)  # ///////////////////////////////////////
        # self._init_weights()  # ////////////////////////////////////////////

    def _conv_bn_relu(self, in_ch, out_ch, stride=1):
        return nn.SequentialCell([nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=stride,
                                            pad_mode='pad', padding=1, has_bias=False),
                                  nn.BatchNorm2d(num_features=out_ch, momentum=0.9),
                                  nn.ReLU()])

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def construct(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.pool1(x)
        score = self.fish(x)
        out = P.Reshape()(score, (P.Shape()(x)[0], -1,))

        return out


# ==============================================================================================
class Bottleneck(nn.Cell):
    def __init__(self, inplanes, planes, stride=1, mode='NORM', k=1, dilation=1):
        super(Bottleneck, self).__init__()
        self.mode = mode
        self.relu = nn.ReLU()
        self.k = k

        btnk_ch = planes // 4
        self.bn1 = nn.BatchNorm2d(num_features=inplanes, momentum=0.9)
        self.conv1 = nn.Conv2d(in_channels=inplanes, out_channels=btnk_ch, kernel_size=1, pad_mode='pad',
                               has_bias=False)

        self.bn2 = nn.BatchNorm2d(num_features=btnk_ch, momentum=0.9)
        self.conv2 = nn.Conv2d(in_channels=btnk_ch, out_channels=btnk_ch, kernel_size=3, stride=stride, pad_mode='pad',
                               padding=dilation, dilation=dilation, has_bias=False)

        self.bn3 = nn.BatchNorm2d(num_features=btnk_ch, momentum=0.9)
        self.conv3 = nn.Conv2d(in_channels=btnk_ch, out_channels=planes, kernel_size=1, pad_mode='pad', has_bias=False)

        if mode == 'UP':
            self.shortcut = None
        elif inplanes != planes or stride > 1:
            self.shortcut = nn.SequentialCell([
                nn.BatchNorm2d(num_features=inplanes, momentum=0.9),
                self.relu,
                nn.Conv2d(in_channels=inplanes, out_channels=planes, kernel_size=1, stride=stride, pad_mode='pad',
                          has_bias=False)
            ])
        else:
            self.shortcut = None

    def _pre_act_forward(self, x):
        residual = x

        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)

        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        out = self.bn3(out)
        out = self.relu(out)
        out = self.conv3(out)

        if self.mode == 'UP':
            residual = self.squeeze_idt(x)
        elif self.shortcut is not None:
            residual = self.shortcut(residual)
        out += residual

        return out

    def squeeze_idt(self, idt):
        n, c, h, w = idt.shape
        reshape = P.Reshape()
        reduce_sum = P.ReduceSum(keep_dims=False)
        after_reshape = reshape(idt, (n, c // self.k, self.k, h, w))
        return reduce_sum(after_reshape, 2)

    def construct(self, x):
        out = self._pre_act_forward(x)
        return out
