import math

import mindspore
import mindspore.nn as nn
import numpy as np
from mindspore import ops, load_checkpoint, load_param_into_net
from mindspore.common.initializer import HeUniform, Uniform, _calculate_correct_fan, Zero, One, Constant


class CTRL(nn.Cell):
    """Lenet network structure."""

    # define the operator required
    def __init__(self, visual_dim, sentence_embed_dim, semantic_dim,
                 middle_layer_dim, dropout_rate=1.0):
        super(CTRL, self).__init__()
        self.weight_init = HeUniform(negative_slope=math.sqrt(5))

        self.semantic_dim = semantic_dim
        self.visual_dim = visual_dim
        self.sentence_embed_dim = sentence_embed_dim

        self.zeros_init = Zero()
        self.ones_init = One()
        self.constant_init = Constant(value=2)
        # self.v2s_fc = nn.Dense(visual_dim, semantic_dim, weight_init=Constant(value=0.02),
        #                        bias_init=Constant(value=0.02))
        # self.s2s_fc = nn.Dense(sentence_embed_dim, semantic_dim, weight_init=Constant(value=0.02),
        #                        bias_init=Constant(value=0.02))
        # self.fc1 = nn.Conv2d(semantic_dim * 4, middle_layer_dim, kernel_size=1, stride=1,
        #                      pad_mode='valid', has_bias=True, weight_init=Constant(value=0.03),
        #                      bias_init=Constant(value=0.02))
        # self.fc2 = nn.Conv2d(middle_layer_dim, 3, kernel_size=1, stride=1, pad_mode='valid',
        #                      has_bias=True, weight_init=Constant(value=0.03),
        #                      bias_init=Constant(value=0.02))

        self.v2s_fc = nn.Dense(visual_dim, semantic_dim, weight_init=self.weight_init,
                               bias_init=Uniform(scale=self.get_scale((semantic_dim, visual_dim))),
                               has_bias=True)
        self.s2s_fc = nn.Dense(sentence_embed_dim, semantic_dim, weight_init=self.weight_init,
                               bias_init=Uniform(scale=self.get_scale((semantic_dim, sentence_embed_dim))),
                               has_bias=True)
        self.fc1 = nn.Conv2d(semantic_dim * 3, middle_layer_dim, kernel_size=1, stride=1,
                             pad_mode='valid', weight_init=self.weight_init,
                             bias_init=Uniform(scale=self.get_scale((middle_layer_dim, semantic_dim * 3, 1, 1))),
                               has_bias=True)
        self.fc2 = nn.Conv2d(middle_layer_dim, 3, kernel_size=1, stride=1, pad_mode='valid',
                             weight_init=self.weight_init,
                             bias_init=Uniform(scale=self.get_scale((3, middle_layer_dim, 1, 1))),
                               has_bias=True)
        self.fc_concat = nn.Dense(semantic_dim * 2, semantic_dim, weight_init=self.weight_init,
                                  bias_init=Uniform(scale=self.get_scale((semantic_dim, semantic_dim * 2))),
                                  has_bias=True)

        self.norm = nn.Norm(axis=1, keep_dims=True)
        self.bn = nn.BatchNorm1d(num_features=semantic_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(keep_prob=dropout_rate)

        self.tile = ops.Tile()
        self.reshape = ops.Reshape()
        self.concat = ops.Concat(axis=2)
        self.expand_dims = ops.ExpandDims()
        self.transpose = ops.Transpose()
        self.squeeze = ops.Squeeze(0)
        self.is_infer = False

        # self.tensor_summary = ops.TensorSummary()

    def get_scale(self, shape):
        fan_in = _calculate_correct_fan(shape, mode='fan_in')
        res = 1 / math.sqrt(fan_in)
        return res

    # use the preceding operators to construct networks
    def construct(self, input_feature):
        visual_feature, sentence_embed = input_feature[:, :self.visual_dim], input_feature[:, self.visual_dim:]
        batch_size, _ = visual_feature.shape
        transformed_clip = self.v2s_fc(visual_feature)
        transformed_sentence = self.s2s_fc(sentence_embed)

        # bn正则化
        transformed_clip = self.bn(transformed_clip)
        transformed_sentence = self.bn(transformed_sentence)
        # transformed_clip = self.relu(transformed_clip)
        # transformed_sentence = self.relu(transformed_sentence)
        # transformed_clip = transformed_clip / self.norm(transformed_clip)
        # transformed_sentence = transformed_sentence / self.norm(transformed_sentence)

        multiples = (batch_size, 1)
        vv_f = self.tile(transformed_clip, multiples)
        vv_f = self.reshape(vv_f, (batch_size, batch_size, self.semantic_dim))
        # self.tensor_summary("vv_f", vv_f[0])
        multiples = (1, batch_size)
        ss_f = self.tile(transformed_sentence, multiples)
        ss_f = self.reshape(ss_f, (batch_size, batch_size, self.semantic_dim))
        # self.tensor_summary("ss_f", ss_f[0])
        mul_feature = vv_f * ss_f
        add_feature = vv_f + ss_f
        cat_feature = self.concat((vv_f, ss_f))
        cat_feature = self.fc_concat(cat_feature)
        # cat_feature = self.bn(cat_feature)
        cross_modal_vec = self.concat((mul_feature, add_feature, cat_feature))

        cross_modal_vec = self.expand_dims(cross_modal_vec, 0)
        # self.tensor_summary("cross_modal_vec", cross_modal_vec[0][0][0])
        perm = (0, 3, 1, 2)
        out = self.transpose(cross_modal_vec, perm)

        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        perm = (0, 2, 3, 1)
        out = self.transpose(out, perm)
        out = self.squeeze(out)
        # self.tensor_summary("out", out)

        return out

class CTRL_Loss(nn.Cell):
    def __init__(self, lambda_reg):
        super(CTRL_Loss, self).__init__()
        self.lambda_reg = lambda_reg
        # 从dim=2切，切成三份
        self.split = ops.Split(2, 3)
        self.reshape = ops.Reshape()
        self.eye = ops.Eye()
        self.ones = ops.Ones()
        self.mul = ops.Mul()
        self.exp = ops.Exp()
        self.log = ops.Log()
        self.mean = ops.ReduceMean(keep_dims=False)
        self.matmul = ops.MatMul()
        self.concat = ops.Concat(axis=1)
        self.abs = ops.Abs()
        self.smooth_loss = nn.SmoothL1Loss()

    def construct(self, output, offset_label):
        batch_size = output.shape[0]
        sim_score_mat, p_reg_mat, l_reg_mat = self.split(output)
        sim_score_mat = self.reshape(sim_score_mat, (batch_size, batch_size))
        p_reg_mat = self.reshape(p_reg_mat, (batch_size, batch_size))
        l_reg_mat = self.reshape(l_reg_mat, (batch_size, batch_size))

        # 计算alignment loss
        I_2 = 2.0 * self.eye(batch_size, batch_size, mindspore.float32)
        all1 = self.ones((batch_size, batch_size), mindspore.float32)
        mask = all1 - I_2

        I = self.eye(batch_size, batch_size, mindspore.float32)
        # batch_para_mat = self.ones((batch_size, batch_size), mindspore.float32) / batch_size
        batch_para_mat = self.ones((batch_size, batch_size), mindspore.float32) / 64
        para_mat = I + batch_para_mat
        loss_mat = self.log(all1 + self.exp(self.mul(mask, sim_score_mat)))
        loss_mat = self.mul(loss_mat, para_mat)
        loss_align = self.mean(loss_mat)

        # 计算回归 loss
        l_reg_diag = self.matmul(self.mul(l_reg_mat, I), self.ones((batch_size, 1), mindspore.float32))
        p_reg_diag = self.matmul(self.mul(p_reg_mat, I), self.ones((batch_size, 1), mindspore.float32))
        offset_pred = self.concat((p_reg_diag, l_reg_diag))
        loss_reg1 = self.mean(self.abs(offset_pred - offset_label))
        loss_reg = self.mean(self.smooth_loss(offset_pred, offset_label))
        loss = loss_align + self.lambda_reg * loss_reg
        return loss

    # def construct(self, visual_feature, sentence_embed):
    #     # visual_feature, sentence_embed = input_feature[:, :self.visual_dim], input_feature[:, self.visual_dim:]
    #     batch_size, _ = visual_feature.shape
    #     transformed_clip = self.v2s_fc(visual_feature)
    #     transformed_sentence = self.s2s_fc(sentence_embed)
    #
    #     multiples = (batch_size, 1)
    #     vv_f = self.tile(transformed_clip, multiples)
    #     vv_f = self.reshape(vv_f, (batch_size, batch_size, self.semantic_dim))
    #
    #     multiples = (1, batch_size)
    #     ss_f = self.tile(transformed_sentence, multiples)
    #     ss_f = self.reshape(ss_f, (batch_size, batch_size, self.semantic_dim))
    #
    #     mul_feature = vv_f * ss_f
    #     add_feature = vv_f + ss_f
    #     cat_feature = self.concat((vv_f, ss_f))
    #     cross_modal_vec = self.concat((mul_feature, add_feature, cat_feature))
    #
    #     cross_modal_vec = self.expand_dims(cross_modal_vec, 0)
    #     # if self.is_infer:
    #     #     perm = ()
    #     perm = (0, 3, 1, 2)
    #     out = self.transpose(cross_modal_vec, perm)
    #
    #     out = self.fc1(out)
    #     out = self.relu(out)
    #     out = self.fc2(out)
    #     perm = (0, 2, 3, 1)
    #     out = self.transpose(out, perm)
    #     out = self.squeeze(out)
    #
    #     return out

#
# set_seed(2023)
#
# from config import CONFIG
# from utils import *
# from mindspore import dataset as ds
# print(mindspore.ops.UniformReal(seed=2021)((1, 5)))
# import numpy as np
# print(np.random.rand(1, 5))
#
# cfg = CONFIG()
#
# a = mindspore.Tensor(np.random.rand(2, cfg.visual_dim) * 8, mindspore.float32)
# b = mindspore.Tensor(np.random.rand(2, cfg.sentence_embed_dim) * 8, mindspore.float32)
# a = ops.Concat(axis=1)((a, b))
#
# net = CTRL(cfg.visual_dim, cfg.sentence_embed_dim, cfg.semantic_dim, cfg.middle_layer_dim)
# ctrl_loss = CTRL_Loss(cfg.lambda_reg)
# # 加载预训练模型
# path = './checkpoint_99.ckpt'
# param_dict = load_checkpoint(path)
# load_param_into_net(net, param_dict)
#
# dataset = TrainDataset(cfg.train_feature_dir,
#                                              cfg.train_csv_path,
#                                              cfg.visual_dim,
#                                              cfg.sentence_embed_dim,
#                                              cfg.IoU,
#                                              cfg.nIoU,
#                                              cfg.context_num,
#                                              cfg.context_size,
#                                              )
# dataset = ds.GeneratorDataset(dataset, ["vis_sent", "offset"], shuffle=False)
# dataset = dataset.batch(64)
# net_opt = nn.Adam(net.trainable_params(), learning_rate=1e-5, weight_decay=1e-5)
# net = WithLossCell(net, ctrl_loss)
# net = TrainOneStepCell(net, net_opt)
# net.set_train()
#
# for i, (vis_sent, label) in enumerate(dataset):
#     loss = net(*(vis_sent, label))
#     # loss = ctrl_loss(out, label)
#     # print(f"out:{out}")
#     if (i+1) % 1 == 0:
#         print(f"i:{i}")
#         # print(f"label:{label}")
#         print(f"loss:{loss}")
#         # print(f"grad:{grads[7]}")
#
# print(out)
# with open('./v2s_fc_out.txt', 'w') as f:
#     for data in out.asnumpy()[0].tolist():
#         f.write(str(data))
#         f.write('\n')
