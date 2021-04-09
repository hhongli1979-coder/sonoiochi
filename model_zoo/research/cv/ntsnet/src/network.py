import math


from mindspore import dtype as mstype, Tensor
import mindspore
import numpy as np
from mindspore import nn, ops, load_checkpoint, load_param_into_net


from mindspore.ops import functional as F
from mindspore.ops import operations as P
from src.resnet import resnet50
from src.config import config

M_FOR_SRCUTINIZER = config.M_FOR_SRCUTINIZER
K = config.K
num_classes = config.num_classes

INPUT_SIZE = config.INPUT_SIZE

def dense_default_state(in_channel, out_channel):
    '''Weight init for dense cell'''
    stdv = 1 / math.sqrt(in_channel)
    weight = Tensor(np.random.uniform(-stdv, stdv, (out_channel, in_channel)).astype(np.float32))
    bias = Tensor(np.random.uniform(-stdv, stdv, (out_channel)).astype(np.float32))
    return weight, bias

def _fc(in_channel, out_channel):
    weight, bias = dense_default_state(in_channel, out_channel)
    return nn.Dense(in_channel, out_channel,has_bias=True,
                  weight_init=weight, bias_init=bias).to_float(mstype.float32)



def _conv(in_channels, out_channels, kernel_size=3, stride=1, padding=0, pad_mode='pad'):
    """Conv2D wrapper."""
    shape = (out_channels, in_channels, kernel_size, kernel_size)
    stdv = 1 / math.sqrt(in_channels * kernel_size * kernel_size)
    weights = Tensor(np.random.uniform(-stdv, stdv, shape).astype(np.float32))


    shape_bias = (out_channels,)
    biass = Tensor(np.random.uniform(-stdv, stdv, shape_bias).astype(np.float32))

    return nn.Conv2d(in_channels, out_channels,
                     kernel_size=kernel_size, stride=stride, padding=padding,
                     pad_mode=pad_mode, weight_init=weights, has_bias=True, bias_init=biass)
_default_anchors_setting = (
    dict(layer='p3', stride=32, size=48, scale=[2 ** (1. / 3.), 2 ** (2. / 3.)], aspect_ratio=[0.667, 1, 1.5]),
    dict(layer='p4', stride=64, size=96, scale=[2 ** (1. / 3.), 2 ** (2. / 3.)], aspect_ratio=[0.667, 1, 1.5]),
    dict(layer='p5', stride=128, size=192, scale=[1, 2 ** (1. / 3.), 2 ** (2. / 3.)], aspect_ratio=[0.667, 1, 1.5]),
)

def generate_default_anchor_maps(anchors_setting=None, input_shape=INPUT_SIZE):
    """
    generate default anchor

    :param anchors_setting: all informations of anchors
    :param input_shape: shape of input images, e.g. (h, w)
    :return: center_anchors: # anchors * 4 (oy, ox, h, w)
             edge_anchors: # anchors * 4 (y0, x0, y1, x1)
             anchor_area: # anchors * 1 (area)
    """
    #stride=32,size=48,scale= 2 ** (1. / 3.),aspect_ratio=0.667,INPUT_SIZE=448
    if anchors_setting is None:
        anchors_setting = _default_anchors_setting

    center_anchors = np.zeros((0, 4), dtype=np.float32)
    edge_anchors = np.zeros((0, 4), dtype=np.float32)
    anchor_areas = np.zeros((0,), dtype=np.float32)
    input_shape = np.array(input_shape, dtype=int)#[448，448]

    for anchor_info in anchors_setting:

        stride = anchor_info['stride']#32
        size = anchor_info['size']#48
        scales = anchor_info['scale']#2 ** (1. / 3.)
        aspect_ratios = anchor_info['aspect_ratio']#0.667

        output_map_shape = np.ceil(input_shape.astype(np.float32) / stride)#448/32=14.(14,14)
        output_map_shape = output_map_shape.astype(np.int)#(14,14)
        output_shape = tuple(output_map_shape) + (4,)#(14,14,4)
        ostart = stride / 2.#32/2=16
        oy = np.arange(ostart, ostart + stride * output_shape[0], stride)#16开始，16+32*14 = 464是结束，32是步长。一共14个框
        oy = oy.reshape(output_shape[0], 1)#(14,1)
        ox = np.arange(ostart, ostart + stride * output_shape[1], stride)#16开始，16+32*14 = 464是结束，32是步长。一共14个框
        ox = ox.reshape(1, output_shape[1])#(1,14)
        center_anchor_map_template = np.zeros(output_shape, dtype=np.float32)#(14,14,4)
        center_anchor_map_template[:, :, 0] = oy
        center_anchor_map_template[:, :, 1] = ox
        for scale in scales:
            for aspect_ratio in aspect_ratios:
                center_anchor_map = center_anchor_map_template.copy()
                center_anchor_map[:, :, 2] = size * scale / float(aspect_ratio) ** 0.5
                center_anchor_map[:, :, 3] = size * scale * float(aspect_ratio) ** 0.5

                edge_anchor_map = np.concatenate((center_anchor_map[..., :2] - center_anchor_map[..., 2:4] / 2.,
                                                  center_anchor_map[..., :2] + center_anchor_map[..., 2:4] / 2.),
                                                 axis=-1)
                anchor_area_map = center_anchor_map[..., 2] * center_anchor_map[..., 3]
                center_anchors = np.concatenate((center_anchors, center_anchor_map.reshape(-1, 4)))
                edge_anchors = np.concatenate((edge_anchors, edge_anchor_map.reshape(-1, 4)))
                anchor_areas = np.concatenate((anchor_areas, anchor_area_map.reshape(-1)))

    return center_anchors, edge_anchors, anchor_areas
    #(1614, 4) (1614, 4) (1614,)

class Navigator(nn.Cell):
#(n+2p-k)/s+1
    def __init__(self):
        super(Navigator, self).__init__()

        self.down1 = _conv(2048, 128, 3, 1, padding=1, pad_mode='pad')
        self.down2 = _conv(128, 128, 3, 2, padding=1,  pad_mode='pad')
        self.down3 = _conv(128, 128, 3, 2, padding=1,  pad_mode='pad')
        self.ReLU = nn.ReLU()
        self.tidy1 = _conv(128, 6, 1, 1, padding=0,  pad_mode='same')
        self.tidy2 = _conv(128, 6, 1, 1, padding=0,  pad_mode='same')
        self.tidy3 = _conv(128, 9, 1, 1, padding=0,  pad_mode='same')
        self.opConcat = ops.Concat(axis=1)
        self.opReshape = ops.Reshape()


    def construct(self, x):#x(batch_size,2048,14,14)
        batch_size = x.shape[0]
        d1 = self.ReLU(self.down1(x))#(batch_size,128,)
        d2 = self.ReLU(self.down2(d1))
        d3 = self.ReLU(self.down3(d2))
        t1 = self.tidy1(d1)
        t2 = self.tidy2(d2)
        t3 = self.tidy3(d3)
        t1 = self.opReshape(t1,(batch_size, -1,1))
        t2 = self.opReshape(t2, (batch_size, -1, 1))
        t3 = self.opReshape(t3, (batch_size, -1, 1))
        return self.opConcat((t1, t2, t3))#(1614,)

class myreducemean(nn.Cell):
    def __init__(self,boolvar):
        super(myreducemean, self).__init__()
        self.opreducemean = ops.ReduceMean(boolvar)
    def construct(self, x):
        x = self.opreducemean(x,(2,3))
        return x

class NTS_NET(nn.Cell):

    def __init__(self,topK=6, num_classes=200,resnet50Path = ""):
        super(NTS_NET, self).__init__()
        feature_extractor = resnet50(1001)
        param_dict = load_checkpoint(resnet50Path)
        load_param_into_net(feature_extractor, param_dict)
        self.feature_extractor = feature_extractor  # 特征提取器

        self.feature_extractor.end_point = _fc(512 * 4, num_classes)
        self.navigator = Navigator()  # 导航器
        self.topK = topK
        self.num_classes = num_classes
        self.scrutinizer = _fc(2048 * (M_FOR_SRCUTINIZER + 1), num_classes)  # 检查器
        self.teacher = _fc(512 * 4, num_classes)  # 教师
        _, edge_anchors, _ = generate_default_anchor_maps()  # 在448 * 448的图上产生1614个待选窗口
        self.pad_side = 224
        self.Pad_ops = ops.Pad(((0, 0), (0, 0), (self.pad_side, self.pad_side), (self.pad_side, self.pad_side)))
        self.np_edge_anchors = edge_anchors + 224
        self.edge_anchors = Tensor(self.np_edge_anchors,mindspore.float32)#(1614,4)
        self.opzeros = ops.Zeros()
        self.opones = ops.Ones()
        self.concat_op = ops.Concat(axis=1)
        self.nms = P.NMSWithMask(0.25)
        self.topK_op = ops.TopK(sorted=True)#从大到小排列
        self.opReshape = ops.Reshape()
        self.opResizeLinear = ops.ResizeBilinear((224, 224))
        self.transpose = ops.Transpose()
        self.opsCropResize = ops.CropAndResize(method="bilinear_v2")
        self.min_float_num = -65536.0
        self.selected_mask_shape = (1614,)
        self.unchosen_score = Tensor(self.min_float_num * np.ones(self.selected_mask_shape, np.float32),mindspore.float32)
        self.gatherND = ops.GatherNd()
        self.gatherD = ops.GatherD()
        self.splitop = P.Split(axis=1, output_num=5)
        self.splitop2 = P.Split(axis=2, output_num=5)
        self.splitop3 = P.Split(axis=1, output_num=6)
        self.squeezeop = P.Squeeze()
        self.select = P.Select()
        self.perm = (1, 2, 0)
        self.box_index = self.opzeros(((K,)), mindspore.int32)
        self.crop_size = (224, 224)
        self.perm2 = (0, 3, 1, 2)
        self.M_FOR_SRCUTINIZER = M_FOR_SRCUTINIZER
        self.sortop = ops.Sort(descending=True)
        self.stackop = ops.Stack()


    def construct(self, x):#这里的x是(batch_size,3,448,448)
        resnet_out, rpn_feature, feature = self.feature_extractor(x)
        x_pad = self.Pad_ops(x)#(batch_size,3,896,896)
        batch_size = x.shape[0]
        rpn_feature = F.stop_gradient(rpn_feature)
        rpn_score = self.navigator(rpn_feature)  # 得到信息量(batch_size,1614)#navigator何时更新的呢？
        edge_anchors = self.edge_anchors  # 一副图对应的几个锚（框）的四个坐标


        top_k_info = []
        current_img_for_teachers = []
        for i in range(batch_size):  # 对7张图里的每一个都做运算
            rpn_score_current_img = self.opReshape(rpn_score[i:i+1:1, ::],(-1, 1))#当前图片各个框的信息量(1614,)

            bbox_score = self.squeezeop(rpn_score_current_img)
            bbox_score_sorted, bbox_score_sorted_indices = self.sortop(bbox_score)
            bbox_score_sorted_concat = self.opReshape(bbox_score_sorted,(-1, 1))
            edge_anchors_sorted_concat = self.gatherND(edge_anchors, self.opReshape(bbox_score_sorted_indices,(1614, 1)))
            bbox = self.concat_op((edge_anchors_sorted_concat, bbox_score_sorted_concat))


            # bbox =self.concat_op((edge_anchors,rpn_score_current_img))#一副图上的bbox(四个坐标加上信息量).(1614，5)
            _ , _ , selected_mask = self.nms(bbox)
            selected_mask = F.stop_gradient(selected_mask)
            bbox_score = self.squeezeop(bbox_score_sorted_concat)
            scores_using = self.select(selected_mask, bbox_score, self.unchosen_score)

            # scores_using = F.stop_gradient(scores_using)
            _, topK_indices = self.topK_op(scores_using, self.topK)  # (topk,)
            topK_indices = self.opReshape(topK_indices,(K,1))
            bbox_topk = self.gatherND(bbox, topK_indices)#(topk,5)
            top_k_info.append(self.opReshape(bbox_topk[::, 4:5:1],(-1,)))

            temp_pad = self.opReshape(x_pad[i:i+1:1,::,::,::],(3,896,896))  # (3,896,896)
            temp_pad = self.transpose(temp_pad, self.perm)  # (896,896,3)
            tensor_image = self.opReshape(temp_pad, (1,) + temp_pad.shape)  # (1,896,896,3),即Tensor(image)
            tensor_box = self.gatherND(edge_anchors_sorted_concat, topK_indices)#self.edge_anchors[topK_indices]#(topk,4)
            tensor_box = tensor_box / 895
            current_img_for_teacher = self.opsCropResize(tensor_image, tensor_box, self.box_index, self.crop_size)
            current_img_for_teacher = self.opReshape(current_img_for_teacher,(-1,224,224,3))
            current_img_for_teacher = self.transpose(current_img_for_teacher, self.perm2)  # (K,3,224,224)
            current_img_for_teacher = self.opReshape(current_img_for_teacher, (-1,3,224,224))
            current_img_for_teachers.append(current_img_for_teacher)

        feature = self.opReshape(feature,(batch_size, 1, -1) ) # (batch_size,1,2048)
        top_k_info = self.stackop(top_k_info)
        top_k_info = self.opReshape(top_k_info,(batch_size, self.topK))
        current_img_for_teachers = self.stackop(current_img_for_teachers)
        current_img_for_teachers = self.opReshape(current_img_for_teachers, (batch_size * self.topK, 3, 224,224))
        current_img_for_teachers = F.stop_gradient(current_img_for_teachers)
        _, _, pre_teacher_features = self.feature_extractor(current_img_for_teachers)
        pre_teacher_features = self.opReshape(pre_teacher_features,(batch_size, self.topK, 2048))
        pre_scrutinizer_features = pre_teacher_features[::,0:self.M_FOR_SRCUTINIZER:1,::]
        pre_scrutinizer_features = self.opReshape(pre_scrutinizer_features,(batch_size, self.M_FOR_SRCUTINIZER, 2048))
        pre_scrutinizer_features = self.opReshape(self.concat_op((pre_scrutinizer_features, feature)),(batch_size, -1))
        scrutinizer_out = self.scrutinizer(pre_scrutinizer_features)
        teacher_out = self.teacher(pre_teacher_features)#teacher_out意味着当前topk个框在各个标签类别处的置信度

        return resnet_out, scrutinizer_out, teacher_out,top_k_info
        ##(batch_size, 200),(batch_size, 200),(batch_size,6, 200),(batch_size,6, 5),(batch_size,6)

class MyWithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):#backbone就是ntsnet
        super(MyWithLossCell, self).__init__(auto_prefix=True)
        self._backbone = backbone
        self._loss_fn = loss_fn
        self.oneTensor = Tensor(1.0, mindspore.float32)
        self.zeroTensor = Tensor(0.0, mindspore.float32)
        self.opReshape = ops.Reshape()
        self.opOnehot = ops.OneHot()
        self.oplogsoftmax = ops.LogSoftmax()
        self.opZeros = ops.Zeros()
        self.opOnes = ops.Ones()
        self.opRelu = ops.ReLU()
        self.opGatherD = ops.GatherD()
        self.squeezeop = P.Squeeze()
        self.reducesumop = ops.ReduceSum()
        self.oprepeat = ops.repeat_elements
        self.cast = ops.Cast()


    def construct(self, image_data, label):#label是一个tensor,int32
        batch_size = image_data.shape[0]
        origin_label = label
        labelx = self.opReshape(label,(-1,1))
        origin_label_repeatk_2D = self.oprepeat(labelx, rep=K, axis=1)#(7,6)
        origin_label_repeatk = self.opReshape(origin_label_repeatk_2D,(-1,))
        origin_label_repeatk_unsqueeze = self.opReshape(origin_label_repeatk_2D, (-1,1))





        resnet_out, scrutinizer_out, teacher_out, top_k_info = self._backbone(image_data)
        teacher_out = self.opReshape(teacher_out,(batch_size * K, -1))#(batch_size*k,200)
        #=============begin calculate ranking loss====================
        log_softmax_teacher_out = -1 * self.oplogsoftmax(teacher_out)
        log_softmax_teacher_out_result = self.opGatherD(log_softmax_teacher_out, 1, origin_label_repeatk_unsqueeze)


        log_softmax_teacher_out_result = self.opReshape(log_softmax_teacher_out_result,(batch_size, K))

        oneHotLabel = self.opOnehot(origin_label, num_classes, self.oneTensor, self.zeroTensor)  # (7,200)
        resnet_real_out_loss = self._loss_fn(resnet_out, oneHotLabel)
        scrutinizer_out_loss = self._loss_fn(scrutinizer_out, oneHotLabel)
        loss = self.opZeros((), mindspore.float32)

        num = top_k_info.shape[0]
        for i in range(K):#(batch_size, K)
            log_softmax_teacher_out_inlabel_unsqueeze = self.opReshape(log_softmax_teacher_out_result[::, i:i+1:1],(-1, 1))
            compareX = log_softmax_teacher_out_result > log_softmax_teacher_out_inlabel_unsqueeze
            pivot = self.opReshape(top_k_info[::, i:i+1:1],(-1, 1))
            information = 1 - pivot + top_k_info
            loss_p = information * compareX
            loss_p_temp = self.opRelu(loss_p)
            loss_p = self.reducesumop(loss_p_temp)
            loss += loss_p  #
        rank_loss = loss / num
        # =============end calculate ranking loss====================

        oneHotLabel2 = self.opOnehot(origin_label_repeatk, num_classes, self.oneTensor, self.zeroTensor)
        teacher_loss = self._loss_fn(teacher_out, oneHotLabel2)
        total_loss = resnet_real_out_loss + rank_loss + scrutinizer_out_loss + teacher_loss

        return total_loss

    @property
    def backbone_network(self):
        return self._backbone

