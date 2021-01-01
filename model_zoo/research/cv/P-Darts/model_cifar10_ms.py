import mindspore
import mindspore.nn as nn
import mindspore.ops.operations as P
from mindspore.ops import functional as F  # ////
import numpy as np  # ////
from mindspore import Parameter, Tensor  # ////


class Cell_ms(nn.Cell):  # ///

    def __init__(self, genotype, C_prev_prev, C_prev, C, reduction, reduction_prev):
        super(Cell_ms, self).__init__()  # ///
        
        if reduction_prev:
            self.preprocess0 = FactorizedReduce(C_prev_prev, C)
        else:
            self.preprocess0 = ReLUConvBN(C_prev_prev, C, 1, 1, 0)
        
        self.preprocess1 = ReLUConvBN(C_prev, C, 1, 1, 0)
        if reduction:
            op_names, indices = zip(*genotype.reduce)
            concat = genotype.reduce_concat            
        else:
            op_names, indices = zip(*genotype.normal)
            concat = genotype.normal_concat
        
        self._compile(C, op_names, indices, concat, reduction)

    def _compile(self, C, op_names, indices, concat, reduction):
        assert len(op_names) == len(indices)
        self._steps = len(op_names) // 2
        self._concat = list(concat)
        self.multiplier = len(concat)
        self._ops = []
        for name, index in zip(op_names, indices):
            stride = 2 if reduction and index < 2 else 1
            op = OPS[name](C, stride, True)
            self._ops.append(op)  # ///
        self._indices = indices
        self._ops.append(op)
    def construct(self, s0, s1, drop_prob):
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)
        states = [s0, s1]
        for i in range(self._steps):
            h1 = states[self._indices[2 * i]]
            h2 = states[self._indices[2 * i + 1]]
            op1 = self._ops[2 * i]
            op2 = self._ops[2 * i + 1]
            h1 = op1(h1)
            h2 = op2(h2)
            if self.training and drop_prob > 0.:
                if not isinstance(op1, Identity):
                    h1 = drop_path(h1, drop_prob)
                if not isinstance(op2, Identity):
                    h2 = drop_path(h2, drop_prob)
            s = h1 + h2
            states += [s]
        out = P.Concat(1)((states[2],states[3],states[4],states[5]))
        return out


class AuxiliaryHeadCIFAR(nn.Cell):

    def __init__(self, C, num_classes):
        """assuming input size 8x8"""
        super(AuxiliaryHeadCIFAR, self).__init__()
        self.features = nn.SequentialCell([
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=5, stride=3, pad_mode='valid'),  # image size = 2 x 2
            nn.Conv2d(in_channels=C, out_channels=128, kernel_size=1, pad_mode='pad', has_bias=False),
            nn.BatchNorm2d(num_features=128, momentum=0.9),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=768, kernel_size=2, pad_mode='pad', has_bias=False),
            nn.BatchNorm2d(num_features=768, momentum=0.9),
            nn.ReLU()
        ])
        self.classifier = nn.Dense(in_channels=768, out_channels=num_classes)

    def construct(self, x):
        x = self.features(x)
        # x = self.classifier(P.Reshape()(x, -1))
        x = self.classifier(P.Reshape()(x, (P.Shape()(x)[0], -1,)))
        return x


class AuxiliaryHeadImageNet(nn.Cell):

    def __init__(self, C, num_classes):
        """assuming input size 14x14"""
        super(AuxiliaryHeadImageNet, self).__init__()
        self.features = nn.SequentialCell([
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=5, stride=2, pad_mode='valid'),
            nn.Conv2d(in_channels=C, out_channels=128, kernel_size=1, pad_mode='pad', has_bias=False),
            nn.BatchNorm2d(num_features=128, momentum=0.9),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=768, kernel_size=2, pad_mode='pad', has_bias=False),
            nn.BatchNorm2d(num_features=768, momentum=0.9),
            nn.ReLU()
        ])
        self.classifier = nn.Dense(in_channels=768, out_channels=num_classes)

    def construct(self, x):
        x = self.features(x)
        x = self.classifier(P.Reshape()(x, (P.Shape()(x)[0], -1,)))
        return x


class NetworkCIFAR(nn.Cell):

    def __init__(self, C, num_classes, layers, auxiliary, genotype):
        super(NetworkCIFAR, self).__init__()
        self._layers = layers
        self._auxiliary = auxiliary
        stem_multiplier = 3
        C_curr = stem_multiplier * C
        self.stem = nn.SequentialCell([
            nn.Conv2d(in_channels=3, out_channels=C_curr, kernel_size=3, pad_mode='pad', padding=1, has_bias=False),
            nn.BatchNorm2d(num_features=C_curr, momentum=0.9)
        ])
        C_prev_prev, C_prev, C_curr = C_curr, C_curr, C

        # cells = nn.CellList()  # ///
        # reduction_prev = False
        # for i in range(layers):
        #     if i in [layers // 3, 2 * layers // 3]:
        #         C_curr *= 2
        #         reduction = True
        #     else:
        #         reduction = False
        #     cell = Cell_ms(genotype, C_prev_prev, C_prev, C_curr, reduction, reduction_prev)  # ///
        #     reduction_prev = reduction
        #     cells.append(cell)  # ///
        #     C_prev_prev, C_prev = C_prev, cell.multiplier * C_curr
        #     if i == 2 * layers // 3:
        #         C_to_auxiliary = C_prev

        cellsss, C_to_auxiliary = self._make_layer(layers, C_curr, genotype, C_prev_prev, C_prev)
        self.cellsss = cellsss
        if auxiliary:
            self.auxiliary_head = AuxiliaryHeadCIFAR(C_to_auxiliary, num_classes)
        self.global_pooling = P.ReduceMean(keep_dims=True)
        self.classifier_ = nn.Dense(in_channels=576, out_channels=num_classes)
    """
    ////
    """
    def _make_layer(self, layers, C_curr, genotype, C_prev_prev, C_prev):
        cellsss = nn.CellList()
        # cells = []
        reduction_prev = False
        for i in range(layers):
            if i in [layers // 3, 2 * layers // 3]:
                C_curr *= 2
                reduction = True
            else:
                reduction = False
            cell2 = Cell_ms(genotype, C_prev_prev, C_prev, C_curr, reduction, reduction_prev)
            reduction_prev = reduction
            cellsss.append(cell2)
            C_prev_prev, C_prev = C_prev, cell2.multiplier * C_curr
            if i == 2 * layers // 3:
                C_to_auxiliary_ = C_prev
        return cellsss, C_to_auxiliary_

    def construct(self, input):
        logits_aux = None
        s0 = s1 = self.stem(input)
        for i, cell in enumerate(self.cellsss):
            # s0, s1 = s1, cell(s0, s1, self.drop_path_prob)
            s0, s1 = s1, cell(s0, s1, 0.3)  # 暂时用于测试///
            if i == 2 * self._layers // 3:
                if self._auxiliary and self.training:
                    logits_aux = self.auxiliary_head(s1)
        out = self.global_pooling(s1, (2, 3)) 
        logits = self.classifier_(P.Reshape()(out, (P.Shape()(out)[0], -1,)))
        # return logits, logits_aux
        return logits


class NetworkImageNet(nn.Cell):

    def __init__(self, C, num_classes, layers, auxiliary, genotype):
        super(NetworkImageNet, self).__init__()
        self._layers = layers
        self._auxiliary = auxiliary
        self.stem0 = nn.SequentialCell([
            nn.Conv2d(in_channels=3, out_channels=C // 2, kernel_size=3, stride=2, pad_mode='pad', padding=1, has_bias=False),
            nn.BatchNorm2d(num_features=C // 2, momentum=0.9),
            nn.ReLU(),
            nn.Conv2d(in_channels=C // 2, out_channels=C, kernel_size=3, stride=2, pad_mode='pad', padding=1, has_bias=False),
            nn.BatchNorm2d(num_features=C, momentum=0.9),
        ])
        self.stem1 = nn.SequentialCell([
            nn.ReLU(),
            nn.Conv2d(in_channels=C, out_channels=C, kernel_size=3, stride=2, pad_mode='pad', padding=1, has_bias=False),
            nn.BatchNorm2d(num_features=C, momentum=0.9),
        ])
        C_prev_prev, C_prev, C_curr = C, C, C

        self.cellsss = nn.CellList()  # ///
        reduction_prev = True
        for i in range(layers):
            if i in [layers // 3, 2 * layers // 3]:
                C_curr *= 2
                reduction = True
            else:
                reduction = False
            cell = Cell_ms(genotype, C_prev_prev, C_prev, C_curr, reduction, reduction_prev)  # ///
            reduction_prev = reduction
            self.cellsss.append(cell)  # ///
            C_prev_prev, C_prev = C_prev, cell.multiplier * C_curr
            if i == 2 * layers // 3:
                C_to_auxiliary = C_prev

        if auxiliary:
            self.auxiliary_head = AuxiliaryHeadImageNet(C_to_auxiliary, num_classes)
        self.global_pooling = nn.AvgPool2d(kernel_size=7, stride=7, pad_mode='valid')
        self.classifier = nn.Dense(in_channels=C_prev, out_channels=num_classes)  # 可能需要改
        # self.classifier = nn.Dense(in_channels=576, out_channels=num_classes)

    def construct(self, input):
        logits_aux = None
        s0 = self.stem0(input)
        s1 = self.stem1(s0)
        for i, cell in enumerate(self.cellsss):
            s0, s1 = s1, cell(s0, s1, self.drop_path_prob)
            if i == 2 * self._layers // 3:
                if self._auxiliary and self.training:
                    logits_aux = self.auxiliary_head(s1)
        out = self.global_pooling(s1)

        logits = self.classifier(P.Reshape()(out, (P.Shape()(out)[0], -1,)))
        # return logits, logits_aux
        return logits


# operations===========================================================================================================
OPS = {
    'none': lambda C, stride, affine: Zero(stride),
    'avg_pool_3x3': lambda C, stride, affine: nn.AvgPool2d(3, stride=stride, pad_mode="same"),  # ///
    'max_pool_3x3': lambda C, stride, affine: nn.MaxPool2d(3, stride=stride, pad_mode="same"),  # ///
    'skip_connect': lambda C, stride, affine: Identity() if stride == 1 else FactorizedReduce(C, C, affine=affine),
    'sep_conv_3x3': lambda C, stride, affine: SepConv(C, C, 3, stride, 1, affine=affine),
    'sep_conv_5x5': lambda C, stride, affine: SepConv(C, C, 5, stride, 2, affine=affine),
    'sep_conv_7x7': lambda C, stride, affine: SepConv(C, C, 7, stride, 3, affine=affine),
    'dil_conv_3x3': lambda C, stride, affine: DilConv(C, C, 3, stride, 2, 2, affine=affine),
    'dil_conv_5x5': lambda C, stride, affine: DilConv(C, C, 5, stride, 4, 2, affine=affine),
    'conv_7x1_1x7': lambda C, stride, affine: nn.SequentialCell([
        nn.ReLU(inplace=False),
        nn.Conv2d(C, C, (1, 7), stride=(1, stride), padding=(0, 3), bias=False),
        nn.Conv2d(C, C, (7, 1), stride=(stride, 1), padding=(3, 0), bias=False),
        nn.BatchNorm2d(C, affine=affine)]
    ),
}


class ReLUConvBN(nn.Cell):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(ReLUConvBN, self).__init__()
        self.op = nn.SequentialCell([
            nn.ReLU(),
            nn.Conv2d(in_channels=C_in, out_channels=C_out, kernel_size=kernel_size, stride=stride, pad_mode='pad', padding=padding, has_bias=False),
            nn.BatchNorm2d(num_features=C_out, momentum=0.9, affine=affine)
        ])

    def construct(self, x):
        return self.op(x)


class DilConv(nn.Cell):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, dilation, affine=True):
        super(DilConv, self).__init__()
        # self.op = nn.SequentialCell([
            # nn.ReLU(),
            # nn.Conv2d(in_channels=C_in, out_channels=C_in, kernel_size=kernel_size, stride=stride, pad_mode='pad', padding=padding, dilation=dilation, group=C_in, has_bias=False),
            # nn.Conv2d(in_channels=C_in, out_channels=C_out, kernel_size=1, pad_mode='pad', padding=0, has_bias=False),
            # nn.BatchNorm2d(num_features=C_out, momentum=0.9, affine=affine),
        # ])
        self.relu = nn.ReLU()
        self.conv_1 = nn.Conv2d(in_channels=C_in, out_channels=C_in, kernel_size=kernel_size, stride=stride, pad_mode='same')# , padding=padding)
        self.conv_2 = nn.Conv2d(in_channels=C_in, out_channels=C_out, kernel_size=1, pad_mode='pad', padding=0, has_bias=False)
        self.bn1 = nn.BatchNorm2d(num_features=C_out, momentum=0.9, affine=affine)

    def construct(self, x):
        x = self.relu(x)
        x = self.conv_1(x)
        x = self.conv_2(x)
        x = self.bn1(x)
        return x


class SepConv(nn.Cell):
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(SepConv, self).__init__()
        self.op = nn.SequentialCell([
            nn.ReLU(),
            nn.Conv2d(in_channels=C_in, out_channels=C_in, kernel_size=kernel_size, stride=stride, pad_mode='pad', padding=padding, group=C_in, has_bias=False),
            nn.Conv2d(in_channels=C_in, out_channels=C_in, kernel_size=1, pad_mode='pad', padding=0, has_bias=False),
            nn.BatchNorm2d(num_features=C_in, momentum=0.9, affine=affine),
            nn.ReLU(),
            nn.Conv2d(in_channels=C_in, out_channels=C_in, kernel_size=kernel_size, stride=1, pad_mode='pad', padding=padding, group=C_in, has_bias=False),
            nn.Conv2d(in_channels=C_in, out_channels=C_out, kernel_size=1, pad_mode='pad', padding=0, has_bias=False),
            nn.BatchNorm2d(num_features=C_out, momentum=0.9, affine=affine),
        ])

    def construct(self, x):
        return self.op(x)


class Identity(nn.Cell):
    def __init__(self):
        super(Identity, self).__init__()

    def construct(self, x):
        return x


'''
class Zero(nn.Module):

  def __init__(self, stride):
    super(Zero, self).__init__()
    self.stride = stride

  def forward(self, x):
    if self.stride == 1:
      return x.mul(0.)
    return x[:,:,::self.stride,::self.stride].mul(0.)
'''


class Zero(nn.Cell):

    def __init__(self, stride):
        super(Zero, self).__init__()
        self.stride = stride

    def construct(self, x):
        n, c, h, w = P.Shape()(x)
        h //= self.stride
        w //= self.stride
        padding = Tensor(np.zeros([n, c, h, w]), mindspore.float32)  # ///
        return padding


class FactorizedReduce(nn.Cell):

    def __init__(self, C_in, C_out, affine=True):
        super(FactorizedReduce, self).__init__()
        assert C_out % 2 == 0
        self.relu = nn.ReLU()
        self.conv_1 = nn.Conv2d(in_channels=C_in, out_channels=C_out // 2, kernel_size=1, stride=2, pad_mode='pad', padding=0, has_bias=False)
        self.conv_2 = nn.Conv2d(in_channels=C_in, out_channels=C_out // 2, kernel_size=1, stride=2, pad_mode='pad', padding=0, has_bias=False)
        self.bn = nn.BatchNorm2d(num_features=C_out, momentum=0.9, affine=affine)

    def construct(self, x):
        x = self.relu(x)
        out = P.Concat(1)((self.conv_1(x), self.conv_2(x[:, :, 1:, 1:])))
        out = self.bn(out)
        return out


# utils's drop_path=========================================================================================
def drop_path(x, drop_prob):
    size = F.shape(x)  # ////
    if drop_prob > 0.:
        keep_prob = 1. - drop_prob
        mask = Parameter(Tensor(np.random.binomial(1, keep_prob, (size[0], 1, 1, 1)), mindspore.float32),name='cute')  # ///
        x = x / keep_prob  # ///
        x = x * mask  # ///
    return x
        
