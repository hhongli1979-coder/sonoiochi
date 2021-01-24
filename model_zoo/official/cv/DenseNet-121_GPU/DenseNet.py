import mindspore.nn as nn
from mindspore.common.initializer import TruncatedNormal
import mindspore.ops.operations as P
import numpy as np


def weight_variable():
    """Weight initial."""
    return TruncatedNormal(0.02)


class Block_Conv2d(nn.Cell):
    def __init__(self, in_channels, out_channels, stride=1,
                 pad_mode='same', bottleneck=True, keep_prob=1.0, eps=1.1e-5):
        super(Block_Conv2d, self).__init__()
        weight = weight_variable()
        weight2 = weight_variable()
        self.bn = nn.BatchNorm2d(in_channels, eps)
        self.relu = nn.ReLU()
        list_bottleneck_op = []
        if bottleneck:
            inter_channel = out_channels * 4
            conv1 = nn.Conv2d(in_channels=in_channels, out_channels=inter_channel,
                              kernel_size=1, stride=stride, pad_mode=pad_mode, weight_init=weight)
            bn1 = nn.BatchNorm2d(inter_channel, eps)
            list_bottleneck_op.append(conv1)
            list_bottleneck_op.append(nn.Dropout(keep_prob=keep_prob))
            list_bottleneck_op.append(bn1)
            list_bottleneck_op.append(nn.ReLU())
            in_channels = inter_channel
        self.bottleneck_op_sequential = nn.SequentialCell(list_bottleneck_op)
        self.conv2 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                               kernel_size=3, stride=stride, pad_mode=pad_mode, weight_init=weight2)
        self.dropout = nn.Dropout(keep_prob=keep_prob)

    def construct(self, x):
        x = self.bn(x)
        x = self.relu(x)
        x = self.bottleneck_op_sequential(x)
        x = self.conv2(x)
        x = self.dropout(x)
        return x


class Block_Conv_Concat(nn.Cell):
    def __init__(self, in_channels, growth_rate, bottleneck, keep_prob, eps):
        super(Block_Conv_Concat, self).__init__()
        self.block_conv = Block_Conv2d(in_channels, growth_rate,
                                       bottleneck=bottleneck, keep_prob=keep_prob, eps=eps)
        self.concat = P.Concat(axis=1)

    def construct(self, x):
        bc = self.block_conv(x)
        x = self.concat((x, bc))
        return x


class Block_Dense(nn.Cell):
    def __init__(self, in_channels, num_block_conv, nb_filter, growth_rate,
                 bottleneck=True, keep_prob=1.0, grow_nb_filters=True, eps=1.1e-5):
        super(Block_Dense, self).__init__()
        self.nb_filter = nb_filter
        list_block_conv = []
        for i in range(num_block_conv):
            block_conv = Block_Conv_Concat(in_channels, growth_rate,
                                           bottleneck=bottleneck, keep_prob=keep_prob, eps=eps)
            list_block_conv.append(block_conv)
            if grow_nb_filters:
                self.nb_filter += growth_rate
            in_channels = in_channels+growth_rate
        self.block_conv_sequential = nn.SequentialCell(list_block_conv)
        self.out_channels = in_channels

    def construct(self, x):
        x = self.block_conv_sequential(x)
        return x


class Block_Transition(nn.Cell):
    def __init__(self, in_channels, nb_filter, compression=0.5, keep_prob=1.0, eps=1.1e-5):
        super(Block_Transition, self).__init__()
        weight = weight_variable()
        self.bn = nn.BatchNorm2d(in_channels, eps)
        self.relu = nn.ReLU()
        self.out_channels = int(nb_filter * compression)
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=self.out_channels,
                              kernel_size=(1, 1), weight_init=weight)
        self.dropout = nn.Dropout(keep_prob=keep_prob)
        self.avg = nn.AvgPool2d(kernel_size=2, stride=2)

    def construct(self, x):
        x = self.bn(x)
        x = self.relu(x)
        x = self.conv(x)
        x = self.dropout(x)
        x = self.avg(x)
        return x


def init_densenet_params(reduction, nb_layers_per_block, depth, bottleneck, nb_dense_block, nb_filter, growth_rate, subsample_initial_block):
    if reduction != 0.0:
        assert reduction <= 1.0 and reduction > 0.0, 'reduction value must lie between 0.0 and 1.0'
    if type(nb_layers_per_block) is list or type(nb_layers_per_block) is tuple:
        nb_layers = list(nb_layers_per_block)  # Convert tuple to list
        assert len(nb_layers) == (
            nb_dense_block), 'If list, nb_layer is used as provided.Note that list size must be (nb_dense_block)'
        final_nb_layer = nb_layers[-1]
        nb_layers = nb_layers[:-1]
    else:
        if nb_layers_per_block == -1:
            assert (
                depth - 4) % 3 == 0, 'Depth must be 3 N + 4 if nb_layers_per_block == -1'
            count = int((depth - 4) / 3)
            if bottleneck:
                count = count // 2
            nb_layers = [count for _ in range(nb_dense_block)]
            final_nb_layer = count
        else:
            final_nb_layer = nb_layers_per_block
            nb_layers = [nb_layers_per_block] * nb_dense_block
    if nb_filter <= 0:
        nb_filter = 2 * growth_rate
    compression = 1.0 - reduction
    if subsample_initial_block:
        initial_kernel = 7
        initial_strides = 2
    else:
        initial_kernel = 3
        initial_strides = 1
    return nb_layers, final_nb_layer, nb_filter, compression, initial_kernel, initial_strides


class DenseNet(nn.Cell):
    def __init__(self, in_channels, num_classes=10, depth=40, nb_dense_block=3, growth_rate=12,
                 nb_filter=-1, nb_layers_per_block=-1, bottleneck=True, reduction=0.5, conv2d_keep_prob=1.0,
                 subsample_initial_block=False, eps=1.1e-5):
        super(DenseNet, self).__init__()
        weight = weight_variable()
        weight2 = weight_variable()
        weight3 = weight_variable()
        nb_layers, final_nb_layer, nb_filter, compression, initial_kernel, initial_strides = init_densenet_params(
            reduction, nb_layers_per_block, depth, bottleneck, nb_dense_block, nb_filter, growth_rate, subsample_initial_block)
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=nb_filter, kernel_size=initial_kernel,
                               stride=initial_strides, weight_init=weight)
        out_channels = nb_filter
        list_subsample_initial_block = []
        if subsample_initial_block:
            bn1 = nn.BatchNorm2d(out_channels, eps)
            relu1 = nn.ReLU()
            max1 = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='same')
            list_subsample_initial_block.append(bn1)
            list_subsample_initial_block.append(relu1)
            list_subsample_initial_block.append(max1)
        self.subsample_initial_block_squential = nn.SequentialCell(
            list_subsample_initial_block)

        list_dense_transition_sequential = []
        for block_idx in range(nb_dense_block - 1):
            dense_block = Block_Dense(out_channels, nb_layers[block_idx], nb_filter, growth_rate,
                                      bottleneck, conv2d_keep_prob, eps=eps)
            out_channels = dense_block.out_channels
            nb_filter = dense_block.nb_filter
            transition_block = Block_Transition(
                out_channels, nb_filter, compression, keep_prob=conv2d_keep_prob, eps=eps)
            out_channels = transition_block.out_channels
            dense_transition_sequential = nn.SequentialCell(
                dense_block, transition_block)
            list_dense_transition_sequential.append(
                dense_transition_sequential)
            nb_filter = int(nb_filter * compression)
        self.dense_transition_sequential = nn.SequentialCell(
            list_dense_transition_sequential)

        self.last_dense_block = Block_Dense(out_channels, final_nb_layer, nb_filter, growth_rate,
                                            bottleneck, conv2d_keep_prob, eps=eps)
        out_channels = self.last_dense_block.out_channels
        self.bn2 = nn.BatchNorm2d(out_channels, eps)
        self.relu = nn.ReLU()
        self.avg = nn.AvgPool2d(kernel_size=4, stride=2)
        self.glob_avg = P.ReduceMean(keep_dims=True)
        self.flatten = nn.Flatten()
        self.fc = nn.Dense(out_channels, num_classes, weight2, weight3)

    def construct(self, x):
        x = self.conv1(x)
        x = self.subsample_initial_block_squential(x)
        x = self.dense_transition_sequential(x)
        x = self.last_dense_block(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.avg(x)
        x = self.glob_avg(x, (2, 3))
        x = self.flatten(x)
        x = self.fc(x)
        return x


def print_trainable_params_count(network):
    params = network.trainable_params()
    trainable_params_count = 0
    for i in range(len(params)):
        param = params[i]
        shape = param.data.shape
        size = np.prod(shape)
        trainable_params_count += size
    print("trainable_params_count:"+str(trainable_params_count))


def create_densenet_K12_L40(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, depth=40, bottleneck=False,
                       reduction=0.0, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet_K12_L100(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, depth=100, bottleneck=False,
                       reduction=0.0, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet_K24_L100(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, depth=100, bottleneck=False,
                       reduction=0.0, growth_rate=24, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet_K12_L00_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, depth=100,
                       conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet_K24_L250_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, depth=250,
                       growth_rate=24, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet_K40_L190_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, depth=190,
                       growth_rate=40, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet121_K32_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, nb_layers_per_block=[
                       6, 12, 24, 16], nb_dense_block=4, growth_rate=32, subsample_initial_block=True, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet169_K32_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, nb_layers_per_block=[
                       6, 12, 32, 32], nb_dense_block=4, growth_rate=32, subsample_initial_block=True, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet201_K32_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, nb_layers_per_block=[
                       6, 12, 48, 32], nb_dense_block=4, growth_rate=32, subsample_initial_block=True, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet161_K48_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, nb_layers_per_block=[
                       6, 12, 36, 24], nb_dense_block=4, growth_rate=48, subsample_initial_block=True, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


def create_densenet264_K32_BC(num_classes, conv2d_keep_prob=1.0):
    network = DenseNet(3, num_classes, nb_layers_per_block=[
                       6, 12, 64, 48], nb_dense_block=4, growth_rate=32, subsample_initial_block=True, conv2d_keep_prob=conv2d_keep_prob)
    print_trainable_params_count(network)
    return network


if __name__ == '__main__':
    #    network = DenseNet(3,10,depth=40,bottleneck=False,reduction=0.0,conv2d_keep_prob=0.8)
    #    network = DenseNet(3,1000,nb_filter=64,nb_layers_per_block=[6, 12, 64, 48],nb_dense_block=4,growth_rate=32,subsample_initial_block=True,conv2d_keep_prob=0.8)
    #    network = DenseNet(3,1000,nb_filter=64,nb_layers_per_block=[6, 10, 12, 12],nb_dense_block=4,growth_rate=12,subsample_initial_block=True,conv2d_keep_prob=0.8)
    #    network = DenseNet(3,1000,nb_filter=64,nb_layers_per_block=[6, 12, 32, 32],nb_dense_block=4,growth_rate=12,subsample_initial_block=True,conv2d_keep_prob=0.8)
    #    print_trainable_params_count(network)
    net = create_densenet121_K32_BC(num_classes=1000, conv2d_keep_prob=0.8)
    net.get_flags()
    for name in net.name_cells():
        print(name)
