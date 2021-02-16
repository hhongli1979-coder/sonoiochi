import torch as T
import mindspore as MS
MS.context.set_context(mode=MS.context.PYNATIVE_MODE, device_target='GPU', save_graphs=False)


class Mod(T.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = T.nn.Conv2d(1,32,3,1,1)
        self.bn1 = T.nn.BatchNorm2d(32)
        self.c2 = T.nn.Conv2d(32,64,3,1,1)
        self.bn2 = T.nn.BatchNorm2d(64)
        self.c3 = T.nn.Conv2d(64,128,3,1,1)
        self.bn3 = T.nn.BatchNorm2d(128)
        self.c4 = T.nn.Conv2d(128,256,3,1,1)
        self.bn4 = T.nn.BatchNorm2d(256)
        self.c5 = T.nn.Conv2d(256,10,3,1,1)
    def forward(self, x, use_last=True):
        x = self.c1(x)
        x = self.bn1(x)
        x = T.nn.functional.relu(x)
        x = T.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.c2(x)
        x = self.bn2(x)
        x = T.nn.functional.relu(x)
        x = T.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.c3(x)
        x = self.bn3(x)
        x = T.nn.functional.relu(x)
        x = T.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.c4(x)
        x = self.bn4(x)
        x = T.nn.functional.relu(x)
        if use_last:
            x = self.c5(x)
            x = T.nn.functional.avg_pool2d(x, kernel_size=3, stride=1)
            x = x.view(x.shape[0], x.shape[1])
        return x


def get_conv(c):
    return MS.nn.Conv2d(
            in_channels=c.in_channels,
            out_channels=c.out_channels,
            kernel_size=c.kernel_size,
            stride=c.stride,
            pad_mode='pad',
            padding=1,
            dilation=(1, 1),
            group=1,
            has_bias=True,
            weight_init=MS.Tensor(c.weight.detach().cpu().numpy()),
            bias_init=MS.Tensor(c.bias.detach().cpu().numpy()))

def get_conv_not_copy_weight(c):
    return MS.nn.Conv2d(
            in_channels=c.in_channels,
            out_channels=c.out_channels,
            kernel_size=c.kernel_size,
            stride=c.stride,
            pad_mode='pad',
            padding=1,
            dilation=(1, 1),
            group=1,
            has_bias=True)

def get_bn(b):
    return MS.nn.BatchNorm2d(
        num_features=b.num_features,
        gamma_init=MS.Tensor(b.weight.cpu().detach().numpy()),
        beta_init=MS.Tensor(b.bias.cpu().detach().numpy()),
        moving_mean_init=MS.Tensor(b.running_mean.cpu().detach().numpy()),
        moving_var_init=MS.Tensor(b.running_var.cpu().detach().numpy()))


class GlobalAvgPooling(MS.nn.Cell):
    """
    Global avg pooling definition.
    Args:
    Returns:
        Tensor, output tensor.
    Examples:
        >>> GlobalAvgPooling()
    """

    def __init__(self):
        super(GlobalAvgPooling, self).__init__()
        self.mean = MS.ops.ReduceMean(keep_dims=False)

    def construct(self, x):
        x = self.mean(x, (2, 3))
        return x

class MS_Mod(MS.nn.Cell):
    def __init__(self, m):
        super(MS_Mod, self).__init__()
        self.relu = MS.nn.ReLU()
        self.maxpool = MS.nn.MaxPool2d(kernel_size=2, stride=2)
        #self.avgpool = MS.nn.AvgPool2d(kernel_size=3, stride=1)
        self.c1 = get_conv(m.c1)
        self.bn1 = get_bn(m.bn1)
        self.c2 = get_conv(m.c2)
        self.bn2 = get_bn(m.bn2)
        self.c3 = get_conv(m.c3)
        self.bn3 = get_bn(m.bn3)
        self.c4 = get_conv(m.c4)
        self.bn4 = get_bn(m.bn4)
        self.c5 = get_conv(m.c5)
        self.gap = GlobalAvgPooling()

    def construct(self, x):
        x = self.c1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c4(x)
        x = self.bn4(x)
        x = self.relu(x)

        x = self.c5(x)
        #x = self.avgpool(x)
        x = self.gap(x)
        return x


class MS_Mod_Clean(MS.nn.Cell):
    def __init__(self, m):
        super(MS_Mod_Clean, self).__init__()
        self.relu = MS.nn.ReLU()
        self.maxpool = MS.nn.MaxPool2d(kernel_size=2, stride=2)
        self.c1 = get_conv(m.c1)
        self.bn1 = get_bn(m.bn1)
        self.c2 = get_conv(m.c2)
        self.bn2 = get_bn(m.bn2)
        self.c3 = get_conv(m.c3)
        self.bn3 = get_bn(m.bn3)
        self.c4 = get_conv(m.c4)
        self.bn4 = get_bn(m.bn4)
        self.c5 =  get_conv(T.nn.Conv2d(256,10,3,1,1))
        #self.c5 = get_conv_not_copy_weight(m.c5)
        self.gap = GlobalAvgPooling()

    def construct(self, x):
        x = self.c1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c4(x)
        x = self.bn4(x)
        x = self.relu(x)

        x = self.c5(x)
        x = self.gap(x)
        return x

def get_emoji_ms_model():
    m = T.load('binary_untraced.data')
    return MS_Mod_Clean(m)

class EmojiModel(MS.nn.Cell):
    def __init__(self):
        super(EmojiModel, self).__init__()
        self.relu = MS.nn.ReLU()
        self.maxpool = MS.nn.MaxPool2d(kernel_size=2, stride=2)
        self.gap = GlobalAvgPooling()
        self.c1 = MS.nn.Conv2d(1, 32, (3, 3), (1, 1), pad_mode='pad', padding=1, dilation=(1, 1), group=1, has_bias=True)
        self.bn1 = MS.nn.BatchNorm2d(32)
        self.c2 = MS.nn.Conv2d(32, 64, (3, 3), (1, 1), pad_mode='pad', padding=1, dilation=(1, 1), group=1, has_bias=True)
        self.bn2 = MS.nn.BatchNorm2d(64)
        self.c3 = MS.nn.Conv2d(64, 128, (3, 3), (1, 1), pad_mode='pad', padding=1, dilation=(1, 1), group=1, has_bias=True)
        self.bn3 = MS.nn.BatchNorm2d(128)
        self.c4 = MS.nn.Conv2d(128, 256, (3, 3), (1, 1), pad_mode='pad', padding=1, dilation=(1, 1), group=1, has_bias=True)
        self.bn4 = MS.nn.BatchNorm2d(256)
        self.c5 = MS.nn.Conv2d(256, 10, (3, 3), (1, 1), pad_mode='pad', padding=1, dilation=(1, 1), group=1, has_bias=True)

    def construct(self, x):
        x = self.c1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.c4(x)
        x = self.bn4(x)
        x = self.relu(x)

        x = self.c5(x)
        x = self.gap(x)
        return x
