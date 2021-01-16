import mindspore.nn as nn
from mindspore.ops import operations as P
from mindspore.common.initializer import Normal as normal_


class ConvEnc(nn.Cell):
    def __init__(self, in_chan, out_chan, normalize=True, stride=2):
        super(ConvEnc, self).__init__()

        conv = nn.Conv2d(in_channels=in_chan, out_channels=out_chan, kernel_size=4, stride=stride, pad_mode='pad', padding=1, has_bias=True, weight_init=normal_(0.02))
        model = [conv]

        if normalize:
            norm = nn.BatchNorm2d(out_chan)
            model += [norm]

        model += [nn.LeakyReLU(alpha=0.2)]
        self.model = nn.SequentialCell([*model])

    def construct(self, x):
        return self.model(x)

class ConvDec(nn.Cell):
    def __init__(self, in_chan, out_chan, dropout=False):
        super(ConvDec, self).__init__()

        conv = nn.Conv2dTranspose(in_chan, out_chan, 4, stride=2, pad_mode='pad', padding=1, has_bias=True, weight_init=normal_(0.02))
        model = [conv]

        norm = nn.BatchNorm2d(out_chan)
        model += [norm]

        if dropout:
            model += [nn.Dropout(keep_prob=0.5)]

        model += [nn.ReLU()]
        self.model = nn.SequentialCell([*model])

    def construct(self, x):
        return self.model(x)


class Generator(nn.Cell):
    def __init__(self, auto_prefix=True):
        super().__init__(auto_prefix=auto_prefix)
        self.enc1 = ConvEnc(3, 64, normalize=False)
        self.enc2 = ConvEnc(64, 128)
        self.enc3 = ConvEnc(128, 256)
        self.enc4 = ConvEnc(256, 512)
        self.enc5 = ConvEnc(512, 512)
        self.enc6 = ConvEnc(512, 512)
        self.enc7 = ConvEnc(512, 512)
        self.bott = ConvEnc(512, 512, normalize=False)

        self.dec7 = ConvDec(512, 512, dropout=True)
        self.dec6 = ConvDec(1024, 512, dropout=True)
        self.dec5 = ConvDec(1024, 512, dropout=True)
        self.dec4 = ConvDec(1024, 512)
        self.dec3 = ConvDec(1024, 256)
        self.dec2 = ConvDec(512, 128)
        self.dec1 = ConvDec(256, 64)

        self.conv = nn.Conv2dTranspose(128, 3, 4, stride=2, pad_mode='pad', padding=1, has_bias=True)
        self.tanh = nn.Tanh()

    def construct(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        enc4 = self.enc4(enc3)
        enc5 = self.enc5(enc4)
        enc6 = self.enc6(enc5)
        enc7 = self.enc7(enc6)

        bott = self.bott(enc7)

        dec7 = self.dec7(bott)
        dec6 = self.dec6(P.Concat(1)((dec7, enc7)))
        dec5 = self.dec5(P.Concat(1)((dec6, enc6)))
        dec4 = self.dec4(P.Concat(1)((dec5, enc5)))
        dec3 = self.dec3(P.Concat(1)((dec4, enc4)))
        dec2 = self.dec2(P.Concat(1)((dec3, enc3)))
        dec1 = self.dec1(P.Concat(1)((dec2, enc2)))
        conv = self.conv(P.Concat(1)((dec1, enc1)))

        return self.tanh(conv)


class Discriminator(nn.Cell):
    def __init__(self, auto_prefix=True):
        super().__init__(auto_prefix=auto_prefix)
        self.conv1 = ConvEnc(6, 64, normalize=False)
        self.conv2 = ConvEnc(64, 128)
        self.conv3 = ConvEnc(128, 256)
        self.conv4 = ConvEnc(256, 512, stride=1)
        self.conv5 = nn.Conv2d(in_channels=512, out_channels=1, kernel_size=4, pad_mode='pad', padding=1, has_bias=True)

    def construct(self, a, b):
        x = P.Concat(1)((a, b))
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)

        return x
