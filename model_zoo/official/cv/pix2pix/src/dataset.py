from PIL import Image
from mindspore.ops import operations as P
from mindspore.common import dtype as mstype
import mindspore.nn as nn
import glob
from mindspore import Tensor

def load_image(file):
    img = Image.open(file)
    img_b = img.crop((0,0,256,256))
    img_a = img.crop((256,0,512,256))
    return img_a, img_b

class dataset(object):
    def __init__(self, root, mode):
        if mode is not None:
            self.files = glob.glob('%s/%s/*'%(root, mode))
            self.mode = mode
        else:
            self.files = glob.glob('%s/*'%(root))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        a, b = load_image(self.files[idx])
        return a, b

class Clamp(nn.Cell):
    def __init__(self, amin, amax):
        super(Clamp, self).__init__()
        self.maximum = P.Maximum()
        self.minimum = P.Minimum()
        self.tensor_min = Tensor(amin, dtype=mstype.float32)
        self.tensor_max = Tensor(amax, dtype=mstype.float32)

    def construct(self, x):
        x1 = self.maximum(x, self.tensor_min)
        x2 = self.minimum(x1, self.tensor_max)
        return x2

class ToIMG(nn.Cell):
    def __init__(self):
        super(ToIMG, self).__init__()
        self.clamp = Clamp(0, 1)
        self.reshape = P.Reshape()
        self.cast = P.Cast()

    def construct(self, x):
        x = 0.5 * (self.cast(x, mstype.float32) + 1.0)
        x = self.clamp(x)
        x = self.reshape(x, (-1, 3, 256, 256))
        return x
