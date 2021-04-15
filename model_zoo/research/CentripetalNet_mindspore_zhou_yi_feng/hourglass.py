import mindspore.nn as nn
import mindspore.ops as P


class convolution(nn.Cell):
    def __init__(self, k, inp_dim, out_dim, stride=1, with_bn=True):
        super(convolution, self).__init__()

        pad = (k - 1) // 2  # What is K? kernel??
        print(pad)
        self.conv = nn.Conv2d(inp_dim, out_dim, k, padding=pad, stride=stride,pad_mode='pad', has_bias=not with_bn)
        self.bn = nn.BatchNorm2d(out_dim) if with_bn else nn.SequentialCell()
        self.relu = nn.ReLU()

    def construct(self, x):
        conv = self.conv(x)
        bn = self.bn(conv)
        relu = self.relu(bn)
        return relu

class residual(nn.Cell):
    def __init__(self, k, inp_dim, out_dim, stride=1, with_bn=True):
        super(residual, self).__init__()

        self.conv1 = nn.Conv2d(inp_dim, out_dim, 3, padding=1, stride=stride,pad_mode='pad', has_bias=False)
        self.bn1 = nn.BatchNorm2d(out_dim)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv2d(out_dim, out_dim, 3, padding=1,pad_mode='pad', has_bias=False)
        self.bn2 = nn.BatchNorm2d(out_dim)

        self.skip = nn.SequentialCell(
            nn.Conv2d(inp_dim, out_dim, 1, stride=stride,pad_mode='pad', has_bias=False),
            nn.BatchNorm2d(out_dim)
        ) if stride != 1 or inp_dim != out_dim else nn.SequentialCell()
        self.relu = nn.ReLU()

    def construct(self, x):
        conv1 = self.conv1(x)
        bn1 = self.bn1(conv1)
        relu1 = self.relu1(bn1)

        conv2 = self.conv2(relu1)
        bn2 = self.bn2(conv2)

        skip = self.skip(x)
        return self.relu(bn2 + skip)

class MergeUp(nn.Cell):
    def construct(self, up1, up2):
        return up1 + up2

def make_merge_layer(dim):
    return MergeUp()

def make_layer(k, inp_dim, out_dim, modules, layer=convolution, **kwargs):  # layer is choosed from conv/fc/res
    layers = [layer(k, inp_dim, out_dim, **kwargs)]
    for _ in range(1, modules):
        layers.append(layer(k, out_dim, out_dim, **kwargs))
    return nn.SequentialCell(*layers)


def make_layer_revr(k, inp_dim, out_dim, modules, layer=convolution, **kwargs):
    layers = []
    for _ in range(modules - 1):
        layers.append(layer(k, inp_dim, inp_dim, **kwargs))
    layers.append(layer(k, inp_dim, out_dim, **kwargs))
    return nn.SequentialCell(*layers)

#def make_pool_layer(dim):
#    return nn.MaxPool2d(kernel_size=2, stride=2)

def make_pool_layer(dim):
    return nn.SequentialCell()

def make_kp_layer(cnv_dim, curr_dim, out_dim):
    return nn.SequentialCell(
        convolution(3, cnv_dim, curr_dim, with_bn=False),
        nn.Conv2d(curr_dim, out_dim, 1,pad_mode='pad',has_bias=True)
    )

def make_hg_layer(kernel, dim0, dim1, mod, layer=convolution, **kwargs):
    layers  = [layer(kernel, dim0, dim1, stride=2)]
    layers += [layer(kernel, dim1, dim1) for _ in range(mod - 1)]
    return nn.SequentialCell(*layers)

def make_inter_layer(dim):
    return residual(3, dim, dim)

def make_cnv_layer(inp_dim, out_dim):
    return convolution(3, inp_dim, out_dim)



class kp_module(nn.Cell):
    def __init__(
        self, n, dims, modules, layer=residual, trans_conv=False,
        make_up_layer=make_layer, make_low_layer=make_layer,#what does up and low mean?
        make_hg_layer=make_layer, make_hg_layer_revr=make_layer_revr,
        make_pool_layer=make_pool_layer,
        make_merge_layer=make_merge_layer, **kwargs
    ):
        super(kp_module, self).__init__()

        self.n   = n

        curr_mod = modules[0]
        next_mod = modules[1]

        curr_dim = dims[0]
        next_dim = dims[1]

        self.up1  = make_up_layer(#make_layer
            3, curr_dim, curr_dim, curr_mod,
            layer=layer, **kwargs
        )
        self.max1 = make_pool_layer(curr_dim)
        self.low1 = make_hg_layer(
            3, curr_dim, next_dim, curr_mod,
            layer=layer, **kwargs
        )
        #a recurse defination, interesting.
        self.low2 = kp_module(
            n - 1, dims[1:], modules[1:], layer=layer,
            make_up_layer=make_up_layer,
            make_low_layer=make_low_layer,
            make_hg_layer=make_hg_layer,
            make_hg_layer_revr=make_hg_layer_revr,
            make_pool_layer=make_pool_layer,
            make_merge_layer=make_merge_layer,
            **kwargs
        ) if self.n > 1 else \
        make_low_layer(
            3, next_dim, next_dim, next_mod,
            layer=layer, **kwargs
        )
        self.low3 = make_hg_layer_revr(
            3, next_dim, curr_dim, curr_mod,
            layer=layer, **kwargs
        )
        self.trans_conv = trans_conv
        if self.trans_conv:
            self.up2  = nn.Conv2dTranspose(curr_dim, curr_dim, kernel_size=4, stride=2, padding=1,pad_mode='pad',has_bias=True)

        self.merge = make_merge_layer(curr_dim)

    def construct(self, x):
        up1  = self.up1(x)
        max1 = self.max1(x)
        low1 = self.low1(max1)
        low2 = self.low2(low1)
        low3 = self.low3(low2)
        if self.trans_conv:
            up2  = self.up2(low3)
        else:
            up2 = P.ResizeBilinear((low3.shape[2]*2,low3.shape[3]*2))(low3)
        return self.merge(up1, up2)

"""
n       = 5
dims    = [256, 256, 384, 384, 384, 512]
modules = [2, 2, 2, 2, 2, 4]
out_dim = 80
"""

class Hourglass(nn.Cell):
    def __init__(
        self, n, nstack, dims, modules, out_dim, pre=None, cnv_dim=256,trans_conv=False,
        make_cnv_layer = make_cnv_layer,
        make_up_layer=make_layer, make_low_layer=make_layer,
        make_hg_layer=make_hg_layer, make_hg_layer_revr=make_layer_revr,
        make_pool_layer=make_pool_layer,
        make_merge_layer=make_merge_layer, make_inter_layer=make_inter_layer,
        kp_layer=residual
    ):
        super(Hourglass, self).__init__()

        self.nstack    = nstack

        curr_dim = dims[0]

        self.pre = nn.SequentialCell(
            convolution(7, 3, 128, stride=2),
            residual(3, 128, 256, stride=2)
        ) if pre is None else pre

        self.hg_modules  = nn.CellList([
            kp_module(
                n, dims, modules, trans_conv=trans_conv, layer=kp_layer,
                make_up_layer=make_up_layer,
                make_low_layer=make_low_layer,
                make_hg_layer=make_hg_layer,
                make_hg_layer_revr=make_hg_layer_revr,
                make_pool_layer=make_pool_layer,
                make_merge_layer=make_merge_layer
            ) for _ in range(nstack)#nstack is 2 in the Corner paper
        ])

        self.inters = nn.CellList([
            make_inter_layer(curr_dim) for _ in range(nstack - 1)
        ])

        self.inters_ = nn.CellList([
            nn.SequentialCell(
                nn.Conv2d(curr_dim, curr_dim, 1,pad_mode='pad', has_bias=False),
                nn.BatchNorm2d(curr_dim)
            ) for _ in range(nstack - 1)
        ])

        self.cnvs = nn.CellList([
            make_cnv_layer(curr_dim, cnv_dim) for _ in range(nstack)
        ])

        self.cnvs_   = nn.CellList([
            nn.SequentialCell(
                nn.Conv2d(cnv_dim, curr_dim, 1,pad_mode='pad', has_bias=False),
                nn.BatchNorm2d(curr_dim)
            ) for _ in range(nstack - 1)
        ])

        self.relu = nn.ReLU()

    def construct(self, x):
        inter = self.pre(x)
        layers = zip(
            self.hg_modules, self.cnvs,
        )
        outs = []
        
        for ind, layer in enumerate(layers):
            hg_, cnv_          = layer[0:2]

            hg  = hg_(inter)
            cnv = cnv_(hg)
            outs.append(cnv)
            
            if ind < self.nstack - 1:
                inter = self.inters_[ind](inter) + self.cnvs_[ind](cnv)
                inter = self.relu(inter)
                inter = self.inters[ind](inter)
        
        return outs


if __name__=='__main__':
    from mindspore import context
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    n       = 5
    dims    = [256, 256, 384, 384, 384, 512]
    modules = [2, 2, 2, 2, 2, 4]
    out_dim = 80
    
    import numpy as np
    
    model = Hourglass(n=n, nstack=2,dims=dims, modules=modules, out_dim=out_dim )
    from mindspore.common.tensor import Tensor
    import mindspore.common.dtype as mstype
    img = Tensor(np.random.rand(4,3,511, 511),mstype.float32)
    out = model(img)
    print(f'out[0].shape:{out[0].shape}')
    print(f'out[0].shape:{out[1].shape}')
    print('finished')
    
#    import pdb
#    pdb.set_trace()

