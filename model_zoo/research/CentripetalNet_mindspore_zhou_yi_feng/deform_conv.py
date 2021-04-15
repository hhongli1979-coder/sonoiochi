import mindspore.nn as nn
import mindspore.ops as P
from mindspore.common.tensor import Tensor
import numpy as np
import mindspore.common.dtype as mstype
from mindspore.ops import functional as F

class DeformConv2d(nn.Cell):
    def __init__(self, inc, outc, kernel_size=3, stride=1, padding=1, bias=False):
        super(DeformConv2d, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.Pad(paddings =((0,0),(0,0),(padding,padding),(padding,padding)))
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, pad_mode='pad', has_bias=bias)
        self.transpose=P.Transpose()
        self.floor=P.Floor()
        self.concat=P.Concat(axis =-1)
        self.concat_0=P.Concat(axis=0)
        self.concat_1=P.Concat(axis=1)
        self.expand_dims = P.ExpandDims()
        p_n_x, p_n_y = np.meshgrid(
            np.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1),
            np.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1))
        self.p_n_x = Tensor(p_n_x,mstype.float32)
        self.p_n_y = Tensor(p_n_y,mstype.float32)
        self.flatten=P.Flatten()
        self.reshape = P.Reshape()
        self.tile = P.Tile()
        self.expand_dims = P.ExpandDims()
        self.gather_v2=P.GatherV2()

    def construct(self, x, offset):
        ks = self.kernel_size
        N = offset.shape[1] // 2

        if self.padding:
            x = self.zero_padding(x)

        # (b, 2N, h, w)
        p = self._get_p(offset, None)

        # (b, h, w, 2N)
        p = self.transpose(p, (0, 2, 3, 1))
        q_lt = self.floor(p)
        q_rb = q_lt + 1

        q_lt = self.concat((P.clip_by_value(q_lt[..., :N], 0, x.shape[2]-1), P.clip_by_value(q_lt[..., N:], 0, x.shape[3]-1)))
        q_rb = self.concat((P.clip_by_value(q_rb[..., :N], 0, x.shape[2]-1), P.clip_by_value(q_rb[..., N:], 0, x.shape[3]-1)))
        q_lb = self.concat((q_lt[..., :N], q_rb[..., N:]))
        q_rt = self.concat((q_rb[..., :N], q_lt[..., N:]))

        # clip p
        p = self.concat((P.clip_by_value(p[..., :N], 0, x.shape[2]-1), P.clip_by_value(p[..., N:], 0, x.shape[3]-1)))

        # bilinear kernel (b, h, w, N)
        g_lt = (1 + (q_lt[..., :N] - p[..., :N])) * (1 + (q_lt[..., N:] - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N] - p[..., :N])) * (1 - (q_rb[..., N:] - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N] - p[..., :N])) * (1 - (q_lb[..., N:] - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N] - p[..., :N])) * (1 + (q_rt[..., N:] - p[..., N:]))

        # (b, c, h, w, N)
        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        # (b, c, h, w, N)
        x_offset = self.expand_dims(g_lt,1) * x_q_lt + self.expand_dims(g_rb,1) * x_q_rb + self.expand_dims(g_lb,1) * x_q_lb + self.expand_dims(g_rt,1) * x_q_rt

        x_offset = self._reshape_x_offset(x_offset, ks)
        out = self.conv(x_offset)

        return out

    def _get_p_n(self, N, dtype):
        # (2N, 1)
        p_n = self.concat_0((self.flatten(self.p_n_x), self.flatten(self.p_n_y)))
        p_n = self.reshape(p_n,(1, 2*N, 1, 1))

        return p_n

    def _get_p_0(self, h, w, N, dtype):
        p_0_x, p_0_y = np.meshgrid(
            np.arange(1, h*self.stride+1, self.stride),
            np.arange(1, w*self.stride+1, self.stride))
        p_0_x = Tensor(p_0_x,mstype.float32)
        p_0_y = Tensor(p_0_y,mstype.float32)
        p_0_x = self.flatten(p_0_x)
        p_0_x=self.reshape(p_0_x,(1, 1, h, w))
        p_0_x=self.tile(p_0_x,(1, N, 1, 1))
        p_0_y = self.flatten(p_0_y)
        p_0_y=self.reshape(p_0_y,(1, 1, h, w))
        p_0_y=self.tile(p_0_y,(1, N, 1, 1))
        p_0 = self.concat_1((p_0_x, p_0_y))

        return p_0

    def _get_p(self, offset, dtype):
        N, h, w = offset.shape[1]//2, offset.shape[2], offset.shape[3]

        # (1, 2N, 1, 1)
        p_n = self._get_p_n(N, dtype)
        # (1, 2N, h, w)
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.shape
        padded_w = x.shape[3]
        c = x.shape[1]
        # (b, c, h*w)
        x = self.reshape(x,(b, c, -1))

        # (b, h, w, N)
        index = q[..., :N]*padded_w + q[..., N:]  # offset_x*w + offset_y
        # (b, c, h*w*N)
        index = self.expand_dims(index,1)
        index = P.BroadcastTo((index.shape[0], c, index.shape[2], index.shape[3], index.shape[4]))(index)
        index = self.reshape(index,(b, c, -1))
        index = Tensor(index.asnumpy(),mstype.int32)
#        print(f'=========x.shape:{x.shape}==========')
#        print(f'=========index.shape:{index.shape}==========')
#        x_offset = self.gather_v2(x,index,-1)
#        out[i][j][k] = input[index[i][j][k]][j][k]  # if dim == 0
#        out[i][j][k] = input[i][index[i][j][k]][k]  # if dim == 1
#        out[i][j][k] = input[i][j][index[i][j][k]]  # if dim == 2
        x_offset=np.zeros(index.shape)
        x=x.asnumpy()
        index=index.asnumpy()
        for i in range(index.shape[0]):
            for j in range(index.shape[1]):
                for k in range(index.shape[2]):
                    x_offset[i][j][k] = x[i][j][index[i][j][k]]
        x_offset=Tensor(x_offset,mstype.float32)
#        print(f'=========x_offset.shape:{x_offset.shape}==========')
        x_offset = self.reshape(x_offset,(b, c, h, w, N))

        return x_offset

    def _reshape_x_offset(self,x_offset, ks):
        b, c, h, w, N = x_offset.shape
        x_offset = self.concat(tuple([self.reshape(x_offset[..., s:s+ks],(b, c, h, w*ks)) for s in range(0, N, ks)]))
        x_offset = self.reshape(x_offset,(b, c, h*ks, w*ks))

        return x_offset

if __name__=='__main__':
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    import numpy as np
    model = DeformConv2d(3,10)
    from mindspore.common.tensor import Tensor
    import mindspore.common.dtype as mstype
    img = Tensor(np.random.rand(4,3,200, 200),mstype.float32)
    p_conv = nn.Conv2d(3, 2*3*3, kernel_size=3, padding=1, stride=1,pad_mode='pad',has_bias=True)
    offset = p_conv(img)
    out = model(img,offset)
    print(out.shape)
    print('finished')
