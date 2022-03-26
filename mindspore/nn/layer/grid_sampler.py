import numpy as np
import mindspore.common.dtype as mstype
from mindspore import context
from mindspore.ops import operations as P
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore.ops.primitive import constexpr
import torch
from torch.nn import functional as PT_F

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=False)
context.set_context(max_call_depth=3000)


@constexpr
def get_const_tensor(input_shape):
    return Tensor(np.zeros(input_shape), dtype=mstype.float32)


class GridSampler2D(Cell):
    """
     input shape = [N, C, H, W]
     grid_shape  = [N, H, W, 2]
     output shape = [N, C, H, W]
    """

    def __init__(self, mode='bilinear', padding_mode='zeros', align_corners=None):
        """Initialize GridSampler2D."""
        super(GridSampler2D, self).__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
        self.transpose = P.Transpose()
        self.zeros = P.Zeros()
        self.floor = P.Floor()
        self.shape = P.Shape()
        self.cast = P.Cast()
        self.rank = P.Rank()
        self.pad_value = 6
        self.pad = P.Pad(((0, self.pad_value), (0, self.pad_value)))

    def grid_sampler_unnormalize(self, coord, side, align_corners):
        if align_corners:
            return ((coord + 1) / 2) * (side - 1)
        else:
            return ((coord + 1) * side - 1) / 2

    def safe_get(self, input, grid_index):
        gather_value = P.GatherNd()(input, grid_index)
        return gather_value

    def index_processing(self, x0, x1, y0, y1, index_len):
        # cast to int for indices
        x0 = self.cast(x0, mstype.int32)
        x1 = self.cast(x1, mstype.int32)
        y0 = self.cast(y0, mstype.int32)
        y1 = self.cast(y1, mstype.int32)

        # concat to gathernd
        gridy0x0 = P.Concat(axis=-1)((y0, x0)) + self.pad_value
        gridy1x0 = P.Concat(axis=-1)((y1, x0)) + self.pad_value
        gridy0x1 = P.Concat(axis=-1)((y0, x1)) + self.pad_value
        gridy1x1 = P.Concat(axis=-1)((y1, x1)) + self.pad_value
        return gridy0x0, gridy1x0, gridy0x1, gridy1x1

    def construct(self, input, grid):
        N, C, H, W = self.shape(input)
        grid_H = self.shape(grid)[1]
        grid_W = self.shape(grid)[2]
        output_tensor = self.zeros((N, C, grid_H, grid_W), mstype.float32)

        # split x, y form grid and restore dims to (N, H, W, 1)
        x = grid[:, :, :, 0]
        y = grid[:, :, :, 1]
        x = P.ExpandDims()(x, -1)
        y = P.ExpandDims()(y, -1)

        ix = self.grid_sampler_unnormalize(x, W, self.align_corners)
        iy = self.grid_sampler_unnormalize(y, H, self.align_corners)

        # get floor x and x+1
        x0 = self.floor(ix)
        x1 = x0 + 1

        y0 = self.floor(iy)
        y1 = y0 + 1

        gridy0x0, gridy1x0, gridy0x1, gridy1x1 = self.index_processing(x0, x1, y0, y1, N * H * W)

        # Get W matrix before I matrix, as I matrix requires Channel information
        # import pdb; pdb.set_trace()
        wa = (self.cast(x1, mstype.float32) - ix) * (self.cast(y1, mstype.float32) - iy)
        wb = (self.cast(x1, mstype.float32) - ix) * (iy - self.cast(y0, mstype.float32))
        wc = (ix - self.cast(x0, mstype.float32)) * (self.cast(y1, mstype.float32) - iy)
        wd = (ix - self.cast(x0, mstype.float32)) * (iy - self.cast(y0, mstype.float32))
        wa = P.Squeeze(-1)(wa)
        wb = P.Squeeze(-1)(wb)
        wc = P.Squeeze(-1)(wc)
        wd = P.Squeeze(-1)(wd)
        # pad H or W to avoid overflow in GatherNd.        
        input_pad = P.Concat(3)((input, get_const_tensor((N, C, H, self.pad_value))))
        input_pad = P.Concat(2)((input_pad, get_const_tensor((N, C, self.pad_value, W + self.pad_value))))
        
        input_pad = P.Concat(3)((get_const_tensor((N, C, H+self.pad_value, self.pad_value)), input_pad))
        input_pad = P.Concat(2)((get_const_tensor((N, C, self.pad_value, W + 2*self.pad_value)), input_pad))
        


        # Get values of the input by provided x0,y0,x1,y1 by channel
        for n in range(N):
            gridy0x0_n = gridy0x0[n, :, :, :]
            gridy1x0_n = gridy1x0[n, :, :, :]
            gridy0x1_n = gridy0x1[n, :, :, :]
            gridy1x1_n = gridy1x1[n, :, :, :]
            wa_n = wa[n, :, :]
            wb_n = wb[n, :, :]
            wc_n = wc[n, :, :]
            wd_n = wd[n, :, :]
            for c in range(C):
                # input in H, W dim
                input = input_pad[n, c, :, :]
                Ia = self.safe_get(input, gridy0x0_n)
                Ib = self.safe_get(input, gridy1x0_n)
                Ic = self.safe_get(input, gridy0x1_n)
                Id = self.safe_get(input, gridy1x1_n)
                output = Ia * wa_n + Ib * wb_n + Ic * wc_n + Id * wd_n
                output_tensor[n, c, :, :] = output
        return output_tensor


if __name__ == "__main__":

    def trans_ms(pt_tensor):
        return Tensor(pt_tensor.detach().numpy())


    def grid_sample_ops(N, in_c, in_h, in_w, out_h, out_w):
        inp = torch.Tensor(np.random.random((N, in_c, in_h, in_w)).astype(np.float32))
        # grid的生成方式等价于用mesh_grid
        grid_list = []
        for i in range(N):
            new_h = torch.linspace(-1, 1, out_h).view(-1, 1).repeat(1, out_w)
            new_w = torch.linspace(-1, 1, out_w).repeat(out_h, 1)
            grid = torch.cat((new_h.unsqueeze(2), new_w.unsqueeze(2)), dim=2)
            grid = grid.unsqueeze(0)
            grid_list.append(grid)
        grid = torch.cat(grid_list, dim=0)

        print("===input shape===", inp.shape)
        print("===grid shape===", grid.shape)

        # pytorch
        outp = PT_F.grid_sample(inp, grid=grid, mode='bilinear', align_corners=True)
        print("===torch out", outp.shape)
        # mindspore
        res = GridSampler2D(align_corners=True)(trans_ms(inp), trans_ms(grid)).asnumpy()
        print("===ms res", res.shape)

        np.testing.assert_allclose(outp, res, rtol=1e-4, atol=0)


    def test_ops1():
        N = 4
        in_c = 128
        in_h = 14
        in_w = 32
        out_h = 14
        out_w = 32
        grid_sample_ops(N, in_c, in_h, in_w, out_h, out_w)


    def test_ops2():
        N = 4
        in_c = 96
        in_h = 28
        in_w = 64
        out_h = 28
        out_w = 64
        grid_sample_ops(N, in_c, in_h, in_w, out_h, out_w)


    def test_ops3():
        N = 4
        in_c = 64
        in_h = 55
        in_w = 128
        out_h = 55
        out_w = 128
        grid_sample_ops(N, in_c, in_h, in_w, out_h, out_w)


    def test_ops4():
        N = 4
        in_c = 32
        in_h = 109
        in_w = 256
        out_h = 109
        out_w = 256
        grid_sample_ops(N, in_c, in_h, in_w, out_h, out_w)


    def test_ops():
        N = 1
        in_c = 1
        in_h = 2
        in_w = 2
        out_h = 2
        out_w = 2
        grid_sample_ops(N, in_c, in_h, in_w, out_h, out_w)


    import time

    start_time = time.time()
    test_ops()
    end_time = time.time()
    print("test_ops cast", end_time - start_time)

    start_time = time.time()
    test_ops1()
    end_time = time.time()
    print("test_ops cast", end_time - start_time)

    start_time = time.time()
    test_ops2()
    end_time = time.time()
    print("test_ops cast", end_time - start_time)

    start_time = time.time()
    test_ops3()
    end_time = time.time()
    print("test_ops cast", end_time - start_time)

    start_time = time.time()
    test_ops4()
    end_time = time.time()
    print("test_ops cast", end_time - start_time)
