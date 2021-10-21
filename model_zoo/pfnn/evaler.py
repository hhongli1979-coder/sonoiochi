import argparse
import time
import numpy as np
from mindspore import context, Tensor
from mindspore import dtype as mstype
from mindspore import save_checkpoint, load_param_into_net, load_checkpoint
from src import *
from Data import *


def ArgParser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=int, default=1,
                        help="the type of the problem")
    parser.add_argument("--bound", type=float, default=[-1.0, 1.0, -1.0, 1.0],
                        help="lower and upper bound of the domain")
    parser.add_argument("--teset_nx", type=int, default=[101, 101],
                        help="size of the test set")
    parser.add_argument("--use_cuda", type=bool, default=True,
                        help="device")
    parser.add_argument("--g_path", type=str, default="./optimal_state/optimal_state_g_pfnn.ckpt",
                        help="the path that will put checkpoint of netg")
    parser.add_argument("--f_path", type=str, default="./optimal_state/optimal_state_f_pfnn.ckpt",
                        help="the path that will put checkpoint of netf")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = ArgParser()
    if args.use_cuda:
        context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    else:
        context.set_context(mode=context.PYNATIVE_MODE, devide_target="CPU")

    bound = np.array(args.bound).reshape(2, 2)
    TeSet = TestSet(bound, args.teset_nx, args.problem)
    lenfac = LenFac(Tensor(args.bound, mstype.float32).reshape(2, 2), 1)

    netg = NetG()
    netf = NetF()
    netloss = Loss(netf)
    load_param_into_net(netg, load_checkpoint(args.g_path), strict_load=True)
    load_param_into_net(netf, load_checkpoint(args.f_path), strict_load=True)
    error = eval(netg, netf, lenfac, TeSet)
    print(f"The Test Error: {error}")
