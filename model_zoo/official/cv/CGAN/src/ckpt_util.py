import os
from mindspore.train.serialization import save_checkpoint, load_checkpoint, load_param_into_net


def save_ckpt(args, G, D, epoch):
    # should remove old ckpt
    if epoch - 1 >= 0:
        os.remove(os.path.join(args.ckpt_dir, f"G_{epoch-1}.ckpt"))
        os.remove(os.path.join(args.ckpt_dir, f"D_{epoch-1}.ckpt"))
    save_checkpoint(G, os.path.join(args.ckpt_dir, f"G_{epoch}.ckpt"))
    save_checkpoint(D, os.path.join(args.ckpt_dir, f"D_{epoch}.ckpt"))


def load_ckpt(args, G, D, epoch):
    if args.ckpt_dir is not None:
        param_G = load_checkpoint(os.path.join(
            args.ckpt_dir, f"G_{epoch}.ckpt"))
        load_param_into_net(G, param_G)
    if args.ckpt_dir is not None and D is not None:
        param_D = load_checkpoint(os.path.join(
            args.ckpt_dir, f"G_{epoch}.ckpt"))
        load_param_into_net(D, param_D)
