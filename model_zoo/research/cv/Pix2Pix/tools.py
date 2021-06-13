"""
    Tools for Pix2Pix model.
"""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from mindspore import Tensor
from config import get_args
import cv2 as cv

args = get_args()

def custom_blur_demo(image):   # 锐化
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    dst = cv.filter2D(image, -1, kernel=kernel)
    # cv.imshow("custom_blur_demo", dst)
    return dst

def save_losses(G_losses, D_losses, idx):
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(G_losses, label="G")
    plt.plot(D_losses, label="D")
    plt.xlabel("iterations")
    plt.ylabel("Losses")
    plt.legend()
    plt.savefig(args.loss_show_dir+"/{}.png".format(idx))


def save_image(img, img_path):
    """Save a numpy image to the disk

    Parameters:
        img (numpy array / Tensor): image to save.
        image_path (str): the path of the image.
    """
    if isinstance(img, Tensor):
        img = decode_image(img)
    elif not isinstance(img, np.ndarray):
        raise ValueError("img should be Tensor or numpy array, but get {}".format(type(img)))
    # print(img)
    # print(img.dtype)
    # plt.imshow(img)

    # img_ruihua = custom_blur_demo(img)
    img_pil = Image.fromarray(img)
    # print(img_pil.size)
    img_pil.save(img_path+".jpg")

def decode_image(img):
    """Decode a [1, C, H, W] Tensor to image numpy array."""
    mean = 0.5 * 255
    std = 0.5 * 255

    return (img.asnumpy()[0] * std + mean).astype(np.uint8).transpose((1, 2, 0))   # ——>（256，256，3）


def get_lr_new():
    """
    Learning rate generator.
    For 'linear', we keep the same learning rate for the first <opt.n_epochs> epochs
    and linearly decay the rate to zero over the next <opt.n_epochs_decay> epochs.
    """
    # if args.lr_policy == 'linear':
    lrs = [0.0002] * 400 * 100
    lr_epoch = 0
    for epoch in range(100):
        lr_epoch = 0.0002 * (100 - epoch) / 100
        lrs += [lr_epoch] * 400
    lrs += [lr_epoch] * 400 * (200 - 100 - 100)
    return Tensor(np.array(lrs).astype(np.float32))
    # return args.lr    # 如果 args.lr_policy != 'linear'

def get_lr(global_step, warmup_epochs, total_epochs, steps_per_epoch):
    """
    generate learning rate array

    Args:
       global_step(int): total steps of the training
       lr_init(float): init learning rate
       lr_end(float): end learning rate
       lr_max(float): max learning rate
       warmup_epochs(float): number of warmup epochs
       total_epochs(int): total epoch of training
       steps_per_epoch(int): steps of one epoch
       lr_adjust_epoch(int): lr adjust in lr_adjust_epoch, after that, the lr is lr_end

    Returns:
       np.array, learning rate array
    """
    lr_each_step = []
    total_steps = steps_per_epoch * total_epochs     # 400 * 200
    warmup_steps = steps_per_epoch * warmup_epochs   # 400 * 100
    # adjust_steps = lr_adjust_epoch * steps_per_epoch
    for i in range(total_steps):
        if i < warmup_steps:
            lr = 0.0004
        else:
            dangqian_epoch = int(i/steps_per_epoch)
            lr_1 = 1.0 - max(0, dangqian_epoch + 1 - 100) / float(100 + 1)
            lr = 0.0004 * lr_1

        lr_each_step.append(lr)

    # print(lr_each_step)

    # current_step = global_step-1
    # lr_each_step = np.array(lr_each_step).astype(np.float32)
    # learning_rate = lr_each_step[current_step:]

    return np.asarray(lr_each_step, np.float32)
