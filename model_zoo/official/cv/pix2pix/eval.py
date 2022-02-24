import os, sys, glob
import argparse
import numpy as np
from PIL import Image
from mindspore.ops import operations as P
import mindspore.dataset as de
from mindspore.dataset.transforms.py_transforms import Compose
import mindspore.dataset.vision.py_transforms as T

from mindspore import context
from mindspore import Tensor
from mindspore.train.serialization import save_checkpoint, load_checkpoint, load_param_into_net

from src.pix2pix import Generator
from src.dataset import dataset, ToIMG

def DataLoader(data, batchsize, shuffle, transform):
    de_dataset = de.GeneratorDataset(data, ["a","b"], shuffle=False)
    de_dataset = de_dataset.map(input_columns="a", operations=transform)
    de_dataset = de_dataset.map(input_columns="b", operations=transform)
    if shuffle:
        de_dataset = de_dataset.shuffle(buffer_size=10000)
    de_dataset = de_dataset.batch(batchsize, drop_remainder=True)
    return de_dataset


if __name__ == "__main__":
    print("eval")
    parser = argparse.ArgumentParser(description='pix2pix_eval')
    parser.add_argument('--checkpoint_path', type=str, default='generator.ckpt', help='the path of generator model.')
    parser.add_argument('--dataset_path', type=str, default='cityscapes', help='cityscapes dataset path.')
    parser.add_argument('--output_path', type=str, default='.', help='output path for the generated images.')
    args_opt = parser.parse_args()

    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")

    os.makedirs(args_opt.output_path, exist_ok=True)

    transform = Compose([
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5),
                    (0.5, 0.5, 0.5)),
    ])


    val_loader = DataLoader(dataset(args_opt.dataset_path, "paired_val"), 1, shuffle=False, transform=transform)
    toimg = ToIMG()
    netG = Generator()

    gen_param_dict = load_checkpoint(args_opt.checkpoint_path)
    load_param_into_net(netG, gen_param_dict)

    list = (glob.glob('{}/{}/*'.format(args_opt.dataset_path, "paired_val")))

    for i, (a, b) in enumerate(val_loader.create_tuple_iterator()):
        path, name = os.path.split(list[i])

        a_imgs = toimg(a)
        a_data = a_imgs.asnumpy().squeeze()*255
        a_out = np.zeros([256,256,3])
        for j in range(3):
            a_out[:,:,j] = a_data[j,:,:]
        a_out = Image.fromarray(a_out.astype(np.uint8), mode='RGB')

        gen_imgs = netG(a)
        gen_imgs = toimg(gen_imgs)
        gen_data = gen_imgs.asnumpy().squeeze()*255
        gen_out = np.zeros([256,256,3])
        for j in range(3):
            gen_out[:,:,j] = gen_data[j,:,:]
        gen_out = Image.fromarray(gen_out.astype(np.uint8), mode='RGB')

        b_imgs = toimg(b)
        b_data = b_imgs.asnumpy().squeeze()*255
        b_out = np.zeros([256,256,3])
        for j in range(3):
            b_out[:,:,j] = b_data[j,:,:]
        b_out = Image.fromarray(b_out.astype(np.uint8), mode='RGB')

        target = Image.new('RGB', (768,256))
        target.paste(a_out, (0, 0, 256, 256))
        target.paste(b_out, (256, 0, 512, 256))
        target.paste(gen_out, (512, 0, 768, 256))

        print("{}/500: {}".format(i+1, name))
        target.save('{}/{}_A-B-fakeB.png'.format(args_opt.output_path, name))
        gen_out.save('{}/{}'.format(args_opt.output_path, name))
