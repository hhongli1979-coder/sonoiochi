"""Evaluate mIou and Pixacc"""
import os
import time
import argparse
import yaml
import numpy as np
from PIL import Image
import mindspore.ops as ops
import mindspore.dataset.vision.py_transforms as transforms
from models import ICNet
from utils import SegmentationMetric
from utils import SetupLogger
from mindspore import Tensor
from mindspore import load_param_into_net
from mindspore import load_checkpoint


parser = argparse.ArgumentParser(description="ICNet Evaluation")
parser.add_argument("--ckpt_path", type=str, default="/root/bigpingping/ckpt/ICNet-160_93.ckpt",
                    help="ckpt_path, default67.7")

args_opt = parser.parse_args()

class Evaluator:
    """evaluate"""
    def __init__(self, config):
        self.cfg = config
        # self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # get valid dataset images and targets
        self.image_paths, self.mask_paths = _get_city_pairs(config["train"]["cityscapes_root"], "val")

        # create network
        self.model = ICNet(nclass=19, backbone='resnet50', istraining=False)

        # load ckpt
        ckpt_file_name = args_opt.ckpt_path
        param_dict = load_checkpoint(ckpt_file_name)
        load_param_into_net(self.model, param_dict)

        # evaluation metrics
        self.metric = SegmentationMetric(19)

    def eval(self):
        """evaluate"""
        self.metric.reset()
        # self.model.eval()
        model = self.model
        # model = model.eval()
        model = model.set_train(False)

        logger.info("Start validation, Total sample: {:d}".format(len(self.image_paths)))
        list_time = []


        for i in range(len(self.image_paths)):
            image = Image.open(self.image_paths[i]).convert('RGB')  # image shape: (W,H,3)
            mask = Image.open(self.mask_paths[i])  # mask shape: (W,H)

            image = self._img_transform(image)  # image shape: (3,H,W) [0,1]
            mask = self._mask_transform(mask)  # mask shape: (H,w)

            image = Tensor(image)

            # print("image", image.shape)
            expand_dims = ops.ExpandDims()
            image = expand_dims(image, 0)

            start_time = time.time()
            outputs = model(image, image)
            end_time = time.time()
            step_time = end_time - start_time

            expand_dims = ops.ExpandDims()
            mask = expand_dims(mask, 0)
            self.metric.update(outputs[0], mask)
            list_time.append(step_time)

        pixAcc, mIoU = self.metric.get()

        average_time = sum(list_time) / len(list_time)
        # self.current_mIoU = average_mIoU
        print("avgmiou", mIoU)
        print("avg_pixacc", pixAcc)
        print("avgtime", average_time)

    def _img_transform(self, image):
        """img_transform"""
        to_tensor = transforms.ToTensor()
        normalize = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
        image = to_tensor(image)
        image = normalize(image)
        return image

    def _mask_transform(self, mask):
        mask = self._class_to_index(np.array(mask).astype('int32'))
        return Tensor(np.array(mask).astype('int32'))  # torch.LongTensor

    def _class_to_index(self, mask):
        """assert the value"""
        values = np.unique(mask)
        self._key = np.array([-1, -1, -1, -1, -1, -1,
                              -1, -1, 0, 1, -1, -1,
                              2, 3, 4, -1, -1, -1,
                              5, -1, 6, 7, 8, 9,
                              10, 11, 12, 13, 14, 15,
                              -1, -1, 16, 17, 18])
        self._mapping = np.array(range(-1, len(self._key) - 1)).astype('int32')
        for value in values:
            assert value in self._mapping
        # 获取mask中各像素值对应于_mapping的索引
        index = np.digitize(mask.ravel(), self._mapping, right=True)
        # 依据上述索引index，根据_key，得到对应的mask图
        return self._key[index].reshape(mask.shape)


def _get_city_pairs(folder, split='train'):
    """get dataset img_mask_path_pairs"""
    def get_path_pairs(img_folder, mask_folder):
        img_paths = []
        mask_paths = []
        for root, _, files in os.walk(img_folder):
            for filename in files:
                if filename.endswith('.png'):
                    imgpath = os.path.join(root, filename)
                    foldername = os.path.basename(os.path.dirname(imgpath))
                    maskname = filename.replace('leftImg8bit', 'gtFine_labelIds')
                    maskpath = os.path.join(mask_folder, foldername, maskname)
                    if os.path.isfile(imgpath) and os.path.isfile(maskpath):
                        img_paths.append(imgpath)
                        mask_paths.append(maskpath)
                    else:
                        print('cannot find the mask or image:', imgpath, maskpath)
        print('Found {} images in the folder {}'.format(len(img_paths), img_folder))
        return img_paths, mask_paths

    if split in ('train', 'val', 'test'):
        # "./Cityscapes/leftImg8bit/train" or "./Cityscapes/leftImg8bit/val"
        img_folder = os.path.join(folder, 'leftImg8bit/' + split)
        # "./Cityscapes/gtFine/train" or "./Cityscapes/gtFine/val"
        mask_folder = os.path.join(folder, 'gtFine/' + split)
        # img_paths与mask_paths的顺序是一一对应的
        img_paths, mask_paths = get_path_pairs(img_folder, mask_folder)
        return img_paths, mask_paths


if __name__ == '__main__':
    # Set config file
    config_path = "./configs/icnet.yaml"
    with open(config_path, "r") as yaml_file:
        cfg = yaml.load(yaml_file.read())
        # print(cfg)
        # print(cfg["model"]["backbone"])
        print(cfg["train"]["specific_gpu_num"])

    # Use specific GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["train"]["specific_gpu_num"])
    num_gpus = len(cfg["train"]["specific_gpu_num"].split(','))
    # print("torch.cuda.is_available(): {}".format(torch.cuda.is_available()))
    # print("torch.cuda.device_count(): {}".format(torch.cuda.device_count()))
    # print("torch.cuda.current_device(): {}".format(torch.cuda.current_device()))

    # outdir = os.path.join(cfg["train"]["ckpt_dir"], "evaluate_output")
    # if not os.path.exists(outdir):
    #     os.makedirs(outdir)

    logger = SetupLogger(name="semantic_segmentation",
                         save_dir=cfg["train"]["ckpt_dir"],
                         distributed_rank=0,
                         filename='{}_{}_evaluate_log.txt'.format(cfg["model"]["name"], cfg["model"]["backbone"]))

    evaluator = Evaluator(cfg)
    evaluator.eval()
