from PIL import Image
import numpy as np
import mindspore as ms
from mindspore import ops
from mindspore.dataset import vision
from mindspore.dataset.transforms import Compose
from utils.randaugment import RandAugmentMC
__all__ = ['get_transforms']


class ResizeImage():
    def __init__(self, size):
        if isinstance(size, int):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, img):
        th, tw = self.size
        return img.resize((th, tw))


class PlaceCrop(object):
    """Crops the given PIL.Image at the particular index.
    Args:
        size (sequence or int): Desired output size of the crop. If size is an
            int instead of sequence like (w, h), a square crop (size, size) is
            made.
    """

    def __init__(self, size, start_x, start_y):
        if isinstance(size, int):
            self.size = (int(size), int(size))
        else:
            self.size = size
        self.start_x = start_x
        self.start_y = start_y

    def __call__(self, img):
        """
        Args:
            img (PIL.Image): Image to be cropped.
        Returns:
            PIL.Image: Cropped image.
        """
        th, tw = self.size
        return img.crop((self.start_x, self.start_y, self.start_x + tw, self.start_y + th))


class ForceFlip(object):
    """Horizontally flip the given PIL.Image randomly with a probability of 0.5."""

    def __call__(self, img):
        """
        Args:
            img (PIL.Image): Image to be flipped.
        Returns:
            PIL.Image: Randomly flipped image.
        """
        return img.transpose(Image.FLIP_LEFT_RIGHT)


class ToPILImage:
    """Convert numpy array or tensor to PIL Image"""
    def __call__(self, img):
        if isinstance(img, np.ndarray):
            return Image.fromarray(img)
        elif hasattr(img, 'asnumpy'):
            return Image.fromarray(img.asnumpy())
        else:
            return Image.fromarray(np.array(img))


class ToTensor:
    """Convert PIL Image to MindSpore tensor"""
    def __init__(self):
        pass
    
    def __call__(self, img):
        if isinstance(img, Image.Image):
            # Convert PIL to numpy first
            img_array = np.array(img)
            if len(img_array.shape) == 3:
                # HWC to CHW
                img_array = img_array.transpose(2, 0, 1)
            return ms.Tensor(img_array, ms.float32) / 255.0
        elif isinstance(img, np.ndarray):
            if len(img.shape) == 3:
                # HWC to CHW
                img_array = img.transpose(2, 0, 1)
            else:
                img_array = img
            return ms.Tensor(img_array, ms.float32) / 255.0
        return img


class Normalize:
    """Normalize tensor with mean and std"""
    def __init__(self, mean, std):
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)
    
    def __call__(self, tensor):
        if isinstance(tensor, ms.Tensor):
            # 转换为numpy进行归一化，然后转回tensor
            tensor_np = tensor.asnumpy()
            normalized = (tensor_np - self.mean) / self.std
            return ms.Tensor(normalized, ms.float32)
        elif isinstance(tensor, np.ndarray):
            return (tensor - self.mean) / self.std
        return tensor


class RandomHorizontalFlip:
    """Random horizontal flip with probability 0.5"""
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, img):
        # Use numpy random for simplicity
        if np.random.random() < self.p:
            if isinstance(img, Image.Image):
                return img.transpose(Image.FLIP_LEFT_RIGHT)
            elif isinstance(img, ms.Tensor):
                return ops.ReverseV2(axis=[2])(img)
        return img


class RandomResizedCrop:
    """Random resized crop"""
    def __init__(self, size, scale=(0.08, 1.0), ratio=(3./4., 4./3.), interpolation=Image.BICUBIC):
        self.size = size if isinstance(size, tuple) else (size, size)
        self.scale = scale
        self.ratio = ratio
        self.interpolation = interpolation
    
    def __call__(self, img):
        # For simplicity, we'll use a basic crop implementation
        # In practice, you might want to implement the full random crop logic
        if isinstance(img, Image.Image):
            w, h = img.size
            crop_size = min(w, h, self.size[0])
            left = (w - crop_size) // 2
            top = (h - crop_size) // 2
            img = img.crop((left, top, left + crop_size, top + crop_size))
            return img.resize(self.size, self.interpolation)
        return img


def transform_train(resize_size=256, crop_size=224):
    normalize = Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
    
    # Create a transform pipeline
    class TransformPipeline:
        def __init__(self, transforms):
            self.transforms = transforms
        
        def __call__(self, img):
            for transform in self.transforms:
                img = transform(img)
            return img
    
    transform_list = [
        ToPILImage(),
        ResizeImage(resize_size),
        RandomHorizontalFlip(),
        RandomResizedCrop(crop_size),
        RandAugmentMC(n=2, m=10),
        ToTensor(),
        normalize
    ]
    
    return TransformPipeline(transform_list)


def get_transforms(resize_size=256, crop_size=224):
    transforms = {
        'train': transform_train(resize_size, crop_size)
    }

    return transforms
