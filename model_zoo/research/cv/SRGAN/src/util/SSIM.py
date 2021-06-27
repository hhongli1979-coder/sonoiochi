import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np




def fspecial_gauss(size: int, sigma):
    """ Implementation of Gaussian filter(MATLAB) in Python
    Args:
        size (int): Wave filter size.
        sigma (float): Standard deviation of filter.
    Returns:
        Picture after using filter.
    """
    x, y = np.mgrid[-size // 2 + 1:size // 2 + 1, -size // 2 + 1:size // 2 + 1]
    gauss = np.exp(-((x ** 2 + y ** 2) / (2.0 * sigma ** 2)))
    gauss = Tensor(gauss / gauss.sum()).float().unsqueeze(0).unsqueeze(0)
    out = gauss.repeat(3, 1, 1, 1)
    return out

class SSIM(nn.Cell):
    
    def __init__(self) -> None:
        super(SSIM, self).__init__()
        self.filter_weight = fspecial_gauss(11, 1.5)

    def forward(self, image1_tensor: torch.Tensor, image2_tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image1_tensor (torch.Tensor): Original tensor picture.
            image2_tensor (torch.Tensor): Target tensor picture.
        Returns:
            torch.Tensor.
        """
        assert image1_tensor.shape == image2_tensor.shape
        out = torch.mean(ssim(image1_tensor, image2_tensor, filter_weight=self.filter_weight))

        return out