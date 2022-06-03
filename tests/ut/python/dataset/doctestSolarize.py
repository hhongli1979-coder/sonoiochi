    """
    Apply RandAugment data augmentation method based on
    `RandAugment: Learning Augmentation Strategies from Data <https://arxiv.org/pdf/1909.13719.pdf>`.
    This operation works only with 3-channel RGB images.

    Args:
        num_ops (int, optional): Number of augmentation transformations to apply sequentially (default=2).
        magnitude (int, optional): Magnitude for all the transformations and its value should be smaller than the value
            of num_magnitude_bins(default=9).
        num_magnitude_bins (int, optional): The number of different magnitude values. Valid values are greater than 2
            (default=31).
        interpolation (Inter, optional): Image interpolation mode for Resize operator.
            It can be any of [Inter.NEAREST, Inter.BILINEAR, Inter.BICUBIC, Inter.AREA]
            (default=Inter.NEAREST).
            - Inter.NEAREST: means interpolation method is nearest-neighbor interpolation.
            - Inter.BILINEAR: means interpolation method is bilinear interpolation.
            - Inter.BICUBIC: means the interpolation method is bicubic interpolation.
            - Inter.AREA: means the interpolation method is area interpolation.
        fill_value (Union[int, tuple[int, int, int]], optional): Pixel fill value for the area outside the transformed
            image. It can be an int or a 3-tuple. If it is a 3-tuple, it is used to fill R, G, B channels respectively.
            If it is an integer, it is used for all RGB channels. The fill_value values must be in range [0, 255]
            (default=0).

    Examples:
        >>> import mindspore.dataset as ds
        >>> import mindspore.dataset.vision.c_transforms as c_vision
        >>> data_dir = "../data/dataset/testImageNetData/train/"

        >>> dataset_ = ds.ImageFolderDataset(data_dir, 1, shuffle=False, decode=True)
        >>> invert_op = c_vision.Solarize(2)
        >>> image_folder_dataset = dataset_.map(operations=invert_op, input_columns=["image"])
    """


if __name__ == '__main__':
    import doctest
    doctest.testmod(verbose=True)
