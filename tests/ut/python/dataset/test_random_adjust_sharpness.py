import numpy as np
import pytest
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as v_c_trans
from mindspore.dataset.vision.c_transforms import Decode, RandomAdjustSharpness, RandomSharpness

image_file = './data/class1/0.jpg'
data_dir = './data/testImageNetData/train/'


def test_prob_random_adjust_sharpness_01():
    """
    Test eager, normal test.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    op2 = RandomAdjustSharpness(degree=2.0, prob=0.5)
    rgb_data = op1(image)
    op2(rgb_data)


def test_prob_random_adjust_sharpness_02():
    """
    Test eager, test prob with default value.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    op2 = RandomAdjustSharpness(degree=2.0, prob=0.5)

    rgb_data = op1(image)
    op2(rgb_data)


def test_prob_random_adjust_sharpness_03():
    """
    Test eager, test prob out of range [0., 1.]
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(ValueError):
        op2 = v_c_trans.RandomAdjustSharpness(degree=2.0, prob=2)
        op2(rgb_data)


# prob类型错误验证
@pytest.mark.parametrize("prob", [False, [2,], '1', None, (2,)])
def test_prob_random_adjust_sharpness_04():
    """
    Test eager, prob wrong type test.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree=2.0, prob=False)
        op2(rgb_data)


def test_prob_random_adjust_sharpness_05():
    """
    Test eager, prob wrong type test.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree=2.0, prob=[2,])
        op2(rgb_data)


def test_prob_random_adjust_sharpness_06():
    """
    Test eager, prob wrong type test.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree=2.0, prob='1')
        op2(rgb_data)


def test_prob_random_adjust_sharpness_07():
    """
    Test eager, prob wrong type test.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree=2.0, prob=(2,))
        op2(rgb_data)


def test_degree_random_adjust_sharpness_08():
    """
    Test eager, test degree out of range [0., )
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(ValueError):
        op2 = v_c_trans.RandomAdjustSharpness(degree=-2.0, prob=0.3)
        op2(rgb_data)


def test_degree_random_adjust_sharpness_09():
    """
    Test eager, test degree with wrong type.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree=[2,], prob=0.6)
        op2(rgb_data)


def test_degree_random_adjust_sharpness_10():
    """
    Test eager, test degree with wrong type.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree=(2,), prob=0.6)
        op2(rgb_data)


def test_degree_random_adjust_sharpness_11():
    """
    Test eager, test degree with wrong type.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree=False, prob=0.6)
        op2(rgb_data)


def test_degree_random_adjust_sharpness_12():
    """
    Test eager, test degree with wrong type.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    rgb_data = op1(image)
    with pytest.raises(TypeError):
        op2 = RandomAdjustSharpness(degree='1', prob=0.6)
        op2(rgb_data)


def test_eager_random_adjust_sharpness_13():
    """
    test eager, test prob.
    """
    image = np.fromfile(image_file, dtype=np.int32)
    op1 = Decode(rgb=True)
    op2 = RandomAdjustSharpness(degree=2.0, prob=0.4)
    op3 = RandomSharpness((2.0, 2.0))
    rgb_data = op1(image)
    inverted = op3(rgb_data)
    invert_count = 0
    not_invert_count = 0
    i = 0
    while i < 1000:
        i += 1
        random_inverted = op2(rgb_data)
        if (random_inverted == inverted).all():
            invert_count += 1
        elif (random_inverted == rgb_data).all():
            not_invert_count += 1
    print(invert_count, not_invert_count)


def test_pipeline_random_adjust_sharpness_14():
    """
    test pipeline, test prob.
    """
    dataset = ds.ImageFolderDataset(data_dir, 1, shuffle=False, decode=True)
    for data in dataset.create_dict_iterator(output_numpy=True):
        rgb_image = data['image']

    op1 = RandomAdjustSharpness(degree=2.0, prob=0.1)
    op2 = RandomSharpness((2.0, 2.0))

    inv_dataset = dataset.map(input_columns=['image'], operations=op2)
    for data in inv_dataset.create_dict_iterator(output_numpy=True):
        inv_image = data['image']

    inv_count = 0
    not_inv_count = 0
    i = 0
    while i < 1000:
        i += 1
        dataset_r = ds.ImageFolderDataset(data_dir, 1, shuffle=False, decode=True)
        r_inv_dataset = dataset_r.map(input_columns=['image'], operations=op1)
        for data in r_inv_dataset.create_dict_iterator(output_numpy=True):
            r_inv_image = data['image']

        if (r_inv_image == inv_image).all():
            inv_count += 1
        elif (r_inv_image == rgb_image).all():
            not_inv_count += 1
    print(inv_count, not_inv_count)


if __name__ == "__main__":
    test_prob_random_adjust_sharpness_01()
    test_prob_random_adjust_sharpness_02()
    test_prob_random_adjust_sharpness_03()
    test_prob_random_adjust_sharpness_04()
    test_prob_random_adjust_sharpness_05()
    test_prob_random_adjust_sharpness_06()
    test_prob_random_adjust_sharpness_07()
    test_degree_random_adjust_sharpness_08()
    test_degree_random_adjust_sharpness_09()
    test_degree_random_adjust_sharpness_10()
    test_degree_random_adjust_sharpness_11()
    test_degree_random_adjust_sharpness_12()
    test_eager_random_adjust_sharpness_13()
    test_pipeline_random_adjust_sharpness_14()
