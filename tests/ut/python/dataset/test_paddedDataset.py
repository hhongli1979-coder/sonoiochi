import os
import numpy as np
import pytest
import mindspore.dataset as ds
from mindspore.mindrecord import FileWriter
FILES_NUM = 4
CV_FILE_NAME = "../data/mindrecord/imagenet.mindrecord"
CV_DIR_NAME = "../data/mindrecord/testImageNetData"

def generator_5():
    for i in range(0, 5):
        yield (np.array([i]),)

def generator_8():
    for i in range(5, 8):
        yield (np.array([i]),)

def generator_10():
    for i in range(0, 10):
        yield (np.array([i]),)

def generator_20():
    for i in range(10, 20):
        yield (np.array([i]),)

def generator_30():
    for i in range(20, 30):
        yield (np.array([i]),)




def test_TFrecord_Padded():

    DATA_DIR = ["../data/dataset/test_tf_file_3_images/train-0000-of-0001.data"]
    SCHEMA_DIR = "../data/dataset/test_tf_file_3_images/datasetSchema.json"
    resultList = [[159109, 2], [192607, 3], [179251, 4], [1, 5]]
    verifyList = []
    shardNum = 4
    for i in range(shardNum):
        data = ds.TFRecordDataset(DATA_DIR, SCHEMA_DIR, columns_list=["image"],
                                  shuffle=False, shard_equal_rows=True)

        paddedSamples = [{'image': np.zeros(1, np.uint8)}, {'image': np.zeros(2, np.uint8)},
                         {'image': np.zeros(3, np.uint8)}, {'image': np.zeros(4, np.uint8)},
                         {'image': np.zeros(5, np.uint8)}]

        paddedDS = ds.PaddedDataSet(paddedSamples)
        ConcatDS = data + paddedDS
        testsampler = ds.DistributedSampler(num_shards=shardNum, shard_id=i, shuffle=False, num_samples=None)
        ConcatDS.setSampler(testsampler)
        shardList = []
        for item in ConcatDS.create_dict_iterator():
            shardList.append(len(item['image']))
        verifyList.append(shardList)
    assert verifyList == resultList

def test_GeneratorDataSet_Padded():

    resultList = []
    for i in range(10):
        temList = []
        temList.append(i)
        temList.append(10+i)
        resultList.append(temList)

    verifyList = []
    data1 = ds.GeneratorDataset(generator_20, ["col1"])
    data2 = ds.GeneratorDataset(generator_10, ["col1"])
    data3 = data2 + data1
    shardNum = 10
    for i in range(shardNum):
        distributedSampler = ds.DistributedSampler(num_shards=shardNum, shard_id=i, shuffle=False, num_samples=None)
        data3.setSampler(distributedSampler)
        temList = []
        for ele in data3.create_dict_iterator():
            temList.append(ele['col1'][0])
        verifyList.append(temList)

    assert verifyList == resultList

def test_Reapeat_afterPadded():

    resultList = [1, 3, 5, 7]
    verifyList = []

    data1 = [{'image': np.zeros(1, np.uint8)}, {'image': np.zeros(2, np.uint8)},
             {'image': np.zeros(3, np.uint8)}, {'image': np.zeros(4, np.uint8)},
             {'image': np.zeros(5, np.uint8)}]
    data2 = [{'image': np.zeros(6, np.uint8)}, {'image': np.zeros(7, np.uint8)},
             {'image': np.zeros(8, np.uint8)}]

    ds1 = ds.PaddedDataSet(data1)
    ds2 = ds.PaddedDataSet(data2)
    ds3 = ds1 + ds2

    testsampler = ds.DistributedSampler(num_shards=2, shard_id=0, shuffle=False, num_samples=None)
    ds3.setSampler(testsampler)
    reapeatNum = 2
    ds3 = ds3.repeat(reapeatNum)
    for item in ds3.create_dict_iterator():
        verifyList.append(len(item['image']))

    assert verifyList == resultList * reapeatNum

def test_bath_afterPadded():
    data1 = [{'image': np.zeros(1, np.uint8)}, {'image': np.zeros(1, np.uint8)},
             {'image': np.zeros(1, np.uint8)}, {'image': np.zeros(1, np.uint8)},
             {'image': np.zeros(1, np.uint8)}]
    data2 = [{'image': np.zeros(1, np.uint8)}, {'image': np.zeros(1, np.uint8)},
             {'image': np.zeros(1, np.uint8)}]

    ds1 = ds.PaddedDataSet(data1)
    ds2 = ds.PaddedDataSet(data2)
    ds3 = ds1 + ds2

    testsampler = ds.DistributedSampler(num_shards=2, shard_id=0, shuffle=False, num_samples=None)
    ds3.setSampler(testsampler)

    ds4 = ds3.batch(2)
    assert sum([1 for _ in ds4]) == 2

def test_Unevenly_distributed():

    resultList = [[1, 4, 7], [2, 5, 8], [3, 6]]
    verifyList = []

    data1 = [{'image': np.zeros(1, np.uint8)}, {'image': np.zeros(2, np.uint8)},
             {'image': np.zeros(3, np.uint8)}, {'image': np.zeros(4, np.uint8)},
             {'image': np.zeros(5, np.uint8)}]
    data2 = [{'image': np.zeros(6, np.uint8)}, {'image': np.zeros(7, np.uint8)},
             {'image': np.zeros(8, np.uint8)}]

    testsampler = ds.DistributedSampler(num_shards=4, shard_id=0, shuffle=False, num_samples=None, offset=1)

    ds1 = ds.PaddedDataSet(data1)
    ds2 = ds.PaddedDataSet(data2)
    ds3 = ds1 + ds2
    numShard = 3
    for i in range(numShard):
        temList = []
        testsampler = ds.DistributedSampler(num_shards=numShard, shard_id=i, shuffle=False, num_samples=None)
        ds3.setSampler(testsampler)
        for item in ds3.create_dict_iterator():
            temList.append(len(item['image']))
        verifyList.append(temList)
    assert verifyList == resultList

def test_three_datasets_connected():

    resultList = []
    for i in range(10):
        temList = []
        temList.append(i)
        temList.append(10 + i)
        temList.append(20 + i)
        resultList.append(temList)

    verifyList = []
    data1 = ds.GeneratorDataset(generator_10, ["col1"])
    data2 = ds.GeneratorDataset(generator_20, ["col1"])
    data3 = ds.GeneratorDataset(generator_30, ["col1"])
    data4 = data1 + data2 + data3
    shardNum = 10
    for i in range(shardNum):
        distributedSampler = ds.DistributedSampler(num_shards=shardNum, shard_id=i, shuffle=False, num_samples=None)
        data4.setSampler(distributedSampler)
        temList = []
        for ele in data4.create_dict_iterator():
            temList.append(ele['col1'][0])
        verifyList.append(temList)

    assert verifyList == resultList

def test_raise_error():
    data1 = [{'image': np.zeros(1, np.uint8)}, {'image': np.zeros(2, np.uint8)},
             {'image': np.zeros(3, np.uint8)}, {'image': np.zeros(4, np.uint8)},
             {'image': np.zeros(5, np.uint8)}]
    data2 = [{'image': np.zeros(6, np.uint8)}, {'image': np.zeros(7, np.uint8)},
             {'image': np.zeros(8, np.uint8)}]

    ds1 = ds.PaddedDataSet(data1)
    ds4 = ds1.batch(2)
    ds2 = ds.PaddedDataSet(data2)
    ds3 = ds4 + ds2

    with pytest.raises(TypeError) as excinfo:
        testsampler = ds.DistributedSampler(num_shards=2, shard_id=0, shuffle=False, num_samples=None)
        ds3.setSampler(testsampler)
        assert excinfo.type == 'TypeError'

    with pytest.raises(TypeError) as excinfo:
        otherSampler = ds.SequentialSampler()
        ds3.setSampler(otherSampler)
        assert excinfo.type == 'TypeError'

    with pytest.raises(ValueError) as excinfo:
        testsampler = ds.DistributedSampler(num_shards=2, shard_id=0, shuffle=True, num_samples=None)
        ds3.setSampler(testsampler)
        assert excinfo.type == 'ValueError'

    with pytest.raises(ValueError) as excinfo:
        testsampler = ds.DistributedSampler(num_shards=2, shard_id=0, shuffle=False, num_samples=5)
        ds3.setSampler(testsampler)
        assert excinfo.type == 'ValueError'

def test_imagefolden_padded():
    DATA_DIR = "../data/dataset/testPK/data"
    data = ds.ImageFolderDatasetV2(DATA_DIR)

    data1 = [{'image': np.zeros(1, np.uint8), 'label': np.array(0, np.int32)},
             {'image': np.zeros(2, np.uint8), 'label': np.array(1, np.int32)},
             {'image': np.zeros(3, np.uint8), 'label': np.array(0, np.int32)},
             {'image': np.zeros(4, np.uint8), 'label': np.array(1, np.int32)},
             {'image': np.zeros(5, np.uint8), 'label': np.array(0, np.int32)},
             {'image': np.zeros(6, np.uint8), 'label': np.array(1, np.int32)}]

    data2 = ds.PaddedDataSet(data1)
    data3 = data + data2
    testsampler = ds.DistributedSampler(num_shards=5, shard_id=4, shuffle=False, num_samples=None)
    data3.setSampler(testsampler)
    assert sum([1 for _ in data3]) == 10
    verifyList = []

    for ele in data3.create_dict_iterator():
        verifyList.append(len(ele['image']))
    assert verifyList[8] == 1
    assert verifyList[9] == 6

def test_more_shard_padded():
    resultList = []
    for i in range(8):
        resultList.append(1)
    resultList.append(0)

    data1 = ds.GeneratorDataset(generator_5, ["col1"])
    data2 = ds.GeneratorDataset(generator_8, ["col1"])
    data3 = data1 + data2
    vertifyList = []
    numShard = 9
    for i in range(numShard):
        temList = []
        testsampler = ds.DistributedSampler(num_shards=numShard, shard_id=i, shuffle=False, num_samples=None)
        data3.setSampler(testsampler)
        for item in data3.create_dict_iterator():
            temList.append(item['col1'])
        vertifyList.append(temList)

    assert [len(ele) for ele in vertifyList] == resultList

    vertifyList1 = []
    resultList1 = []
    for i in range(8):
        resultList1.append([i+1])
    resultList1.append([])

    data1 = [{'image': np.zeros(1, np.uint8)}, {'image': np.zeros(2, np.uint8)},
             {'image': np.zeros(3, np.uint8)}, {'image': np.zeros(4, np.uint8)},
             {'image': np.zeros(5, np.uint8)}]
    data2 = [{'image': np.zeros(6, np.uint8)}, {'image': np.zeros(7, np.uint8)},
             {'image': np.zeros(8, np.uint8)}]

    ds1 = ds.PaddedDataSet(data1)
    ds2 = ds.PaddedDataSet(data2)
    ds3 = ds1 + ds2

    for i in range(numShard):
        temList = []
        testsampler = ds.DistributedSampler(num_shards=numShard, shard_id=i, shuffle=False, num_samples=None)
        ds3.setSampler(testsampler)
        for item in ds3.create_dict_iterator():
            temList.append(len(item['image']))
        vertifyList1.append(temList)

    assert vertifyList1 == resultList1

def get_data(dir_name):
    """
    usage: get data from imagenet dataset
    params:
    dir_name: directory containing folder images and annotation information

    """
    if not os.path.isdir(dir_name):
        raise IOError("Directory {} not exists".format(dir_name))
    img_dir = os.path.join(dir_name, "images")
    ann_file = os.path.join(dir_name, "annotation.txt")
    with open(ann_file, "r") as file_reader:
        lines = file_reader.readlines()

    data_list = []
    for i, line in enumerate(lines):
        try:
            filename, label = line.split(",")
            label = label.strip("\n")
            with open(os.path.join(img_dir, filename), "rb") as file_reader:
                img = file_reader.read()
            data_json = {"id": i,
                         "file_name": filename,
                         "data": img,
                         "label": int(label)}
            data_list.append(data_json)
        except FileNotFoundError:
            continue
    return data_list

@pytest.fixture(name="remove_mindrecord_file")
def add_and_remove_cv_file():
    """add/remove cv file"""
    paths = ["{}{}".format(CV_FILE_NAME, str(x).rjust(1, '0'))
             for x in range(FILES_NUM)]
    try:
        for x in paths:
            if os.path.exists("{}".format(x)):
                os.remove("{}".format(x))
            if os.path.exists("{}.db".format(x)):
                os.remove("{}.db".format(x))
        writer = FileWriter(CV_FILE_NAME, FILES_NUM)
        data = get_data(CV_DIR_NAME)
        cv_schema_json = {"id": {"type": "int32"},
                          "file_name": {"type": "string"},
                          "label": {"type": "int32"},
                          "data": {"type": "bytes"}}
        writer.add_schema(cv_schema_json, "img_schema")
        writer.add_index(["file_name", "label"])
        writer.write_raw_data(data)
        writer.commit()
        yield "yield_cv_data"
    except Exception as error:
        for x in paths:
            os.remove("{}".format(x))
            os.remove("{}.db".format(x))
        raise error
    else:
        for x in paths:
            os.remove("{}".format(x))
            os.remove("{}.db".format(x))

def test_Mindrecord_Padded(remove_mindrecord_file):
    resultList = []
    verifyList = [[1, 2], [3, 4], [5, 11], [6, 12], [7, 13], [8, 14], [9], [10]]
    num_readers = 4
    data_set = ds.MindDataset(CV_FILE_NAME + "0", ['file_name'], num_readers, shuffle=False)
    data1 = [{'file_name': np.array(b'image_00011.jpg', dtype='|S15')},
             {'file_name': np.array(b'image_00012.jpg', dtype='|S15')},
             {'file_name': np.array(b'image_00013.jpg', dtype='|S15')},
             {'file_name': np.array(b'image_00014.jpg', dtype='|S15')}]
    ds1 = ds.PaddedDataSet(data1)
    ds2 = data_set + ds1
    shardNum = 8
    for i in range(shardNum):
        testsampler = ds.DistributedSampler(num_shards=shardNum, shard_id=i, shuffle=False, num_samples=None)
        ds2.setSampler(testsampler)
        temList = []
        for ele in ds2.create_dict_iterator():
            temList.append(int(ele['file_name'].tostring().decode().lstrip('image_').rstrip('.jpg')))
        resultList.append(temList)
    assert resultList == verifyList




if __name__ == '__main__':
    test_TFrecord_Padded()
    test_GeneratorDataSet_Padded()
    test_Reapeat_afterPadded()
    test_bath_afterPadded()
    test_Unevenly_distributed()
    test_three_datasets_connected()
    test_raise_error()
    test_imagefolden_padded()
    test_more_shard_padded()
    test_Mindrecord_Padded(add_and_remove_cv_file)
