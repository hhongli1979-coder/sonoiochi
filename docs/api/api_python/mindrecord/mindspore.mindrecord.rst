MindRecord是MindSpore提供的一种高效数据格式，此模块提供了一些方法帮助用户将不同数据集转换为MindRecord格式，
也提供了一些操作MindRecord数据文件的方法如读取、写入、检索等。
用户可以使用 `FileWriter` API生成MindRecord格式数据文件，并使用 `MindDataset API <https://www.mindspore.cn/docs/zh-CN/master/api_python/dataset/mindspore.dataset.MindDataset.html>`_ 加载MindRecord格式数据集。

.. image:: data_conversion_concept.png

MindSpore格式数据可以加方便地保存和加载数据，其目标是归一化用户的数据集，并针对不同数据场景进行了性能优化。
使用MindSpore Record数据格式可以减少磁盘IO、网络IO开销，从而获得更好的数据加载体验。

用户还可以通过相应的子模块将其他格式数据集转换为MindRecord格式数据集，详见 `MindRecord格式转换 <https://www.mindspore.cn/docs/zh-CN/master/model_train/dataset/record.html>`_ 。

用户也可以配置加密、解密和完整性校验，保证MindRecord格式数据集的安全。
