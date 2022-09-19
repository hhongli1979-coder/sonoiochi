.. role:: hidden
    :class: hidden-section

.. currentmodule:: {{ module }}

Pre-processing Operation
^^^^^^^^^^^^^^

.. msplatformautosummary::
    :toctree: Tensor
    :nosignatures:

    apply
    concat
    filter
    flat_map
    map
    project
    rename
    repeat
    reset
    save
    set_dynamic_columns
    shuffle
    skip
    split
    take
    zip

Batch
^^^^^^^^^^^^^^^^^^^

.. msplatformautosummary::
    :toctree: Tensor
    :nosignatures:

    batch
    bucket_batch_by_length

Iterator
^^^^^^^^^^^^^^^^^^^^

.. msplatformautosummary::
    :toctree: Tensor
    :nosignatures:

    create_dict_iterator
    create_tuple_iterator

Attribute
^^^^^^^^^^^^^^^^^^^^

.. msplatformautosummary::
    :toctree: Tensor
    :nosignatures:

    dynamic_min_max_shapes
    get_batch_size
    get_class_indexing
    get_col_names
    get_dataset_size
    get_repeat_count
    input_indexs
    num_classes
    output_shapes
    output_types

Apply Sampler
^^^^^^^^^^^^^^^^^

.. msplatformautosummary::
    :toctree: Tensor
    :nosignatures:

    add_sampler
    use_sampler

Others
^^^^^^^^^^^^^^^^^^

.. msplatformautosummary::
    :toctree: Tensor
    :nosignatures:

    close_pool
    device_queue
    sync_update
    sync_wait
    to_json
    to_device
