# Tensor View Mechanism

[![View Source On Gitee](https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/website-images/master/resource/_static/logo_source_en.svg)](https://gitee.com/mindspore/docs/blob/master/docs/mindspore/source_en/features/view.md)

## Overview

A view operation creates a new tensor that shares the same data storage as the original tensor but has a different shape or layout. In other words, a view operation does not copy data but holds the existing data from a different perspective.

Core Features:

- **Memory Sharing**: The new tensor created by a view operation shares the underlying data storage with the original tensor.
- **Zero Copy**: No data is copied, avoiding memory allocation overhead.
- **Shape Transformation**: The shape of a tensor can be changed without altering its data content.

## Tensor View Methods

### Tensor.view()

The `Tensor.view()` method is used to quickly and efficiently change the shape of a Tensor.

```python
import mindspore

# Create the original tensor
x = mindspore.tensor([[1, 2, 3], [4, 5, 6]])
print("Original tensor:", x)
print("Original shape:", x.shape)

# Change shape using view
y = x.view(-1)  # Flatten to a 1D tensor
print("After flattening:", y)
print("New shape:", y.shape)

# Change to another shape
z = x.view(3, 2)  # Change to a 3x2 tensor
print("Changed tensor:", z)
print("New shape:", z.shape)
```

The running result is as follows:

```text
Original tensor: [[1 2 3]
 [4 5 6]]
Original shape: (2, 3)
After flattening: [1 2 3 4 5 6]
New shape: (6,)
Changed tensor: [[1 2]
 [3 4]
 [5 6]]
New shape: (3, 2)
```

### Tensor.view_as()

The `Tensor.view_as()` method reshapes a tensor to have the same shape as another target tensor.

```python
import mindspore

x = mindspore.tensor([[1, 2, 3], [4, 5, 6]])
target = mindspore.tensor([[0, 0], [0, 0], [0, 0]])

# Change x to have the same shape as target
y = x.view_as(target)
print("Result:", y)
print("Target shape:", target.shape)
print("Result shape:", y.shape)
```

The running result is as follows:

```text
Result: [[1 2]
 [3 4]
 [5 6]]
Target shape: (3, 2)
Result shape: (3, 2)
```

## Notes

### Tensor Contiguity

The view operation requires the tensor to be contiguous in memory. If the input tensor is not contiguous, or if the output of `view` needs to be passed to an operator that does not support view inputs, the `contiguous()` method must be called first to ensure the tensor is contiguous.

```python
import mindspore

x = mindspore.tensor([[1, 2, 3], [4, 5, 6]])
y = mindspore.mint.transpose(x, (1, 0))  # Create a non-contiguous tensor

# Check for contiguity
print("Is y contiguous:", y.is_contiguous())

# Use contiguous() to ensure contiguity
z = y.contiguous().view(-1)
print("Is z contiguous:", z.is_contiguous())
```

The running result is as follows:

```text
Is y contiguous: False
Is z contiguous: True
```

### Consistent Total Number of Elements

The view operation requires the total number of elements in the new shape to be the same as in the original tensor.

```python
import mindspore

x = mindspore.tensor([1, 2, 3, 4, 5, 6])
print("Number of elements in original tensor:", x.numel())

# Correct: 6 = 2 * 3
y = x.view(2, 3)
print("Changed to 2x3:", y)

# Error: 6 ≠ 2 * 4
try:
    z = x.view(2, 4)
except RuntimeError as e:
    print("Shape mismatch error:", e)
```

The running result is as follows:

```text
Number of elements in original tensor: 6
Changed to 2x3: [[1 2 3]
 [4 5 6]]
Shape mismatch error: For 'View', the shape of the output tensor [2, 4] is invalid.
```

## view vs. reshape

- **view operation**:
    - **Strict Contiguity Requirement**: The View operation requires that the tensor must be contiguous in memory.
    - **Failure Mechanism**: If the tensor is not contiguous, the view operation will throw an error.
    - **Solution**: You need to call the `contiguous()` method first.

- **reshape operation**:
    - **Flexible Handling**: The `reshape` operation is more flexible and does not require the tensor to be contiguous.
    - **Automatic Handling**: If the tensor is not contiguous, `reshape` will automatically create a new copy.
    - **Always Successful**: As long as the shapes match, the `reshape` operation will always succeed.

## Comparison of View and Inplace Features

### View Features

- **Shared Data**: The new Tensor created by the View operator shares the underlying data with the original Tensor and does not copy the data.
- **New Tensor Object**: The View operation returns a new Tensor object, but this new object points to the original data memory.
- **Independent Properties**: The new Tensor can have independent shape, stride, and dtype.
- **Bidirectional Impact**: Modifying the data of the View Tensor affects the original Tensor, and vice versa.

### Inplace Features

- **In-place Modification**: The Inplace operator directly calculates and modifies the data on the memory of the original Tensor without creating a new Tensor object.
- **Memory Saving**: Since no new Tensor is created to store the result, memory can be saved.
- **Naming Convention**: In MindSpore, inplace operators are usually identified by a trailing underscore `_`, such as `add_`.

### Main Differences

| Feature | View | Inplace |
| :--- | :--- | :--- |
| **Return Value** | Returns a new Tensor object | Returns the modified original Tensor object |
| **Number of Objects** | Creates a new Tensor object that shares data with the original object | Does not create a new object, modifies it on the original object |
| **Core Purpose** | Efficiently access data from different "perspectives" | Save memory, calculate and update directly on the original data |

For more information on the usage of view inplace features, please refer to the following document:
Reference [view inplace](https://www.mindspore.cn/docs/en/master/static_graph.html)

## View Operator Support List

Currently, MindSpore framework's support for the view feature in Pynative mode is very complete, but in KBK mode, the view feature of some operators still needs to be improved. The following is the situation of the MindSpore framework's view operator switching to KBK:

|API Name|Whether switched to KBK|
|:----|:----|
|[mindspore.mint.broadcast_to](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.broadcast_to.html)|✔️|
|[mindspore.mint.chunk](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.chunk.html)|✔️|
|[mindspore.mint.diagonal](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.diagonal.html)|✔️|
|[mindspore.mint.expand_dims](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.expand_dims.html)|✔️|
|[mindspore.mint.narrow](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.narrow.html)|✔️|
|[mindspore.mint.select](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.select.html)|✔️|
|[mindspore.mint.slice](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.slice.html)|✔️|
|[mindspore.mint.split](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.split.html)|✔️|
|[mindspore.mint.transpose](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.transpose.html)|✔️|
|[mindspore.mint.unstack](https://www.mindspore.cn/docs/en/master/api_python/mint/mindspore.mint.unstack.html)|✔️|
