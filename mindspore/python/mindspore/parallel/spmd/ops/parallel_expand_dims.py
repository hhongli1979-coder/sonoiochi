"""
Distributed implementation for ExpandDims operator.
"""
from .parallel_ops import DistributedOp

class ExpandDimsDistributedOp(DistributedOp):
    
    def __init__(self, op_name: str = "_expand_dims_dist_op"):
        super().__init__(op_name)

    @staticmethod
    def _normalize_axis(axis, in_rank):
        """Normalize possibly-negative axis to [0, in_rank], where out_rank = in_rank + 1."""
        if not isinstance(axis, int):
            raise TypeError(f"ExpandDims: axis must be int, but got {type(axis)}")
        min_axis = -(in_rank + 1)
        max_axis = in_rank
        if axis < min_axis or axis > max_axis:
            raise ValueError(
                f"ExpandDims: axis out of range. "
                f"For input rank={in_rank}, valid axis in [{min_axis}, {max_axis}], but got {axis}"
            )
        return axis + (in_rank + 1) if axis < 0 else axis

    def _check_and_get(self, input_layouts, extra_args):
        """
        Validate input layout tuple length, fetch layout and axis, and return normalized axis.
        """
        if len(input_layouts) != 1:
            raise ValueError(f"Layout must be a tuple of length 1, but got {len(input_layouts)}")
        layout = input_layouts[0]

        if isinstance(extra_args, dict):
            if "axis" not in extra_args:
                raise ValueError("ExpandDims: 'axis' must be provided in extra_args")
            axis = extra_args["axis"]
        elif isinstance(extra_args, (tuple, list)):
            if not extra_args:
                raise ValueError("ExpandDims: extra_args must contain axis")
            axis = extra_args[0]
        else:
            axis = extra_args

        tensor_map = layout.tensor_map
        if not isinstance(tensor_map, (list, tuple)):
            raise TypeError("ExpandDims: layout.tensor_map must be a list/tuple")
        in_rank = len(tensor_map)

        norm_axis = self._normalize_axis(axis, in_rank)
        return layout, norm_axis, in_rank

    @staticmethod
    def _insert_not_shard_dim(tensor_map, axis):
        """
        Insert a non-sharded dim (-1) into tensor_map at position 'axis'.
        Keep all other dims unchanged.
        """
        new_map = list(tensor_map)
        new_map.insert(axis, -1)  
        return new_map

    @staticmethod
    def _build_out_layout_like(layout, new_tensor_map):
        """
        Try to construct an output Layout object "like" the input layout but
        with a new tensor_map. 
        """

        if hasattr(layout, "copy"):
            try:
                out_layout = layout.copy()
                if hasattr(out_layout, "tensor_map"):
                    out_layout.tensor_map = new_tensor_map
                    return out_layout
            except Exception: 
                pass

        if hasattr(layout, "with_tensor_map"):
            try:
                return layout.with_tensor_map(new_tensor_map)
            except Exception:  
                pass

        if hasattr(layout, "to_dict") and callable(layout.to_dict):
            d = layout.to_dict()
            d["tensor_map"] = new_tensor_map
            if hasattr(layout.__class__, "from_dict"):
                try:
                    return layout.__class__.from_dict(d)
                except Exception:  
                    pass

        try:
            if hasattr(layout, "rank_list"):
                return layout.__class__(layout.device_matrix, new_tensor_map, layout.rank_list)
        except Exception:  
            pass
        try:
            return layout.__class__(layout.device_matrix, new_tensor_map)
        except Exception as e: 
            raise RuntimeError(
                "ExpandDims: cannot construct output Layout with new tensor_map; "
                "please implement a proper 'with_tensor_map' / 'from_dict' / constructor."
            ) from e

    def infer_layout(self, input_layouts, extra_args):
        """
        Infer output layout for ExpandDims.

        Args:
            input_layouts (tuple[Layout]): (x_layout,)
            extra_args: axis (int) OR {"axis": int} OR (axis,)

        Returns:
            out_layout (Layout): the output layout after inserting a non-sharded dim at axis
        """

        layout, axis, in_rank = self._check_and_get(input_layouts, extra_args)
        new_tensor_map = self._insert_not_shard_dim(layout.tensor_map, axis)

        if len(new_tensor_map) != in_rank + 1:
            raise RuntimeError(
                f"ExpandDims: internal error, new tensor_map rank mismatch. "
                f"in_rank={in_rank}, axis={axis}, new_map={new_tensor_map}"
            )

        out_layout = self._build_out_layout_like(layout, new_tensor_map)

        return out_layout
    
    def infer_layout_ExpandDims(self, input_layouts, extra_args):
        """Forward to infer_layout to satisfy 'infer_layout_suffix: ExpandDims'."""
        return self.infer_layout(input_layouts, extra_args) 