# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import math


class NpRoiAlignRotated:
    def __init__(self, features, rois, pooled_height, pooled_width, spatial_scale, sample_num):
        self.features = features
        self.rois = rois
        self.rois_n = rois.shape[0]
        self.channels = features.shape[1]
        self.in_height = features.shape[2]
        self.in_width = features.shape[3]
        self.pooled_height = pooled_height
        self.pooled_width = pooled_width
        self.spatial_scale = spatial_scale
        self.sample_num = sample_num

    def roi_align_rotated_compute(self):
        roi_batch_ind_arr = self.rois[:, 0]
        roi_center_w_arr = self.rois[:, 1] * self.spatial_scale
        roi_center_h_arr = self.rois[:, 2] * self.spatial_scale
        roi_width_arr = self.rois[:, 3] * self.spatial_scale
        roi_height_arr = self.rois[:, 4] * self.spatial_scale
        theta_arr = self.rois[:, 5]
        roi_width_arr = np.maximum(roi_width_arr, 1.0)
        roi_height_arr = np.maximum(roi_height_arr, 1.0)
        bin_size_h_arr = roi_height_arr / self.pooled_height
        bin_size_w_arr = roi_width_arr / self.pooled_width

        roi_start_h_arr = -roi_height_arr / 2.0
        roi_start_w_arr = -roi_width_arr / 2.0
        cosscalar_theta_arr = np.cos(theta_arr)
        sinscalar_theta_arr = np.sin(theta_arr)        

        output_tensor = np.zeros(
            [self.rois_n, self.channels, self.pooled_height, self.pooled_width], "float32")

        for roi_idx in range(self.rois_n):
            roi_width = roi_width_arr[roi_idx]
            roi_height = roi_height_arr[roi_idx]
            roi_center_w = roi_center_w_arr[roi_idx]
            roi_center_h = roi_center_h_arr[roi_idx]
            roi_start_w = roi_start_w_arr[roi_idx]
            roi_start_h = roi_start_h_arr[roi_idx]
            bin_size_w = bin_size_w_arr[roi_idx]
            bin_size_h = bin_size_h_arr[roi_idx]
            batch_idx = int(roi_batch_ind_arr[roi_idx])
            cosscalar_theta = cosscalar_theta_arr[roi_idx]
            sinscalar_theta = sinscalar_theta_arr[roi_idx]
            roi_bin_grid_h = self.sample_num if (self.sample_num > 0) else math.ceil(roi_height / self.pooled_height)
            roi_bin_grid_w = self.sample_num if (self.sample_num > 0) else math.ceil(roi_width / self.pooled_height)
            count = roi_bin_grid_h * roi_bin_grid_w

            for ph in range(self.pooled_height):
                for pw in range(self.pooled_width):
                    sum_out = np.zeros([self.channels], "float32")
                    for iy in range(roi_bin_grid_h):
                        yy = roi_start_h + ph * bin_size_h + (iy + 0.5) * bin_size_h / roi_bin_grid_h
                        for ix in range(roi_bin_grid_w):
                            xx = roi_start_w + pw * bin_size_w + (ix + 0.5) * bin_size_w / roi_bin_grid_w
                            x = xx * cosscalar_theta - yy * sinscalar_theta + roi_center_w
                            y = xx * sinscalar_theta + yy * cosscalar_theta + roi_center_h
                            sum_out += self.bilinear_interpolate(batch_idx, y, x)
                    output_tensor[roi_idx, :, ph, pw] = sum_out / count

        return output_tensor

    def bilinear_interpolate(self, batch_idx, y, x):
        if (y < -1.0 or y > self.in_height or x < -1.0 or x > self.in_width):
            return np.zeros([self.channels], "float32")

        if (y <= 0):
            y = 0
        if (x <= 0):
            x = 0
        y_low = int(y)
        x_low = int(x)
        y_high = 0
        x_high = 0

        if (y_low >= self.in_height - 1):
            y_high = y_low = self.in_height - 1
            y = y_low
        else:
            y_high = y_low + 1

        if (x_low >= self.in_width - 1):
            x_high = x_low = self.in_width - 1
            x = x_low
        else:
            x_high = x_low + 1

        ly = y - y_low
        lx = x - x_low
        hy = 1.0 - ly
        hx = 1.0 - lx
        # do bilinear interpolation
        lt = self.features[batch_idx, :, y_low, x_low]
        rt = self.features[batch_idx, :, y_low, x_high]
        lb = self.features[batch_idx, :, y_high, x_low]
        rb = self.features[batch_idx, :, y_high, x_high]
        w1 = hy * hx
        w2 = hy * lx
        w3 = ly * hx
        w4 = ly * lx

        val = (w1 * lt + w2 * rt + w3 * lb + w4 * rb)

        return val
