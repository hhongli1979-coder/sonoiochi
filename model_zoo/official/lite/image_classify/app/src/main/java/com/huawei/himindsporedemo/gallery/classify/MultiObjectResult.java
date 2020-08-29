/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2016-2020. All rights reserved.
 */
package com.huawei.himindsporedemo.gallery.classify;

import android.graphics.Rect;

import java.util.LinkedHashMap;

/**
 * [MultiObjectResult]<BR>
 */
public class MultiObjectResult {
	public LinkedHashMap<String, Rect> hashMap = new LinkedHashMap<String, Rect>();
	public void clear() {
		hashMap.clear();
	}
}
