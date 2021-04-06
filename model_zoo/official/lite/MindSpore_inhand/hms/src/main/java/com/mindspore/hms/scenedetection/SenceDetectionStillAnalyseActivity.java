/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 * <p>
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * <p>
 * http://www.apache.org/licenses/LICENSE-2.0
 * <p>
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.mindspore.hms.scenedetection;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.text.method.ScrollingMovementMethod;
import android.util.Log;
import android.util.Pair;
import android.view.View;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;
import androidx.core.content.FileProvider;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.alibaba.android.arouter.launcher.ARouter;
import com.bumptech.glide.Glide;
import com.huawei.hmf.tasks.OnFailureListener;
import com.huawei.hmf.tasks.OnSuccessListener;
import com.huawei.hmf.tasks.Task;
import com.huawei.hms.mlsdk.common.MLException;
import com.huawei.hms.mlsdk.common.MLFrame;
import com.huawei.hms.mlsdk.scd.MLSceneDetection;
import com.huawei.hms.mlsdk.scd.MLSceneDetectionAnalyzer;
import com.huawei.hms.mlsdk.scd.MLSceneDetectionAnalyzerFactory;
import com.huawei.hms.mlsdk.scd.MLSceneDetectionAnalyzerSetting;
import com.mindspore.hms.BitmapUtils;
import com.mindspore.hms.R;

import java.io.File;
import java.io.FileNotFoundException;
import java.text.NumberFormat;
import java.util.HashMap;
import java.util.List;

@Route(path = "/hms/SenceDetectionStillAnalyseActivity")
public class SenceDetectionStillAnalyseActivity extends AppCompatActivity {
    private static final String TAG = SenceDetectionStillAnalyseActivity.class.getSimpleName();
    private static final int RC_CHOOSE_PHOTO = 1;
    private static final int RC_CHOOSE_CAMERA = 2;

    private boolean isPreViewShow = false;

    private ImageView imgPreview;
    private TextView textOriginImage;
    private Uri imageUri;

    private Bitmap originBitmap;

    private TextView mTextView;
    private MLSceneDetectionAnalyzer analyzer;
    private Integer maxWidthOfImage;
    private Integer maxHeightOfImage;
    private boolean isLandScape;
    public static HashMap<String, String> mHashMap;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_sence_detection_still_analyse);
        init();
    }

    private void init() {
        Toolbar mToolbar = findViewById(R.id.segmentation_toolbar);
        mToolbar.setNavigationOnClickListener(view -> finish());

        mTextView = findViewById(R.id.text_text);
        imgPreview = findViewById(R.id.img_origin);
        textOriginImage = findViewById(R.id.tv_image);

        mTextView.setMovementMethod(ScrollingMovementMethod.getInstance());

        MLSceneDetectionAnalyzerSetting setting = new MLSceneDetectionAnalyzerSetting.Factory()

                .setConfidence(0.0f)
                .create();
        analyzer = MLSceneDetectionAnalyzerFactory.getInstance().getSceneDetectionAnalyzer(setting);

        mHashMap = new HashMap<>();
        mHashMap.put("stage", "舞台");
        mHashMap.put("beach", "沙滩");
        mHashMap.put("bluesky", "蓝天");
        mHashMap.put("sunset", "日出日落");
        mHashMap.put("food", "美食");
        mHashMap.put("flower", "花朵");
        mHashMap.put("greenplant", "绿植");
        mHashMap.put("snow", "雪景");
        mHashMap.put("night", "夜景");
        mHashMap.put("Text", "文字");
        mHashMap.put("cat", "猫");
        mHashMap.put("dog", "狗");
        mHashMap.put("fireworks", "烟花");
        mHashMap.put("overcast", "阴天");
        mHashMap.put("fallen", "秋叶");
        mHashMap.put("panda", "熊猫");
        mHashMap.put("car", "汽车");
        mHashMap.put("oldbuildings", "中式建筑");
        mHashMap.put("bicycle", "自行车");
        mHashMap.put("waterfall", "瀑布");
        mHashMap.put("playground", "游乐场");
        mHashMap.put("corridor", "走廊巷道");
        mHashMap.put("cabin", "火车飞机内");
        mHashMap.put("washroom", "卫生间");
        mHashMap.put("kitchen", "厨房");
        mHashMap.put("bedroom", "卧室");
        mHashMap.put("diningroom", "餐厅");
        mHashMap.put("livingroom", "客厅");
        mHashMap.put("skyscraper", "摩天大楼+");
        mHashMap.put("bridge", "桥梁");
        mHashMap.put("waterside", "海滨/湖滨");
        mHashMap.put("mountain", "山峰");
        mHashMap.put("overlook", "城市俯瞰");
        mHashMap.put("construction", "工地");
        mHashMap.put("islam", "伊斯兰式建");
        mHashMap.put("european", "欧式建筑");
        mHashMap.put("footballfield", "足球场");
        mHashMap.put("baseballfield", "棒球场");
        mHashMap.put("tenniscourt", "网球场");
        mHashMap.put("carinside", "轿车内部");
        mHashMap.put("badmintoncourt", "羽毛球馆");
        mHashMap.put("pingpangcourt", "乒乓球馆");
        mHashMap.put("swimmingpool", "游泳馆");
        mHashMap.put("alpaca", "羊驼");
        mHashMap.put("library", "图书馆");
        mHashMap.put("supermarket", "超市");
        mHashMap.put("restaurant", "饭店");
        mHashMap.put("tiger", "老虎");
        mHashMap.put("penguin", "企鹅");
        mHashMap.put("elephant", "大象");
        mHashMap.put("dinosaur", "恐龙");
        mHashMap.put("watersurface", "水面");
        mHashMap.put("indoorbasketballco", "室内篮球场");
        mHashMap.put("bowlingalley", "保龄球馆");
        mHashMap.put("classroom", "教室");
        mHashMap.put("rabbit", "兔子");
        mHashMap.put("rhinoceros", "犀牛");
        mHashMap.put("camel", "骆驼");
        mHashMap.put("tortoise", "乌龟");
        mHashMap.put("leopard", "豹子");
        mHashMap.put("giraffe", "长颈鹿");
        mHashMap.put("peacock", "孔雀");
        mHashMap.put("kangaroo", "袋鼠");
        mHashMap.put("lion", "狮子");
        mHashMap.put("motorcycle", "电动车/摩");
        mHashMap.put("aircraft", "飞机");
        mHashMap.put("train", "火车");
        mHashMap.put("ship", "轮船");
        mHashMap.put("glasses", "眼镜");
        mHashMap.put("watch", "手表");
        mHashMap.put("highwheels", "高跟鞋");
        mHashMap.put("washingmachine", "洗衣机");
        mHashMap.put("airconditioner", "空调");
        mHashMap.put("camera", "相机");
        mHashMap.put("map", "地图");
        mHashMap.put("keyboard", "键盘");
        mHashMap.put("redenvelope", "红包");
        mHashMap.put("fucharacter", "福 字");
        mHashMap.put("xicharacter", "囍 字");
        mHashMap.put("dragondance", "舞龙");
        mHashMap.put("liondance", "舞狮");
        mHashMap.put("go", "围棋");
        mHashMap.put("teddybear", "泰迪熊");
        mHashMap.put("transformer", "京剧脸谱");
        mHashMap.put("thesmurfs", "蓝精灵");
        mHashMap.put("littlepony", "小马宝莉");
        mHashMap.put("butterfly", "蝴蝶");
        mHashMap.put("ladybug", "瓢虫");
        mHashMap.put("dragonfly", "蜻蜓");
        mHashMap.put("billiardroom", "桌球房");
        mHashMap.put("meetingroom", "会议室");
        mHashMap.put("office", "办公室");
        mHashMap.put("bar", "酒吧");
        mHashMap.put("mallcourtyard", "商场中庭");
        mHashMap.put("deer", "梅花鹿");
        mHashMap.put("cathedralhall", "教堂正厅");
        mHashMap.put("bee", "蜜蜂");
        mHashMap.put("helicopter", "直升机");
        mHashMap.put("mahjong", "麻将");
        mHashMap.put("chess", "象棋");
        mHashMap.put("mcDonalds", "麦当劳");
        mHashMap.put("ornamentalfish", "观赏鱼");
        mHashMap.put("widebuildings", "广角城楼");
        mHashMap.put("other", "其他");
    }

    public void onClickPhoto(View view) {
        openGallay(RC_CHOOSE_PHOTO);
        textOriginImage.setVisibility(View.GONE);
    }

    public void onClickCamera(View view) {
        openCamera();
        textOriginImage.setVisibility(View.GONE);
    }


    public void onClickRealTime(View view) {
        ARouter.getInstance().build("/hms/SenceDetectionLiveAnalyseActivity").navigation();
    }

    private void openGallay(int request) {
        Intent intent = new Intent(Intent.ACTION_PICK, null);
        intent.setDataAndType(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "image/*");
        startActivityForResult(intent, request);
    }

    private void openCamera() {
        Intent intentToTakePhoto = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        String mTempPhotoPath = Environment.getExternalStorageDirectory() + File.separator + "photo.jpeg";
        imageUri = FileProvider.getUriForFile(this, getApplicationContext().getPackageName() + ".fileprovider", new File(mTempPhotoPath));
        intentToTakePhoto.putExtra(MediaStore.EXTRA_OUTPUT, imageUri);
        startActivityForResult(intentToTakePhoto, RC_CHOOSE_CAMERA);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode == RESULT_OK) {
            if (RC_CHOOSE_PHOTO == requestCode) {
                if (null != data && null != data.getData()) {
                    this.imageUri = data.getData();
                    showOriginImage();
                } else {
                    finish();
                }
            } else if (RC_CHOOSE_CAMERA == requestCode) {
                showOriginCamera();
            }
        } else {
            textOriginImage.setVisibility(!isPreViewShow ? View.VISIBLE : View.GONE);
        }
    }

    private void showOriginImage() {
        File file = BitmapUtils.getFileFromMediaUri(this, imageUri);
        Bitmap photoBmp = BitmapUtils.getBitmapFormUri(this, Uri.fromFile(file));
        int degree = BitmapUtils.getBitmapDegree(file.getAbsolutePath());
        originBitmap = BitmapUtils.rotateBitmapByDegree(photoBmp, degree).copy(Bitmap.Config.ARGB_8888, true);
        if (originBitmap != null) {
            Glide.with(this).load(originBitmap).into(imgPreview);
            isPreViewShow = true;
            showTextRecognition();
        } else {
            isPreViewShow = false;
        }
    }

    private void showOriginCamera() {
        try {
            Pair<Integer, Integer> targetedSize = this.getTargetSize();
            int targetWidth = targetedSize.first;
            int maxHeight = targetedSize.second;
            Bitmap bitmap = BitmapFactory.decodeStream(getContentResolver().openInputStream(imageUri));
            originBitmap = BitmapUtils.zoomImage(bitmap, targetWidth, maxHeight);
        } catch (FileNotFoundException e) {
            e.printStackTrace();
        }
        // Determine how much to scale down the image.
        Log.e(TAG, "resized image size width:" + originBitmap.getWidth() + ",height: " + originBitmap.getHeight());
        if (originBitmap != null) {
            Glide.with(this).load(originBitmap).into(imgPreview);
            isPreViewShow = true;
            showTextRecognition();
        } else {
            isPreViewShow = false;
        }
    }

    private Pair<Integer, Integer> getTargetSize() {
        Integer targetWidth;
        Integer targetHeight;
        Integer maxWidth = this.getMaxWidthOfImage();
        Integer maxHeight = this.getMaxHeightOfImage();
        targetWidth = this.isLandScape ? maxHeight : maxWidth;
        targetHeight = this.isLandScape ? maxWidth : maxHeight;
        Log.i(TAG, "height:" + targetHeight + ",width:" + targetWidth);
        return new Pair<>(targetWidth, targetHeight);
    }

    private Integer getMaxWidthOfImage() {
        if (this.maxWidthOfImage == null) {
            if (this.isLandScape) {
                this.maxWidthOfImage = ((View) this.imgPreview.getParent()).getHeight();
            } else {
                this.maxWidthOfImage = ((View) this.imgPreview.getParent()).getWidth();
            }
        }
        return this.maxWidthOfImage;
    }

    private Integer getMaxHeightOfImage() {
        if (this.maxHeightOfImage == null) {
            if (this.isLandScape) {
                this.maxHeightOfImage = ((View) this.imgPreview.getParent()).getWidth();
            } else {
                this.maxHeightOfImage = ((View) this.imgPreview.getParent()).getHeight();
            }
        }
        return this.maxHeightOfImage;
    }

    private void showTextRecognition() {
        MLFrame frame = MLFrame.fromBitmap(originBitmap);
        Task<List<MLSceneDetection>> task = analyzer.asyncAnalyseFrame(frame);
        task.addOnSuccessListener(new OnSuccessListener<List<MLSceneDetection>>() {
            public void onSuccess(List<MLSceneDetection> result) {

                if (result != null && !result.isEmpty()) {
                    SenceDetectionStillAnalyseActivity.this.displaySuccess(result);
                } else {
                    SenceDetectionStillAnalyseActivity.this.displayFailure();
                }
            }
        })
                .addOnFailureListener(new OnFailureListener() {
                    public void onFailure(Exception e) {

                        // failure.
                        if (e instanceof MLException) {
                            MLException mlException = (MLException) e;

                            int errorCode = mlException.getErrCode();

                            String errorMessage = mlException.getMessage();
                        } else {

                        }
                    }
                });
    }

    private void displaySuccess(List<MLSceneDetection> sceneInfos) {
        String str = getResources().getString(R.string.image_scene_count) + "：" + sceneInfos.size() + "\n";
        for (int i = 0; i < sceneInfos.size(); i++) {
            MLSceneDetection sceneInfo = sceneInfos.get(i);
            String result = sceneInfo.getResult().toLowerCase();
            if (mHashMap.containsKey(result)) {
                result = mHashMap.get(result);
            }
            NumberFormat fmt = NumberFormat.getPercentInstance();
            fmt.setMaximumFractionDigits(2);
            str += getResources().getString(R.string.image_scene) + "：" + result + "\n" + getResources().getString(R.string.image_score) + "：" + fmt.format(sceneInfo.getConfidence()) + "\n";
        }
        mTextView.setText(str);
    }

    private void displayFailure() {
        Toast.makeText(this.getApplicationContext(), "Fail", Toast.LENGTH_SHORT).show();
    }


    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (this.analyzer != null) {
            this.analyzer.stop();
        }

    }
}