package com.huawei.flclient.activity;

import android.os.Build;
import android.os.Bundle;

import androidx.annotation.RequiresApi;
import androidx.appcompat.app.AppCompatActivity;

import com.huawei.flclient.AsyncFLJob;
import com.huawei.flclient.EarlyStopMod;

public class MainActivity extends AppCompatActivity {

    private String parentPath;

    @RequiresApi(api = Build.VERSION_CODES.M)
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        this.parentPath = this.getExternalFilesDir(null).getAbsolutePath();

        AssetCopyer.copyAllAssets(this.getApplicationContext(), parentPath);
        trainUnitTest();
//        predictUnitTet();
    }

    public void trainUnitTest() {
        String url = "null";
        String flName = "null";

        String modelPath = parentPath + "/model/albert.ms";
        String flID = "null";
        int batchSize = 32;
        int epochs = 2;
        int iterations = 3;
        String trainDataset = parentPath + "/data/train/91.tsv" + "," +
                parentPath + "/data/vocab.txt" + "," +
                parentPath + "/data/label.tsv";
        String testDataset = "null";
        EarlyStopMod earlyStopMod = EarlyStopMod.valueOf("NotEarlyStop");
        boolean ifInteract = false;

        AsyncFLJob asyncFLJob = new AsyncFLJob();
        asyncFLJob.asyncFLJobRun(url, flName, modelPath, flID, batchSize, epochs,
                iterations, trainDataset, testDataset, earlyStopMod, ifInteract);
        System.out.println("======test train end=========");
    }

    public void predictUnitTet() {
        String data = "test string";
        String modelPath = parentPath + "/model/albert.ms";
        System.out.println("modelPath: "+modelPath);
        String vocal_file = parentPath + "/data/vocab.txt"; //实际为数据预处理的词典文件转化为的 String数组
        System.out.println("vocal_file: "+vocal_file);
        AsyncFLJob asyncFLJob = new AsyncFLJob();
        int label = asyncFLJob.modelInferenceSingleData(data, modelPath, vocal_file);
        System.out.println("label: "+label);
    }
}