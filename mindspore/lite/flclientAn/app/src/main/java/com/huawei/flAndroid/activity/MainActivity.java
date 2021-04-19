package com.huawei.flAndroid.activity;

import android.os.Build;
import android.os.Bundle;

import androidx.annotation.RequiresApi;
import androidx.appcompat.app.AppCompatActivity;

import com.huawei.flAndroid.pki.PkiFLClient;
import com.huawei.flAndroid.pki.PkiKeyProvider;
import com.huawei.flAndroid.utils.AssetCopyer;
import com.huawei.flclient.AsyncFLJob;
import com.huawei.flclient.EarlyStopMod;

import java.nio.charset.StandardCharsets;
import java.security.cert.Certificate;
import java.security.cert.CertificateEncodingException;
import java.util.Base64;
import java.util.UUID;

@RequiresApi(api = Build.VERSION_CODES.P)
public class MainActivity extends AppCompatActivity {

    private String parentPath;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        this.parentPath = this.getExternalFilesDir(null).getAbsolutePath();

        AssetCopyer.copyAllAssets(this.getApplicationContext(), parentPath);
        try {
//            if (!initPkiVerify()) {
//                throw new Exception("init pki verify failed");
//            }
        } catch (Exception e) {
            e.printStackTrace();
        }
        trainUnitTest();
        predictUnitTet();
    }

    private boolean initPkiVerify() throws CertificateEncodingException {
        String url = "http://127.0.0.1:8080/cert/verify";
        String fl_id = UUID.randomUUID().toString();
        String challenge = "123aaa";
        PkiKeyProvider pkiKeyProvider = PkiKeyProvider.getInstance();
        pkiKeyProvider.generatePair(fl_id, challenge);

        String timeStamp = String.valueOf(System.currentTimeMillis());
        String sourceData = fl_id + " " + timeStamp;
        byte[] signDataBytes = pkiKeyProvider.signData(fl_id, sourceData.getBytes(StandardCharsets.UTF_8));

        Certificate[] certificates = pkiKeyProvider.getCertificateChain(fl_id);
        PkiFLClient pkiFLClient = new PkiFLClient(url, fl_id, timeStamp,
                Base64.getEncoder().encodeToString(signDataBytes), certificates);
        return pkiFLClient.requestAsyncUpdateModel();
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