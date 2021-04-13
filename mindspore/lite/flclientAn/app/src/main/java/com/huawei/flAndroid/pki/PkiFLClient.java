package com.huawei.flAndroid.pki;

import android.os.Build;
import android.util.Log;

import androidx.annotation.RequiresApi;

import com.google.flatbuffers.FlatBufferBuilder;
import com.huawei.flclient.FLCommunication;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectOutputStream;
import java.nio.ByteBuffer;
import java.security.cert.Certificate;
import java.security.cert.X509Certificate;
import java.util.Arrays;
import java.util.Base64;
import java.util.concurrent.TimeoutException;

import static com.huawei.flAndroid.pki.ResponsePkiVerify.SUCCEED;

public class PkiFLClient {
    private String url;
    private String flID;
    private String timeStamp;
    private String signData;
    private Certificate[] certificates;
    private final FLCommunication flCommunication;

    public PkiFLClient(String url, String flID, String timeStamp, String signData,
                       Certificate[] certificates) {
        this.flCommunication = FLCommunication.getInstance();
        try {
            this.flCommunication.setTimeOut(100);
            this.url = url;
            this.flID = flID;
            this.timeStamp = timeStamp;
            this.signData = signData;
            this.certificates = certificates;
        } catch (TimeoutException e) {
            e.printStackTrace();
        }
    }

    @RequiresApi(api = Build.VERSION_CODES.O)
    public boolean requestAsyncUpdateModel() {
        FlatBufferBuilder builder = new FlatBufferBuilder();
        int flIDOffset = builder.createString(flID);
        int timeStampOffset = builder.createString(timeStamp);
        int signDataOffset = builder.createString(signData);

        Base64.Encoder encoder = Base64.getEncoder();
        int keyAttestationOffset = builder.createString(encoder.encodeToString(serialize(certificates[0])));
        int equipCertOffset = builder.createString(encoder.encodeToString(serialize(certificates[1])));
        int equipCACertOffset = builder.createString(encoder.encodeToString(serialize(certificates[2])));
        int rootCertOffset = builder.createString(encoder.encodeToString(serialize(certificates[3])));
        int certificateChain = CertificateChain.createCertificateChain(builder, keyAttestationOffset,
                equipCertOffset, equipCACertOffset, rootCertOffset);

        VerifyData.startVerifyData(builder);
        VerifyData.addFlId(builder, flIDOffset);
        VerifyData.addTimeStamp(builder, timeStampOffset);
        VerifyData.addCertificateChain(builder, certificateChain);
        VerifyData.addSignData(builder, signDataOffset);
        int verifySendData = VerifyData.endVerifyData(builder);
        
        builder.finish(verifySendData);

        byte[] msg = builder.sizedByteArray();
        try {
            byte[] responseData = flCommunication.syncRequest(url + "/verify", msg);
            ByteBuffer buffer = ByteBuffer.wrap(responseData);
            ResponsePkiVerify responsePkiVerify = ResponsePkiVerify.getRootAsResponsePkiVerify(buffer);
            return judgeResponsePkiVerify(responsePkiVerify);
        } catch (IOException e) {
            e.printStackTrace();
            return false;
        }
    }

    private boolean judgeResponsePkiVerify(ResponsePkiVerify responsePkiVerify) {
        if (responsePkiVerify == null) {
            return false;
        }
        return responsePkiVerify.retcode() == SUCCEED;
    }

    private byte[] serialize(Object object) {
        ObjectOutputStream objectOutputStream;
        ByteArrayOutputStream byteArrayOutputStream;
        byteArrayOutputStream = new ByteArrayOutputStream();
        try {
            objectOutputStream = new ObjectOutputStream(byteArrayOutputStream);
            objectOutputStream.writeObject(object);
            return byteArrayOutputStream.toByteArray();
        } catch (IOException e) {
            e.printStackTrace();
        }
        return null;
    }
}
