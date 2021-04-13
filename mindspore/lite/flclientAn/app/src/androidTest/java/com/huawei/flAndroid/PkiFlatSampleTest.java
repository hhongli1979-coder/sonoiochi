package com.huawei.flAndroid;

import com.google.flatbuffers.FlatBufferBuilder;
import com.huawei.flAndroid.pki.CertificateChain;
import com.huawei.flAndroid.pki.VerifyData;

import org.junit.Assert;
import org.junit.Test;

import java.nio.ByteBuffer;

public class PkiFlatSampleTest {

    @Test
    public void flatSample(){
        FlatBufferBuilder builder = new FlatBufferBuilder(1024);

        int keyAttestation = builder.createString("keyAttestation");
        int equipCert = builder.createString("equipCert");
        int equipCACert = builder.createString("equipCACert");
        int rootCert = builder.createString("rootCert");

        int certificateChain = CertificateChain.createCertificateChain(builder, keyAttestation,
                equipCert, equipCACert, rootCert);

        int fl_id = builder.createString("fl_id");
        int timeStamp = builder.createString("timeStamp");

        VerifyData.startVerifyData(builder);
        VerifyData.addFlId(builder, fl_id);
        VerifyData.addTimeStamp(builder, timeStamp);
        VerifyData.addCertificateChain(builder, certificateChain);
        int orc = VerifyData.endVerifyData(builder);

        builder.finish(orc);
        byte[] buf = builder.sizedByteArray();
        ByteBuffer buffer = ByteBuffer.wrap(buf);

        VerifyData verifyData = VerifyData.getRootAsVerifyData(buffer);
        Assert.assertEquals(verifyData.flId(), "fl_id");
        Assert.assertEquals(verifyData.timeStamp(), "timeStamp");
        Assert.assertEquals(verifyData.certificateChain().keyAttestation(), "keyAttestation");
        Assert.assertEquals(verifyData.certificateChain().equipCert(), "equipCert");
        Assert.assertEquals(verifyData.certificateChain().equipCACert(), "equipCACert");
        Assert.assertEquals(verifyData.certificateChain().rootCert(), "rootCert");
    }
}
