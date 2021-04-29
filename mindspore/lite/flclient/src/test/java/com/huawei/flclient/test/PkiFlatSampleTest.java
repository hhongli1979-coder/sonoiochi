package com.huawei.flclient.test;

import com.google.flatbuffers.FlatBufferBuilder;
//import com.huawei.flclient.pki.CertificateChain;
//import com.huawei.flclient.pki.VerifySendData;

import org.junit.Assert;
import org.junit.Test;

import java.nio.ByteBuffer;

public class PkiFlatSampleTest {

//    @Test
//    public void flatSample(){
//        FlatBufferBuilder builder = new FlatBufferBuilder(1024);
//
//        int keyAttestation = builder.createString("keyAttestation");
//        int equipCert = builder.createString("equipCert");
//        int equipCACert = builder.createString("equipCACert");
//        int rootCert = builder.createString("rootCert");
//
//        int certificateChain = CertificateChain.createCertificateChain(builder, keyAttestation,
//                equipCert, equipCACert, rootCert);
//
//        int fl_id = builder.createString("fl_id");
//        int timeStamp = builder.createString("timeStamp");
//        int flIDSign = builder.createString("flIDSign");
//        int timeStampSign = builder.createString("timeStampSign");
//
//        VerifySendData.startVerifySendData(builder);
//        VerifySendData.addFlId(builder, fl_id);
//        VerifySendData.addTimeStamp(builder, timeStamp);
//        VerifySendData.addCertificateChain(builder, certificateChain);
//        VerifySendData.addFlIDSign(builder, flIDSign);
//        VerifySendData.addTimeStampSign(builder, timeStampSign);
//        int orc = VerifySendData.endVerifySendData(builder);
//
//        builder.finish(orc);
//        byte[] buf = builder.sizedByteArray();
//        ByteBuffer buffer = ByteBuffer.wrap(buf);
//
//        VerifySendData verifySendData = VerifySendData.getRootAsVerifySendData(buffer);
//        Assert.assertEquals(verifySendData.flId(), "fl_id");
//        Assert.assertEquals(verifySendData.flIDSign(), "flIDSign");
//        Assert.assertEquals(verifySendData.timeStamp(), "timeStamp");
//        Assert.assertEquals(verifySendData.timeStampSign(), "timeStampSign");
//        Assert.assertEquals(verifySendData.certificateChain().keyAttestation(), "keyAttestation");
//        Assert.assertEquals(verifySendData.certificateChain().equipCert(), "equipCert");
//        Assert.assertEquals(verifySendData.certificateChain().equipCACert(), "equipCACert");
//        Assert.assertEquals(verifySendData.certificateChain().rootCert(), "rootCert");
//    }
}
