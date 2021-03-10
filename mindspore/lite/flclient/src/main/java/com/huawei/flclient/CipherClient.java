package com.huawei.flclient;
//import java.awt.*;
import java.io.IOException;
import java.io.UnsupportedEncodingException;
import java.nio.ByteBuffer;
import java.security.NoSuchAlgorithmException;
import java.security.Security;
import java.security.spec.InvalidKeySpecException;
import java.time.LocalDateTime;
import java.util.*;

import com.google.flatbuffers.FlatBufferBuilder;

import com.huawei.flclient.cipher.*;
import com.huawei.flclient.cipher.Random;
import mindspore.schema.*;
import org.omg.PortableInterceptor.SYSTEM_EXCEPTION;

import java.math.BigInteger;
import java.util.concurrent.TimeoutException;

import javax.crypto.Cipher;
import javax.xml.ws.Response;

import static java.lang.Math.min;
//import sun.misc.SharedSecrets;

//import javax.swing.*;

public class CipherClient {
    private FLCommunication flCommunication;

    private boolean ifAsync;
    private boolean use_elb;
    private String ip;
    private int port;
    private int serverNum;

    private String fl_name;
    private String fl_id;
    private final int iteration;
    private int featureSize;
    private int seedSize = 32;
    private int getKeyTimes = 0;
    private int getShareSecretTimes = 0;
    private int maxGetTimes = 5;
    private int t;                            // t-out-of-n in share secrets
    private List<byte[]> cKey = new ArrayList<>();
    private List<byte[]> sKey = new ArrayList<>();
    private byte[] b_u;
    private String nextRequestTime;

    private Map<String,ClientPublicKey> clientPublicKeyList =  new HashMap<String,ClientPublicKey>(); // restore the returned public key from server in GetExchangeKeys
    private Map<String, byte[]> s_uvKeys = new HashMap<String, byte[]>();                // restore  s_uv
    private Map<String, byte[]> c_uvKeys = new HashMap<String, byte[]>();                 // restore  c_uv
    private List<EncryptShare> clientShareList = new ArrayList<>();         // restore the share secrets which will be used in RequestShareSecrets
    private List<EncryptShare> returnShareList = new ArrayList<>();         // restore the returned share secrets  from server in GetShareSecrets
    private float[] featureMask;
    private List<String> u1ClientList = new ArrayList<>();
    private List<String> u2_uClientList = new ArrayList<>();                   // restore the clients who request success in <share secrets> except u
    private List<String> u3ClientList = new ArrayList<>();                    // restore the returned client list from server in GetClientList
    private List<DecryptShareSecrets> decryptShareSecretsList = new ArrayList<>(); // restore the decrypt share secrets which will be used in SendReconstructSecret

    // other function
    private byte[] prime;
    private KEYAgreement keyAgreement = new KEYAgreement();
    private Random random = new Random();


    public CipherClient(String fl_id, int iter, String ip, int port, int minSecretNum, byte[] prime, int featureSize, boolean ifAsync, boolean use_elb, int serverNum) {     // t: t-out-of-n
        flCommunication = FLCommunication.getInstance();
        try {
            flCommunication.setTimeOut(1200);
        } catch (TimeoutException e) {
            System.out.println("catch time out for flCommunication! ");
            e.printStackTrace();
        }
        this.fl_name = "hello";
        this.fl_id = fl_id;
        this.iteration = iter;
        this.featureSize = featureSize;  //need todo
        this.ip = ip;
        this.port = port;
        this.t = minSecretNum;
        this.ifAsync = ifAsync;
        this.use_elb = use_elb;

        this.serverNum = serverNum;
        this.prime = prime;
        this.featureMask = new float[this.featureSize];
    }

    //set private
    public void setFl_id(String fl_id) {
        this.fl_id = fl_id;
    }

    public void setNextRequestTime(String nextRequestTime) {
        this.nextRequestTime = nextRequestTime;
    }

    public void setB_u(byte[] b_u) {
        this.b_u = b_u;
    }

    public void setClientShareList(List<EncryptShare> clientShareList) { // todo generated ShareSecret: fl_id_src(u): [ShareSecret1,ShareSecret2,....]; ShareSecret1:fl_id_des(v),e_uv
        this.clientShareList.clear();
        this.clientShareList = clientShareList;
    }

    public void setFeatureMask(float[] featureMask) {
        this.featureMask = featureMask;
    }

    public void setClientList(List<String> clientList) {
        this.u3ClientList = clientList;
    }

    public void setDecryptShareSecretsList(List<DecryptShareSecrets> array) {
        this.decryptShareSecretsList.clear();
        this.decryptShareSecretsList = array;
    }

    //get private
    public String getFl_id() {
        return fl_id;
    }

    public String getNextRequestTime() {
        return nextRequestTime;
    }

    public Map<String,ClientPublicKey> getClientPublicKeyList() {
        return clientPublicKeyList;
    }

    public List<EncryptShare> getClientShareList() {
        return clientShareList;
    }

    public List<EncryptShare> getReturnShareList() {
        return returnShareList;
    }

    public float[] getFeatureMask() {
        return featureMask;
    }

    public List<String> getU3ClientList() {
        return u3ClientList;
    }

    public List<DecryptShareSecrets> getDecryptShareSecretsList() {
        return decryptShareSecretsList;
    }

    //other function
    public void genDHKeyPairs(){            // generated PublicKeys: (s_sk,s_pk)/(c_sk,c_pk)
        byte[] csk = keyAgreement.generatePrivateKey();
        byte[] cpk = keyAgreement.generatePublicKey(csk);
        byte[] ssk = keyAgreement.generatePrivateKey();
        byte[] spk = keyAgreement.generatePublicKey(ssk);
        this.cKey.add(cpk);
        this.cKey.add(csk);
        this.sKey.add(spk);
        this.sKey.add(ssk);
    }

    public void genIndividualSecret() {
        byte[] key = new byte[seedSize];
        random.GetRandomBytes(key);
        setB_u(key);
    }

    public List<ShareSecret> genSecretShares(byte[] secret) throws UnsupportedEncodingException {
        List<ShareSecret> shareSecretList = new ArrayList<>();
        int size = u1ClientList.size();

        // todo for test:
        System.out.println("[PairWiseMask] ==========test u1 clients list:============");
        System.out.print("[PairWiseMask] ");
        for (int k=0; k<size; k++) {
            System.out.print(u1ClientList.get(k) + " ");
        }
        System.out.println();


        ShareSecrets shamir = new ShareSecrets(t, size-1);
        ShareSecrets.SecretShare[] shares = shamir.split(secret,prime);
        int j = 0;
        for (int i=0; i<size; i++) {
            String v_fl_id = u1ClientList.get(i);
            if (fl_id.equals(v_fl_id)) {
                continue;
            } else {
                ShareSecret shareSecret = new ShareSecret();
                NewArray<byte[]> array = new NewArray<>();

                int index = shares[j].getNum();
                BigInteger intShare = shares[j].getShare();
                byte[] share = BaseUtil.BigInteger2byteArray(intShare);

                array.setSize(share.length);
                array.setArray(share);

                shareSecret.setFl_id(v_fl_id);
                shareSecret.setShare(array);
                shareSecret.setIndex(index);
                shareSecretList.add(shareSecret);
                j+=1;
            }
        }
        return shareSecretList;
    }

    public void genEncryptExchangedKeys() throws InvalidKeySpecException, NoSuchAlgorithmException {
        c_uvKeys.clear();
        for (String key : clientPublicKeyList.keySet()) {
            ClientPublicKey curPublicKey = clientPublicKeyList.get(key);
            String v_fl_id = curPublicKey.getFl_id();
            if (fl_id.equals(v_fl_id)) {
                continue;
            } else {
                byte[] secret1 = keyAgreement.keyAgreement(cKey.get(1), curPublicKey.getC_pk().getArray());
                byte[] salt = new byte[0];
                byte[] secret = keyAgreement.getEncryptedPassword(secret1, salt);
                c_uvKeys.put(v_fl_id, secret);
            }
        }
    }

    public void encryptShares() throws Exception {
        System.out.println("[PairWiseMask] ************** generate encrypt share secrets for RequestShareSecrets **************");
        List<EncryptShare> encryptShareList = new ArrayList<>();
        // connect s_sk_uv, b_uv, index_s, index_b  and  then Encrypt them
        List<ShareSecret> s_sk_uv = genSecretShares(sKey.get(1));
        List<ShareSecret> b_uv = genSecretShares(b_u);

        //todo for test:
        System.out.println("[PairWiseMask] **********test s_sk: ******************");
        System.out.println("[PairWiseMask] " + BaseUtil.byte2HexString(sKey.get(1)));
        System.out.println("[PairWiseMask] **********test <genSecretShares()> s_sk_uv|b_uv ******************");
        for (int k=0;k<s_sk_uv.size();k++) {
            System.out.println("[PairWiseMask] fl_id_v: "+s_sk_uv.get(k).getFl_id()+" s_sk_uv: "+BaseUtil.byte2HexString(s_sk_uv.get(k).getShare().getArray())+" index: "+s_sk_uv.get(k).getIndex());
        }
        for (int k=0;k<b_uv.size();k++) {
            System.out.println("[PairWiseMask] fl_id_v: "+b_uv.get(k).getFl_id()+" b_uv: "+BaseUtil.byte2HexString(b_uv.get(k).getShare().getArray())+" index: "+b_uv.get(k).getIndex());
        }

        for (int i=0; i<b_uv.size(); i++) {
            EncryptShare encryptShare = new EncryptShare();
            NewArray<byte[]> array = new NewArray<>();
            String v_fl_id = b_uv.get(i).getFl_id();
            byte[] s_share = s_sk_uv.get(i).getShare().getArray();
            byte[] b_share = b_uv.get(i).getShare().getArray();
            byte[] s_index = BaseUtil.Integer2byteArray(s_sk_uv.get(i).getIndex());
            byte[] b_index = BaseUtil.Integer2byteArray(b_uv.get(i).getIndex());
            byte[] allSecret = new byte[s_share.length + b_share.length + s_index.length + b_index.length + 4 ];
            allSecret[0] = (byte) s_share.length;
            allSecret[1] = (byte) b_share.length;
            allSecret[2] = (byte) s_index.length;
            allSecret[3] = (byte) b_index.length;
            System.arraycopy(s_index, 0, allSecret, 4, s_index.length);
            System.arraycopy(b_index, 0, allSecret, 4 + s_index.length, b_index.length);
            System.arraycopy(s_share, 0, allSecret, 4 + s_index.length + b_index.length, s_share.length);
            System.arraycopy(b_share, 0, allSecret, 4 + s_index.length + b_index.length + s_share.length, b_share.length);
            // encrypt:
            byte[] ivec_in = new byte[16];
            AESEncrypt aesEncrypt = new AESEncrypt(c_uvKeys.get(v_fl_id), ivec_in, "CBC");
            byte[] encrypt_data = aesEncrypt.Encrypt(c_uvKeys.get(v_fl_id), allSecret);
            array.setSize(encrypt_data.length);
            array.setArray(encrypt_data);
            encryptShare.setFl_id(v_fl_id);
            encryptShare.setShare(array);
            encryptShareList.add(encryptShare);
        }
        setClientShareList(encryptShareList);

    }

    public float[] doubleMaskingWeight() throws Exception {                   // round2:  mask model outside
        int size = u2_uClientList.size();

        // todo for test:
        System.out.println("[PairWiseMask] ==========test u2_u clients list:============");
        System.out.print("[PairWiseMask] ");
        for (int k=0; k<size; k++) {
            System.out.print(u2_uClientList.get(k) + " ");
        }
        System.out.println();

        //todo for test:
        System.out.println("[PairWiseMask] **********test  noise_suv :******************");


        List<Float> noise_b_u = new ArrayList<>();
        random.RandomAESCTR(noise_b_u, featureSize, b_u);

        float[] mask = new float[featureSize];
        for (int i=0; i<size; i++) {
            String v_fl_id = u2_uClientList.get(i);
            ClientPublicKey curPublicKey = clientPublicKeyList.get(v_fl_id);
            if (fl_id.equals(v_fl_id)) {
                continue;
            } else {
                byte[] salt = new byte[0];
                byte[] secret1 = keyAgreement.keyAgreement(sKey.get(1), curPublicKey.getS_pk().getArray());
                byte[] secret = keyAgreement.getEncryptedPassword(secret1, salt);
                s_uvKeys.put(v_fl_id, secret);
                List<Float> noise_s_uv = new ArrayList<>();
                random.RandomAESCTR(noise_s_uv, featureSize, secret);

                int sign;
                if (fl_id.compareTo(v_fl_id) > 0)
                    sign = 1 ;
                else
                    sign = -1;

                //todo test:
                System.out.println("[PairWiseMask] fl_id_u: "+fl_id+" fl_id_v: "+v_fl_id);
                System.out.print("[PairWiseMask] ");
                int tag =0;
                for (int j=0; j<noise_s_uv.size(); j++) {
                    mask[j] = mask[j] + sign * noise_s_uv.get(j);

                    // todo test:

                    if (tag<10) {
                        System.out.print(sign * noise_s_uv.get(j) + " ");
                        tag+=1;
                    }
                }
                //todo test:
                System.out.println();

            }
        }
        for (int j=0; j<noise_b_u.size(); j++) {
            mask[j] = mask[j] + noise_b_u.get(j);
        }

        // todo test:
        System.out.println("[PairWiseMask] **********test <noise_bu> :******************");
        System.out.print("[PairWiseMask] ");
        for (int s=0;s<min(10,noise_b_u.size());s++) {
            System.out.print(noise_b_u.get(s)+" ");
        }
        System.out.println();

        setFeatureMask(mask);
        System.out.println("[PairWiseMask] **********test <genMaskExchangedKeys()> s_uv ******************");
        for (String key : s_uvKeys.keySet()) {
            System.out.println("[PairWiseMask] fl_id_v: "+key+ "  s_uv: "+BaseUtil.byte2HexString(s_uvKeys.get(key)));
        }
        System.out.println("[PairWiseMask] **********test <doubleMaskingWeight()> mask ******************");
        System.out.print("[PairWiseMask] ");
        for (int k =0; k<min(10,featureMask.length);k++) {
            System.out.print(featureMask[k]+" ");
        }
        System.out.println();

        return mask;
    }

    public void decryptSecretShares() throws Exception {
        //decrypt Secret and restore: fl_id_v s_sk_vu b_vu index_b index_s
        List<DecryptShareSecrets> decryptSecretsList = new ArrayList<>();
        int size = returnShareList.size();
        for (int i = 0; i < size; i++) {
            DecryptShareSecrets decryptShareSecrets = new DecryptShareSecrets();
            EncryptShare encryptShare = returnShareList.get(i);
            String v_fl_id = encryptShare.getFl_id();
            byte[] share = encryptShare.getShare().getArray();
            //decrypt:
            byte[] ivec_in = new byte[16];
            AESEncrypt aesEncrypt = new AESEncrypt(c_uvKeys.get(v_fl_id), ivec_in, "CBC");
            byte[] decryptShare = aesEncrypt.Decrypt(c_uvKeys.get(v_fl_id), share);
            int s_size = (int) decryptShare[0];
            int b_size = (int) decryptShare[1];
            int s_index_len = (int) decryptShare[2];
            int b_index_len = (int) decryptShare[3];
            int s_index = BaseUtil.byteArray2Integer(Arrays.copyOfRange(decryptShare,4, 4 + s_index_len));
            int b_index = BaseUtil.byteArray2Integer(Arrays.copyOfRange(decryptShare,4 + s_index_len, 4 + s_index_len +  b_index_len));
            byte[] s_sk_uv = Arrays.copyOfRange(decryptShare,4 + s_index_len +  b_index_len, 4 + s_index_len +  b_index_len + s_size);
            byte[] b_uv = Arrays.copyOfRange(decryptShare,4 + s_index_len +  b_index_len + s_size, 4 + s_index_len +  b_index_len + s_size + b_size);

            NewArray<byte[]> s_sk_vu = new NewArray<>();
            s_sk_vu.setSize(s_size);
            s_sk_vu.setArray(s_sk_uv);
            NewArray b_vu  = new NewArray();
            b_vu.setSize(b_size);
            b_vu.setArray(b_uv);
            // restore:
            decryptShareSecrets.setFl_id(v_fl_id);
            decryptShareSecrets.setS_sk_vu(s_sk_vu);
            decryptShareSecrets.setB_vu(b_vu);
            decryptShareSecrets.setIndex_s(s_index);
            decryptShareSecrets.setIndex_b(b_index);
            decryptSecretsList.add(decryptShareSecrets);
        }
        setDecryptShareSecretsList(decryptSecretsList);

    }

    public void sleep(long millis) {
        try {
            Thread.sleep(millis);                 //1000 milliseconds is one second.
        } catch(InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
    }

    public NewArray<byte[]> byteToArray( ByteBuffer buf, int size) {
        NewArray<byte[]> newArray = new NewArray<>();
        newArray.setSize(size);
        byte[] array = new byte[size];
        for (int i=0; i<size; i++) {
            byte word = buf.get();
            array[i]= word;
        }
        newArray.setArray(array);
        return newArray;
    }


    //round0: for requestExchangeKeys
    public FLClientStatus requestExchangeKeys() {
        System.out.println("[PairWiseMask] ==============request fl_id: "+fl_id+"==============");
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[PairWiseMask] ==============requestExchangeKeys url: "+url+"==============");
        genDHKeyPairs();

        // todo for test:
        System.out.println("[PairWiseMask] **********test <genDHKeyPairs()> (s_sk,s_pk)/(c_sk,c_pk) ******************");
        System.out.println("[PairWiseMask] s_sk: "+ BaseUtil.byte2HexString(sKey.get(1)));
        System.out.println("[PairWiseMask] s_pk: "+ BaseUtil.byte2HexString(sKey.get(0)));
        System.out.println("[PairWiseMask] c_sk: "+ BaseUtil.byte2HexString(cKey.get(1)));
        System.out.println("[PairWiseMask] c_pk: "+ BaseUtil.byte2HexString(cKey.get(0)));

        byte[] c_pk = cKey.get(0);
        byte[] s_pk = sKey.get(0);
        FlatBufferBuilder fbbuilder = new FlatBufferBuilder();
        int id = fbbuilder.createString(fl_id);
        int cpk = RequestExchangeKeys.createCPkVector(fbbuilder, c_pk);
        int spk = RequestExchangeKeys.createSPkVector(fbbuilder, s_pk);
        String dateTime = LocalDateTime.now().toString();
        int time = fbbuilder.createString(dateTime);
        int exchangeKeysRoot = RequestExchangeKeys.createRequestExchangeKeys(fbbuilder, id, cpk, spk, iteration, time);
        fbbuilder.finish(exchangeKeysRoot);
        byte[] msg = fbbuilder.sizedByteArray();
        if (ifAsync) {
            try {
                flCommunication.asyncRequest(url + "/exchangeKeys", msg, new IAsyncCallBack() {
                    @Override
                    public FLClientStatus onFailure(IOException exception) {
                        exception.printStackTrace();
                        return FLClientStatus.FAILED;
                    }

                    @Override
                    public FLClientStatus onResponse(byte[] msg) {
                        ByteBuffer buffer = ByteBuffer.wrap(msg);
                        ResponseExchangeKeys responseExchangeKeys = ResponseExchangeKeys.getRootAsResponseExchangeKeys(buffer);
                        FLClientStatus status = judgeRequestExchangeKeys(responseExchangeKeys);
                        return status;
                    }
                });
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;

            }
        } else {
            try{
                byte[] responseData =  flCommunication.syncRequest(url + "/exchangeKeys", msg);
                ByteBuffer buffer = ByteBuffer.wrap(responseData);
                ResponseExchangeKeys responseExchangeKeys = ResponseExchangeKeys.getRootAsResponseExchangeKeys(buffer);
                FLClientStatus status = judgeRequestExchangeKeys(responseExchangeKeys);
                return status;
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }

        }

        return FLClientStatus.SUCCESS;
    }

    public FLClientStatus judgeRequestExchangeKeys(ResponseExchangeKeys bufData){
        int retcode = bufData.retcode();
        System.out.println("[PairWiseMask] **************the response of RequestExchangeKeys**************");
        System.out.println("[PairWiseMask] return code: " + retcode);
        System.out.println("[PairWiseMask] reason: " + bufData.reason());
        System.out.println("[PairWiseMask] current iteration in server: " + bufData.iteration());
        System.out.println("[PairWiseMask] next request time: " + bufData.nextReqTime());
        switch(retcode) {
            case(ResponseCode.RepeatRequest):
            case(ResponseCode.SucNotReady):
                System.out.println("[PairWiseMask] RequestExchangeKeys success");
                return FLClientStatus.SUCCESS;
            case(ResponseCode.OutOfTime):
                // todo : jump to StartFlJob
                System.out.println("[PairWiseMask] RequestExchangeKeys out of time: need wait and request startFLJob again");
                setNextRequestTime(bufData.nextReqTime());
                return FLClientStatus.RESTRAT;
            case(ResponseCode.RequestError):
            case(ResponseCode.SystemError):
                System.out.println("[PairWiseMask] catch RequestError or SystemError in RequestExchangeKeys");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[PairWiseMask] un sloved error code in RequestExchangeKeys");
                return FLClientStatus.FAILED;
        }
    }

    //round0: for getExchangeKeys
    public FLClientStatus getExchangeKeys() {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[PairWiseMask] ==============getExchangeKeys url: "+url+"==============");
        FlatBufferBuilder fbbuilder = new FlatBufferBuilder();
        int id = fbbuilder.createString(fl_id);
        String dateTime = LocalDateTime.now().toString();
        int time = fbbuilder.createString(dateTime);
        int getexchangeKeysRoot = GetExchangeKeys.createGetExchangeKeys(fbbuilder, id, iteration, time);
        fbbuilder.finish(getexchangeKeysRoot);
        byte[] msg = fbbuilder.sizedByteArray();
        if (ifAsync) {
            try {
                flCommunication.asyncRequest(url + "/getKeys", msg, new IAsyncCallBack() {
                    @Override
                    public FLClientStatus onFailure(IOException exception) {
                        exception.printStackTrace();
                        return FLClientStatus.FAILED;
                    }

                    @Override
                    public FLClientStatus onResponse(byte[] msg) {
                        ByteBuffer buffer = ByteBuffer.wrap(msg);
                        ReturnExchangeKeys returnExchangeKeys = ReturnExchangeKeys.getRootAsReturnExchangeKeys(buffer);
                        FLClientStatus status = judgeGetExchangeKeys(returnExchangeKeys);
                        return status;
                    }
                });
            }catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }
        } else {
            try{
                byte[] responseData =  flCommunication.syncRequest(url + "/getKeys", msg);
                ByteBuffer buffer = ByteBuffer.wrap(responseData);
                ReturnExchangeKeys returnExchangeKeys = ReturnExchangeKeys.getRootAsReturnExchangeKeys(buffer);
                FLClientStatus status = judgeGetExchangeKeys(returnExchangeKeys);
                return status;
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }

        }
        return FLClientStatus.SUCCESS;
    }

    public FLClientStatus judgeGetExchangeKeys(ReturnExchangeKeys bufData){
        int retcode = bufData.retcode();
        System.out.println("[PairWiseMask] **************the response of GetExchangeKeys**************");
        System.out.println("[PairWiseMask] return code: " + retcode);
        System.out.println("[PairWiseMask] current iteration in server: " + bufData.iteration());
        System.out.println("[PairWiseMask] next request time: " + bufData.nextReqTime());
        switch(retcode) {
            case(ResponseCode.SUCCEED):
                System.out.println("[PairWiseMask] GetExchangeKeys success");
                clientPublicKeyList.clear();
                u1ClientList.clear();
                int length = bufData.remotePublickeysLength();
                for (int i=0; i<length; i++){
                    ClientPublicKey publicKey = new ClientPublicKey();
                    String srcFlId = bufData.remotePublickeys(i).flId();
                    publicKey.setFl_id(srcFlId);
                    ByteBuffer bufCpk = bufData.remotePublickeys(i).cPkAsByteBuffer();
                    int sizeCpk =  bufData.remotePublickeys(i).cPkLength();
                    ByteBuffer bufSpk = bufData.remotePublickeys(i).sPkAsByteBuffer();
                    int sizeSpk = bufData.remotePublickeys(i).sPkLength();
                    publicKey.setC_pk(byteToArray(bufCpk, sizeCpk));
                    publicKey.setS_pk(byteToArray(bufSpk, sizeSpk));
                    clientPublicKeyList.put(srcFlId,publicKey);
                    u1ClientList.add(srcFlId);
                }

                // todo test
                int size = clientPublicKeyList.size();
                if (size!=0){
                    System.out.println("[PairWiseMask] for test: the returned client public key from server after<GetExchangeKeys>: ");
                    for(String key:clientPublicKeyList.keySet() ){
                        System.out.println("[PairWiseMask] fl_id: "+clientPublicKeyList.get(key).getFl_id()+"  c_pk: "+BaseUtil.byte2HexString(clientPublicKeyList.get(key).getC_pk().getArray())+"  s_pk: "+BaseUtil.byte2HexString(clientPublicKeyList.get(key).getS_pk().getArray()));
                    }
                }
                return FLClientStatus.SUCCESS;
            case(ResponseCode.SucNotReady):
                System.out.println("[PairWiseMask] server is not ready now, need wait and request GetExchangeKeys again!");
                return FLClientStatus.WAIT;
            case(ResponseCode.OutOfTime):
                // todo : jump to StartFlJob
                System.out.println("[PairWiseMask] GetExchangeKeys out of time: need wait and request startFLJob again");
                setNextRequestTime(bufData.nextReqTime());
                return FLClientStatus.RESTRAT;
            case(ResponseCode.RequestError):
            case(ResponseCode.SystemError):
                System.out.println("[PairWiseMask] catch SucNotMatch or SystemError in GetExchangeKeys");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[PairWiseMask] un sloved error code in GetExchangeKeys");
                return FLClientStatus.FAILED;
        }
    }

    //round1: for requestShareSecrets
    public FLClientStatus requestShareSecrets() throws Exception {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[PairWiseMask] ==============requestShareSecrets url: "+url+"==============");
        genIndividualSecret();  // b_u
        genEncryptExchangedKeys(); //c_uv
        encryptShares();  //  s_sk_uv+b_uv--> e_uv

        // todo for test:
        System.out.println("[PairWiseMask] **********test <genIndividualSecret()> b_u ******************");
        System.out.println("[PairWiseMask] b_u: "+BaseUtil.byte2HexString(b_u));
        System.out.println("[PairWiseMask] **********test <genEncryptExchangedKeys()> c_uv ******************");
        for (String key : c_uvKeys.keySet()) {
            System.out.println("[PairWiseMask] fl_id_v: "+key+ "  c_uv: "+ BaseUtil.byte2HexString(c_uvKeys.get(key)));
        }
        System.out.println("[PairWiseMask] **********test <encryptShares()> e_uv ******************");
        for (int k =0; k<clientShareList.size();k++) {
            System.out.println("[PairWiseMask] fl_id_v: "+clientShareList.get(k).getFl_id()+ "  e_uv: "+BaseUtil.byte2HexString(clientShareList.get(k).getShare().getArray()));
        }

        FlatBufferBuilder fbbuilder = new FlatBufferBuilder();
        int id = fbbuilder.createString(fl_id);
        String dateTime = LocalDateTime.now().toString();
        int time = fbbuilder.createString(dateTime);
        int clientShareSize = clientShareList.size();
        if (clientShareSize <= 0) {
            System.out.println("[PairWiseMask] encrypt_shares is not ready now!");
            sleep(200);
            FLClientStatus status = requestShareSecrets();
            return status;
        } else {
            int[] add = new int[clientShareSize];
            for (int i = 0; i < clientShareSize; i++) {
                int fl_id = fbbuilder.createString(clientShareList.get(i).getFl_id());
                int share_secret = ClientShare.createShareVector(fbbuilder, clientShareList.get(i).getShare().getArray());
                ClientShare.startClientShare(fbbuilder);
                ClientShare.addFlId(fbbuilder, fl_id);
                ClientShare.addShare(fbbuilder, share_secret);
                int clientShareRoot = ClientShare.endClientShare(fbbuilder);
                add[i] = clientShareRoot;
            }
            int encrypted_shares = RequestShareSecrets.createEncryptedSharesVector(fbbuilder, add);
            int requestShareSecretsRoot = RequestShareSecrets.createRequestShareSecrets(fbbuilder, id, encrypted_shares, iteration, time);
            fbbuilder.finish(requestShareSecretsRoot);
            byte[] msg = fbbuilder.sizedByteArray();
            if (ifAsync) {
                try {
                    flCommunication.asyncRequest(url + "/shareSecrets", msg, new IAsyncCallBack() {
                        @Override
                        public FLClientStatus onFailure(IOException exception) {
                            exception.printStackTrace();
                            return FLClientStatus.FAILED;
                        }

                        @Override
                        public FLClientStatus onResponse(byte[] msg) {
                            ByteBuffer buffer = ByteBuffer.wrap(msg);
                            ResponseShareSecrets responseShareSecrets = ResponseShareSecrets.getRootAsResponseShareSecrets(buffer);
                            FLClientStatus status = judgeRequestShareSecrets(responseShareSecrets);
                            return status;
                        }
                    });
                } catch (Exception e) {
                    e.printStackTrace();
                    return FLClientStatus.FAILED;
                }
            } else {
                try {
                    byte[] responseData = flCommunication.syncRequest(url + "/shareSecrets", msg);
                    ByteBuffer buffer = ByteBuffer.wrap(responseData);
                    ResponseShareSecrets responseShareSecrets = ResponseShareSecrets.getRootAsResponseShareSecrets(buffer);
                    FLClientStatus status = judgeRequestShareSecrets(responseShareSecrets);
                    return status;
                } catch (Exception e) {
                    e.printStackTrace();
                    return FLClientStatus.FAILED;
                }

            }
        }

        return FLClientStatus.SUCCESS;
    }

    public FLClientStatus judgeRequestShareSecrets(ResponseShareSecrets bufData) {
        int retcode = bufData.retcode();
        System.out.println("[PairWiseMask] **************the response of RequestShareSecrets**************");
        System.out.println("[PairWiseMask] return code: " + retcode);
        System.out.println("[PairWiseMask] reason: " + bufData.reason());
        System.out.println("[PairWiseMask] current iteration in server: " + bufData.iteration());
        System.out.println("[PairWiseMask] next request time: " + bufData.nextReqTime());
        switch(retcode) {
            case(ResponseCode.RepeatRequest):
            case(ResponseCode.SucNotReady):
                System.out.println("[PairWiseMask] RequestShareSecrets success");
                return FLClientStatus.SUCCESS;
            case(ResponseCode.OutOfTime):
                // todo : jump to StartFlJob
                System.out.println("[PairWiseMask] RequestShareSecrets out of time: need wait and request startFLJob again");
                setNextRequestTime(bufData.nextReqTime());
                return FLClientStatus.RESTRAT;
            case(ResponseCode.RequestError):
            case(ResponseCode.SystemError):
                System.out.println("[PairWiseMask] catch SucNotMatch or SystemError in RequestShareSecrets");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[PairWiseMask] un sloved error code in RequestShareSecrets");
                return FLClientStatus.FAILED;
        }
    }

    // for get share secrets
    public FLClientStatus getShareSecrets() {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[PairWiseMask] ==============getShareSecrets url: "+url+"==============");
        FlatBufferBuilder fbbuilder = new FlatBufferBuilder();
        int id = fbbuilder.createString(fl_id);
        String dateTime = LocalDateTime.now().toString();
        int time = fbbuilder.createString(dateTime);
        int getShareSecrets = GetShareSecrets.createGetShareSecrets(fbbuilder, id, iteration, time);
        fbbuilder.finish(getShareSecrets);
        byte[] msg = fbbuilder.sizedByteArray();
        if (ifAsync) {
            try {
                flCommunication.asyncRequest(url + "/getSecrets", msg, new IAsyncCallBack() {
                    @Override
                    public FLClientStatus onFailure(IOException exception) {
                        exception.printStackTrace();
                        return FLClientStatus.FAILED;
                    }

                    @Override
                    public FLClientStatus onResponse(byte[] msg) {
                        ByteBuffer buffer = ByteBuffer.wrap(msg);
                        ReturnShareSecrets returnShareSecrets = ReturnShareSecrets.getRootAsReturnShareSecrets(buffer);
                        FLClientStatus status = judgeGetShareSecrets(returnShareSecrets);
                        return status;
                    }
                });
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }
        } else {
            try {
                byte[] responseData = flCommunication.syncRequest(url + "/getSecrets", msg);
                ByteBuffer buffer = ByteBuffer.wrap(responseData);
                ReturnShareSecrets returnShareSecrets = ReturnShareSecrets.getRootAsReturnShareSecrets(buffer);
                FLClientStatus status = judgeGetShareSecrets(returnShareSecrets);
                return status;
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }
        }
        return FLClientStatus.SUCCESS;
    }

    public FLClientStatus judgeGetShareSecrets(ReturnShareSecrets bufData) {
        int retcode = bufData.retcode();
        System.out.println("[PairWiseMask] **************the response of GetShareSecrets**************");
        System.out.println("[PairWiseMask] return code: " + retcode);
        System.out.println("[PairWiseMask] current iteration in server: " + bufData.iteration());
        System.out.println("[PairWiseMask] next request time: " + bufData.nextReqTime());
        System.out.println("[PairWiseMask] the size of encrypted_shares: " + bufData.encryptedSharesLength());
        switch(retcode) {
            case(ResponseCode.SUCCEED):
                System.out.println("[PairWiseMask] GetShareSecrets success");
                returnShareList.clear();
                u2_uClientList.clear();
                int length = bufData.encryptedSharesLength();
                for (int i=0; i<length; i++){
                    EncryptShare shareSecret = new EncryptShare();
                    shareSecret.setFl_id(bufData.encryptedShares(i).flId());
                    ByteBuffer bufShare = bufData.encryptedShares(i).shareAsByteBuffer();
                    int sizeShare = bufData.encryptedShares(i).shareLength();
                    shareSecret.setShare(byteToArray(bufShare, sizeShare));
                    returnShareList.add(shareSecret);
                    u2_uClientList.add(bufData.encryptedShares(i).flId());
                }

                // todo test
                int size = returnShareList.size();
                System.out.println("[PairWiseMask] for test: the returned share secrets from server after <GetShareSecrets>");
                for (int k =0; k<size; k++) {
                    System.out.println("[PairWiseMask] fl_id_src: "+ returnShareList.get(k).getFl_id()+"  share: "+ BaseUtil.byte2HexString(returnShareList.get(k).getShare().getArray()));
                }

                return FLClientStatus.SUCCESS;
            case(ResponseCode.SucNotReady):
                System.out.println("[PairWiseMask] server is not ready now, need wait and request GetShareSecrets again!");
                return FLClientStatus.WAIT;
            case(ResponseCode.OutOfTime):
                // todo : jump to StartFlJob
                System.out.println("[PairWiseMask] GetShareSecrets out of time: need wait and request startFLJob again");
                setNextRequestTime(bufData.nextReqTime());
                return FLClientStatus.RESTRAT;
            case(ResponseCode.RequestError):
            case(ResponseCode.SystemError):
                System.out.println("[PairWiseMask] catch SucNotMatch or SystemError in GetShareSecrets");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[PairWiseMask] un sloved error code in GetShareSecrets");
                return FLClientStatus.FAILED;
        }
    }


    //round3: for get client list
    public FLClientStatus getClientList() {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[PairWiseMask] ==============getClientList url: "+url+"==============");
        FlatBufferBuilder builder = new FlatBufferBuilder();
        int id = builder.createString(fl_id);
        String dateTime = LocalDateTime.now().toString();
        int time = builder.createString(dateTime);
        int clientListRoot = GetClientList.createGetClientList(builder, id, iteration, time);
        builder.finish(clientListRoot);
        byte[] msg = builder.sizedByteArray();
        if (ifAsync) {
            try {
                flCommunication.asyncRequest(url + "/getClientList", msg, new IAsyncCallBack() {

                    @Override
                    public FLClientStatus onFailure(IOException exception) {
                        exception.printStackTrace();
                        return FLClientStatus.FAILED;
                    }

                    @Override
                    public FLClientStatus onResponse(byte[] msg) {
                        ByteBuffer buffer = ByteBuffer.wrap(msg);
                        ReturnClientList clientListRsp = ReturnClientList.getRootAsReturnClientList(buffer);
                        FLClientStatus status = judgeGetClientList(clientListRsp);
                        return status;
                    }
                });
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }
        } else {
            try {
                byte[] responseData = flCommunication.syncRequest(url + "/getClientList", msg);
                ByteBuffer buffer = ByteBuffer.wrap(responseData);
                ReturnClientList clientListRsp = ReturnClientList.getRootAsReturnClientList(buffer);
                FLClientStatus status = judgeGetClientList(clientListRsp);
                return status;
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }
        }
        return FLClientStatus.SUCCESS;
    }

    public FLClientStatus judgeGetClientList(ReturnClientList bufData){
        int retcode = bufData.retcode();
        System.out.println("[PairWiseMask] **************the response of GetClientList**************");
        System.out.println("[PairWiseMask] return code: " + retcode);
        System.out.println("[PairWiseMask] reason: " + bufData.reason());
        System.out.println("[PairWiseMask] current iteration in server: " + bufData.iteration());
        System.out.println("[PairWiseMask] next request time: " + bufData.nextReqTime());
        System.out.println("[PairWiseMask] the size of clients: " + bufData.clientsLength());
        FLClientStatus status;
        switch(retcode) {
            case(ResponseCode.SUCCEED):
                System.out.println("[PairWiseMask] GetClientList success");
                u3ClientList.clear();
                int clientSize = bufData.clientsLength();
                for (int i=0; i<clientSize; i++) {
                    String curFlId = bufData.clients(i);
                    u3ClientList.add(curFlId);
                }

                // for test
                List<String> clientList = getU3ClientList();
                int size = clientList.size();
                if(size!=0) {
                    System.out.println("[PairWiseMask] for test: the returned u3_client_list form server after <GetClientList>");
                    System.out.print("[PairWiseMask] ");
                    for(int j=0;j<size;j++){
                        System.out.print(clientList.get(j)+"  ");
                    }
                    System.out.println();
                }
                try {
                    decryptSecretShares();
                }  catch (Exception e) {
                    e.printStackTrace();
                    return FLClientStatus.FAILED;
                }
                status = sendReconstructSecret();
                return status;
            case(ResponseCode.SucNotReady):
                System.out.println("[PairWiseMask] server is not ready now, need wait and request GetClientList again!");
                return FLClientStatus.WAIT;
            case(ResponseCode.OutOfTime):
                // todo : jump to StartFlJob
                System.out.println("[PairWiseMask] GetClientList out of time: need wait and request startFLJob again");
                setNextRequestTime(bufData.nextReqTime());
                return FLClientStatus.RESTRAT;
            case(ResponseCode.RequestError):
            case(ResponseCode.SystemError):
                System.out.println("[PairWiseMask] catch SucNotMatch or SystemError in GetClientList");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[PairWiseMask] un sloved error code in GetClientList");
                return FLClientStatus.FAILED;
        }
    }

    // for send reconstruct secret
    public FLClientStatus sendReconstructSecret() {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[PairWiseMask] ==============sendReconstructSecret url: "+url+"==============");
        FlatBufferBuilder builder = new FlatBufferBuilder();
        int desFlId = builder.createString(fl_id);
        String dateTime = LocalDateTime.now().toString();
        int time = builder.createString(dateTime);
        int shareSecretsSize = decryptShareSecretsList.size();
        if (shareSecretsSize <= 0) {
            System.out.println("[PairWiseMask] request failed: the decryptShareSecretsList is null, please waite.");
            return FLClientStatus.FAILED;                   //todo
        } else {
            int[] decryptShareList = new int[shareSecretsSize];
            for (int i=0; i<shareSecretsSize; i++) {
                DecryptShareSecrets decryptShareSecrets = decryptShareSecretsList.get(i);
                String srcFlId = decryptShareSecrets.getFl_id();
                byte[] share;
                int index;
                if (u3ClientList.contains(srcFlId)) {
                    share = decryptShareSecrets.getB_vu().getArray();      // srcFlId is in U_3
                    index = decryptShareSecrets.getIndex_b();
                } else {
                    share = decryptShareSecrets.getS_sk_vu().getArray();   // srcFlId is not in U_3
                    index = decryptShareSecrets.getIndex_s();
                }
                int fbsSrcFlId = builder.createString(srcFlId);
                int fbsShare = ClientShare.createShareVector(builder, share);
                int clientShare = ClientShare.createClientShare(builder, fbsSrcFlId, fbsShare, index);
                decryptShareList[i] = clientShare;
            }

            int reconstructShareSecrets = SendReconstructSecret.createReconstructSecretSharesVector(builder, decryptShareList);
            int reconstructSecretRoot = SendReconstructSecret.createSendReconstructSecret(builder, desFlId, reconstructShareSecrets, iteration, time);
            builder.finish(reconstructSecretRoot);
            byte[] msg = builder.sizedByteArray();

            // todo for test:  decryptShareList
            System.out.println("[PairWiseMask] for test: the sent data <reconstruct_secret_shares> for <sendReconstructSecret>");
            ByteBuffer buf = ByteBuffer.wrap(msg);
            SendReconstructSecret data = SendReconstructSecret.getRootAsSendReconstructSecret(buf);
            System.out.println("[PairWiseMask] fl_id_u: "+data.flId());
            int lenData = data.reconstructSecretSharesLength();
            for (int k=0; k<lenData; k++){
                ByteBuffer clientShare = data.reconstructSecretShares(k).shareAsByteBuffer();
                int share_size = data.reconstructSecretShares(k).shareLength();
                int index = data.reconstructSecretShares(k).index();
                NewArray<byte[]> byteArray = byteToArray(clientShare, share_size);
                System.out.println("[PairWiseMask] fl_id_v: "+ data.reconstructSecretShares(k).flId()+"  string : "+BaseUtil.byte2HexString(byteArray.getArray())+" index: "+index);
            }

            if (ifAsync) {
                try {
                    flCommunication.asyncRequest(url + "/reconstructSecrets", msg, new IAsyncCallBack() {

                        @Override
                        public FLClientStatus onFailure(IOException exception) {
                            exception.printStackTrace();
                            return FLClientStatus.FAILED;
                        }

                        @Override
                        public FLClientStatus onResponse(byte[] msg) {
                            ByteBuffer buffer = ByteBuffer.wrap(msg);
                            ReconstructSecret reconstructSecretRsp = ReconstructSecret.getRootAsReconstructSecret(buffer);
                            FLClientStatus status = judgeSendReconstructSecrets(reconstructSecretRsp);
                            return status;
                        }

                    });
                } catch (Exception e) {
                    System.out.println("[PairWiseMask] un sloved error code in reconstruct");
                    e.printStackTrace();
                    return FLClientStatus.FAILED;
                }
            } else {
                try {
                    byte[] responseData = flCommunication.syncRequest(url + "/reconstructSecrets", msg);
                    ByteBuffer buffer = ByteBuffer.wrap(responseData);
                    ReconstructSecret reconstructSecretRsp = ReconstructSecret.getRootAsReconstructSecret(buffer);
                    FLClientStatus status = judgeSendReconstructSecrets(reconstructSecretRsp);
                    return status;
                } catch (Exception e) {
                    System.out.println("[PairWiseMask] un sloved error code in reconstruct");
                    e.printStackTrace();
                    return FLClientStatus.FAILED;
                }
            }
        }
        return FLClientStatus.SUCCESS;
    }

    public FLClientStatus judgeSendReconstructSecrets(ReconstructSecret bufData){
        int retcode = bufData.retcode();
        System.out.println("[PairWiseMask] **************the response of SendReconstructSecrets**************");
        System.out.println("[PairWiseMask] return code: " + retcode);
        System.out.println("[PairWiseMask] reason: " + bufData.reason());
        System.out.println("[PairWiseMask] current iteration in server: " + bufData.iteration());
        System.out.println("[PairWiseMask] next request time: " + bufData.nextReqTime());
        switch(retcode) {
            case(ResponseCode.SUCCEED):
            case(ResponseCode.SucNotReady):
            case(ResponseCode.RepeatRequest):
                System.out.println("[PairWiseMask] ReconstructSecrets success");
                return FLClientStatus.SUCCESS;
            case(ResponseCode.OutOfTime):
                // todo : jump to StartFlJob
                System.out.println("[PairWiseMask] SendReconstructSecrets out of time: need wait and request startFLJob again");
                setNextRequestTime(bufData.nextReqTime());
                return FLClientStatus.RESTRAT;
            case(ResponseCode.RequestError):
            case(ResponseCode.SystemError):
                System.out.println("[PairWiseMask] catch SucNotMatch or SystemError in SendReconstructSecrets");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[PairWiseMask] un sloved error code in SendReconstructSecrets");
                return FLClientStatus.FAILED;
        }
    }


    public FLClientStatus exchangeKeys() {
        System.out.println("[PairWiseMask] ==================== round0: RequestExchangeKeys+GetExchangeKeys ======================");
        FLClientStatus curStatus;
        // RequestExchangeKeys
        {
            curStatus = requestExchangeKeys();
            while (curStatus == FLClientStatus.WAIT) {
                curStatus = requestExchangeKeys();
            }
            if(curStatus != FLClientStatus.SUCCESS) {
                return curStatus;                         // failed, restart
            }
       }

       // GetExchangeKeys
        {
            curStatus = getExchangeKeys();
            while (curStatus == FLClientStatus.WAIT) {
                curStatus = getExchangeKeys();
            }
            if(curStatus != FLClientStatus.SUCCESS) {
                return curStatus;                         // failed, restart
            }
        }
    return curStatus;     // success
    }


    public FLClientStatus shareSecrets() throws Exception {
        System.out.println("[PairWiseMask] ==================== round1: RequestShareSecrets+GetShareSecrets ======================");
        FLClientStatus curStatus;
        // RequestShareSecrets
        {
            curStatus = requestShareSecrets();
            while (curStatus == FLClientStatus.WAIT) {
                sleep(300);
                curStatus = requestShareSecrets();
            }
            if(curStatus != FLClientStatus.SUCCESS) {
                return curStatus;                         // failed, restart
            }
        }

        // GetShareSecrets
        {
            curStatus = getShareSecrets();
            while (curStatus == FLClientStatus.WAIT) {
                sleep(300);
                curStatus = getShareSecrets();
            }
            if(curStatus != FLClientStatus.SUCCESS) {
                return curStatus;                         // failed, restart
            }
        }
        return curStatus;     // success

    }


    public FLClientStatus reconstructSecrets() {
        System.out.println("[PairWiseMask] =================== round3: GetClientList+SendReconstructSecret ========================");
        FLClientStatus curStatus;
        // GetClientList
        {
            curStatus = getClientList();
            while (curStatus == FLClientStatus.WAIT) {
                sleep(300);
                curStatus = getClientList();
            }
            if(curStatus != FLClientStatus.SUCCESS) {
                return curStatus;                         // failed, restart
            }
        }

        // SendReconstructSecret
        {
            curStatus = sendReconstructSecret();
            while (curStatus == FLClientStatus.WAIT) {
                sleep(300);
                curStatus = sendReconstructSecret();
            }
            if(curStatus != FLClientStatus.SUCCESS) {
                return curStatus;                         // failed, restart
            }
        }
        return curStatus;     // success
    }
}


class EncryptShare {

    private String fl_id;
    private NewArray<byte[]> share;

    public String getFl_id() {
        return fl_id;
    }

    public void setFl_id(String fl_id) {
        this.fl_id = fl_id;
    }

    public NewArray<byte[]> getShare() {
        return share;
    }

    public void setShare(NewArray<byte[]> share) {
        this.share = share;
    }
}


class ShareSecret {

    private String fl_id;
    private  NewArray<byte[]> share;
    private int index;

    public String getFl_id() {
        return fl_id;
    }

    public void setFl_id(String fl_id) {
        this.fl_id = fl_id;
    }

    public NewArray<byte[]> getShare() {
        return share;
    }

    public void setShare(NewArray<byte[]> share) {
        this.share = share;
    }

    public int getIndex() {
        return index;
    }

    public void setIndex(int index) {
        this.index = index;
    }
}

class ClientPublicKey {

    private String fl_id;
    private NewArray<byte[]> c_pk;
    private NewArray<byte[]> s_pk;

    public String getFl_id() {
        return fl_id;
    }

    public void setFl_id(String fl_id) {
        this.fl_id = fl_id;
    }

    public NewArray<byte[]> getC_pk() {
        return c_pk;
    }

    public void setC_pk(NewArray<byte[]> c_pk) {
        this.c_pk = c_pk;
    }

    public NewArray<byte[]> getS_pk() {
        return s_pk;
    }

    public void setS_pk(NewArray<byte[]> s_pk) {
        this.s_pk = s_pk;
    }
}


class NewArray<T> {

    private int size;
    private T array;

    public int getSize() {
        return size;
    }

    public void setSize(int size) {
        this.size = size;
    }

    public T getArray() {
        return array;
    }

    public void setArray(T array) {
        this.array = array;
    }

}

class DecryptShareSecrets{
    private String fl_id;
    private NewArray<byte[]> s_sk_vu;
    private NewArray<byte[]> b_vu;
    private int index_s;
    private int index_b;

    public String getFl_id() {
        return fl_id;
    }

    public void setFl_id(String fl_id) {
        this.fl_id = fl_id;
    }

    public NewArray<byte[]> getS_sk_vu() {
        return s_sk_vu;
    }

    public void setS_sk_vu(NewArray<byte[]> s_sk_vu) {
        this.s_sk_vu = s_sk_vu;
    }

    public NewArray<byte[]> getB_vu() {
        return b_vu;
    }

    public void setB_vu(NewArray<byte[]> b_vu) {
        this.b_vu = b_vu;
    }

    public int getIndex_s() {
        return index_s;
    }

    public void setIndex_s(int index_s) {
        this.index_s = index_s;
    }

    public int getIndex_b() {
        return index_b;
    }

    public void setIndex_b(int index_b) {
        this.index_b = index_b;
    }
}