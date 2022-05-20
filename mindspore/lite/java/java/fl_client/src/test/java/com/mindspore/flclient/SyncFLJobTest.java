package com.mindspore.flclient;

import com.mindspore.flclient.model.Client;
import com.mindspore.flclient.model.RunType;
import mockit.Capturing;
import mockit.Mock;
import mockit.MockUp;
import mockit.Expectations;
import mockit.Verifications;
import org.junit.*;

import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class SyncFLJobTest {
    static FLMockServer webServer =  new FLMockServer();
    static public List<Object[]> testCases;
    static String utBasePath;
    int sleepCallTimes = 0;
    SyncFLJob syncFLJob;

    @BeforeClass
    public static void runBeforeAllTheTest() throws IOException {
        utBasePath = System.getenv("MS_FL_UT_BASE_PATH");
        String projectPath = System.getProperty("user.dir");
        if (utBasePath == null || utBasePath.isEmpty()) {
            utBasePath = projectPath;
        }
        String caseFilePath = utBasePath + "/test_case/sync_fl_job_test_case.json";
        FLFrameTestCaseParser caseParser = new FLFrameTestCaseParser(caseFilePath);
        testCases = caseParser.Parser();

        // If MS_CATCH_MSG is set must have real server node, and close the mock server
        if (System.getenv("MS_CATCH_MSG") == null) {
            webServer = new FLMockServer();
            webServer.run(6668);
        }
    }

    @AfterClass
    public static void runAfterAllTheTest() {
        webServer.stop();
    }

    @Before
    public void setUp() {
        FLFrameTestCase flTestCase = (FLFrameTestCase) testCases.get(0)[1];
        if (System.getenv("MS_CATCH_MSG") != null) {
            FLCommunication.setMsgDumpFlg(true);
            FLCommunication.setMsgDumpPath(utBasePath + "/test_data/" + "SyncFLJobTest");
        } else {
            webServer.setCaseRes(flTestCase.getHttpRes());
        }
        flTestCase.getRealPath(utBasePath);
        webServer.setCaseRes(flTestCase.getHttpRes());
        String inputShape = flTestCase.getInputShape();
        FLParameter flParameter = FLParameter.getInstance();

        if (!("null".equals(inputShape) || inputShape == null)) {
            flParameter.setInputShape(SyncFLJob.getInputShapeArray(inputShape));
        }

        // create dataset of map
        Map<RunType, List<String>> dataMap =
                SyncFLJob.createDatasetMap(flTestCase.getTrainDataPath(), flTestCase.getEvalDataPath(),
                        flTestCase.getInferDataPath(), flTestCase.getPathRegex());

        // create weight name of list
        SyncFLJob.createWeightNameList(flTestCase.getTrainWeightName(), flTestCase.getInferWeightName(),
                flTestCase.getNameRegex(), flParameter);

        flParameter.setFlName(flTestCase.getFlName());
        syncFLJob = new SyncFLJob();
        flParameter.setDataMap(dataMap);
        flParameter.setTrainModelPath(flTestCase.getTrainModelPath());
        flParameter.setInferModelPath(flTestCase.getInferModelPath());
        flParameter.setSslProtocol(flTestCase.getSslProtocol());
        flParameter.setDeployEnv(flTestCase.getDeployEnv());
        flParameter.setDomainName(flTestCase.getDomainName());
        if (Common.isHttps()) {
            flParameter.setCertPath(flTestCase.getCertPath());
        }
        flParameter.setUseElb(Boolean.parseBoolean(flTestCase.getUseElb()));
        flParameter.setServerNum(Integer.parseInt(flTestCase.getServerNum()));
        flParameter.setThreadNum(Integer.parseInt(flTestCase.getThreadNum()));
        flParameter.setCpuBindMode(BindMode.valueOf(flTestCase.getCpuBindMode()));
        flParameter.setBatchSize(Integer.parseInt(flTestCase.getBatchSize()));
    }

    @After
    public void tearDown() {
    }

    @Test
    public void testFlJobRun_Success(@Capturing FLJobResultCallback flJobResultCallback) {
        // mock
        MockUp<Common> mockCommon = new MockUp<Common>() {
            @Mock
            public void sleep(long millis) {
                sleepCallTimes++;
            }
        };

        syncFLJob.flJobRun();
        new Verifications() {
            {
                flJobResultCallback.onFlJobFinished(anyString, anyInt, anyInt);
                times = 1;
            }
        };
    }

    @Test
    public void testFlJobRun_initDataSets_Fail(@Capturing Client client) {
        // mock
        MockUp<Common> mockCommon = new MockUp<Common>() {
            @Mock
            public void sleep(long millis) {
                sleepCallTimes++;
            }
        };
        new Expectations(){
            {
                client.initDataSets((Map<RunType, List<String>>) withNotNull());
                HashMap<RunType, Integer> initDataRet =  new HashMap<RunType, Integer>();
                initDataRet.put(RunType.TRAINMODE, 1);
                result =initDataRet;
            }
        };
        syncFLJob.flJobRun();
        new Verifications(){
            {
                client.initDataSets((Map<RunType, List<String>>) withNotNull()); times =1;
            }
        };
    }

    @Test
    public void testFlJobRun_StartFLJob_Fail(@Capturing FLJobResultCallback flJobResultCallback) {
        // mock
        MockUp<Common> mockCommon = new MockUp<Common>() {
            @Mock
            public void sleep(long millis) {
                sleepCallTimes++;
            }

            @Mock
            public long getWaitTime(String nextRequestTime) {
                return 100;
            }
        };
        MockUp<FLLiteClient> flLiteClientMockUp = new MockUp<FLLiteClient>() {
            @Mock
            public FLClientStatus startFLJob() {
                return FLClientStatus.RESTART;
            }
        };

        syncFLJob.flJobRun();
        new Verifications() {
            {
                flJobResultCallback.onFlJobIterationFinished(anyString, anyInt, anyInt);
                times = 2;
                // The resultCode is wrong, because
                flJobResultCallback.onFlJobFinished(anyString, anyInt, 200);
                times = 1;
            }
        };
    }
}