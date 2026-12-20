package com.example.faceoslab;

import android.Manifest;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Message;
import android.os.Messenger;
import android.os.Process;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.ComponentActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.Preview;
import androidx.camera.core.ImageProxy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;

import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;

import com.google.android.material.bottomnavigation.BottomNavigationView;
import com.google.android.material.button.MaterialButton;
import com.google.android.material.card.MaterialCardView;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.google.common.util.concurrent.ListenableFuture;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.ByteBuffer;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * FaceOSLab Apple-style light UI. The interface deliberately distinguishes
 * camera/OS functions that work now from model-specific face recognition that
 * must not be reported as working until its weights and adapters are verified.
 */
public class MainActivity extends ComponentActivity {
    private static final int C_BG = Color.rgb(245, 247, 250);
    private static final int C_WHITE = Color.WHITE;
    private static final int C_TEXT = Color.rgb(28, 35, 46);
    private static final int C_SECONDARY = Color.rgb(105, 115, 129);
    private static final int C_BLUE = Color.rgb(42, 105, 220);
    private static final int C_BORDER = Color.rgb(230, 234, 240);
    private static final int C_GREEN = Color.rgb(37, 145, 105);
    private static final int C_AMBER = Color.rgb(190, 126, 26);

    private LinearLayout root;
    private LinearLayout content;
    private BottomNavigationView bottomNavigation;
    private PreviewView previewView;
    private FaceDetectionOverlayView faceOverlayView;
    private TextView previewPlaceholder;
    private TextView cameraStateText;
    private TextView coachText;
    private TextView modelInferenceText;
    private MaterialButton cameraButton;
    private volatile boolean cameraStarted = false;
    private TextView homeModelText;
    private TextView systemStatusText;
    private TextView experimentStatsText;

    private final ExecutorService cameraExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean modelBusy = new AtomicBoolean(false);
    private final AtomicBoolean modelWarmupStarted = new AtomicBoolean(false);
    private volatile String modelPipelineError;
    private final AtomicLong frameIndex = new AtomicLong(0);
    private final AtomicLong lastCoachUiMs = new AtomicLong(0);
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final Runnable statusTicker = new Runnable() {
        @Override public void run() {
            if (currentPage == 2) {
                refreshStatus();
                mainHandler.postDelayed(this, 1200);
            }
        }
    };

    private MetricsStore metrics;
    private FrameDispatcher dispatcher;
    private SmartPowerController power;
    private CaptureCoach coach;
    private OnnxModelRegistry models;
    private FaceModelPipeline modelPipeline;
    private FaceDetector faceDetector;
    private ProcessCameraProvider cameraProvider;
    private boolean cameraStarting = false;
    private boolean serviceBound = false;
    private volatile Messenger remoteMessenger;
    private long ipcSentNs = 0;
    private double lastIpcMs = -1;
    private int lastServicePid = -1;
    private volatile int currentPage = 0;
    private volatile boolean cameraForeground = false;
    private final AtomicLong captureEpoch = new AtomicLong(0);
    private final AtomicLong cameraStartToken = new AtomicLong(0);
    private volatile boolean dualProcess = false;
    private IdentityStore identities;
    private String pendingEnrollment;
    private String pendingAvatarRefreshName;
    private String pendingStudentId = "";
    private String pendingDepartment = "";
    private String pendingNote = "";
    private LinearLayout enrollmentStatusCard;
    private TextView enrollmentTitleText;
    private TextView enrollmentText;
    private MaterialButton enrollButton;
    private float[] latestEmbedding;
    private long latestEmbeddingMs;
    private Bitmap latestFaceThumbnail;
    private String latestMatchedName;
    private float[] verifiedEmbeddingSnapshot;
    private Bitmap verifiedFaceThumbnailSnapshot;
    private long verifiedSnapshotAt;
    private android.widget.EditText identityNameField;
    private android.widget.EditText identityStudentIdField;
    private android.widget.EditText identityDepartmentField;
    private android.widget.EditText identityNoteField;
    private LinearLayout optionalIdentityFields;
    private boolean optionalIdentityExpanded;
    private int liveStreak;
    private float[] previousLiveEmbedding;
    private long previousLiveMs;
    private boolean enrolling;
    private volatile String cameraStatus = "等待开启摄像头";
    private boolean updatingNavigation = false;
    private Thread comparisonThread;
    private volatile int workerCount = 2;
    private volatile boolean graphOptimized=true;
    private final AtomicLong analyzedFrames=new AtomicLong(0);
    private final AtomicLong completedFrames=new AtomicLong(0);
    private volatile long firstCompletedMs=0, lastCompletedMs=0;
    private String currentConfig = "单进程模型推理 / 2 个调度线程";

    private final Messenger replyMessenger = new Messenger(new Handler(Looper.getMainLooper(), msg -> {
        if (msg.what == 2) {
            long now = SystemClock.elapsedRealtimeNanos();
            lastIpcMs = (now - ipcSentNs) / 1_000_000.0;
            if (msg.getData() != null) lastServicePid = msg.getData().getInt("servicePid", -1);
            refreshStatus();
        }
        return true;
    }));

    private final ServiceConnection connection = new ServiceConnection() {
        @Override public void onServiceConnected(ComponentName name, IBinder binder) {
            remoteMessenger = new Messenger(binder);
            serviceBound = true;
            modelPipelineError = null;
            if(currentPage==0&&modelInferenceText!=null)modelInferenceText.setText("AI 分析已就绪");
            pingService();
            refreshStatus();
        }
        @Override public void onServiceDisconnected(ComponentName name) {
            remoteMessenger = null;
            // Binding remains registered; Android can reconnect it automatically.
            resetLive();
            if (currentPage == 0 && modelInferenceText != null && dualProcess) {
                modelInferenceText.setText("已切回本机推理");
            }
            refreshStatus();
        }
    };

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().setStatusBarColor(C_BG);
        getWindow().setNavigationBarColor(C_WHITE);
        getWindow().getDecorView().setSystemUiVisibility(
                View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);

        metrics = new MetricsStore();
        dispatcher = new FrameDispatcher(metrics);
        power = new SmartPowerController(this);
        coach = new CaptureCoach();
        models = new OnnxModelRegistry();
        identities = new IdentityStore(this);
        File[] leftovers=getCacheDir().listFiles((dir,name)->name.startsWith("face_frame_")&&name.endsWith(".tmp"));
        if(leftovers!=null)for(File f:leftovers)f.delete();
        modelPipeline = new FaceModelPipeline(this, models);
        FaceDetectorOptions faceOptions = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .enableTracking()
                .build();
        faceDetector = FaceDetection.getClient(faceOptions);

        buildShell();
        showPage(0);
    }

    @Override protected void onResume() {
        super.onResume();
        cameraForeground = true;
        if (currentPage == 0) {
            boolean permissionGranted = ContextCompat.checkSelfPermission(
                    this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
            if (!permissionGranted) {
                if (cameraProvider != null) cameraProvider.unbindAll();
                cameraStarted = false;
                cameraStarting = false;
            } else if (!cameraStarted && !cameraStarting) {
                startCamera();
            }
            updateEnrollmentUi();
        }
    }
    @Override protected void onPause() {
        cameraForeground=false; captureEpoch.incrementAndGet(); resetLive();
        super.onPause();
    }
    @Override public void onBackPressed() {
        if (pendingAvatarRefreshName != null) {
            new MaterialAlertDialogBuilder(this)
                    .setTitle("头像更新尚未完成")
                    .setMessage("退出将取消本次头像采集，不会修改原有身份资料。是否取消？")
                    .setNegativeButton("继续采集", null)
                    .setPositiveButton("取消更新", (dialog, which) -> {
                        pendingAvatarRefreshName = null;
                        resetLive();
                        finish();
                    }).show();
            return;
        }
        if (pendingEnrollment != null) {
            new MaterialAlertDialogBuilder(this)
                    .setTitle("注册尚未完成")
                    .setMessage("退出将取消当前人脸采集。是否取消注册并退出？")
                    .setNegativeButton("继续注册", null)
                    .setPositiveButton("取消注册并退出", (dialog, which) -> {
                        pendingEnrollment = null;
                        pendingStudentId = "";
                        pendingDepartment = "";
                        pendingNote = "";
                        enrolling = false;
                        resetLive();
                        finish();
                    })
                    .show();
            return;
        }
        if (currentPage != 0) {
            showPage(0);
            return;
        }
        super.onBackPressed();
    }
    private void resetLive() {
        latestEmbedding = null;
        latestEmbeddingMs = 0;
        if (latestFaceThumbnail != null && !latestFaceThumbnail.isRecycled()) {
            latestFaceThumbnail.recycle();
        }
        latestFaceThumbnail = null;
        latestMatchedName = null;
        liveStreak = 0;
        previousLiveEmbedding = null;
        previousLiveMs = 0;
        cameraStatus = "等待人脸识别";
        updateEnrollmentUi();
    }

    private boolean hasFreshLiveResult() {
        return latestEmbedding != null
                && SystemClock.elapsedRealtime() - latestEmbeddingMs <= 3500
                && liveStreak >= 3;
    }

    private boolean hasFreshVerifiedSnapshot() {
        return verifiedEmbeddingSnapshot != null
                && SystemClock.elapsedRealtime() - verifiedSnapshotAt <= 180_000L;
    }

    private void clearVerifiedSnapshot() {
        if (verifiedFaceThumbnailSnapshot != null && !verifiedFaceThumbnailSnapshot.isRecycled()) {
            verifiedFaceThumbnailSnapshot.recycle();
        }
        verifiedFaceThumbnailSnapshot = null;
        verifiedEmbeddingSnapshot = null;
        verifiedSnapshotAt = 0L;
    }
    private void updateCameraUi() {
        if (currentPage != 0) return;
        boolean permissionGranted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED;
        if (cameraButton != null) {
            if (cameraStarted) {
                cameraButton.setVisibility(View.GONE);
            } else {
                cameraButton.setVisibility(View.VISIBLE);
                if (cameraStarting) {
                    cameraButton.setText("正在启动…");
                    cameraButton.setEnabled(false);
                } else {
                    cameraButton.setText(!permissionGranted ? "授权并开启摄像头"
                            : (cameraStatus != null && cameraStatus.startsWith("摄像头启动失败")
                            ? "重试开启摄像头" : "开启摄像头"));
                    cameraButton.setEnabled(true);
                }
            }
        }
        if (cameraStateText != null) {
            if (!permissionGranted) {
                cameraStateText.setText("需要摄像头权限");
            } else if (cameraStarting) {
                cameraStateText.setText("正在启动摄像头…");
            } else if (cameraStarted) {
                cameraStateText.setText("摄像头已开启");
            } else if (cameraStatus != null && cameraStatus.startsWith("摄像头启动失败")) {
                cameraStateText.setText("摄像头不可用，请重试");
            } else {
                cameraStateText.setText("等待开启摄像头");
            }
        }
    }

    private void updateEnrollmentUi() {
        if (currentPage != 0) return;
        updateCameraUi();
        if (enrollmentStatusCard == null || enrollmentTitleText == null
                || enrollmentText == null || enrollButton == null) return;

        boolean fresh = hasFreshLiveResult();
        boolean cameraReady = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED && cameraStarted && cameraForeground;
        boolean modelProblem = modelPipelineError != null || modelsReadyCount() != 3;
        boolean canRegister = fresh && cameraReady && !modelProblem
                && latestMatchedName == null && !enrolling;
        boolean showCard = pendingEnrollment != null || pendingAvatarRefreshName != null || fresh || modelProblem;
        enrollmentStatusCard.setVisibility(showCard ? View.VISIBLE : View.GONE);

        int panelColor = Color.rgb(242, 246, 252);
        int titleColor = C_TEXT;
        String title = "等待人脸识别";
        String detail = "请正对镜头，保持人脸居中";
        boolean showAction = false;
        boolean actionEnabled = false;
        String actionLabel = "等待验证通过";
        int actionColor = C_BLUE;

        if (pendingAvatarRefreshName != null) {
            showCard = true;
            showAction = true;
            if (fresh && pendingAvatarRefreshName.equals(latestMatchedName)
                    && latestFaceThumbnail != null) {
                panelColor = Color.rgb(235, 248, 242);
                titleColor = C_GREEN;
                title = "身份匹配成功 · 可以更新头像";
                detail = "已匹配到「" + pendingAvatarRefreshName
                        + "」。本次只更新头像，不会修改人脸特征和个人资料。";
                actionEnabled = cameraReady && !enrolling;
                actionLabel = enrolling ? "正在保存…" : "保存新头像";
                actionColor = C_GREEN;
            } else if (fresh && pendingAvatarRefreshName.equals(latestMatchedName)) {
                panelColor = Color.rgb(235, 248, 242);
                titleColor = C_GREEN;
                title = "身份匹配成功 · 正在准备头像";
                detail = "已匹配到目标身份，请保持正脸，等待头像缩略图生成。";
                actionLabel = "等待头像生成";
                actionColor = C_GREEN;
            } else if (fresh && latestMatchedName != null) {
                panelColor = Color.rgb(252, 246, 235);
                titleColor = C_AMBER;
                title = "当前人脸与档案不匹配";
                detail = "当前识别为「" + latestMatchedName + "」，请由「"
                        + pendingAvatarRefreshName + "」本人重新验证。";
                actionLabel = "等待本人验证";
            } else if (modelProblem) {
                title = "识别暂不可用";
                detail = "请检查模型状态后重试";
                actionLabel = "等待模型就绪";
            } else if (!cameraReady) {
                title = cameraStarting ? "正在启动摄像头" : "等待摄像头就绪";
                detail = "允许摄像头访问，并保持应用在前台";
                actionLabel = "等待摄像头";
            } else {
                title = "请本人正对镜头";
                detail = "系统需要再次匹配原身份，才能更新这张头像。";
                actionLabel = "等待身份匹配";
            }
        } else if (pendingEnrollment != null) {
            showCard = true;
            if (fresh) {
                panelColor = Color.rgb(235, 248, 242);
                titleColor = C_GREEN;
                title = "验证成功 · 可以注册";
                detail = "注册对象：" + pendingEnrollment + "。确认后将保存加密档案。";
                showAction = true;
                actionEnabled = cameraReady && latestFaceThumbnail != null && !enrolling;
                actionLabel = enrolling ? "正在保存…" : "确认注册并保存";
                actionColor = C_GREEN;
            } else if (modelPipelineError != null) {
                title = "识别暂不可用";
                detail = "请到设置页检查模型状态后重试";
            } else if (!cameraReady) {
                title = cameraStarting ? "正在启动摄像头" : "等待摄像头就绪";
                detail = "允许摄像头访问，并保持应用在前台";
            } else {
                title = liveStreak > 0 ? "正在验证人脸" : "请正对镜头";
                detail = liveStreak > 0 ? "保持稳定，系统正在完成连续活体验证" : "将人脸置于画面中央，确保光线均匀";
            }
            showAction = true;
            if (!fresh) {
                actionEnabled = false;
                actionLabel = enrolling ? "正在保存…" : "等待验证通过";
            }
        } else if (modelProblem) {
            showCard = true;
            panelColor = Color.rgb(252, 246, 235);
            titleColor = C_AMBER;
            title = "识别暂不可用";
            detail = "请检查模型状态，完成初始化后重试";
        } else if (fresh && latestMatchedName != null) {
            showCard = true;
            panelColor = Color.rgb(235, 244, 253);
            titleColor = C_BLUE;
            title = "识别成功";
            detail = "已匹配身份：" + latestMatchedName;
        } else if (fresh) {
            showCard = true;
            panelColor = Color.rgb(235, 248, 242);
            titleColor = C_GREEN;
            title = "验证成功 · 可以注册";
            detail = "当前人脸尚未登记，可以创建新的身份档案。";
            showAction = true;
            actionEnabled = canRegister && latestFaceThumbnail != null;
            actionLabel = "填写资料并注册";
            actionColor = C_GREEN;
        }

        enrollmentStatusCard.setVisibility(showCard ? View.VISIBLE : View.GONE);
        enrollmentStatusCard.setBackground(roundDrawable(panelColor, dp(16)));
        enrollmentTitleText.setText(title);
        enrollmentTitleText.setTextColor(titleColor);
        enrollmentText.setText(detail);
        enrollButton.setVisibility(showAction ? View.VISIBLE : View.GONE);
        enrollButton.setText(actionLabel);
        enrollButton.setEnabled(actionEnabled);
        enrollButton.setBackgroundTintList(ColorStateList.valueOf(actionColor));
    }

    private void buildShell() {
        root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(C_BG);

        content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        root.addView(content, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        bottomNavigation = new BottomNavigationView(this);
        bottomNavigation.setBackgroundColor(C_WHITE);
        bottomNavigation.setElevation(dp(8));
        bottomNavigation.setLabelVisibilityMode(BottomNavigationView.LABEL_VISIBILITY_LABELED);
        bottomNavigation.inflateMenu(com.example.faceoslab.R.menu.bottom_nav);
        bottomNavigation.setItemIconTintList(new ColorStateList(
                new int[][]{new int[]{android.R.attr.state_checked}, new int[]{}},
                new int[]{C_BLUE, C_SECONDARY}));
        bottomNavigation.setItemTextColor(new ColorStateList(
                new int[][]{new int[]{android.R.attr.state_checked}, new int[]{}},
                new int[]{C_BLUE, C_SECONDARY}));
        bottomNavigation.setOnItemSelectedListener(item -> {
            if (updatingNavigation) return true;
            int page;
            if (item.getItemId() == R.id.nav_home) page = 0;
            else if (item.getItemId() == R.id.nav_identity) page = 1;
            else if (item.getItemId() == R.id.nav_experiment) page = 2;
            else page = 3;
            return requestPage(page);
        });
        root.addView(bottomNavigation, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        setContentView(root);
    }

    /**
     * Protect an in-progress enrollment from being silently discarded by tab changes.
     * Returning false from the bottom-navigation listener keeps the current tab selected
     * while the confirmation dialog is visible.
     */
    private boolean requestPage(int page) {
        if (page == currentPage) return true;
        if (pendingAvatarRefreshName != null && page != 0) {
            new MaterialAlertDialogBuilder(this)
                    .setTitle("正在更新头像")
                    .setMessage("离开页面会取消本次头像采集，原有档案不会改变。是否取消？")
                    .setNegativeButton("继续采集", null)
                    .setPositiveButton("取消并离开", (dialog, which) -> {
                        pendingAvatarRefreshName = null;
                        resetLive();
                        showPage(page);
                    }).show();
            return false;
        }
        if (pendingEnrollment != null && page != 0) {
            new MaterialAlertDialogBuilder(this)
                    .setTitle("正在进行人脸注册")
                    .setMessage("离开当前页面会取消“" + pendingEnrollment
                            + "”的本次采集。是否放弃注册并离开？")
                    .setNegativeButton("继续注册", null)
                    .setPositiveButton("放弃注册并离开", (dialog, which) -> {
                        pendingEnrollment = null;
                        pendingStudentId = "";
                        pendingDepartment = "";
                        pendingNote = "";
                        enrolling = false;
                        resetLive();
                        showPage(page);
                    })
                    .show();
            return false;
        }
        showPage(page);
        return true;
    }

    private void showPage(int page) {
        if (page != 0 && (pendingEnrollment != null || pendingAvatarRefreshName != null)) {
            requestPage(page);
            return;
        }
        mainHandler.removeCallbacks(statusTicker);
        captureEpoch.incrementAndGet(); resetLive();
        currentPage = page;
        if (page != 0) {
            enrollmentStatusCard = null;
            enrollmentTitleText = null;
            enrollmentText = null;
            enrollButton = null;
            cameraButton = null;
            cameraStateText = null;
        }
        if (page != 0) {
            cameraStartToken.incrementAndGet();
            if (cameraProvider != null) cameraProvider.unbindAll();
            cameraStarted = false;
            cameraStarting = false;
        }
        content.removeAllViews();
        switch (page) {
            case 0: buildHomePage(); break;
            case 1: buildIdentityPage(); break;
            case 2: buildExperimentPage(); break;
            default: buildSettingsPage(); break;
        }
        if (bottomNavigation != null) {
            int id = page == 0 ? R.id.nav_home : page == 1 ? R.id.nav_identity
                    : page == 2 ? R.id.nav_experiment : R.id.nav_settings;
            if (bottomNavigation.getSelectedItemId() != id) {
                updatingNavigation = true;
                bottomNavigation.setSelectedItemId(id);
                updatingNavigation = false;
            }
        }
        refreshStatus();
        if (page == 2) mainHandler.postDelayed(statusTicker, 1200);
    }

    private LinearLayout newPage(String title, String subtitle) {
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setClipToPadding(false);
        scroll.setPadding(0, 0, 0, dp(14));

        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(22), dp(25), dp(22), dp(24));
        scroll.addView(page, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        content.addView(scroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        TextView heading = text(title, 30, C_TEXT, true);
        heading.setPadding(0, dp(1), 0, dp(6));
        page.addView(heading);
        TextView sub = text(subtitle, 13, C_SECONDARY, false);
        sub.setPadding(0, 0, 0, dp(21));
        page.addView(sub);
        return page;
    }

    private MaterialCardView createCard(LinearLayout parent) {
        MaterialCardView card = new MaterialCardView(this);
        card.setCardBackgroundColor(C_WHITE);
        card.setRadius(dp(23));
        card.setCardElevation(0);
        card.setStrokeWidth(dp(1));
        card.setStrokeColor(C_BORDER);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(16);
        parent.addView(card, lp);

        LinearLayout inner = new LinearLayout(this);
        inner.setOrientation(LinearLayout.VERTICAL);
        inner.setPadding(dp(19), dp(18), dp(19), dp(19));
        card.addView(inner);
        return card;
    }

    private void addSectionHeading(LinearLayout parent, String title, String subtitle) {
        LinearLayout block = new LinearLayout(this);
        block.setOrientation(LinearLayout.VERTICAL);
        block.setPadding(dp(2), dp(5), dp(2), dp(9));
        TextView heading = text(title, 16, C_TEXT, true);
        block.addView(heading);
        TextView description = text(subtitle, 12, C_SECONDARY, false);
        description.setPadding(0, dp(3), 0, 0);
        block.addView(description);
        parent.addView(block);
    }

    private LinearLayout cardContent(MaterialCardView card) {
        return (LinearLayout) card.getChildAt(0);
    }

    private void addInfoCard(LinearLayout parent, String title, String body) {
        MaterialCardView card = createCard(parent);
        LinearLayout inner = cardContent(card);
        inner.addView(text(title, 17, C_TEXT, true));
        TextView description = text(body, 13, C_SECONDARY, false);
        description.setPadding(0, dp(7), 0, 0);
        inner.addView(description);
    }

    private void buildHomePage() {
        LinearLayout page = newPage("FaceOSLab", "人脸采集 · 智能分析");

        LinearLayout welcome = new LinearLayout(this);
        welcome.setOrientation(LinearLayout.HORIZONTAL);
        welcome.setGravity(Gravity.CENTER_VERTICAL);
        TextView section = text("实时采集", 15, C_TEXT, true);
        welcome.addView(section, new LinearLayout.LayoutParams(0, -2, 1f));
        homeModelText = pill(modelsReadyCount() == 3 ? "模型就绪" : "模型待检查",
                modelsReadyCount() == 3 ? C_GREEN : C_AMBER);
        welcome.addView(homeModelText);
        page.addView(welcome);
        addSpace(page, 12);

        MaterialCardView cameraCard = createCard(page);
        LinearLayout cameraBody = cardContent(cameraCard);
        LinearLayout titleRow = new LinearLayout(this);
        titleRow.setOrientation(LinearLayout.HORIZONTAL);
        titleRow.setGravity(Gravity.CENTER_VERTICAL);
        titleRow.addView(text("人脸采集", 19, C_TEXT, true),
                new LinearLayout.LayoutParams(0, -2, 1f));
        titleRow.addView(pill("前置摄像头", C_BLUE));
        cameraBody.addView(titleRow);

        FrameLayout previewFrame = new FrameLayout(this);
        previewFrame.setBackground(roundDrawable(Color.rgb(238, 242, 248), dp(17)));
        LinearLayout.LayoutParams previewLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(244));
        previewLp.topMargin = dp(14);
        previewLp.bottomMargin = dp(12);
        cameraBody.addView(previewFrame, previewLp);

        previewView = new PreviewView(this);
        previewView.setScaleType(PreviewView.ScaleType.FIT_CENTER);
        previewView.setImplementationMode(PreviewView.ImplementationMode.COMPATIBLE);
        previewFrame.addView(previewView, new FrameLayout.LayoutParams(-1, -1));
        faceOverlayView = new FaceDetectionOverlayView(this);
        previewFrame.addView(faceOverlayView, new FrameLayout.LayoutParams(-1, -1));
        previewPlaceholder = text("允许摄像头权限后显示实时画面", 13, C_SECONDARY, true);
        previewPlaceholder.setGravity(Gravity.CENTER);
        previewFrame.addView(previewPlaceholder, new FrameLayout.LayoutParams(-1, -1));

        cameraStateText = text("等待开启摄像头", 12, C_SECONDARY, false);
        cameraStateText.setPadding(dp(2), 0, dp(2), dp(5));
        cameraBody.addView(cameraStateText);

        coachText = text("保持正脸，确保光线充足", 13, C_SECONDARY, false);
        coachText.setVisibility(View.GONE);
        cameraBody.addView(coachText);

        TextView helpLink = text("采集帮助与注意事项", 12, C_BLUE, true);
        helpLink.setGravity(Gravity.END);
        helpLink.setPadding(0, dp(6), 0, dp(6));
        helpLink.setOnClickListener(v -> showCaptureHelp());
        cameraBody.addView(helpLink);

        modelInferenceText = text("AI 正在准备…", 12, C_SECONDARY, false);
        modelInferenceText.setVisibility(View.GONE);
        cameraBody.addView(modelInferenceText);

        cameraButton = primaryButton("开启摄像头");
        cameraButton.setOnClickListener(v -> ensureCameraPermissionAndStart());
        cameraBody.addView(cameraButton);

        enrollmentStatusCard = new LinearLayout(this);
        enrollmentStatusCard.setOrientation(LinearLayout.VERTICAL);
        enrollmentStatusCard.setPadding(dp(15), dp(14), dp(15), dp(14));
        enrollmentStatusCard.setBackground(roundDrawable(Color.rgb(242, 246, 252), dp(16)));
        LinearLayout.LayoutParams statusLp = new LinearLayout.LayoutParams(-1, -2);
        statusLp.topMargin = dp(10);
        cameraBody.addView(enrollmentStatusCard, statusLp);
        enrollmentTitleText = text("等待人脸识别", 18, C_TEXT, true);
        enrollmentStatusCard.addView(enrollmentTitleText);
        enrollmentText = text("请正对镜头，保持人脸居中", 13, C_SECONDARY, false);
        enrollmentText.setPadding(0, dp(6), 0, dp(2));
        enrollmentStatusCard.addView(enrollmentText);
        enrollButton = primaryButton("等待验证通过");
        enrollButton.setOnClickListener(v -> {
            if (pendingAvatarRefreshName != null) confirmAvatarRefresh();
            else if (pendingEnrollment != null) confirmEnrollment();
            else beginRegistrationFromVerifiedFace();
        });
        enrollmentStatusCard.addView(enrollButton);
        enrollmentStatusCard.setVisibility(View.GONE);

        updateEnrollmentUi();
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            updateCameraUi();
        }
    }

    private void showCaptureHelp() {
        new MaterialAlertDialogBuilder(this)
                .setTitle("采集帮助")
                .setMessage("• 一次只采集一人\n• 正对镜头，保持自然表情\n• 确保光线均匀，避免强光和背光\n• 手机保持稳定，等待页面显示“验证成功”\n• 若未通过，请稍微调整距离和角度后重试")
                .setPositiveButton("知道了", null)
                .show();
    }

    private void beginRegistrationFromVerifiedFace() {
        if (!hasFreshLiveResult() || latestEmbedding == null || latestFaceThumbnail == null) {
            toast("请先完成活体验证，再开始注册");
            return;
        }
        clearVerifiedSnapshot();
        verifiedEmbeddingSnapshot = latestEmbedding.clone();
        verifiedFaceThumbnailSnapshot = latestFaceThumbnail.copy(Bitmap.Config.ARGB_8888, false);
        verifiedSnapshotAt = SystemClock.elapsedRealtime();
        showPage(1);
    }

    private void buildIdentityPage() {
        boolean snapshotReady = hasFreshVerifiedSnapshot() && verifiedFaceThumbnailSnapshot != null;
        LinearLayout page = newPage("人脸管理", "身份档案 · 本地加密保存");

        MaterialCardView registerCard = createCard(page);
        LinearLayout registerBody = cardContent(registerCard);
        LinearLayout registerTitle = new LinearLayout(this);
        registerTitle.setOrientation(LinearLayout.HORIZONTAL);
        registerTitle.setGravity(Gravity.CENTER_VERTICAL);
        registerTitle.addView(text("新建身份档案", 18, C_TEXT, true),
                new LinearLayout.LayoutParams(0, -2, 1f));
        registerTitle.addView(pill(snapshotReady ? "验证已通过" : "待验证",
                snapshotReady ? C_GREEN : C_BLUE));
        registerBody.addView(registerTitle);

        TextView intro = text(snapshotReady
                ? "人脸验证已完成，填写资料后即可保存。"
                : "填写姓名后开始人脸验证，验证通过即可保存。", 13, C_SECONDARY, false);
        intro.setPadding(0, dp(7), 0, dp(13));
        registerBody.addView(intro);

        identityNameField = createProfileInput("姓名（必填）", 40);
        registerBody.addView(identityNameField, new LinearLayout.LayoutParams(-1, dp(50)));

        TextView optionalToggle = text(optionalIdentityExpanded
                ? "收起补充资料  −" : "添加补充资料（选填）  ＋", 13, C_BLUE, true);
        optionalToggle.setPadding(dp(2), dp(14), dp(2), dp(10));
        optionalToggle.setOnClickListener(v -> {
            optionalIdentityExpanded = !optionalIdentityExpanded;
            if (optionalIdentityFields != null) {
                optionalIdentityFields.setVisibility(optionalIdentityExpanded ? View.VISIBLE : View.GONE);
            }
            optionalToggle.setText(optionalIdentityExpanded
                    ? "收起补充资料  −" : "添加补充资料（选填）  ＋");
        });
        registerBody.addView(optionalToggle);

        optionalIdentityFields = new LinearLayout(this);
        optionalIdentityFields.setOrientation(LinearLayout.VERTICAL);
        optionalIdentityFields.setVisibility(optionalIdentityExpanded ? View.VISIBLE : View.GONE);
        identityStudentIdField = createProfileInput("学号 / 测试编号", 32);
        identityDepartmentField = createProfileInput("学院 / 班级", 60);
        identityNoteField = createProfileInput("备注", 120);
        addProfileField(optionalIdentityFields, identityStudentIdField);
        addProfileField(optionalIdentityFields, identityDepartmentField);
        addProfileField(optionalIdentityFields, identityNoteField);
        registerBody.addView(optionalIdentityFields);

        MaterialButton register = primaryButton(snapshotReady ? "确认注册并保存" : "开始人脸验证");
        register.setOnClickListener(v -> {
            String n = identityNameField.getText().toString().trim();
            if (n.isEmpty()) {
                toast("请输入姓名");
                identityNameField.requestFocus();
                return;
            }
            String studentId = identityStudentIdField.getText().toString().trim();
            String department = identityDepartmentField.getText().toString().trim();
            String note = identityNoteField.getText().toString().trim();
            if (hasFreshVerifiedSnapshot() && verifiedFaceThumbnailSnapshot != null) {
                new MaterialAlertDialogBuilder(this)
                        .setTitle("确认注册")
                        .setMessage("请确认采集对象本人已知情并同意。应用将在本机加密保存人脸特征、头像缩略图和你填写的资料。")
                        .setNegativeButton("再检查一下", null)
                        .setPositiveButton("同意并保存", (d, w) ->
                                saveVerifiedSnapshot(n, studentId, department, note))
                        .show();
            } else {
                startEnrollment(n, studentId, department, note);
            }
        });
        registerBody.addView(register);

        TextView privacy = text("隐私与数据说明", 12, C_BLUE, true);
        privacy.setPadding(dp(2), dp(12), dp(2), 0);
        privacy.setOnClickListener(v -> new MaterialAlertDialogBuilder(this)
                .setTitle("隐私与数据说明")
                .setMessage("摄像头画面仅在本机处理，不会上传。注册后仅保存加密人脸特征、加密头像缩略图及你填写的资料，不保存完整摄像头照片。数据保存在应用私有空间，可随时删除。请只采集本人或已明确同意的测试者。")
                .setPositiveButton("知道了", null).show());
        registerBody.addView(privacy);

        addSpace(page, 2);
        MaterialCardView storedCard = createCard(page);
        LinearLayout stored = cardContent(storedCard);
        LinearLayout storedTitle = new LinearLayout(this);
        storedTitle.setOrientation(LinearLayout.HORIZONTAL);
        storedTitle.setGravity(Gravity.CENTER_VERTICAL);
        storedTitle.addView(text("已保存身份", 18, C_TEXT, true),
                new LinearLayout.LayoutParams(0, -2, 1f));

        try {
            List<IdentityStore.Record> records = identities.records();
            storedTitle.addView(pill(String.valueOf(records.size()), C_BLUE));
            stored.addView(storedTitle);
            if (records.isEmpty()) {
                TextView empty = text("暂无身份记录", 14, C_SECONDARY, false);
                empty.setPadding(0, dp(16), 0, dp(6));
                stored.addView(empty);
            }
            for (IdentityStore.Record record : records) {
                LinearLayout row = new LinearLayout(this);
                row.setGravity(Gravity.CENTER_VERTICAL);
                row.setPadding(0, dp(12), 0, dp(12));
                row.setClickable(true);
                row.setOnClickListener(v -> showIdentityDetail(record));
                row.addView(createRecordAvatar(record, 62),
                        new LinearLayout.LayoutParams(dp(62), dp(62)));

                LinearLayout info = new LinearLayout(this);
                info.setOrientation(LinearLayout.VERTICAL);
                info.setPadding(dp(12), 0, dp(6), 0);
                row.addView(info, new LinearLayout.LayoutParams(0, -2, 1f));
                info.addView(text(record.name, 16, C_TEXT, true));
                String meta = buildRecordMeta(record);
                TextView metaText = text(meta.isEmpty() ? "已保存人脸档案" : meta,
                        12, C_SECONDARY, false);
                metaText.setPadding(0, dp(4), 0, 0);
                metaText.setMaxLines(2);
                info.addView(metaText);
                if (!hasUsableThumbnail(record)) {
                    TextView portraitHint = text("头像待补录 · 点击查看档案", 11, C_AMBER, true);
                    portraitHint.setPadding(0, dp(4), 0, 0);
                    info.addView(portraitHint);
                }
                TextView dateText = text(formatRecordDate(record.createdAt), 11, C_SECONDARY, false);
                dateText.setPadding(0, dp(4), 0, 0);
                info.addView(dateText);

                MaterialButton edit = secondaryButton("编辑");
                edit.setTextSize(12);
                edit.setLayoutParams(new LinearLayout.LayoutParams(dp(64), dp(36)));
                edit.setOnClickListener(v -> showEditIdentityDialog(record));
                row.addView(edit);
                stored.addView(row);
                View divider = new View(this);
                divider.setBackgroundColor(C_BORDER);
                stored.addView(divider, new LinearLayout.LayoutParams(-1, dp(1)));
            }
            if (!records.isEmpty()) {
                MaterialButton clear = secondaryButton("清空全部身份");
                clear.setOnClickListener(v -> new MaterialAlertDialogBuilder(this)
                        .setTitle("清空全部身份？")
                        .setMessage("将删除本机保存的全部人脸模板、头像和资料，且无法恢复。")
                        .setNegativeButton("取消", null)
                        .setPositiveButton("清空", (d, w) -> {
                            try {
                                identities.clear();
                                showPage(1);
                            } catch (Exception e) {
                                toast("清空失败：" + e.getMessage());
                            }
                        }).show());
                stored.addView(clear);
            }
        } catch (Exception e) {
            stored.addView(storedTitle);
            stored.addView(text("身份列表暂时无法读取", 13, C_AMBER, false));
        }
    }

    private android.widget.EditText createProfileInput(String hint, int maxLength) {
        android.widget.EditText input = new android.widget.EditText(this);
        input.setSingleLine(true);
        input.setTextSize(15);
        input.setHint(hint);
        input.setTextColor(C_TEXT);
        input.setHintTextColor(Color.rgb(157, 165, 176));
        input.setPadding(dp(13), dp(10), dp(13), dp(10));
        input.setBackground(roundDrawable(Color.rgb(246, 248, 251), dp(12)));
        input.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(maxLength)});
        return input;
    }

    private void addProfileField(LinearLayout parent, android.widget.EditText field) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, dp(48));
        lp.bottomMargin = dp(8);
        parent.addView(field, lp);
    }

    private void showEditIdentityDialog(IdentityStore.Record record) {
        LinearLayout form = new LinearLayout(this);
        form.setOrientation(LinearLayout.VERTICAL);
        form.setPadding(dp(4), dp(8), dp(4), 0);
        android.widget.EditText name = createProfileInput("姓名（必填）", 40);
        android.widget.EditText studentId = createProfileInput("学号 / 测试编号", 32);
        android.widget.EditText department = createProfileInput("学院 / 班级", 60);
        android.widget.EditText note = createProfileInput("备注", 120);
        name.setText(record.name);
        studentId.setText(record.studentId);
        department.setText(record.department);
        note.setText(record.note);
        addProfileField(form, name);
        addProfileField(form, studentId);
        addProfileField(form, department);
        addProfileField(form, note);

        androidx.appcompat.app.AlertDialog dialog = new MaterialAlertDialogBuilder(this)
                .setTitle("编辑身份资料")
                .setView(form)
                .setNegativeButton("取消", null)
                .setPositiveButton("保存修改", null)
                .create();
        dialog.setOnShowListener(ignored -> dialog.getButton(
                android.content.DialogInterface.BUTTON_POSITIVE).setOnClickListener(v -> {
            String newName = name.getText().toString().trim();
            if (newName.isEmpty()) {
                name.setError("姓名不能为空");
                name.requestFocus();
                return;
            }
            try {
                identities.updateProfile(record.name, newName,
                        studentId.getText().toString(),
                        department.getText().toString(),
                        note.getText().toString());
                dialog.dismiss();
                toast("个人资料已更新，人脸特征保持不变");
                showPage(1);
            } catch (Exception e) {
                toast("保存失败：" + e.getMessage());
            }
        }));
        dialog.show();
    }

    private void beginAvatarRefresh(IdentityStore.Record record) {
        if (modelsReadyCount() != 3) {
            toast("模型尚未就绪，暂时不能更新头像");
            return;
        }
        pendingEnrollment = null;
        pendingAvatarRefreshName = record.name;
        resetLive();
        showPage(0);
        ensureCameraPermissionAndStart();
        updateEnrollmentUi();
        toast("请由「" + record.name + "」本人正对镜头完成验证");
    }

    private void confirmAvatarRefresh() {
        if (enrolling || pendingAvatarRefreshName == null) return;
        if (!hasFreshLiveResult() || latestFaceThumbnail == null) {
            toast("请保持正脸，等待连续验证通过");
            updateEnrollmentUi();
            return;
        }
        if (!pendingAvatarRefreshName.equals(latestMatchedName)) {
            toast("当前人脸与目标档案不匹配，未修改任何数据");
            return;
        }
        byte[] jpeg = encodeThumbnail(latestFaceThumbnail);
        if (jpeg == null || jpeg.length == 0) {
            toast("头像生成失败，请调整位置后重试");
            return;
        }
        enrolling = true;
        updateEnrollmentUi();
        try {
            identities.updateThumbnail(pendingAvatarRefreshName, jpeg);
            String updatedName = pendingAvatarRefreshName;
            pendingAvatarRefreshName = null;
            resetLive();
            toast("「" + updatedName + "」的头像已更新");
            showPage(1);
        } catch (Exception e) {
            toast("头像更新失败：" + e.getMessage());
        } finally {
            enrolling = false;
            updateEnrollmentUi();
        }
    }

    private void startEnrollment(String name, String studentId, String department, String note) {
        if (modelsReadyCount() != 3) {
            toast("AI 模型未就绪，请到设置页检查");
            return;
        }
        new MaterialAlertDialogBuilder(this)
                .setTitle("人脸采集授权")
                .setMessage("请确认采集对象本人已知情并同意。应用仅在本机加密保存人脸特征和头像缩略图，不保存完整摄像头照片，也不会上传数据。")
                .setNegativeButton("取消", null)
                .setPositiveButton("同意并开始", (d, w) -> {
                    clearVerifiedSnapshot();
                    pendingEnrollment = name;
                    pendingStudentId = studentId;
                    pendingDepartment = department;
                    pendingNote = note;
                    showPage(0);
                    ensureCameraPermissionAndStart();
                    updateEnrollmentUi();
                }).show();
    }

    private void saveVerifiedSnapshot(String name, String studentId, String department, String note) {
        if (!hasFreshVerifiedSnapshot() || verifiedFaceThumbnailSnapshot == null) {
            clearVerifiedSnapshot();
            toast("验证结果已过期，请重新进行人脸验证");
            showPage(0);
            return;
        }
        try {
            byte[] jpeg = encodeThumbnail(verifiedFaceThumbnailSnapshot);
            if (jpeg == null || jpeg.length == 0) {
                toast("头像生成失败，请返回首页重新采集");
                return;
            }
            identities.register(name, verifiedEmbeddingSnapshot, studentId, department, note, jpeg);
            clearVerifiedSnapshot();
            toast("注册成功，身份档案已保存");
            optionalIdentityExpanded = false;
            showPage(1);
        } catch (Exception e) {
            toast("注册失败：" + e.getMessage());
        }
    }

    private View createRecordAvatar(IdentityStore.Record record, int sizeDp) {
        FrameLayout frame = new FrameLayout(this);
        frame.setBackground(roundDrawable(Color.rgb(232, 239, 249), dp(14)));
        frame.setClipToOutline(true);
        byte[] bytes = decodeThumbnailBytes(record.thumbnailBase64);
        Bitmap bitmap = bytes == null ? null : BitmapFactory.decodeByteArray(bytes, 0, bytes.length);
        if (bitmap != null) {
            ImageView image = new ImageView(this);
            image.setScaleType(ImageView.ScaleType.CENTER_CROP);
            image.setImageBitmap(bitmap);
            frame.addView(image, new FrameLayout.LayoutParams(-1, -1));
        } else {
            TextView initial = text(record.name.isEmpty() ? "?" : record.name.substring(0, 1),
                    Math.max(18, sizeDp / 2), C_BLUE, true);
            initial.setGravity(Gravity.CENTER);
            frame.addView(initial, new FrameLayout.LayoutParams(-1, -1));
        }
        return frame;
    }

    private byte[] decodeThumbnailBytes(String base64) {
        if (base64 == null || base64.isEmpty()) return null;
        try {
            return android.util.Base64.decode(base64, android.util.Base64.NO_WRAP);
        } catch (Exception ignored) {
            return null;
        }
    }

    private boolean hasUsableThumbnail(IdentityStore.Record record) {
        byte[] bytes = decodeThumbnailBytes(record.thumbnailBase64);
        if (bytes == null || bytes.length == 0) return false;
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(bytes, 0, bytes.length, options);
        return options.outWidth > 0 && options.outHeight > 0;
    }

    private String buildRecordMeta(IdentityStore.Record record) {
        StringBuilder meta = new StringBuilder();
        if (!record.studentId.isEmpty()) meta.append(record.studentId);
        if (!record.department.isEmpty()) {
            if (meta.length() > 0) meta.append(" · ");
            meta.append(record.department);
        }
        if (!record.note.isEmpty()) {
            if (meta.length() > 0) meta.append(" · ");
            meta.append(record.note);
        }
        return meta.toString();
    }

    private String formatRecordDate(long timestamp) {
        if (timestamp <= 0) return "注册时间未知";
        return "注册于 " + new SimpleDateFormat("yyyy-MM-dd", Locale.CHINA).format(new Date(timestamp));
    }

    private void showIdentityDetail(IdentityStore.Record record) {
        LinearLayout detail = new LinearLayout(this);
        detail.setOrientation(LinearLayout.VERTICAL);
        detail.setGravity(Gravity.CENTER_HORIZONTAL);
        detail.setPadding(dp(8), dp(8), dp(8), dp(4));
        detail.addView(createRecordAvatar(record, 148),
                new LinearLayout.LayoutParams(dp(148), dp(148)));
        TextView name = text(record.name, 20, C_TEXT, true);
        name.setPadding(0, dp(12), 0, dp(10));
        detail.addView(name);
        StringBuilder contentText = new StringBuilder();
        if (!record.studentId.isEmpty()) contentText.append("学号 / 编号：").append(record.studentId).append("\n");
        if (!record.department.isEmpty()) contentText.append("学院 / 班级：").append(record.department).append("\n");
        if (!record.note.isEmpty()) contentText.append("备注：").append(record.note).append("\n");
        if (!hasUsableThumbnail(record)) {
            contentText.append("尚未保存有效头像，可点击“补录头像”完成采集。\n");
        }
        contentText.append(formatRecordDate(record.createdAt));
        TextView info = text(contentText.toString(), 13, C_SECONDARY, false);
        info.setGravity(Gravity.CENTER);
        info.setLineSpacing(dp(4), 1f);
        detail.addView(info);
        new MaterialAlertDialogBuilder(this)
                .setTitle("身份档案")
                .setView(detail)
                .setNegativeButton("删除档案", (d, w) -> new MaterialAlertDialogBuilder(this)
                        .setTitle("删除该身份？")
                        .setMessage("删除后将移除该身份的人脸模板和资料，且无法恢复。")
                        .setNegativeButton("取消", null)
                        .setPositiveButton("删除", (d2, w2) -> {
                            try {
                                identities.delete(record.name);
                                showPage(1);
                            } catch (Exception e) {
                                toast("删除失败：" + e.getMessage());
                            }
                        }).show())
                .setNeutralButton("编辑资料", (d, w) -> showEditIdentityDialog(record))
                .setPositiveButton(hasUsableThumbnail(record) ? "更新头像" : "补录头像",
                        (d, w) -> beginAvatarRefresh(record))
                .show();
    }

    private void confirmEnrollment() {
        if (enrolling) return;
        if (pendingEnrollment == null) {
            toast("请先在人脸管理页填写资料并开始验证");
            return;
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            toast("请先允许摄像头访问");
            ensureCameraPermissionAndStart();
            return;
        }
        if (!cameraForeground || currentPage != 0) {
            toast("请保持应用在前台并返回首页");
            return;
        }
        if (modelPipelineError != null) {
            toast("识别暂不可用，请到设置页检查模型");
            return;
        }
        if (!hasFreshLiveResult()) {
            toast("验证结果已失效，请保持正脸重新验证");
            updateEnrollmentUi();
            return;
        }
        if (latestFaceThumbnail == null) {
            toast("正在准备头像，请保持正脸等待下一次识别");
            return;
        }

        String name = pendingEnrollment;
        float[] vector = latestEmbedding.clone();
        byte[] thumbnail = encodeThumbnail(latestFaceThumbnail);
        if (thumbnail == null || thumbnail.length == 0) {
            toast("头像生成失败，请保持正脸等待下一帧");
            return;
        }
        enrolling = true;
        updateEnrollmentUi();
        try {
            identities.register(name, vector, pendingStudentId, pendingDepartment, pendingNote, thumbnail);
            pendingEnrollment = null;
            pendingStudentId = "";
            pendingDepartment = "";
            pendingNote = "";
            resetLive();
            toast("注册成功，身份档案已保存");
            optionalIdentityExpanded = false;
            showPage(1);
        } catch (Exception e) {
            toast("注册失败：" + e.getMessage());
        } finally {
            java.util.Arrays.fill(vector, 0f);
            enrolling = false;
            updateEnrollmentUi();
        }
    }

    private byte[] encodeThumbnail(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) return null;
        Bitmap scaled = bitmap;
        if (bitmap.getWidth() > 112 || bitmap.getHeight() > 112) {
            scaled = Bitmap.createScaledBitmap(bitmap, 112, 112, true);
        }
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        scaled.compress(Bitmap.CompressFormat.JPEG, 76, output);
        if (scaled != bitmap && !scaled.isRecycled()) scaled.recycle();
        byte[] bytes = output.toByteArray();
        if (bytes.length > 48 * 1024) {
            output.reset();
            Bitmap smaller = Bitmap.createScaledBitmap(bitmap, 80, 80, true);
            smaller.compress(Bitmap.CompressFormat.JPEG, 68, output);
            smaller.recycle();
            bytes = output.toByteArray();
        }
        if (bytes.length == 0) return null;
        Bitmap verification = BitmapFactory.decodeByteArray(bytes, 0, bytes.length);
        if (verification == null) return null;
        verification.recycle();
        return bytes;
    }

    /**
     * Normal users do not need a separate system-debug tab. Keep the OS-lab
     * controls together with experiment analysis, while hiding raw IPC buttons.
     */
    private void addDeviceExperimentSection(LinearLayout page) {
        MaterialCardView statusCard = createCard(page);
        LinearLayout statusBody = cardContent(statusCard);
        systemStatusText = text("正在读取设备状态…", 14, C_TEXT, false);
        systemStatusText.setLineSpacing(dp(4), 1f);
        statusBody.addView(systemStatusText);

        MaterialButton details = secondaryButton("查看完整运行指标");
        details.setOnClickListener(v -> new MaterialAlertDialogBuilder(this)
                .setTitle("完整运行指标")
                .setMessage(buildSystemStatusReport())
                .setPositiveButton("关闭", null).show());
        statusBody.addView(details);
    }

    private void buildExperimentPage() {
        LinearLayout page = newPage("实验中心", "设备状态 · 运行配置 · 性能对照");

        addSectionHeading(page, "设备状态", "运行概况");
        addDeviceExperimentSection(page);

        addSectionHeading(page, "运行配置", "按需调整实验参数");
        MaterialCardView configCard = createCard(page);
        LinearLayout configBody = cardContent(configCard);

        Switch processMode = new Switch(this);
        processMode.setText("双进程推理");
        processMode.setTextColor(C_TEXT);
        processMode.setChecked(dualProcess);
        processMode.setPadding(0, dp(4), 0, dp(4));
        processMode.setOnCheckedChangeListener((button, checked) -> {
            if (dualProcess == checked) return;
            dualProcess = checked;
            captureEpoch.incrementAndGet();
            resetLive();
            modelPipelineError = null;
            currentConfig = (checked ? "双进程" : "单进程")
                    + "模型推理 / " + workerCount + " 个调度线程";
            if (checked) {
                bindInferenceService();
                toast("已切换为双进程推理");
            } else {
                if (serviceBound) disconnectService();
                toast("已切换为单进程推理");
            }
            refreshStatus();
        });
        configBody.addView(processMode);

        Switch powerSwitch = new Switch(this);
        powerSwitch.setText("智能温控省电");
        powerSwitch.setTextColor(C_TEXT);
        powerSwitch.setPadding(0, dp(4), 0, dp(4));
        powerSwitch.setChecked(power.isEnabled());
        powerSwitch.setOnCheckedChangeListener((buttonView, checked) -> {
            power.setEnabled(checked);
            refreshStatus();
        });
        configBody.addView(powerSwitch);

        TextView threadTitle = text("推理线程", 14, C_TEXT, true);
        threadTitle.setPadding(0, dp(13), 0, dp(4));
        configBody.addView(threadTitle);
        RadioGroup group = new RadioGroup(this);
        group.setOrientation(RadioGroup.HORIZONTAL);
        int selectedId = View.generateViewId();
        for (int n : new int[]{1, 2, 4}) {
            RadioButton radio = new RadioButton(this);
            radio.setId(View.generateViewId());
            radio.setText(n + " 线程");
            radio.setTextColor(C_TEXT);
            radio.setButtonTintList(ColorStateList.valueOf(C_BLUE));
            group.addView(radio);
            if (n == workerCount) selectedId = radio.getId();
        }
        group.check(selectedId);
        configBody.addView(group);

        Switch opt = new Switch(this);
        opt.setText("ONNX 图优化");
        opt.setTextColor(C_TEXT);
        opt.setPadding(0, dp(4), 0, dp(4));
        opt.setChecked(graphOptimized);
        configBody.addView(opt);

        MaterialButton apply = primaryButton("应用配置");
        apply.setOnClickListener(v -> {
            int checkedId = group.getCheckedRadioButtonId();
            RadioButton selected = group.findViewById(checkedId);
            if (selected != null) {
                int next = Integer.parseInt(selected.getText().toString().substring(0, 1));
                if (!dispatcher.setWorkerCount(next)) {
                    toast("当前推理尚未结束，请稍后重试");
                    return;
                }
                workerCount = next;
                graphOptimized = opt.isChecked();
                captureEpoch.incrementAndGet();
                resetLive();
                modelPipelineError = null;
                currentConfig = (dualProcess ? "双进程" : "单进程")
                        + "推理 / " + workerCount + " 线程 / 图优化=" + graphOptimized;
                toast("配置已应用");
                refreshStatus();
            }
        });
        configBody.addView(apply);

        addSectionHeading(page, "实验结果", "实时统计与数据导出");
        MaterialCardView statsCard = createCard(page);
        LinearLayout statsBody = cardContent(statsCard);
        experimentStatsText = text(statsSummary(), 12, C_SECONDARY, false);
        experimentStatsText.setLineSpacing(dp(4), 1f);
        statsBody.addView(experimentStatsText);

        MaterialButton stress = primaryButton("限流对照测试");
        stress.setOnClickListener(v -> {
            if (comparisonThread != null) {
                toast("正在测试，请稍候");
                return;
            }
            final int workers = workerCount;
            stress.setEnabled(false);
            stress.setText("测试中…");
            comparisonThread = new Thread(() -> {
                String result;
                try {
                    result = FrameDispatcher.compareScheduling(workers);
                } catch (InterruptedException cancelled) {
                    Thread.currentThread().interrupt();
                    return;
                } catch (IllegalStateException error) {
                    result = error.getMessage();
                }
                final String message = result;
                runOnUiThread(() -> {
                    comparisonThread = null;
                    if (isFinishing() || isDestroyed()) return;
                    stress.setEnabled(true);
                    stress.setText("限流对照测试");
                    new MaterialAlertDialogBuilder(this)
                            .setTitle("限流对照结果")
                            .setMessage(message)
                            .setPositiveButton("确定", null).show();
                });
            }, "scheduler-comparison");
            comparisonThread.start();
        });
        statsBody.addView(stress);

        MaterialButton export = secondaryButton("导出 CSV 数据");
        export.setOnClickListener(v -> {
            try {
                File file = metrics.exportCsv(this);
                toast("CSV 已导出：\n" + file.getAbsolutePath());
            } catch (Exception e) {
                toast("导出失败：" + e.getMessage());
            }
        });
        statsBody.addView(export);

        MaterialButton report = secondaryButton("生成实验报告");
        report.setOnClickListener(v -> {
            try {
                File file = metrics.exportReport(this,
                        android.os.Build.MANUFACTURER + " " + android.os.Build.MODEL, currentConfig);
                toast("报告已生成：\n" + file.getAbsolutePath());
            } catch (Exception e) {
                toast("生成失败：" + e.getMessage());
            }
        });
        statsBody.addView(report);

        MaterialButton clear = secondaryButton("重置统计数据");
        clear.setOnClickListener(v -> new MaterialAlertDialogBuilder(this)
                .setTitle("重置统计数据？")
                .setMessage("仅清除当前会话统计，不会删除已导出的文件。")
                .setNegativeButton("取消", null)
                .setPositiveButton("重置", (dialog, which) -> {
                    metrics.clear();
                    experimentStatsText.setText(statsSummary());
                }).show());
        statsBody.addView(clear);
    }

    private void buildSettingsPage() {
        LinearLayout page = newPage("设置", "模型与隐私");

        MaterialCardView modelCard = createCard(page);
        LinearLayout inner = cardContent(modelCard);
        LinearLayout modelTitle = new LinearLayout(this);
        modelTitle.setOrientation(LinearLayout.HORIZONTAL);
        modelTitle.setGravity(Gravity.CENTER_VERTICAL);
        modelTitle.addView(text("AI 模型", 18, C_TEXT, true),
                new LinearLayout.LayoutParams(0, -2, 1f));
        modelTitle.addView(pill(modelsReadyCount() + "/3 就绪",
                modelsReadyCount() == 3 ? C_GREEN : C_AMBER));
        inner.addView(modelTitle);
        addModelRow(inner, "人脸检测", "det_500m.onnx");
        addModelRow(inner, "特征提取", "w600k_mbf.onnx");
        addModelRow(inner, "活体检测", "minifasnet_v2.onnx");

        MaterialButton retryPipeline = secondaryButton("重新初始化模型");
        retryPipeline.setOnClickListener(v -> {
            if (modelBusy.get()) {
                toast("模型正在运行，请稍后重试");
                return;
            }
            models.close();
            modelPipeline = new FaceModelPipeline(this, models);
            modelPipelineError = null;
            modelWarmupStarted.set(false);
            toast("模型状态已重置");
            showPage(0);
        });
        inner.addView(retryPipeline);

        MaterialCardView privacyCard = createCard(page);
        LinearLayout privacyBody = cardContent(privacyCard);
        privacyBody.addView(text("隐私与数据", 17, C_TEXT, true));
        TextView privacyRow = text("查看本地存储与数据保护说明     ›", 14, C_BLUE, true);
        privacyRow.setPadding(0, dp(14), 0, dp(5));
        privacyRow.setOnClickListener(v -> new MaterialAlertDialogBuilder(this)
                .setTitle("隐私与数据")
                .setMessage("摄像头画面仅在本机处理，不会上传。注册后仅保存 AES-GCM 加密的人脸特征、头像缩略图和资料，不保存完整摄像头照片。数据保存在应用私有空间，可在“人脸管理”中删除。")
                .setPositiveButton("知道了", null).show());
        privacyBody.addView(privacyRow);

        MaterialCardView aboutCard = createCard(page);
        LinearLayout aboutBody = cardContent(aboutCard);
        aboutBody.addView(text("关于 FaceOSLab", 17, C_TEXT, true));
        TextView aboutRow = text("版本、模型来源与使用边界     ›", 14, C_BLUE, true);
        aboutRow.setPadding(0, dp(14), 0, dp(5));
        aboutRow.setOnClickListener(v -> new MaterialAlertDialogBuilder(this)
                .setTitle("关于 FaceOSLab")
                .setMessage("FaceOSLab Apple Edition\n版本：2.3.6\n最低系统：Android 8.0（API 26）\n\n本应用用于课程教学与实验，不是产品级身份认证系统。不得用于门禁、支付或系统解锁。InsightFace 权重仅供非商业研究；再分发模型前请核对各模型许可。")
                .setPositiveButton("关闭", null).show());
        aboutBody.addView(aboutRow);
    }

    private void addModelStatusRows(LinearLayout page) {
        MaterialCardView card = createCard(page);
        LinearLayout inner = cardContent(card);
        inner.addView(text("模型准备情况", 17, C_TEXT, true));
        addModelStatusText(inner, "det_500m.onnx");
        addModelStatusText(inner, "w600k_mbf.onnx");
        addModelStatusText(inner, "minifasnet_v2.onnx");
    }

    private void addModelStatusText(LinearLayout parent, String name) {
        TextView t = text(name + "  ·  " + models.status(this, name), 12, C_SECONDARY, false);
        t.setPadding(0, dp(6), 0, dp(3));
        parent.addView(t);
    }

    private void addModelRow(LinearLayout parent, String label, String fileName) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp(12), 0, dp(12));
        LinearLayout labels = new LinearLayout(this);
        labels.setOrientation(LinearLayout.VERTICAL);
        labels.addView(text(label, 14, C_TEXT, true));
        labels.addView(text(fileName, 11, C_SECONDARY, false));
        row.addView(labels, new LinearLayout.LayoutParams(0, -2, 1f));
        TextView status = text(models.status(this, fileName), 11,
                models.isPresent(this, fileName) ? C_GREEN : C_AMBER, true);
        row.addView(status);
        parent.addView(row);
        View divider = new View(this);
        divider.setBackgroundColor(C_BORDER);
        parent.addView(divider, new LinearLayout.LayoutParams(-1, dp(1)));
    }

    private void ensureCameraPermissionAndStart() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 200);
        }
    }

    @Override public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == 200 && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else if (requestCode == 200) {
            cameraStatus = "未获得摄像头权限。请在系统设置中允许 FaceOSLab 使用摄像头。";
            updateEnrollmentUi();
            toast("未获得摄像头权限，无法进行人脸注册。");
        }
    }

    private void startCamera() {
        if (previewView == null || currentPage != 0 || cameraStarting || cameraStarted) return;
        final long startToken = cameraStartToken.incrementAndGet();
        cameraStarting = true;
        cameraStarted = false;
        cameraStatus = "正在启动摄像头…";
        updateEnrollmentUi();
        ListenableFuture<ProcessCameraProvider> future = ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            try {
                ProcessCameraProvider provider = future.get();
                if (startToken != cameraStartToken.get() || currentPage != 0
                        || previewView == null || isFinishing()) {
                    return;
                }
                cameraProvider = provider;
                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());
                ImageAnalysis analysis = new ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build();
                analysis.setAnalyzer(cameraExecutor, this::analyzeFrame);
                provider.unbindAll();
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis);
                if (previewPlaceholder != null) previewPlaceholder.setVisibility(View.GONE);
                cameraStarted = true;
                cameraStatus = "摄像头已开启，请将一张人脸置于画面中央。";
                updateEnrollmentUi();
            } catch (Exception e) {
                if (startToken != cameraStartToken.get()) return;
                if (previewPlaceholder != null) {
                    previewPlaceholder.setText("摄像头暂不可用\n请检查权限或重试");
                    previewPlaceholder.setVisibility(View.VISIBLE);
                }
                cameraStarted = false;
                cameraStatus = "摄像头启动失败：" + e.getMessage();
                updateEnrollmentUi();
                toast("摄像头启动失败，请检查权限或重试");
            } finally {
                if (startToken == cameraStartToken.get()) {
                    cameraStarting = false;
                    updateEnrollmentUi();
                }
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void analyzeFrame(ImageProxy image) {
        long arrival = System.nanoTime();
        if(!cameraForeground||currentPage!=0){image.close();return;}
        final long epoch=captureEpoch.get();
        final Messenger inferenceMessenger = remoteMessenger;
        // If the optional service is still connecting or has disconnected, run locally.
        // This prevents the camera pipeline from silently dropping every registration frame.
        final boolean remoteMode = dualProcess && inferenceMessenger != null;
        final int inferThreads=workerCount;
        final boolean optimized=graphOptimized;
        analyzedFrames.incrementAndGet();
        int skip = power.recommendedFrameSkip();
        long index = frameIndex.incrementAndGet();
        if (skip > 0 && (index % (skip + 1)) != 0) {
            dispatcher.noteDropped(); image.close();
            return;
        }

        boolean haveScrfd = models != null && models.isPresent(this, "det_500m.onnx");
        boolean haveW600k = models != null && models.isPresent(this, "w600k_mbf.onnx");
        boolean haveLive=models!=null&&models.isPresent(this,"minifasnet_v2.onnx");
        boolean reserveModelSlot = haveScrfd && haveW600k && haveLive && modelPipelineError == null
                && index % (3L * (skip + 1L)) == 0 && modelBusy.compareAndSet(false, true);

        if(!reserveModelSlot)dispatcher.noteDropped();
        // Convert while the ImageProxy is valid; the actual ONNX work runs off the camera thread.
        Bitmap modelBitmap = null;
        if (reserveModelSlot) {
            try {
                modelBitmap = imageProxyToBitmap(image);
            } catch (Exception e) {
                final String conversionError = "画面处理失败，请重新开启摄像头";
                modelBusy.set(false);
                runOnUiThread(() -> {
                    if (currentPage == 0 && modelInferenceText != null) {
                        modelInferenceText.setText(conversionError);
                    }
                });
            }
        }

        android.media.Image mediaImage = image.getImage();
        if (mediaImage == null) {
            if (modelBitmap != null && !modelBitmap.isRecycled()) modelBitmap.recycle();
            if (reserveModelSlot) modelBusy.set(false);
            image.close();
            return;
        }

        try {
            InputImage input = InputImage.fromMediaImage(mediaImage, image.getImageInfo().getRotationDegrees());
            faceDetector.process(input)
                    .addOnSuccessListener(faces -> {
                        String advice = coach.evaluate(image, faces);
                        long detectionFinished = System.nanoTime();
                        metrics.record("mlkit_face_detection", (detectionFinished - arrival) / 1_000_000.0);

                        long now = SystemClock.uptimeMillis();
                        if (now - lastCoachUiMs.get() > 700) {
                            lastCoachUiMs.set(now);
                            runOnUiThread(() -> {
                                if (coachText != null && currentPage == 0) {
                                    coachText.setText(advice);
                                }
                                if (homeModelText != null && currentPage == 0) homeModelText.setText(modelSummary());
                            });
                        }
                    })
                    .addOnFailureListener(error -> runOnUiThread(() -> {
                        if (coachText != null && currentPage == 0) {
                            coachText.setText("人脸检测暂不可用，请重试");
                        }
                    }))
                    .addOnCompleteListener(task -> image.close());
        } catch (Exception e) {
            image.close();
        }

        if (modelBitmap != null) {
            final Bitmap bitmapForInference = modelBitmap;
            try {
                boolean queued=dispatcher.submitTask(arrival,"inference_queue_and_preprocess",() -> {
                    try {
                        if (modelWarmupStarted.compareAndSet(false, true)) {
                            runOnUiThread(() -> {
                                if (currentPage == 0 && modelInferenceText != null) {
                                    modelInferenceText.setText("正在准备 AI 模型…");
                                }
                            });
                        }
                        if(!remoteMode&&(models.configure(inferThreads,optimized)||modelPipeline==null))modelPipeline=new FaceModelPipeline(this,models);
                        long pipelineStart = System.nanoTime();
                        boolean usedRemote = remoteMode;
                        FaceModelPipeline.Result result;
                        if (usedRemote) {
                            try {
                                result = RemoteInference.run(this, inferenceMessenger,
                                        bitmapForInference, inferThreads, optimized);
                            } catch (Exception remoteError) {
                                // Keep enrollment usable even if the optional Binder process fails.
                                usedRemote = false;
                                if (models.configure(inferThreads, optimized) || modelPipeline == null) {
                                    modelPipeline = new FaceModelPipeline(this, models);
                                }
                                result = modelPipeline.analyze(bitmapForInference);
                                runOnUiThread(() -> {
                                    if (currentPage == 0 && modelInferenceText != null) {
                                        modelInferenceText.setText("已切回本机推理");
                                    }
                                });
                            }
                        } else {
                            if (models.configure(inferThreads, optimized) || modelPipeline == null) {
                                modelPipeline = new FaceModelPipeline(this, models);
                            }
                            result = modelPipeline.analyze(bitmapForInference);
                        }
                        final boolean resultWasRemote = usedRemote;
                        double totalMs = (System.nanoTime() - pipelineStart) / 1_000_000.0;
                        metrics.record("scrfd_detection", result.detectionMs);
                        if(result.liveScore>=0) metrics.record("minifasnet_liveness",result.livenessMs);
                        if (result.embeddingReady) metrics.record("w600k_mbf_embedding", result.embeddingMs);
                        metrics.record("onnx_pipeline_total", totalMs);
                        metrics.record(resultWasRemote?"dual_pipeline_total":"single_pipeline_total",totalMs);
                        metrics.record((resultWasRemote?"dual":"single")+"_t"+inferThreads+"_graph"+(optimized?"on":"off")+"_total",totalMs);
                        metrics.record(optimized?"graph_on_total":"graph_off_total",totalMs);
                        long done=SystemClock.elapsedRealtime();if(firstCompletedMs==0)firstCompletedMs=done;lastCompletedMs=done;completedFrames.incrementAndGet();
                        metrics.record("camera_to_result",(System.nanoTime()-arrival)/1_000_000.0);
                        if(resultWasRemote) metrics.record("ipc_inference_roundtrip",totalMs);

                        int bitmapWidth = bitmapForInference.getWidth();
                        int bitmapHeight = bitmapForInference.getHeight();
                        Bitmap faceThumbnailCandidate = null;
                        if (result.embeddingReady && result.detections.size() == 1) {
                            try {
                                faceThumbnailCandidate = createFaceThumbnail(
                                        bitmapForInference, result.detections.get(0));
                            } catch (Exception ignored) { }
                        }
                        // Capture immutable snapshots for the UI callback.
                        // `result` is assigned in multiple branches above, so it is not
                        // effectively final and cannot be referenced directly by a lambda.
                        final FaceModelPipeline.Result resultForUi = result;
                        final double totalMsForUi = totalMs;
                        final boolean resultWasRemoteForUi = resultWasRemote;
                        final Bitmap thumbnailForUi = faceThumbnailCandidate;
                        runOnUiThread(() -> {
                            if(currentPage!=0||!cameraForeground||captureEpoch.get()!=epoch) {
                                if (thumbnailForUi != null && !thumbnailForUi.isRecycled()) thumbnailForUi.recycle();
                                return;
                            }
                            if(faceOverlayView!=null)faceOverlayView.setDetections(
                                    resultForUi.detections,bitmapWidth,bitmapHeight);
                            acceptResult(resultForUi,totalMsForUi,resultWasRemoteForUi,thumbnailForUi);
                        });
                    } catch (Exception e) {
                        if(captureEpoch.get()!=epoch)return;
                        modelPipelineError = e.getClass().getSimpleName() + "：" + e.getMessage();
                        runOnUiThread(() -> {
                            if (currentPage == 0 && modelInferenceText != null) modelInferenceText.setText("AI 分析暂不可用，请到设置中重试");
                            resetLive();
                            if (faceOverlayView != null) faceOverlayView.clear();
                        });
                    } finally {
                        if (!bitmapForInference.isRecycled()) bitmapForInference.recycle();
                        modelBusy.set(false);
                    }
                });
                if(!queued){bitmapForInference.recycle();modelBusy.set(false);}
            } catch (Exception e) {
                if (!bitmapForInference.isRecycled()) bitmapForInference.recycle();
                modelBusy.set(false);
                modelPipelineError = "无法提交模型推理任务：" + e.getMessage();
            }
        } else if (reserveModelSlot) {
            // The conversion failed before the model task was queued.
            modelBusy.set(false);
        } else if (!haveScrfd || !haveW600k || !haveLive) {
            runOnUiThread(() -> {
                if (currentPage == 0 && modelInferenceText != null) {
                    modelInferenceText.setText("AI 模型未就绪，请到设置页检查");
                }
                if (faceOverlayView != null) faceOverlayView.clear();
            });
        } else if (modelPipelineError != null) {
            runOnUiThread(() -> {
                if (currentPage == 0 && modelInferenceText != null) modelInferenceText.setText("AI 分析暂不可用，请到设置中重试");
            });
        }
    }

    private void acceptResult(FaceModelPipeline.Result r, double totalMs, boolean remoteMode,
                              Bitmap faceThumbnailCandidate) {
        long now = SystemClock.elapsedRealtime();
        String status;
        boolean keepThumbnail = false;
        if (r.detections.size() != 1) {
            resetLive();
            status = r.detections.isEmpty() ? "未检测到人脸" : "请保持画面中只有一人";
        } else if (!r.embeddingReady || !Float.isFinite(r.liveScore)) {
            resetLive();
            int padClass = predictedPadClass(r.liveProbabilities);
            status = padClass >= 0 && padClass != MiniFasNetV2.LIVE_CLASS_INDEX
                    ? "活体检测未通过" : "正在分析，请保持正脸";
        } else {
            boolean continuous = previousLiveEmbedding != null && now - previousLiveMs <= 3500
                    && W600kMbfEmbedder.cosineSimilarity(previousLiveEmbedding, r.embedding) >= 0.65f;
            liveStreak = continuous ? Math.min(3, liveStreak + 1) : 1;
            previousLiveEmbedding = r.embedding;
            previousLiveMs = now;
            if (liveStreak < 3) {
                latestEmbedding = null;
                latestMatchedName = null;
                if (latestFaceThumbnail != null && !latestFaceThumbnail.isRecycled()) {
                    latestFaceThumbnail.recycle();
                }
                latestFaceThumbnail = null;
                status = "正在验证，请保持稳定";
            } else {
                latestEmbedding = r.embedding;
                latestEmbeddingMs = now;
                if (faceThumbnailCandidate != null) {
                    if (latestFaceThumbnail != null && !latestFaceThumbnail.isRecycled()) {
                        latestFaceThumbnail.recycle();
                    }
                    latestFaceThumbnail = faceThumbnailCandidate;
                    keepThumbnail = true;
                }
                try {
                    IdentityStore.Match m = identities.match(r.embedding);
                    latestMatchedName = m.name;
                    status = m.name != null ? "已识别：" + m.name
                            : "验证成功，可以注册";
                } catch (Exception e) {
                    latestMatchedName = null;
                    status = "验证通过，可以注册";
                }
            }
        }
        if (!keepThumbnail && faceThumbnailCandidate != null && !faceThumbnailCandidate.isRecycled()) {
            faceThumbnailCandidate.recycle();
        }
        cameraStatus = status;
        if (modelInferenceText != null) modelInferenceText.setText(status);
        updateEnrollmentUi();

        final long timestamp = latestEmbeddingMs;
        if (timestamp > 0) {
            mainHandler.postDelayed(() -> {
                if (latestEmbeddingMs == timestamp
                        && SystemClock.elapsedRealtime() - timestamp > 3500) {
                    resetLive();
                    if (currentPage == 0 && modelInferenceText != null) {
                        modelInferenceText.setText("请重新正对镜头进行检测");
                    }
                }
            }, 3600);
        }
    }

    private Bitmap createFaceThumbnail(Bitmap frame, ScrfdDetector.Detection face) {
        if (frame == null || frame.isRecycled() || face == null) return null;
        float boxWidth = Math.max(1f, face.right - face.left);
        float boxHeight = Math.max(1f, face.bottom - face.top);
        float side = Math.max(boxWidth, boxHeight) * 1.28f;
        float centerX = (face.left + face.right) * 0.5f;
        float centerY = (face.top + face.bottom) * 0.5f;
        int left = Math.max(0, Math.round(centerX - side * 0.5f));
        int top = Math.max(0, Math.round(centerY - side * 0.5f));
        int right = Math.min(frame.getWidth(), Math.round(centerX + side * 0.5f));
        int bottom = Math.min(frame.getHeight(), Math.round(centerY + side * 0.5f));
        int width = right - left;
        int height = bottom - top;
        if (width < 8 || height < 8) return null;
        Bitmap crop = Bitmap.createBitmap(frame, left, top, width, height);
        Bitmap thumb = Bitmap.createScaledBitmap(crop, 112, 112, true);
        if (thumb != crop && crop != frame && !crop.isRecycled()) crop.recycle();
        return thumb;
    }

    private static int predictedPadClass(float[] probabilities) {
        if (probabilities == null || probabilities.length != 3) return -1;
        int best = 0;
        for (int i = 1; i < probabilities.length; i++) {
            if (probabilities[i] > probabilities[best]) best = i;
        }
        return best;
    }

    /**
     * Converts CameraX YUV_420_888 to an upright ARGB bitmap for ONNX inference.
     * Uses direct BT.601 YUV-to-RGB conversion (no JPEG round-trip).
     * Front-camera mirroring is handled by the preview overlay, not by this bitmap.
     */
    private Bitmap imageProxyToBitmap(ImageProxy image) throws Exception {
        int width = image.getWidth();
        int height = image.getHeight();
        if ((width & 1) != 0 || (height & 1) != 0) {
            throw new IllegalArgumentException("YUV 帧宽高必须为偶数，实际 " + width + "×" + height);
        }
        ImageProxy.PlaneProxy[] planes = image.getPlanes();
        if (planes == null || planes.length < 3 || width <= 0 || height <= 0) {
            throw new IllegalArgumentException("摄像头没有提供有效的 YUV_420_888 图像平面");
        }

        ByteBuffer yBuffer = planes[0].getBuffer().duplicate();
        ByteBuffer uBuffer = planes[1].getBuffer().duplicate();
        ByteBuffer vBuffer = planes[2].getBuffer().duplicate();
        int yBase = yBuffer.position();
        int uBase = uBuffer.position();
        int vBase = vBuffer.position();
        int[] argb = new int[width * height];

        for (int row = 0; row < height; row++) {
            int yRow = yBase + row * planes[0].getRowStride();
            int uvRow = row / 2;
            int uRow = uBase + uvRow * planes[1].getRowStride();
            int vRow = vBase + uvRow * planes[2].getRowStride();
            for (int col = 0; col < width; col++) {
                int yIndex = yRow + col * planes[0].getPixelStride();
                int uvCol = col / 2;
                int uIndex = uRow + uvCol * planes[1].getPixelStride();
                int vIndex = vRow + uvCol * planes[2].getPixelStride();
                if (yIndex >= yBuffer.limit() || uIndex >= uBuffer.limit() || vIndex >= vBuffer.limit()) {
                    throw new IllegalArgumentException("YUV 平面步长越界");
                }

                int y = yBuffer.get(yIndex) & 0xff;
                int u = (uBuffer.get(uIndex) & 0xff) - 128;
                int v = (vBuffer.get(vIndex) & 0xff) - 128;
                int c = Math.max(0, y - 16);

                // BT.601 limited-range conversion.
                int red = clampColor((298 * c + 409 * v + 128) >> 8);
                int green = clampColor((298 * c - 100 * u - 208 * v + 128) >> 8);
                int blue = clampColor((298 * c + 516 * u + 128) >> 8);
                argb[row * width + col] = 0xff000000 | (red << 16) | (green << 8) | blue;
            }
        }

        Bitmap decoded = Bitmap.createBitmap(argb, width, height, Bitmap.Config.ARGB_8888);
        int rotation = image.getImageInfo().getRotationDegrees();
        if (rotation == 0) return decoded;
        Matrix matrix = new Matrix();
        matrix.postRotate(rotation);
        Bitmap rotated = Bitmap.createBitmap(decoded, 0, 0, decoded.getWidth(), decoded.getHeight(), matrix, true);
        if (rotated != decoded) decoded.recycle();
        return rotated;
    }

    private static int clampColor(int value) {
        return Math.max(0, Math.min(255, value));
    }

    private void bindInferenceService() {
        if (!dualProcess || serviceBound) return;
        Intent intent = new Intent(this, InferenceService.class);
        serviceBound = bindService(intent, connection, Context.BIND_AUTO_CREATE);
        if (!serviceBound) toast("推理服务连接请求未成功");
        refreshStatus();
    }

    private void disconnectService() {
        if (!serviceBound) {
            toast("当前没有服务连接");
            return;
        }
        try { unbindService(connection); } catch (Exception ignored) { }
        serviceBound = false;
        remoteMessenger = null;
        lastServicePid=-1;
        captureEpoch.incrementAndGet();resetLive();
        refreshStatus();
        toast("已断开客户端连接；服务进程可能仍由系统管理");
    }

    private void pingService() {
        if (remoteMessenger == null) {
            if(!dualProcess){toast("请先开启独立进程模式");return;}
            bindInferenceService();
            toast("正在连接推理服务，请稍后再试");
            return;
        }
        try {
            Message msg = Message.obtain(null, 1);
            msg.replyTo = replyMessenger;
            ipcSentNs = SystemClock.elapsedRealtimeNanos();
            remoteMessenger.send(msg);
        } catch (Exception e) {
            toast("IPC 请求失败：" + e.getMessage());
        }
    }

    private void refreshStatus() {
        int battery = power == null ? -1 : power.batteryPercent();
        String batteryText = battery < 0 ? "不可用" : battery + "%";
        String thermal = power == null ? "未知" : power.thermalLabel();
        if (systemStatusText != null) {
            String mode = dualProcess ? "双进程" : "单进程";
            String queue = dispatcher == null ? "0" : String.valueOf(dispatcher.inFlight());
            systemStatusText.setText("电量 " + batteryText + "   ·   温控 " + thermal
                    + "\n推理 " + mode + "   ·   线程 " + workerCount + "   ·   在途任务 " + queue);
        }
        if (experimentStatsText != null) experimentStatsText.setText(statsSummary());
        if (homeModelText != null) {
            homeModelText.setText(modelsReadyCount() == 3 ? "模型就绪" : "模型待检查");
        }
    }

    private String buildSystemStatusReport() {
        int battery = power == null ? -1 : power.batteryPercent();
        String batteryText = battery < 0 ? "不可用" : battery + "%";
        String service = remoteMessenger != null ? "已连接" : "未连接";
        String servicePid = remoteMessenger == null ? "未连接"
                : lastServicePid < 0 ? "尚未获取" : String.valueOf(lastServicePid);
        String ipc = lastIpcMs < 0 ? "暂无数据" : String.format(Locale.US, "%.2f ms", lastIpcMs);
        double seconds = Math.max(0, (lastCompletedMs - firstCompletedMs) / 1000.0);
        String fps = seconds > 0
                ? String.format(Locale.US, "%.2f", (completedFrames.get() - 1) / seconds) : "暂无";
        return "主进程 PID：" + Process.myPid()
                + "\n推理服务 PID：" + servicePid
                + "\n服务连接：" + service
                + "\n最近 IPC 往返：" + ipc
                + "\n活动线程数：" + Thread.activeCount()
                + "\nSemaphore 可用许可：" + (dispatcher == null ? 0 : dispatcher.availablePermits())
                + "\n在途任务：" + (dispatcher == null ? 0 : dispatcher.inFlight())
                + "\n已处理任务：" + (dispatcher == null ? 0 : dispatcher.processed())
                + "\n丢弃任务：" + (dispatcher == null ? 0 : dispatcher.dropped())
                + "\n已分析摄像头帧：" + analyzedFrames.get()
                + "\n完成模型流水线：" + completedFrames.get()
                + "\n会话平均有效 FPS：" + fps
                + "\nJava 堆使用：" + ((Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / 1048576) + " MB"
                + "\n电量：" + batteryText
                + "\n热状态：" + (power == null ? "未知" : power.thermalLabel())
                + "\n智能省电：" + (power != null && power.isEnabled() ? "开启" : "关闭");
    }

    private String modelSummary() {
        return modelsReadyCount() == 3 ? "模型就绪" : "模型待检查";
    }

    private String modelInferenceSummary() {
        if (modelPipelineError != null) return "AI 分析暂不可用，请到设置中重试";
        if (modelsReadyCount() != 3) return "AI 模型未就绪，请到设置页检查";
        if (dualProcess && remoteMessenger == null) return "AI 分析已就绪 · 本机推理备用";
        return "等待人脸检测";
    }

    private int modelsReadyCount() {
        int count = 0;
        if (models != null && models.isPresent(this, "det_500m.onnx")) count++;
        if (models != null && models.isPresent(this, "w600k_mbf.onnx")) count++;
        if (models != null && models.isPresent(this, "minifasnet_v2.onnx")) count++;
        return count;
    }

    private String statsSummary() {
        if (metrics == null) return "暂无统计数据";
        return "分阶段耗时（ms）\n"
                + metrics.stageSummary("scrfd_detection", "人脸检测") + "\n"
                + metrics.stageSummary("minifasnet_liveness", "活体检测") + "\n"
                + metrics.stageSummary("w600k_mbf_embedding", "特征提取") + "\n"
                + metrics.stageSummary("onnx_pipeline_total", "总耗时") + "\n\n"
                + "配置对照\n"
                + metrics.compare("single_pipeline_total", "dual_pipeline_total", "单进程", "双进程") + "\n"
                + metrics.compare("graph_off_total", "graph_on_total", "关闭图优化", "开启图优化");
    }

    private MaterialButton primaryButton(String label) {
        MaterialButton button = new MaterialButton(this);
        button.setText(label);
        button.setTextSize(14);
        button.setAllCaps(false);
        button.setTextColor(Color.WHITE);
        button.setCornerRadius(dp(14));
        button.setBackgroundTintList(ColorStateList.valueOf(C_BLUE));
        button.setInsetTop(0);
        button.setInsetBottom(0);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, dp(48));
        lp.topMargin = dp(8);
        button.setLayoutParams(lp);
        return button;
    }

    private MaterialButton secondaryButton(String label) {
        MaterialButton button = new MaterialButton(this);
        button.setText(label);
        button.setTextSize(14);
        button.setAllCaps(false);
        button.setTextColor(C_BLUE);
        button.setCornerRadius(dp(14));
        button.setBackgroundTintList(ColorStateList.valueOf(C_WHITE));
        button.setStrokeColor(ColorStateList.valueOf(C_BORDER));
        button.setStrokeWidth(dp(1));
        button.setInsetTop(0);
        button.setInsetBottom(0);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, dp(46));
        lp.topMargin = dp(8);
        button.setLayoutParams(lp);
        return button;
    }

    private TextView text(String value, int size, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(value);
        t.setTextSize(size);
        t.setTextColor(color);
        t.setIncludeFontPadding(false);
        if (bold) t.setTypeface(t.getTypeface(), android.graphics.Typeface.BOLD);
        return t;
    }

    private TextView pill(String label, int color) {
        TextView t = text(label, 11, color, true);
        t.setPadding(dp(10), dp(7), dp(10), dp(7));
        t.setBackground(roundDrawable(Color.argb(22, Color.red(color), Color.green(color), Color.blue(color)), dp(20)));
        return t;
    }

    private android.graphics.drawable.GradientDrawable roundDrawable(int color, int radius) {
        android.graphics.drawable.GradientDrawable d = new android.graphics.drawable.GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(radius);
        return d;
    }

    private void addSpace(LinearLayout parent, int heightDp) {
        View spacer = new View(this);
        parent.addView(spacer, new LinearLayout.LayoutParams(1, dp(heightDp)));
    }

    private int dp(int value) {
        return (int) (value * getResources().getDisplayMetrics().density + 0.5f);
    }

    private void toast(String message) {
        Toast.makeText(this, message, Toast.LENGTH_LONG).show();
    }

    @Override protected void onDestroy() {
        if (comparisonThread != null) comparisonThread.interrupt();
        super.onDestroy();
        mainHandler.removeCallbacks(statusTicker);
        if (cameraProvider != null) cameraProvider.unbindAll();
        cameraExecutor.shutdown();

        cameraForeground=false;captureEpoch.incrementAndGet();resetLive();
        clearVerifiedSnapshot();
        if (dispatcher != null) dispatcher.shutdown();
        final OnnxModelRegistry closing=models;
        new Thread(()->{try{if(dispatcher.awaitTermination(35,TimeUnit.SECONDS)&&closing!=null)closing.close();}catch(InterruptedException e){Thread.currentThread().interrupt();}},"model-cleanup").start();
        if (faceDetector != null) faceDetector.close();
        if (serviceBound) {
            try { unbindService(connection); } catch (Exception ignored) { }
            serviceBound = false;
        }
    }
}
