package com.example.faceoslab;

import android.content.Context;
import android.os.Environment;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;

public final class MetricsStore {
    public static final class Sample {
        public final long timeMs;
        public final String stage;
        public final double latencyMs;
        Sample(long timeMs, String stage, double latencyMs) {
            this.timeMs = timeMs; this.stage = stage; this.latencyMs = latencyMs;
        }
    }

    private final List<Sample> samples = Collections.synchronizedList(new ArrayList<>());

    public void record(String stage, double latencyMs) {
        samples.add(new Sample(System.currentTimeMillis(), stage, latencyMs));
        if (samples.size() > 10000) {
            synchronized (samples) { samples.remove(0); }
        }
    }

    public List<Sample> snapshot() {
        synchronized (samples) { return new ArrayList<>(samples); }
    }

    public void clear() { synchronized (samples) { samples.clear(); } }

    public double percentile(double p) {
        List<Sample> copy = snapshot();
        if (copy.isEmpty()) return Double.NaN;
        List<Double> values = new ArrayList<>();
        for (Sample s : copy) values.add(s.latencyMs);
        Collections.sort(values);
        int idx = (int)Math.ceil(Math.max(0, Math.min(1, p)) * values.size()) - 1;
        return values.get(Math.max(0, Math.min(values.size() - 1, idx)));
    }

    public double mean() {
        List<Sample> copy = snapshot();
        if (copy.isEmpty()) return Double.NaN;
        double sum = 0;
        for (Sample s : copy) sum += s.latencyMs;
        return sum / copy.size();
    }

    private List<Double> valuesFor(String stage){List<Double> vals=new ArrayList<>();for(Sample s:snapshot())if(stage.equals(s.stage))vals.add(s.latencyMs);Collections.sort(vals);return vals;}
    private double avg(List<Double> v){double sum=0;for(double d:v)sum+=d;return v.isEmpty()?Double.NaN:sum/v.size();}
    private double quantile(List<Double> v,double p){return v.isEmpty()?Double.NaN:v.get(Math.max(0,(int)Math.ceil(v.size()*p)-1));}
    public String stageSummary(String stage,String label){List<Double> v=valuesFor(stage);if(v.isEmpty())return label+"：暂无样本";return String.format(Locale.US,"%s n=%d / 均值 %.1f / P50 %.1f / P95 %.1f",label,v.size(),avg(v),quantile(v,.5),quantile(v,.95));}
    public String compare(String a,String b,String la,String lb){List<Double> x=valuesFor(a),y=valuesFor(b);if(x.isEmpty()||y.isEmpty())return la+" 与 "+lb+"：等待两组数据";double base=avg(x);if(base<=0)return "基线耗时异常";return String.format(Locale.US,"%s %.1f (n=%d) / %s %.1f (n=%d)，均值变化 %+.1f%%",la,base,x.size(),lb,avg(y),y.size(),100*(avg(y)-base)/base);}

    public File exportCsv(Context context) throws Exception {
        File dir = experimentDir(context);
        String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File out = new File(dir, "metrics_" + stamp + ".csv");
        StringBuilder b = new StringBuilder("timestamp_ms,stage,latency_ms\n");
        for (Sample s : snapshot()) {
            b.append(s.timeMs).append(",\"").append(s.stage.replace("\"", "\"\"")).append("\",")
                    .append(String.format(Locale.US, "%.4f", s.latencyMs)).append("\n");
        }
        try (FileOutputStream fos = new FileOutputStream(out)) {
            fos.write(b.toString().getBytes(StandardCharsets.UTF_8));
        }
        return out;
    }

    public File exportReport(Context context, String deviceInfo, String config) throws Exception {
        File dir = experimentDir(context);
        String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File out = new File(dir, "report_input_" + stamp + ".md");
        String report = "# FaceOSLab 实验记录草稿\n\n"
                + "- 设备：" + deviceInfo + "\n"
                + "- 配置：" + config + "\n"
                + "- 样本数：" + snapshot().size() + "\n"
                + "- 平均耗时（包含 ML Kit 检测/调度及已运行的 ONNX 模型阶段，不能将总均值视为单一模型延迟）:" + mean() + " ms\n"
                + "- P50：" + percentile(0.50) + " ms\n"
                + "- P95：" + percentile(0.95) + " ms\n\n"
                + "\n## 分阶段统计\n"+stageSummary("scrfd_detection","检测")+"\n"+stageSummary("minifasnet_liveness","活体")+"\n"+stageSummary("w600k_mbf_embedding","特征")+"\n"+stageSummary("onnx_pipeline_total","流水线")+"\n"+compare("single_pipeline_total","dual_pipeline_total","单进程","双进程")+"\n"+compare("graph_off_total","graph_on_total","关闭图优化","开启图优化")+"\n注意：不同配置若混合，不能据此宣称优化效果。按 CSV 配置字段分组，固定样本并重复测试；模型精度、活体类别及阈值需真机独立验收。\n";
        try (FileOutputStream fos = new FileOutputStream(out)) {
            fos.write(report.getBytes(StandardCharsets.UTF_8));
        }
        return out;
    }

    private File experimentDir(Context context) throws Exception {
        File root = context.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS);
        if (root == null) root = context.getFilesDir();
        File dir = new File(root, "FaceOSLab/experiments");
        if (!dir.exists() && !dir.mkdirs()) throw new IllegalStateException("无法创建实验目录");
        return dir;
    }
}
