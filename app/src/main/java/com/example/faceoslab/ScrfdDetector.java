package com.example.faceoslab;

import android.graphics.Bitmap;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.lang.reflect.Array;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import ai.onnxruntime.NodeInfo;

/**
 * SCRFD 500M-KPS adapter for the supplied det_500m.onnx graph.
 *
 * The inspected graph has one dynamic NCHW input and nine outputs:
 * score [12800,1], [3200,1], [800,1];
 * bbox  [12800,4], [3200,4], [800,4];
 * kps   [12800,10], [3200,10], [800,10].
 * This corresponds to strides 8/16/32 with two anchors per location at 640x640.
 *
 * Preprocessing follows the common InsightFace SCRFD convention: RGB, NCHW,
 * (pixel - 127.5) / 128, aspect-preserving resize and top-left padding.
 * Verify this convention against the original model card/export source before
 * claiming benchmark accuracy; the uploaded archive did not include provenance.
 */
public final class ScrfdDetector {
    public static final int INPUT_SIZE = 640;
    private static final int[] STRIDES = new int[]{8, 16, 32};
    private static final float DEFAULT_SCORE_THRESHOLD = 0.50f;
    private static final float DEFAULT_NMS_THRESHOLD = 0.40f;

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;
    private final List<OutputHead> scoreHeads = new ArrayList<>();
    private final List<OutputHead> boxHeads = new ArrayList<>();
    private final List<OutputHead> landmarkHeads = new ArrayList<>();

    public ScrfdDetector(OrtEnvironment environment, OrtSession session) throws Exception {
        this.environment = environment;
        this.session = session;
        if (session.getInputInfo().size() != 1) {
            throw new IllegalArgumentException("SCRFD 应为单输入模型，实际输入数：" + session.getInputInfo().size());
        }
        Map.Entry<String, NodeInfo> input = session.getInputInfo().entrySet().iterator().next();
        this.inputName = input.getKey();
        long[] inputShape = ((TensorInfo) input.getValue().getInfo()).getShape();
        if (inputShape.length != 4 || inputShape[1] != 3) {
            throw new IllegalArgumentException("SCRFD 输入应为 NCHW、3 通道，实际 shape=" + shape(inputShape));
        }

        for (Map.Entry<String, NodeInfo> entry : session.getOutputInfo().entrySet()) {
            long[] shape = ((TensorInfo) entry.getValue().getInfo()).getShape();
            if (shape.length != 2) continue;
            long count = shape[0];
            long width = shape[1];
            OutputHead head = new OutputHead(entry.getKey(), count);
            if (width == 1) scoreHeads.add(head);
            else if (width == 4) boxHeads.add(head);
            else if (width == 10) landmarkHeads.add(head);
        }
        Comparator<OutputHead> byCountDesc = (a, b) -> Long.compare(b.count, a.count);
        Collections.sort(scoreHeads, byCountDesc);
        Collections.sort(boxHeads, byCountDesc);
        Collections.sort(landmarkHeads, byCountDesc);
        if (scoreHeads.size() != 3 || boxHeads.size() != 3 || landmarkHeads.size() != 3) {
            throw new IllegalArgumentException("SCRFD 输出结构不匹配：score=" + scoreHeads.size()
                    + " bbox=" + boxHeads.size() + " landmark=" + landmarkHeads.size()
                    + "；要求各 3 个尺度输出");
        }
        long[] expected = new long[]{12800, 3200, 800};
        for (int i = 0; i < 3; i++) {
            if (scoreHeads.get(i).count != expected[i]
                    || boxHeads.get(i).count != expected[i]
                    || landmarkHeads.get(i).count != expected[i]) {
                throw new IllegalArgumentException("SCRFD 输出尺度不匹配，期望 12800/3200/800，实际 "
                        + scoreHeads.get(i).count + "/" + boxHeads.get(i).count + "/" + landmarkHeads.get(i).count);
            }
        }
    }

    public List<Detection> detect(Bitmap source) throws Exception {
        return detect(source, DEFAULT_SCORE_THRESHOLD, DEFAULT_NMS_THRESHOLD);
    }

    public List<Detection> detect(Bitmap source, float scoreThreshold, float nmsThreshold) throws Exception {
        if (source == null || source.isRecycled()) return Collections.emptyList();
        int originalWidth = source.getWidth();
        int originalHeight = source.getHeight();
        float scale = Math.min(INPUT_SIZE / (float) originalWidth, INPUT_SIZE / (float) originalHeight);
        int resizedWidth = Math.max(1, Math.round(originalWidth * scale));
        int resizedHeight = Math.max(1, Math.round(originalHeight * scale));
        Bitmap resized = Bitmap.createScaledBitmap(source, resizedWidth, resizedHeight, true);

        int planeSize = INPUT_SIZE * INPUT_SIZE;
        float[] input = new float[3 * planeSize];
        java.util.Arrays.fill(input, -127.5f / 128f);
        int[] pixels = new int[resizedWidth * resizedHeight];
        resized.getPixels(pixels, 0, resizedWidth, 0, 0, resizedWidth, resizedHeight);
        if (resized != source) resized.recycle();

        // RGB planar NCHW; the padded area is black before normalization.
        for (int y = 0; y < resizedHeight; y++) {
            int row = y * resizedWidth;
            int tensorRow = y * INPUT_SIZE;
            for (int x = 0; x < resizedWidth; x++) {
                int color = pixels[row + x];
                int p = tensorRow + x;
                input[p] = (ColorChannels.red(color) - 127.5f) / 128.0f;
                input[planeSize + p] = (ColorChannels.green(color) - 127.5f) / 128.0f;
                input[2 * planeSize + p] = (ColorChannels.blue(color) - 127.5f) / 128.0f;
            }
        }

        ByteBuffer bytes = ByteBuffer.allocateDirect(input.length * 4).order(ByteOrder.nativeOrder());
        FloatBuffer floatBuffer = bytes.asFloatBuffer();
        floatBuffer.put(input);
        floatBuffer.rewind();

        Map<String, OnnxTensor> inputs = new java.util.HashMap<>();
        try (OnnxTensor tensor = OnnxTensor.createTensor(environment, floatBuffer,
                new long[]{1, 3, INPUT_SIZE, INPUT_SIZE})) {
            inputs.put(inputName, tensor);
            try (OrtSession.Result result = session.run(inputs)) {
                List<Detection> candidates = new ArrayList<>();
                for (int level = 0; level < 3; level++) {
                    float[][] scores = asMatrix(result.get(scoreHeads.get(level).name).get().getValue());
                    float[][] boxes = asMatrix(result.get(boxHeads.get(level).name).get().getValue());
                    float[][] landmarks = asMatrix(result.get(landmarkHeads.get(level).name).get().getValue());
                    int stride = STRIDES[level];
                    int grid = INPUT_SIZE / stride;
                    int anchors = 2;
                    boolean scoreLogits = false;
                    for (float[] scoreRow : scores) {
                        if (scoreRow[0] < 0f || scoreRow[0] > 1f) {
                            scoreLogits = true;
                            break;
                        }
                    }
                    for (int i = 0; i < scores.length; i++) {
                        float score = scores[i][0];
                        if (scoreLogits) score = (float) (1.0 / (1.0 + Math.exp(-score)));
                        if (score < scoreThreshold) continue;

                        int location = i / anchors;
                        int gx = location % grid;
                        int gy = location / grid;
                        float cx = gx * stride;
                        float cy = gy * stride;

                        float x1 = (cx - boxes[i][0] * stride) / scale;
                        float y1 = (cy - boxes[i][1] * stride) / scale;
                        float x2 = (cx + boxes[i][2] * stride) / scale;
                        float y2 = (cy + boxes[i][3] * stride) / scale;
                        x1 = clamp(x1, 0, originalWidth - 1);
                        y1 = clamp(y1, 0, originalHeight - 1);
                        x2 = clamp(x2, 0, originalWidth - 1);
                        y2 = clamp(y2, 0, originalHeight - 1);
                        if (x2 <= x1 || y2 <= y1) continue;

                        float[] points = new float[10];
                        for (int p = 0; p < 5; p++) {
                            points[p * 2] = clamp((cx + landmarks[i][p * 2] * stride) / scale, 0, originalWidth - 1);
                            points[p * 2 + 1] = clamp((cy + landmarks[i][p * 2 + 1] * stride) / scale, 0, originalHeight - 1);
                        }
                        candidates.add(new Detection(x1, y1, x2, y2, score, points));
                    }
                }
                return nms(candidates, nmsThreshold);
            }
        }
    }

    private static List<Detection> nms(List<Detection> candidates, float threshold) {
        Collections.sort(candidates, (a, b) -> Float.compare(b.score, a.score));
        List<Detection> kept = new ArrayList<>();
        boolean[] removed = new boolean[candidates.size()];
        for (int i = 0; i < candidates.size(); i++) {
            if (removed[i]) continue;
            Detection current = candidates.get(i);
            kept.add(current);
            if (kept.size() >= 100) break;
            for (int j = i + 1; j < candidates.size(); j++) {
                if (!removed[j] && iou(current, candidates.get(j)) > threshold) removed[j] = true;
            }
        }
        return kept;
    }

    private static float iou(Detection a, Detection b) {
        float x1 = Math.max(a.left, b.left);
        float y1 = Math.max(a.top, b.top);
        float x2 = Math.min(a.right, b.right);
        float y2 = Math.min(a.bottom, b.bottom);
        float intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        float areaA = Math.max(0, a.right - a.left) * Math.max(0, a.bottom - a.top);
        float areaB = Math.max(0, b.right - b.left) * Math.max(0, b.bottom - b.top);
        return intersection / Math.max(1e-6f, areaA + areaB - intersection);
    }

    private static float[][] asMatrix(Object value) {
        if (value instanceof float[][]) return (float[][]) value;
        if (value instanceof float[][][]) {
            float[][][] v = (float[][][]) value;
            if (v.length == 1) return v[0];
        }
        throw new IllegalStateException("SCRFD 输出不是预期的二维 float tensor：" + value.getClass().getName());
    }

    private static float clamp(float v, float min, float max) {
        return Math.max(min, Math.min(max, v));
    }

    private static String shape(long[] dims) {
        return java.util.Arrays.toString(dims);
    }

    private static final class OutputHead {
        final String name;
        final long count;
        OutputHead(String name, long count) { this.name = name; this.count = count; }
    }

    public static final class Detection {
        public final float left, top, right, bottom, score;
        public final float[] landmarks;
        Detection(float left, float top, float right, float bottom, float score, float[] landmarks) {
            this.left = left; this.top = top; this.right = right; this.bottom = bottom;
            this.score = score; this.landmarks = landmarks;
        }
        public float area() { return Math.max(0, right - left) * Math.max(0, bottom - top); }
    }

    private static final class ColorChannels {
        static int red(int color) { return (color >> 16) & 0xff; }
        static int green(int color) { return (color >> 8) & 0xff; }
        static int blue(int color) { return color & 0xff; }
    }
}
