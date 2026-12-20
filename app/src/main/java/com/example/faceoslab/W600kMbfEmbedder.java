package com.example.faceoslab;

import android.graphics.Bitmap;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import ai.onnxruntime.NodeInfo;

/**
 * W600K_MBF (MobileFaceNet-style) embedding adapter.
 *
 * The uploaded graph was inspected as NCHW [dynamic,3,112,112] -> [1,512]; inference uses batch=1.
 * Face alignment uses the standard 112x112 ArcFace five-point template.
 * Input uses RGB and [-1,1] normalization, the common InsightFace convention.
 * The archive did not include a model card or export script, so verify channel
 * order and normalization against the exact weight provenance before accuracy claims.
 */
public final class W600kMbfEmbedder {
    public static final int INPUT_SIZE = 112;
    public static final int EMBEDDING_SIZE = 512;

    private static final double[][] ARCFACE_TEMPLATE = new double[][]{
            {38.2946, 51.6963},
            {73.5318, 51.5014},
            {56.0252, 71.7366},
            {41.5493, 92.3655},
            {70.7299, 92.2041}
    };

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;
    private final String outputName;

    public W600kMbfEmbedder(OrtEnvironment environment, OrtSession session) throws Exception {
        this.environment = environment;
        this.session = session;
        if (session.getInputInfo().size() != 1 || session.getOutputInfo().size() != 1) {
            throw new IllegalArgumentException("W600K_MBF 应为单输入、单输出模型");
        }
        Map.Entry<String, NodeInfo> in = session.getInputInfo().entrySet().iterator().next();
        Map.Entry<String, NodeInfo> out = session.getOutputInfo().entrySet().iterator().next();
        inputName = in.getKey();
        outputName = out.getKey();
        long[] inShape = ((TensorInfo) in.getValue().getInfo()).getShape();
        long[] outShape = ((TensorInfo) out.getValue().getInfo()).getShape();
        if (inShape.length != 4 || inShape[1] != 3 || inShape[2] != 112 || inShape[3] != 112) {
            throw new IllegalArgumentException("W600K_MBF 输入 shape 不匹配，期望 [dynamic,3,112,112]（运行时 batch=1），实际 "
                    + java.util.Arrays.toString(inShape));
        }
        if (outShape.length != 2 || outShape[1] != EMBEDDING_SIZE) {
            throw new IllegalArgumentException("W600K_MBF 输出应为 [1,512]，实际 "
                    + java.util.Arrays.toString(outShape));
        }
    }

    public float[] extract(Bitmap frame, float[] fiveLandmarks) throws Exception {
        if (fiveLandmarks == null || fiveLandmarks.length != 10) {
            throw new IllegalArgumentException("人脸对齐需要 5 个二维关键点");
        }
        Bitmap aligned = align(frame, fiveLandmarks);
        try {
            int plane = INPUT_SIZE * INPUT_SIZE;
            int[] pixels = new int[plane];
            aligned.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);
            float[] input = new float[3 * plane];
            for (int i = 0; i < plane; i++) {
                int color = pixels[i];
                input[i] = (((color >> 16) & 0xff) - 127.5f) / 127.5f;
                input[plane + i] = (((color >> 8) & 0xff) - 127.5f) / 127.5f;
                input[2 * plane + i] = ((color & 0xff) - 127.5f) / 127.5f;
            }

            ByteBuffer bytes = ByteBuffer.allocateDirect(input.length * 4).order(ByteOrder.nativeOrder());
            FloatBuffer floatBuffer = bytes.asFloatBuffer();
            floatBuffer.put(input);
            floatBuffer.rewind();
            Map<String, OnnxTensor> inputs = new HashMap<>();
            try (OnnxTensor tensor = OnnxTensor.createTensor(environment, floatBuffer,
                    new long[]{1, 3, INPUT_SIZE, INPUT_SIZE})) {
                inputs.put(inputName, tensor);
                try (OrtSession.Result result = session.run(inputs)) {
                    Object value = result.get(outputName).get().getValue();
                    float[] embedding = firstVector(value);
                    if (embedding.length != EMBEDDING_SIZE) {
                        throw new IllegalStateException("W600K_MBF 输出维度不是 512，实际：" + embedding.length);
                    }
                    return l2Normalize(embedding);
                }
            }
        } finally {
            aligned.recycle();
        }
    }

    private static Bitmap align(Bitmap source, float[] landmarks) {
        if (source == null || source.isRecycled()) throw new IllegalArgumentException("输入图像无效");
        double srcCx = 0, srcCy = 0, dstCx = 0, dstCy = 0;
        for (int i = 0; i < 5; i++) {
            srcCx += landmarks[i * 2];
            srcCy += landmarks[i * 2 + 1];
            dstCx += ARCFACE_TEMPLATE[i][0];
            dstCy += ARCFACE_TEMPLATE[i][1];
        }
        srcCx /= 5.0; srcCy /= 5.0; dstCx /= 5.0; dstCy /= 5.0;

        double numeratorA = 0, numeratorB = 0, denominator = 0;
        for (int i = 0; i < 5; i++) {
            double sx = landmarks[i * 2] - srcCx;
            double sy = landmarks[i * 2 + 1] - srcCy;
            double dx = ARCFACE_TEMPLATE[i][0] - dstCx;
            double dy = ARCFACE_TEMPLATE[i][1] - dstCy;
            numeratorA += sx * dx + sy * dy;
            numeratorB += sx * dy - sy * dx;
            denominator += sx * sx + sy * sy;
        }
        if (denominator < 1e-8) throw new IllegalArgumentException("关键点退化，无法对齐人脸");
        double a = numeratorA / denominator;
        double b = numeratorB / denominator;
        double norm = a * a + b * b;
        if (norm < 1e-10) throw new IllegalArgumentException("关键点变换无效");
        double tx = dstCx - a * srcCx + b * srcCy;
        double ty = dstCy - b * srcCx - a * srcCy;

        int width = source.getWidth(), height = source.getHeight();
        int[] sourcePixels = new int[width * height];
        source.getPixels(sourcePixels, 0, width, 0, 0, width, height);
        int[] output = new int[INPUT_SIZE * INPUT_SIZE];

        // Inverse-map each canonical output pixel into the source frame.
        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                double dx = x - tx, dy = y - ty;
                double sx = (a * dx + b * dy) / norm;
                double sy = (-b * dx + a * dy) / norm;
                int out = y * INPUT_SIZE + x;
                output[out] = bilinear(sourcePixels, width, height, sx, sy);
            }
        }
        return Bitmap.createBitmap(output, INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888);
    }

    private static int bilinear(int[] pixels, int width, int height, double x, double y) {
        if (x < 0 || y < 0 || x >= width - 1 || y >= height - 1) return 0xff000000;
        int x0 = (int) Math.floor(x), y0 = (int) Math.floor(y);
        int x1 = x0 + 1, y1 = y0 + 1;
        double dx = x - x0, dy = y - y0;
        int c00 = pixels[y0 * width + x0], c10 = pixels[y0 * width + x1];
        int c01 = pixels[y1 * width + x0], c11 = pixels[y1 * width + x1];
        int r = interpolate((c00 >> 16) & 255, (c10 >> 16) & 255, (c01 >> 16) & 255, (c11 >> 16) & 255, dx, dy);
        int g = interpolate((c00 >> 8) & 255, (c10 >> 8) & 255, (c01 >> 8) & 255, (c11 >> 8) & 255, dx, dy);
        int b = interpolate(c00 & 255, c10 & 255, c01 & 255, c11 & 255, dx, dy);
        return 0xff000000 | (r << 16) | (g << 8) | b;
    }

    private static int interpolate(int c00, int c10, int c01, int c11, double dx, double dy) {
        double top = c00 * (1 - dx) + c10 * dx;
        double bottom = c01 * (1 - dx) + c11 * dx;
        return Math.max(0, Math.min(255, (int) Math.round(top * (1 - dy) + bottom * dy)));
    }

    private static float[] firstVector(Object value) {
        if (value instanceof float[][]) {
            float[][] v = (float[][]) value;
            if (v.length > 0) return v[0];
        }
        if (value instanceof float[]) return (float[]) value;
        throw new IllegalStateException("W600K_MBF 输出不是预期的 float embedding：" + value.getClass().getName());
    }

    public static float[] l2Normalize(float[] vector) {
        double sum = 0;
        for (float v : vector) { if (!Float.isFinite(v)) throw new IllegalArgumentException("特征数值无效"); sum += (double)v * v; }
        double norm = Math.sqrt(sum);
        if (norm < 1e-12) throw new IllegalArgumentException("特征向量范数为零");
        float[] normalized = vector.clone();
        for (int i = 0; i < normalized.length; i++) normalized[i] /= (float) norm;
        return normalized;
    }

    public static float cosineSimilarity(float[] a, float[] b) {
        if (a == null || b == null || a.length != b.length || a.length == 0) {
            throw new IllegalArgumentException("特征向量维度不一致");
        }
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        if (normA < 1e-12 || normB < 1e-12) return -1f;
        return (float) (dot / Math.sqrt(normA * normB));
    }
}
