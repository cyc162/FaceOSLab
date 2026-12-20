package com.example.faceoslab;

import android.graphics.Bitmap;
import java.nio.FloatBuffer;
import java.util.Collections;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

/**
 * MiniFASNetV2 adapter matching the supplied Silent-Face-Anti-Spoofing inference path.
 *
 * Official upstream path:
 * - OpenCV image input is BGR.
 * - CropImage uses a 2.7x face-centered crop with boundary compensation.
 * - cv2.resize to 80x80 (linear interpolation).
 * - transform.ToTensor on a NumPy/OpenCV image transposes HWC to CHW and returns
 *   float values WITHOUT dividing by 255 (the division is explicitly commented out
 *   in the supplied official functional.py).
 * - test.py applies softmax and treats argmax == 1 as Real Face.
 *
 * This class deliberately does not add an undocumented [-1, 1] normalization or
 * an extra 0.80 confidence threshold.
 */
public final class MiniFasNetV2 {
    public static final int INPUT_SIZE = 80;
    public static final int LIVE_CLASS_INDEX = 1;
    private static final float CROP_SCALE = 2.7f;

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String input;
    private final String output;

    public MiniFasNetV2(OrtEnvironment env, OrtSession session) throws Exception {
        this.env = env;
        this.session = session;
        if (session.getInputInfo().size() != 1 || session.getOutputInfo().size() != 1) {
            throw new IllegalArgumentException("活体模型应有一个输入和一个输出");
        }
        input = session.getInputNames().iterator().next();
        output = session.getOutputNames().iterator().next();

        long[] in = ((TensorInfo) session.getInputInfo().get(input).getInfo()).getShape();
        long[] out = ((TensorInfo) session.getOutputInfo().get(output).getInfo()).getShape();
        if (in.length != 4 || in[1] != 3 || in[2] != INPUT_SIZE || in[3] != INPUT_SIZE
                || out.length != 2 || out[1] != 3) {
            throw new IllegalArgumentException(
                    "MiniFASNetV2 输入/输出尺寸不符合 1×3×80×80 → 1×3");
        }
    }

    /** Compatibility method for callers that only need the official live-class score. */
    public float score(Bitmap frame, ScrfdDetector.Detection face) throws Exception {
        return predict(frame, face).liveScore;
    }

    /** Runs PAD inference and returns probabilities, logits and the official class decision. */
    public Prediction predict(Bitmap frame, ScrfdDetector.Detection face) throws Exception {
        if (frame == null || frame.isRecycled() || face == null) {
            throw new IllegalArgumentException("活体检测输入图像或人脸框无效");
        }

        int width = frame.getWidth();
        int height = frame.getHeight();
        CropBounds bounds = officialCropBounds(width, height, face);

        Bitmap crop = Bitmap.createBitmap(frame, bounds.left, bounds.top,
                bounds.right - bounds.left + 1, bounds.bottom - bounds.top + 1);
        Bitmap resized = null;
        try {
            // OpenCV cv2.resize(..., INTER_LINEAR) counterpart.
            resized = Bitmap.createScaledBitmap(crop, INPUT_SIZE, INPUT_SIZE, true);
            int planeSize = INPUT_SIZE * INPUT_SIZE;
            int[] pixels = new int[planeSize];
            resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);

            float[] values = new float[3 * planeSize];
            for (int i = 0; i < planeSize; i++) {
                int color = pixels[i];

                // cv2.imread() supplies BGR. The official custom ToTensor()
                // returns float() directly for NumPy arrays: values remain [0,255].
                values[i] = (float) (color & 0xff);                  // B
                values[planeSize + i] = (float) ((color >> 8) & 0xff); // G
                values[2 * planeSize + i] = (float) ((color >> 16) & 0xff); // R
            }

            try (OnnxTensor tensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(values), new long[]{1, 3, INPUT_SIZE, INPUT_SIZE});
                 OrtSession.Result result = session.run(Collections.singletonMap(input, tensor))) {

                Object raw = result.get(output).get().getValue();
                if (!(raw instanceof float[][])
                        || ((float[][]) raw).length != 1
                        || ((float[][]) raw)[0].length != 3) {
                    throw new IllegalStateException("活体输出维度异常");
                }

                float[] logits = ((float[][]) raw)[0].clone();
                for (float value : logits) {
                    if (!Float.isFinite(value)) {
                        throw new IllegalStateException("活体输出包含 NaN/Infinity");
                    }
                }

                // Numerically stable softmax, equivalent to upstream F.softmax(logits).
                double max = Math.max(logits[0], Math.max(logits[1], logits[2]));
                double e0 = Math.exp(logits[0] - max);
                double e1 = Math.exp(logits[1] - max);
                double e2 = Math.exp(logits[2] - max);
                double sum = e0 + e1 + e2;
                if (!Double.isFinite(sum) || sum <= 0.0) {
                    throw new IllegalStateException("活体 Softmax 计算失败");
                }

                float[] probabilities = new float[]{
                        (float) (e0 / sum),
                        (float) (e1 / sum),
                        (float) (e2 / sum)
                };
                int predictedClass = argmax(probabilities);
                return new Prediction(probabilities[LIVE_CLASS_INDEX], probabilities,
                        logits, predictedClass, predictedClass == LIVE_CLASS_INDEX);
            }
        } finally {
            if (resized != null && resized != crop && resized != frame) {
                resized.recycle();
            }
            if (crop != frame) {
                crop.recycle();
            }
        }
    }

    /**
     * Port of official src/generate_patches.py CropImage._get_new_box().
     * SCRFD coordinates are converted to the same integer x/y/width/height bbox
     * convention used by the upstream RetinaFace demo before applying scale/cropping.
     * The returned right/bottom are inclusive, matching NumPy's [start:end+1] slice.
     */
    private static CropBounds officialCropBounds(
            int sourceWidth, int sourceHeight, ScrfdDetector.Detection face) {
        int x = (int) face.left;
        int y = (int) face.top;
        int boxWidth = Math.max(1, (int) (face.right - face.left + 1.0f));
        int boxHeight = Math.max(1, (int) (face.bottom - face.top + 1.0f));

        float scale = Math.min((sourceHeight - 1.0f) / boxHeight,
                Math.min((sourceWidth - 1.0f) / boxWidth, CROP_SCALE));

        float newWidth = boxWidth * scale;
        float newHeight = boxHeight * scale;
        float centerX = boxWidth / 2.0f + x;
        float centerY = boxHeight / 2.0f + y;

        float left = centerX - newWidth / 2.0f;
        float top = centerY - newHeight / 2.0f;
        float right = centerX + newWidth / 2.0f;
        float bottom = centerY + newHeight / 2.0f;

        // Preserve crop dimensions when the face-centered crop touches an image edge.
        if (left < 0.0f) {
            right -= left;
            left = 0.0f;
        }
        if (top < 0.0f) {
            bottom -= top;
            top = 0.0f;
        }
        if (right > sourceWidth - 1.0f) {
            left -= right - sourceWidth + 1.0f;
            right = sourceWidth - 1.0f;
        }
        if (bottom > sourceHeight - 1.0f) {
            top -= bottom - sourceHeight + 1.0f;
            bottom = sourceHeight - 1.0f;
        }

        int x1 = clamp((int) left, 0, sourceWidth - 1);
        int y1 = clamp((int) top, 0, sourceHeight - 1);
        int x2 = clamp((int) right, 0, sourceWidth - 1);
        int y2 = clamp((int) bottom, 0, sourceHeight - 1);
        if (x2 < x1 || y2 < y1) {
            throw new IllegalArgumentException("活体检测裁剪区域无效");
        }
        return new CropBounds(x1, y1, x2, y2);
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private static final class CropBounds {
        final int left, top, right, bottom;
        CropBounds(int left, int top, int right, int bottom) {
            this.left = left;
            this.top = top;
            this.right = right;
            this.bottom = bottom;
        }
    }

    public static final class Prediction {
        public final float liveScore;
        public final float[] probabilities;
        public final float[] logits;
        public final int predictedClassIndex;
        public final boolean isLive;

        Prediction(float liveScore, float[] probabilities, float[] logits,
                   int predictedClassIndex, boolean isLive) {
            this.liveScore = liveScore;
            this.probabilities = probabilities == null ? null : probabilities.clone();
            this.logits = logits == null ? null : logits.clone();
            this.predictedClassIndex = predictedClassIndex;
            this.isLive = isLive;
        }
    }
}
