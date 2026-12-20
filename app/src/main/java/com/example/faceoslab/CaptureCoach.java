package com.example.faceoslab;

import androidx.camera.core.ImageProxy;
import com.google.mlkit.vision.face.Face;

import java.nio.ByteBuffer;
import java.util.List;

/** Real-time capture guidance based on camera luminance and ML Kit face geometry. */
public final class CaptureCoach {
    public String evaluate(ImageProxy image, List<Face> faces) {
        String light = evaluateLighting(image);
        if (!light.startsWith("光照基本合适")) return light;
        if (faces == null || faces.isEmpty()) return "未检测到人脸：请将脸移入画面中央";
        if (faces.size() > 1) return "检测到多人：请保持画面中只有一位采集对象";
        Face face = faces.get(0);
        float yaw = face.getHeadEulerAngleY();
        float pitch = face.getHeadEulerAngleX();
        if (Math.abs(yaw) > 15f) return "请正对手机，减少左右转头";
        if (Math.abs(pitch) > 15f) return "请调整手机或头部，让视线保持水平";
        float ratio = face.getBoundingBox().width() / (float)Math.max(1, image.getWidth());
        if (ratio < 0.22f) return "人脸偏小：请稍微靠近手机";
        if (ratio > 0.72f) return "人脸过近：请稍微远离手机";
        return "人脸位置与姿态良好：请保持稳定";
    }

    public String evaluateLighting(ImageProxy image) {
        try {
            if (image == null || image.getPlanes() == null || image.getPlanes().length == 0) {
                return "正在等待摄像头画面";
            }
            ImageProxy.PlaneProxy plane = image.getPlanes()[0];
            ByteBuffer y = plane.getBuffer().duplicate();
            if (!y.hasRemaining()) return "正在分析画面";
            int rowStride = Math.max(1, plane.getRowStride());
            int pixelStride = Math.max(1, plane.getPixelStride());
            int width = Math.max(1, image.getWidth());
            int height = Math.max(1, image.getHeight());
            int sampleRows = Math.min(height, 48);
            int sampleCols = Math.min(width, 48);
            long sum = 0;
            int samples = 0;
            for (int r = 0; r < sampleRows; r++) {
                int yRow = (r * height / sampleRows) * rowStride;
                for (int c = 0; c < sampleCols; c++) {
                    int offset = yRow + (c * width / sampleCols) * pixelStride;
                    if (offset >= 0 && offset < y.limit()) {
                        sum += (y.get(offset) & 0xff);
                        samples++;
                    }
                }
            }
            if (samples == 0) return "正在分析画面";
            double average = sum / (double) samples;
            if (average < 55) return "光线较暗：建议面向光源，避免背光";
            if (average > 205) return "画面偏亮：建议避开强光直射";
            return "光照基本合适";
        } catch (Exception e) {
            return "采集提示暂不可用";
        }
    }
}
