package com.example.faceoslab;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;

import java.util.Collections;
import java.util.List;

/** Draws SCRFD boxes, five landmarks and confidence over a FIT_CENTER camera preview. */
public final class FaceDetectionOverlayView extends View {
    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pointPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private List<ScrfdDetector.Detection> detections = Collections.emptyList();
    private int imageWidth;
    private int imageHeight;
    private boolean mirrorPreview = true;

    public FaceDetectionOverlayView(Context context) {
        super(context);
        setLayerType(View.LAYER_TYPE_SOFTWARE, null);
        boxPaint.setColor(0xff20c997);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(4f);
        pointPaint.setColor(0xffffb020);
        pointPaint.setStyle(Paint.Style.FILL);
        textPaint.setColor(0xffffffff);
        textPaint.setTextSize(30f);
        textPaint.setFakeBoldText(true);
    }

    public void setDetections(List<ScrfdDetector.Detection> detections, int width, int height) {
        this.detections = detections == null ? Collections.emptyList() : detections;
        this.imageWidth = width;
        this.imageHeight = height;
        invalidate();
    }

    public void clear() {
        detections = Collections.emptyList();
        invalidate();
    }

    @Override protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (imageWidth <= 0 || imageHeight <= 0 || detections.isEmpty()) return;
        float scale = Math.min(getWidth() / (float) imageWidth, getHeight() / (float) imageHeight);
        float offsetX = (getWidth() - imageWidth * scale) * 0.5f;
        float offsetY = (getHeight() - imageHeight * scale) * 0.5f;

        for (ScrfdDetector.Detection d : detections) {
            float left = mapX(d.left, scale, offsetX);
            float right = mapX(d.right, scale, offsetX);
            float top = offsetY + d.top * scale;
            float bottom = offsetY + d.bottom * scale;
            canvas.drawRoundRect(new RectF(Math.min(left, right), top, Math.max(left, right), bottom),
                    8f, 8f, boxPaint);
            for (int i = 0; i < 5; i++) {
                float x = mapX(d.landmarks[i * 2], scale, offsetX);
                float y = offsetY + d.landmarks[i * 2 + 1] * scale;
                canvas.drawCircle(x, y, 5.5f, pointPaint);
            }
            canvas.drawText(String.format(java.util.Locale.US, "%.2f", d.score),
                    Math.min(left, right), Math.max(28f, top - 8f), textPaint);
        }
    }

    private float mapX(float x, float scale, float offsetX) {
        float mapped = mirrorPreview ? imageWidth - x : x;
        return offsetX + mapped * scale;
    }
}
