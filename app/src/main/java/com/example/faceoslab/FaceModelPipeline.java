package com.example.faceoslab;

import android.content.Context;
import android.graphics.Bitmap;
import ai.onnxruntime.OrtEnvironment;
import java.util.ArrayList;
import java.util.List;

/** Actual detector -> PAD -> aligned embedding pipeline. No embedding for failed PAD or multiple faces. */
public final class FaceModelPipeline {
    private final Context context;
    private final OnnxModelRegistry registry;
    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private ScrfdDetector detector;
    private W600kMbfEmbedder embedder;
    private MiniFasNetV2 pad;
    private boolean initialized;

    public FaceModelPipeline(Context context, OnnxModelRegistry registry) {
        this.context = context.getApplicationContext();
        this.registry = registry;
    }

    public synchronized void initialize() throws Exception {
        if (initialized) return;
        detector = new ScrfdDetector(env, registry.getSession(context, "det_500m.onnx"));
        embedder = new W600kMbfEmbedder(env, registry.getSession(context, "w600k_mbf.onnx"));
        pad = new MiniFasNetV2(env, registry.getSession(context, "minifasnet_v2.onnx"));
        initialized = true;
    }

    public synchronized Result analyze(Bitmap frame) throws Exception {
        initialize();

        long start = System.nanoTime();
        List<ScrfdDetector.Detection> faces = detector.detect(frame);
        double detectMs = elapsed(start);
        if (faces.size() != 1) {
            return new Result(faces, -1f, null, null, null, detectMs, 0, 0);
        }

        ScrfdDetector.Detection face = faces.get(0);
        start = System.nanoTime();
        MiniFasNetV2.Prediction padPrediction = pad.predict(frame, face);
        double liveMs = elapsed(start);
        float liveScore = padPrediction.liveScore;

        // Match the supplied upstream test.py decision exactly: argmax == 1 is Real Face.
        // Do not add an undocumented 0.80 probability cutoff on top of the model decision.
        if (!padPrediction.isLive) {
            return new Result(faces, liveScore, padPrediction.probabilities,
                    padPrediction.logits, null, detectMs, liveMs, 0);
        }

        start = System.nanoTime();
        float[] embedding = embedder.extract(frame, face.landmarks);
        return new Result(faces, liveScore, padPrediction.probabilities,
                padPrediction.logits, embedding, detectMs, liveMs, elapsed(start));
    }

    private static double elapsed(long start) {
        return (System.nanoTime() - start) / 1_000_000.0;
    }

    public static final class Result {
        public final List<ScrfdDetector.Detection> detections;
        public final float liveScore;
        /** Softmax probabilities in model class-index order [0, 1, 2]. */
        public final float[] liveProbabilities;
        /** Raw model logits in class-index order [0, 1, 2]. */
        public final float[] liveLogits;
        public final float[] embedding;
        public final double detectionMs, livenessMs, embeddingMs;
        public final boolean embeddingReady;
        public final int embeddingDimension;

        Result(List<ScrfdDetector.Detection> detections,
               float liveScore,
               float[] liveProbabilities,
               float[] liveLogits,
               float[] embedding,
               double detectionMs,
               double livenessMs,
               double embeddingMs) {
            this.detections = new ArrayList<>(detections);
            this.liveScore = liveScore;
            this.liveProbabilities = liveProbabilities == null ? null : liveProbabilities.clone();
            this.liveLogits = liveLogits == null ? null : liveLogits.clone();
            this.embedding = embedding;
            this.detectionMs = detectionMs;
            this.livenessMs = livenessMs;
            this.embeddingMs = embeddingMs;
            this.embeddingReady = embedding != null;
            this.embeddingDimension = embeddingReady ? embedding.length : 0;
        }
    }
}
