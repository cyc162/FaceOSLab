package com.example.faceoslab;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.Message;
import android.os.Messenger;
import android.os.ParcelFileDescriptor;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.util.ArrayList;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/** Real cross-process inference. Binder sends a read-only FD (not a giant bitmap parcel).
 * Frame is kept only in a private temporary file, unlinked before IPC. No photos are retained.
 */
public final class RemoteInference {
    static final int REQUEST=3, RESPONSE=4;
    private static final AtomicLong IDS=new AtomicLong();
    public static FaceModelPipeline.Result run(Context context, Messenger remote, Bitmap frame, int threads, boolean optimized) throws Exception {
        if(remote==null) throw new IllegalStateException("推理服务尚未连接");
        int w=frame.getWidth(), h=frame.getHeight();
        if(w<=0||h<=0||(long)w*h>4_000_000) throw new IllegalArgumentException("摄像头帧尺寸过大");
        int[] pixels=new int[w*h]; frame.getPixels(pixels,0,w,0,0,w,h);
        File file=File.createTempFile("face_frame_", ".tmp",context.getCacheDir());
        try {
            try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(file)))) {
                for(int p:pixels)out.writeInt(p);
            }
            CompletableFuture<Bundle> future=new CompletableFuture<>();
            long id=IDS.incrementAndGet();
            Messenger reply=new Messenger(new Handler(Looper.getMainLooper(),msg->{
                Bundle b=msg.getData(); if(msg.what==RESPONSE&&b.getLong("id",-1)==id)future.complete(b); return true;
            }));
            try(ParcelFileDescriptor fd=ParcelFileDescriptor.open(file,ParcelFileDescriptor.MODE_READ_ONLY)) {
                if(!file.delete())throw new IllegalStateException("无法清理临时帧文件");
                Bundle b=new Bundle();b.putLong("id",id);b.putInt("w",w);b.putInt("h",h);b.putParcelable("frame",fd);b.putInt("threads",threads);b.putBoolean("optimized",optimized);
                Message msg=Message.obtain(null,REQUEST);msg.setData(b);msg.replyTo=reply;remote.send(msg);
            }
            Bundle answer=future.get(30,TimeUnit.SECONDS);
            if(answer.containsKey("error"))throw new IllegalStateException(answer.getString("error"));
            float[] flat=answer.getFloatArray("detections"); ArrayList<ScrfdDetector.Detection> faces=new ArrayList<>();
            if(flat==null||flat.length%15!=0)throw new IllegalStateException("IPC 返回数据异常");
            for(int i=0;i<flat.length;i+=15) {
                float[] points=new float[10]; System.arraycopy(flat,i+5,points,0,10);
                faces.add(new ScrfdDetector.Detection(flat[i],flat[i+1],flat[i+2],flat[i+3],flat[i+4],points));
            }
            return new FaceModelPipeline.Result(faces,answer.getFloat("live",-1),answer.getFloatArray("liveProbabilities"),answer.getFloatArray("liveLogits"),answer.getFloatArray("embedding"),answer.getDouble("detMs"),answer.getDouble("liveMs"),answer.getDouble("embMs"));
        } finally { if(file.exists())file.delete(); }
    }
    static Bundle encode(long id, FaceModelPipeline.Result result){
        Bundle b=new Bundle();b.putLong("id",id); b.putFloat("live",result.liveScore);
        b.putDouble("detMs",result.detectionMs);b.putDouble("liveMs",result.livenessMs);b.putDouble("embMs",result.embeddingMs);
        if(result.liveProbabilities!=null)b.putFloatArray("liveProbabilities",result.liveProbabilities);
        if(result.liveLogits!=null)b.putFloatArray("liveLogits",result.liveLogits);
        if(result.embedding!=null)b.putFloatArray("embedding",result.embedding);
        float[] flat=new float[result.detections.size()*15];int i=0;
        for(ScrfdDetector.Detection d:result.detections){flat[i++]=d.left;flat[i++]=d.top;flat[i++]=d.right;flat[i++]=d.bottom;flat[i++]=d.score;System.arraycopy(d.landmarks,0,flat,i,10);i+=10;}
        b.putFloatArray("detections",flat);return b;
    }
}
