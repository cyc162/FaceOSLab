package com.example.faceoslab;

import android.app.Service;
import android.content.Intent;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Message;
import android.os.Messenger;
import android.os.ParcelFileDescriptor;
import android.os.Process;
import android.os.SystemClock;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Private :inference process. Ping and real three-model inference run on separate threads. */
public class InferenceService extends Service {
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private OnnxModelRegistry registry;
    private FaceModelPipeline pipeline;
    private final Messenger messenger=new Messenger(new Handler(Looper.getMainLooper(),msg->{
        if(msg.replyTo==null)return true;
        Messenger reply=msg.replyTo;
        if(msg.what==1){
            Bundle data=new Bundle();data.putInt("servicePid",Process.myPid());data.putLong("receivedNs",SystemClock.elapsedRealtimeNanos());send(reply,2,data);
        } else if(msg.what==RemoteInference.REQUEST) {
            Bundle data=msg.getData(); long id=data.getLong("id");
            ParcelFileDescriptor fd=data.getParcelable("frame"); int w=data.getInt("w"),h=data.getInt("h"), threads=data.getInt("threads",2); boolean optimized=data.getBoolean("optimized",true);
            try {worker.execute(()->infer(reply,id,fd,w,h,threads,optimized));}catch(Exception e){try{if(fd!=null)fd.close();}catch(Exception ignored){} error(reply,id,e);}
        }
        return true;
    }));
    private void infer(Messenger reply,long id,ParcelFileDescriptor fd,int w,int h,int threads,boolean optimized){
        Bitmap bitmap=null;
        try {
            if(fd==null)throw new IllegalArgumentException("IPC 缺少帧描述符");
            int[] pixels;
            try(DataInputStream in=new DataInputStream(new BufferedInputStream(new ParcelFileDescriptor.AutoCloseInputStream(fd)))) {
                if(w<=0||h<=0||(long)w*h>4_000_000)throw new IllegalArgumentException("IPC 帧尺寸无效");
                pixels=new int[w*h];for(int i=0;i<pixels.length;i++)pixels[i]=in.readInt();
            }
            bitmap=Bitmap.createBitmap(pixels,w,h,Bitmap.Config.ARGB_8888);
            if(registry==null){registry=new OnnxModelRegistry();pipeline=new FaceModelPipeline(this,registry);}
            if(registry.configure(Math.max(1,Math.min(4,threads)),optimized))pipeline=new FaceModelPipeline(this,registry);
            Bundle answer=RemoteInference.encode(id,pipeline.analyze(bitmap));answer.putInt("servicePid",Process.myPid());send(reply,RemoteInference.RESPONSE,answer);
        }catch(Exception e){error(reply,id,e);}finally{if(bitmap!=null)bitmap.recycle();}
    }
    private void error(Messenger reply,long id,Exception e){Bundle b=new Bundle();b.putLong("id",id);b.putString("error",e.toString());send(reply,RemoteInference.RESPONSE,b);}
    private void send(Messenger reply,int what,Bundle b){try{Message msg=Message.obtain(null,what);msg.setData(b);reply.send(msg);}catch(Exception ignored){}}
    @Override public IBinder onBind(Intent intent){return messenger.getBinder();}
    @Override public void onDestroy(){try{worker.execute(()->{if(registry!=null)registry.close();});}catch(Exception ignored){}worker.shutdown();super.onDestroy();}
}
