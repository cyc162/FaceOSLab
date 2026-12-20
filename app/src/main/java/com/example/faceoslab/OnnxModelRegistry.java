package com.example.faceoslab;

import android.content.Context;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import java.io.InputStream;
import java.io.ByteArrayOutputStream;
import java.security.MessageDigest;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Locale;

/** Bundled weights are immutable and identical across both processes. Verify their local hashes before session creation. */
public final class OnnxModelRegistry implements AutoCloseable {
    private final OrtEnvironment environment=OrtEnvironment.getEnvironment();
    private final Map<String,OrtSession> sessions=new LinkedHashMap<>();
    private int threads=2;
    private boolean graphOptimized=true;
    private static String expectedHash(String name){
        switch(name){
            case "det_500m.onnx":return "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a";
            case "w600k_mbf.onnx":return "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f";
            case "minifasnet_v2.onnx":return "6ddec04c380a218f2e64ab2a84ced0edba8786f5991af009862c177791eba3ef";
            default:throw new IllegalArgumentException("未知模型");
        }
    }
    public boolean isPresent(Context context,String name){try(InputStream in=context.getAssets().open("models/"+name)){return in.read()!=-1;}catch(Exception e){return false;}}
    public synchronized String status(Context context,String name){return sessions.containsKey(name)?"已校验并加载（主进程）":isPresent(context,name)?"已内置，推理时校验":"文件缺失";}
    public synchronized boolean configure(int threads,boolean optimized){if(this.threads==threads&&graphOptimized==optimized)return false;close();this.threads=threads;graphOptimized=optimized;return true;}
    public synchronized OrtSession getSession(Context context,String name)throws Exception{
        String expected=expectedHash(name);OrtSession existing=sessions.get(name);if(existing!=null)return existing;
        byte[] model;
        try(InputStream in=context.getAssets().open("models/"+name);ByteArrayOutputStream out=new ByteArrayOutputStream()){
            byte[] buf=new byte[65536];int n;while((n=in.read(buf))!=-1)out.write(buf,0,n);model=out.toByteArray();
        }
        byte[] digest=MessageDigest.getInstance("SHA-256").digest(model);StringBuilder hash=new StringBuilder();for(byte b:digest)hash.append(String.format(Locale.US,"%02x",b&255));
        if(!expected.equals(hash.toString()))throw new IllegalArgumentException("模型文件校验失败："+name);
        try(OrtSession.SessionOptions options=new OrtSession.SessionOptions()){
            options.setIntraOpNumThreads(threads);
            options.setOptimizationLevel(graphOptimized?OrtSession.SessionOptions.OptLevel.ALL_OPT:OrtSession.SessionOptions.OptLevel.NO_OPT);
            OrtSession session=environment.createSession(model,options);sessions.put(name,session);return session;
        }
    }
    @Override public synchronized void close(){for(OrtSession session:sessions.values())try{session.close();}catch(Exception ignored){}sessions.clear();}
}
