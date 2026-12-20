package com.example.faceoslab;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/** Real bounded scheduler for inference; semaphore is local to the main process. */
public final class FrameDispatcher {
    private volatile Semaphore permits = new Semaphore(2);
    private final AtomicInteger inFlight = new AtomicInteger();
    private final AtomicLong processed = new AtomicLong(), dropped = new AtomicLong();
    private volatile ExecutorService executor=Executors.newFixedThreadPool(2);
    private final MetricsStore metrics;
    public FrameDispatcher(MetricsStore metrics){this.metrics=metrics;}
    public void submit(long arrivalNanos){submit(arrivalNanos,"camera_to_scheduler");}
    public void submit(long arrivalNanos,String stage){submitTask(arrivalNanos,stage,()->{});}
    public synchronized boolean submitTask(long arrivalNanos,String stage,Runnable task){
        Semaphore gate=permits;
        if(!gate.tryAcquire()){dropped.incrementAndGet();return false;}
        inFlight.incrementAndGet();
        try{executor.execute(()->{
            try{metrics.record(stage,Math.max(0,System.nanoTime()-arrivalNanos)/1_000_000.0);task.run();processed.incrementAndGet();}
            finally{inFlight.decrementAndGet();gate.release();}
        });return true;}
        catch(RejectedExecutionException e){inFlight.decrementAndGet();gate.release();dropped.incrementAndGet();return false;}
    }
    public void noteDropped(){dropped.incrementAndGet();}
    public synchronized boolean setWorkerCount(int count){
        if(inFlight.get()!=0)return false;
        int safe=Math.max(1,Math.min(4,count));ExecutorService old=executor;executor=Executors.newFixedThreadPool(safe);permits=new Semaphore(safe);old.shutdown();return true;
    }
    public int availablePermits(){return permits.availablePermits();}
    public int inFlight(){return inFlight.get();}
    public long processed(){return processed.get();}
    public long dropped(){return dropped.get();}
    public synchronized void shutdown(){executor.shutdown();}
    public boolean awaitTermination(long timeout,TimeUnit unit)throws InterruptedException{return executor.awaitTermination(timeout,unit);}
}
