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
    public FrameDispatcher(MetricsStore metrics){this(metrics, true);}

    // Only the isolated comparison can bypass admission control.
    private final boolean limited;
    private FrameDispatcher(MetricsStore metrics, boolean limited) {
        this.metrics = metrics;
        this.limited = limited;
    }

    static String compareScheduling(int workers) throws InterruptedException {
        return "模拟负载 · " + workers + " 个线程 · 每组 100 个任务\n每隔约 3 ms 提交，模拟处理 24 ms\n\n"
                + runTrial(workers, true) + "\n\n" + runTrial(workers, false)
                + "\n\n平均耗时只统计完成的任务。总耗时从提交算到完成，不含相机采集和屏幕显示。";
    }

    private static String runTrial(int workers, boolean limited) throws InterruptedException {
        MetricsStore samples = new MetricsStore();
        FrameDispatcher trial = new FrameDispatcher(samples, limited);
        trial.setWorkerCount(workers);
        AtomicLong totalNs = new AtomicLong();
        long start = System.nanoTime();
        try {
            for (int i = 0; i < 100; i++) {
                if (i > 0) Thread.sleep(3);
                long submitted = System.nanoTime();
                trial.submitTask(submitted, "scheduler_stress", () -> {
                    try {
                        Thread.sleep(24);
                    } catch (InterruptedException interrupted) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                    totalNs.addAndGet(System.nanoTime() - submitted);
                });
            }
            trial.shutdown();
            if (!trial.awaitTermination(10, TimeUnit.SECONDS)) {
                throw new IllegalStateException("调度测试超时，请重试");
            }
            double seconds = (System.nanoTime() - start) / 1e9;
            long done = trial.processed();
            if (done == 0 || done + trial.dropped() != 100 || trial.inFlight() != 0
                    || trial.availablePermits() != workers) {
                throw new IllegalStateException("测试未完整结束，请重试");
            }
            double queueMs = 0;
            for (MetricsStore.Sample sample : samples.snapshot()) queueMs += sample.latencyMs;
            return String.format(java.util.Locale.CHINA,
                    "%s  ·  完成 %d  /  丢弃 %d\n平均排队 %.2f ms  ·  平均总耗时 %.2f ms\n吞吐量 %.1f 个/秒",
                    limited ? "开启限流" : "关闭限流", done, trial.dropped(),
                    queueMs / done, totalNs.get() / 1e6 / done, done / seconds);
        } finally {
            trial.executor.shutdownNow();
        }
    }

    public void submit(long arrivalNanos){submit(arrivalNanos,"camera_to_scheduler");}
    public void submit(long arrivalNanos,String stage){submitTask(arrivalNanos,stage,()->{});}
    public synchronized boolean submitTask(long arrivalNanos,String stage,Runnable task){
        Semaphore gate=permits;
        if(limited && !gate.tryAcquire()){dropped.incrementAndGet();return false;}
        inFlight.incrementAndGet();
        try{executor.execute(()->{
            try{metrics.record(stage,Math.max(0,System.nanoTime()-arrivalNanos)/1_000_000.0);task.run();processed.incrementAndGet();}
            finally{inFlight.decrementAndGet();if(limited) gate.release();}
        });return true;}
        catch(RejectedExecutionException e){inFlight.decrementAndGet();if(limited) gate.release();dropped.incrementAndGet();return false;}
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
