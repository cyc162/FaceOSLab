package com.example.faceoslab;

import android.content.Context;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;

/** App-side thermal strategy: reduces this app's frame rate; it cannot cool hardware. */
public final class SmartPowerController {
    private final PowerManager powerManager;
    private final BatteryManager batteryManager;
    private volatile boolean enabled = true;

    public SmartPowerController(Context context) {
        powerManager = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
        batteryManager = (BatteryManager) context.getSystemService(Context.BATTERY_SERVICE);
    }

    public void setEnabled(boolean value) { enabled = value; }
    public boolean isEnabled() { return enabled; }

    public int batteryPercent() {
        if (batteryManager == null) return -1;
        try { return batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY); }
        catch (Exception ignored) { return -1; }
    }

    public String thermalLabel() {
        if (Build.VERSION.SDK_INT < 29 || powerManager == null) return "系统未提供热状态 API";
        try {
            switch (powerManager.getCurrentThermalStatus()) {
                case PowerManager.THERMAL_STATUS_NONE: return "正常";
                case PowerManager.THERMAL_STATUS_LIGHT: return "轻度";
                case PowerManager.THERMAL_STATUS_MODERATE: return "中度";
                case PowerManager.THERMAL_STATUS_SEVERE: return "较高";
                case PowerManager.THERMAL_STATUS_CRITICAL: return "严重";
                case PowerManager.THERMAL_STATUS_EMERGENCY: return "紧急";
                case PowerManager.THERMAL_STATUS_SHUTDOWN: return "系统保护";
                default: return "未知";
            }
        } catch (Exception ignored) { return "读取失败"; }
    }

    /** Number of frames to skip between processed frames; 0 means no skip. */
    public int recommendedFrameSkip() {
        if (!enabled) return 0;
        int skip = 0;
        if (Build.VERSION.SDK_INT >= 29 && powerManager != null) {
            try {
                int status = powerManager.getCurrentThermalStatus();
                if (status >= PowerManager.THERMAL_STATUS_CRITICAL) skip = 5;
                else if (status >= PowerManager.THERMAL_STATUS_SEVERE) skip = 3;
                else if (status >= PowerManager.THERMAL_STATUS_MODERATE) skip = 1;
            } catch (Exception ignored) { }
        }
        int battery = batteryPercent();
        if (battery >= 0 && battery <= 12) skip = Math.max(skip, 2);
        return skip;
    }
}
