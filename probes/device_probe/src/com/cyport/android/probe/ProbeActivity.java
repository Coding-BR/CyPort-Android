package com.cyport.android.probe;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.view.Gravity;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.widget.FrameLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;

public class ProbeActivity extends Activity implements SurfaceHolder.Callback {
    static {
        System.loadLibrary("probe");
    }

    private TextView logView;
    private volatile boolean started = false;

    private static native String runProbes(Surface surface, String reportPath);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        FrameLayout root = new FrameLayout(this);
        SurfaceView sv = new SurfaceView(this);
        sv.getHolder().addCallback(this);
        root.addView(sv, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));

        ScrollView scroll = new ScrollView(this);
        logView = new TextView(this);
        logView.setTextColor(Color.WHITE);
        logView.setBackgroundColor(0x88000000);
        logView.setTextSize(11.0f);
        logView.setPadding(24, 24, 24, 24);
        logView.setText("CyPort-Android Device Probe: waiting for surface...\n");
        scroll.addView(logView);

        FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
                Gravity.TOP | Gravity.START);
        root.addView(scroll, lp);
        setContentView(root);
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        if (started) return;
        started = true;
        final Surface surface = holder.getSurface();
        final File outDir = getExternalFilesDir(null);
        final File reportFile = new File(outDir != null ? outDir : getFilesDir(), "probe_report.txt");
        new Thread(() -> {
            final String summary = runProbes(surface, reportFile.getAbsolutePath());
            runOnUiThread(() -> logView.setText(summary));
        }, "ProbeRunner").start();
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {}

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {}
}
