package com.swiftblood.chat;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.webkit.JavascriptInterface;
import android.webkit.WebSettings;
import android.webkit.WebView;
import org.json.JSONObject;
import java.io.File;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;

/** SwiftBlood Chat (Android) — chat-only.
 *  Loads/validates .sfw (SFWRAW01 header + manifest + SHA-256 payload,
 *  streamed in bounded chunks, progress UI), device/performance info,
 *  chat UI with streaming plumbing. Generation is fail-closed until
 *  the native SwiftBlood runtime ships in an Android build: no fake
 *  tokens are ever produced. Blood policy constants mirror
 *  blood/engine.blood (window 128..32768 default 8192, tokens <=8192).
 */
public class MainActivity extends Activity {
    private WebView web;
    private volatile boolean modelLoaded = false;
    private volatile String modelInfo = "No model loaded";
    private static final int PICK = 41;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        web.addJavascriptInterface(new Bridge(), "Android");
        web.loadUrl("file:///android_asset/index.html");
        setContentView(web);
    }

    private void js(final String code) {
        runOnUiThread(new Runnable(){public void run(){web.evaluateJavascript(code,null);}});
    }
    private static String esc(String s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\') sb.append("\\\\");
            else if (c == '\'') sb.append("\\'");
            else if (c == '\n') sb.append("\\n");
            else if (c < 0x20 || c > 0x7e)
                sb.append(String.format("\\u%04x", (int) c));
            else sb.append(c);
        }
        return sb.toString();
    }

    public class Bridge {
        @JavascriptInterface public void pickModel() {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("*/*");
            startActivityForResult(i, PICK);
        }


        @JavascriptInterface public String perfInfo() {
            ActivityManager am = (ActivityManager) getSystemService(ACTIVITY_SERVICE);
            ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
            am.getMemoryInfo(mi);
            boolean vulkan = getPackageManager().hasSystemFeature(
                    PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL);
            boolean gles31 = getPackageManager().hasSystemFeature(
                    "android.hardware.opengles.aep");
            StringBuilder sb = new StringBuilder();
            sb.append("device: ").append(Build.MANUFACTURER).append(' ')
              .append(Build.MODEL).append("\nandroid: ").append(Build.VERSION.RELEASE)
              .append(" (API ").append(Build.VERSION.SDK_INT).append(")\n");
            sb.append("abi: ").append(String.join(",", Build.SUPPORTED_ABIS)).append('\n');
            sb.append("cores: ").append(Runtime.getRuntime().availableProcessors()).append('\n');
            sb.append(String.format("RAM total %.1f GB · avail %.1f GB%n",
                    mi.totalMem / 1e9, mi.availMem / 1e9));
            sb.append("Vulkan feature: ").append(vulkan)
              .append(" · GLES AEP: ").append(gles31).append('\n');
            sb.append("model: ").append(modelInfo).append('\n');
            sb.append("backend: native runtime not in this build (fail-closed)\n");
            sb.append("Blood policy: window 8192 (128..32768), max_tokens<=8192, ")
              .append("graph capture, 0 sync/chunk\n");
            return sb.toString();
        }

        @JavascriptInterface public void chat(final String prompt,
                                              final String settingsJson) {
            js("onChunk('Native SwiftBlood generation is not available in this "
             + "Android build for .sfw yet \u2014 use the PC CLI with "
             + "--backend hf for legacy-runtime chat.')");
            js("onDone('backend unavailable - fail-closed')");
        }
    }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null) return;
        final Uri uri = data.getData();
        if (uri == null) return;
        if (req != PICK) return;
        new Thread(new Runnable(){public void run(){validate(uri);}}).start();
    }

    private String displayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int i = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (i >= 0) return c.getString(i);
            }
        } catch (Exception ignored) {}
        return "model.sfw";
    }

    /** Stream-validate SFWRAW01. */
    private void validate(Uri uri) {
        String name = displayName(uri);
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            if (in == null) throw new Exception("cannot open file");
            byte[] hdr = readFully(in, 128);
            String magic = new String(hdr, 0, 8, "UTF-8");
            ByteBuffer bb = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN);
            int ver = bb.getInt(8); int flags = bb.getInt(12);
            long nfiles = bb.getLong(16), ntens = bb.getLong(24);
            long moff = bb.getLong(32), mlen = bb.getLong(40);
            byte[] msha = new byte[32], psha = new byte[32];
            System.arraycopy(hdr, 48, msha, 0, 32);
            System.arraycopy(hdr, 80, psha, 0, 32);
            if (!magic.equals("SFWRAW01") || ver != 1 || flags != 0)
                throw new Exception("invalid .sfw header");
            if (mlen <= 0 || mlen > (64L << 20) || moff < 128)
                throw new Exception("invalid manifest bounds");
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            long payload = moff - 128, left = payload;
            byte[] buf = new byte[1 << 20];
            while (left > 0) {
                int n = in.read(buf, 0, (int) Math.min(buf.length, left));
                if (n < 0) throw new Exception("truncated payload");
                md.update(buf, 0, n); left -= n;
                js("onLoadProgress(" + (payload == 0 ? 100
                        : (int) (100 * (payload - left) / payload)) + ")");
            }
            if (!MessageDigest.isEqual(md.digest(), psha))
                throw new Exception("payload SHA-256 mismatch");
            byte[] manifestBytes = readFully(in, (int) mlen);
            if (!MessageDigest.isEqual(
                    MessageDigest.getInstance("SHA-256").digest(manifestBytes), msha))
                throw new Exception("manifest SHA-256 mismatch");
            JSONObject man = new JSONObject(new String(manifestBytes, "UTF-8"));
            String kind = man.optJSONObject("swift_mini") != null
                    ? man.optJSONObject("swift_mini").optString("kind") : "";
            boolean signed = man.has("keygate") && !man.isNull("keygate");
            String keyId = signed ? man.getJSONObject("keygate")
                    .getJSONObject("manifest").optString("key_id") : "";
            modelLoaded = true;
            modelInfo = name + " · " + kind + " · " + ntens + " tensors · "
                    + String.format("%.2f GB", (moff + mlen) / 1e9)
                    + (signed ? " · signed key_id=" + keyId : " · unsigned")
                    + " · SHA-256 OK";
            js("onModelLoaded(true,'" + esc(modelInfo) + "')");
        } catch (Exception e) {
            modelLoaded = false;
            modelInfo = "Load failed: " + e.getMessage();
            js("onModelLoaded(false,'" + esc(modelInfo) + "')");
        }
    }

    private static byte[] readFully(InputStream in, int n) throws Exception {
        byte[] out = new byte[n]; int got = 0;
        while (got < n) {
            int r = in.read(out, got, n - got);
            if (r < 0) throw new Exception("truncated file");
            got += r;
        }
        return out;
    }
}
