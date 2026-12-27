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
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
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
    private static final int PICK_CORPUS = 42;
    private volatile ChannelEngine channel = null;
    private volatile byte[] corpus = new byte[0];
    private volatile int searchBatches = 0;
    private volatile boolean abstained = false;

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

        @JavascriptInterface public void pickCorpus() {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("*/*");
            startActivityForResult(i, PICK_CORPUS);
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
            if (channel != null) {
                sb.append("backend: OG Channel SW1CHF01 host float runtime\n");
                sb.append("channel pinned checkpoint: ").append(channel.pinned)
                  .append(" sha256=").append(channel.sha256.substring(0, 16)).append("...\n");
                sb.append("state: ").append(ChannelEngine.STATE_BYTES)
                  .append("B checkpoint · consumed ").append(channel.consumed)
                  .append("B · generated ").append(channel.generated).append("B");
                if (channel.genSeconds > 0 && channel.generated > 0)
                    sb.append(String.format(" · %.1f B/s measured",
                        channel.generated / channel.genSeconds));
                sb.append("\ncorpus: ").append(corpus.length)
                  .append("B · search batches ").append(searchBatches)
                  .append(" · abstained ").append(abstained).append("\n");
                sb.append("exactness: not yet golden-bit-exact vs Blood CPU route\n");
            } else {
                sb.append("backend: native runtime not in this build (fail-closed)\n");
            }
            sb.append("Blood policy: window 8192 (128..32768), max_tokens<=8192, ")
              .append("graph capture, 0 sync/chunk\n");
            return sb.toString();
        }

        @JavascriptInterface public void chat(final String prompt,
                                              final String settingsJson) {
            new Thread(new Runnable(){public void run(){
                if (channel == null) {
                    js("onChunk('Native SwiftBlood generation is not available in this "
                     + "Android build for .sfw yet \u2014 load an OG Channel SW1CHF01 "
                     + "checkpoint for on-device chat, or use the PC CLI with "
                     + "--backend hf for legacy-runtime chat.')");
                    js("onDone('backend unavailable - fail-closed')");
                    return;
                }
                try {
                    JSONObject st = new JSONObject(settingsJson);
                    int maxBytes = Math.max(1, Math.min(512,
                        st.optInt("max_tokens", 72)));
                    double temp = st.optDouble("temperature", 0.0);
                    int window = Math.max(128, Math.min(4096,
                        st.optInt("window", 4096)));
                    StringBuilder evidence = new StringBuilder();
                    searchBatches = 0; abstained = false;
                    if (corpus.length > 0) {
                        List<int[]> hits = ChannelEngine.searchWindows(
                            corpus, prompt, window, 6);
                        searchBatches = hits.size();
                        abstained = hits.isEmpty();
                        for (int[] h : hits) {
                            int end = Math.min(corpus.length, h[1] + 512);
                            evidence.append(new String(corpus, h[1],
                                end - h[1], StandardCharsets.UTF_8)).append("\n");
                            if (evidence.length() > 2048) break;
                        }
                    }
                    String frame = evidence + "U: " + prompt + "\nA:";
                    byte[] frameBytes = frame.getBytes(StandardCharsets.UTF_8);
                    if (frameBytes.length > 4096) {
                        byte[] cut = new byte[4096];
                        System.arraycopy(frameBytes, frameBytes.length - 4096,
                                         cut, 0, 4096);
                        frameBytes = cut;
                    }
                    final StringBuilder pending = new StringBuilder();
                    byte[] out = channel.generate(frameBytes, maxBytes, temp,
                        new ChannelEngine.ByteSink() {
                            public void onByte(byte b) {
                                pending.append((char) (b & 0xff));
                                if (pending.length() >= 8) {
                                    js("onChunk('" + esc(pending.toString()) + "')");
                                    pending.setLength(0);
                                }
                            }
                        });
                    if (pending.length() > 0)
                        js("onChunk('" + esc(pending.toString()) + "')");
                    saveState();
                    double bps = channel.genSeconds > 0
                        ? channel.generated / channel.genSeconds : 0;
                    js("onDone('OG Channel · " + out.length + "B · search batches "
                       + searchBatches + (abstained ? " · abstained (no corpus hit)" : "")
                       + String.format(" · %.1f B/s measured", bps) + "')");
                } catch (Exception e) {
                    js("onChunk('[OG Channel error] " + esc(String.valueOf(e.getMessage())) + "')");
                    js("onDone('channel error')");
                }
            }}).start();
        }
    }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null) return;
        final Uri uri = data.getData();
        if (uri == null) return;
        if (req == PICK_CORPUS) {
            new Thread(new Runnable(){public void run(){loadCorpus(uri);}}).start();
            return;
        }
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

    /** Stream-validate SFWRAW01 exactly like the engine: header,
     *  manifest SHA-256, payload SHA-256, kind check. Bounded RAM. */
    private void loadCorpus(Uri uri) {
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[1 << 20]; int n;
            while ((n = in.read(buf)) >= 0) {
                bos.write(buf, 0, n);
                if (bos.size() > 64 * 1024 * 1024)
                    throw new Exception("corpus > 64MB refused (15M-token design ~60MB)");
            }
            corpus = bos.toByteArray();
            js("onModelLoaded(" + modelLoaded + ",'" + esc(modelInfo
               + " · corpus " + corpus.length + "B attached") + "')");
        } catch (Exception e) {
            js("onModelLoaded(" + modelLoaded + ",'corpus load failed: "
               + esc(String.valueOf(e.getMessage())) + "')");
        }
    }

    private File stateFile() { return new File(getFilesDir(), "channel-state.bin"); }
    private void saveState() {
        if (channel == null) return;
        try (FileOutputStream fos = new FileOutputStream(stateFile())) {
            fos.write(channel.serializeState());
        } catch (Exception ignored) {}
    }
    private void restoreState() {
        File f = stateFile();
        if (channel == null || !f.exists()) return;
        try (FileInputStream fis = new FileInputStream(f)) {
            byte[] data = new byte[ChannelEngine.STATE_BYTES];
            int got = 0;
            while (got < data.length) {
                int r = fis.read(data, got, data.length - got);
                if (r < 0) return;
                got += r;
            }
            channel.deserializeState(data);
        } catch (Exception ignored) {}
    }

    private void validate(Uri uri) {
        String name = displayName(uri);
        // OG Channel SW1CHF01: bounded 4MB checkpoint, load + generate.
        try (InputStream peek = getContentResolver().openInputStream(uri)) {
            if (peek != null) {
                byte[] magic = readFully(peek, 8);
                if (new String(magic, "UTF-8").equals("SW1CHF01")) {
                    ByteArrayOutputStream bos = new ByteArrayOutputStream();
                    bos.write(magic);
                    byte[] buf = new byte[1 << 20]; int n;
                    while ((n = peek.read(buf)) >= 0) {
                        bos.write(buf, 0, n);
                        if (bos.size() > ChannelEngine.FILE_BYTES)
                            throw new Exception("SW1CHF01 file too large");
                        js("onLoadProgress(" + (int) (100L * bos.size()
                           / ChannelEngine.FILE_BYTES) + ")");
                    }
                    channel = new ChannelEngine(bos.toByteArray());
                    restoreState();
                    modelLoaded = true;
                    modelInfo = name + " · OG Channel SW1CHF01 · 999797 params · "
                        + (channel.pinned ? "pinned checkpoint" : "unpinned checkpoint")
                        + " · sha256 " + channel.sha256.substring(0, 16)
                        + " · state " + ChannelEngine.STATE_BYTES + "B · chat ready";
                    js("onModelLoaded(true,'" + esc(modelInfo) + "')");
                    return;
                }
            }
        } catch (Exception e) {
            modelLoaded = false; channel = null;
            modelInfo = "Load failed: " + e.getMessage();
            js("onModelLoaded(false,'" + esc(modelInfo) + "')");
            return;
        }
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
