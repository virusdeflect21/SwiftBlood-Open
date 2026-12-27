package com.swiftblood.chat;
import java.util.ArrayList;
import java.util.List;
/** OG Channel runtime interface (public chat source).
 * Inference runtime ships in release APK only; closed architecture
 * source is not published here. Stub fails closed. */
public class ChannelEngine {
    public static final int FILE_BYTES = 3999196;
    public static final int STATE_BYTES = 21448;
    public final String sha256 = "";
    public final boolean pinned = false;
    public long consumed = 0, generated = 0;
    public double genSeconds = 0;
    public ChannelEngine(byte[] data) throws Exception {
        throw new Exception("Channel runtime ships in release APK");
    }
    public interface ByteSink { void onByte(byte b); }
    public byte[] generate(byte[] prompt, int maxBytes, double temperature,
                           ByteSink sink) throws Exception {
        throw new Exception("Channel runtime ships in release APK");
    }
    public byte[] serializeState() { return new byte[STATE_BYTES]; }
    public void deserializeState(byte[] data) throws Exception {
        throw new Exception("Channel runtime ships in release APK");
    }
    public static List<int[]> searchWindows(byte[] corpus, String query,
                                            int window, int maxBatches) {
        return new ArrayList<>();
    }
}
