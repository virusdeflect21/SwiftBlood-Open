"""OG Channel runtime interface (public chat source).

The Channel inference runtime ships in release binaries only; closed
architecture source is not published here (public launcher boundary).
This stub keeps the chat source importable and fails closed.
"""
MAGIC = b"SW1CHF01"
STATE_BYTES = 21448
class ChannelError(Exception):
    pass
def is_channel_file(path):
    try:
        with open(path, "rb") as f:
            return f.read(8) == MAGIC
    except OSError:
        return False
class ChannelState:
    @staticmethod
    def deserialize(data):
        raise ChannelError("Channel runtime ships in release binaries")
class ChannelEngine:
    @staticmethod
    def load(path):
        raise ChannelError("Channel runtime ships in release binaries; "
                           "download swiftblood-chat release assets")
def search_windows(corpus, query, window=4096, max_batches=6):
    return {"batches": [], "abstain": True, "window_bytes": window,
            "corpus_bytes": len(corpus)}
