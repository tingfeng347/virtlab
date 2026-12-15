"""Size budget shared by the standalone transfer client and the local importer."""

# One 100,000-iteration job can have one file per checkpoint. Keep space for
# the manifest, policies, skills and model dependencies under the same byte cap.
MAX_ENTRIES = 110_000
MAX_BYTES = 1024**3


def check(entries, size):
    if entries > MAX_ENTRIES or size > MAX_BYTES:
        raise ValueError(
            f"Bundle exceeds import limits ({MAX_ENTRIES} files, {MAX_BYTES} uncompressed bytes)"
        )
