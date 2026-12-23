# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download the LÖVR AppImage in a cancellable setup process."""

import sys
import urllib.request


def _dl_progress(block_num: int, block_size: int, total_size: int) -> None:
    # Keep progress updates on a single terminal line.
    if total_size > 0:
        pct = min(100, block_num * block_size * 100 // total_size)
        print(f"\r  [setup]   {pct}%   ", end="", flush=True)
    else:
        mb = block_num * block_size // (1024 * 1024)
        print(f"\r  [setup]   {mb} MB  ", end="", flush=True)


if __name__ == "__main__":
    try:
        urllib.request.urlretrieve(sys.argv[1], sys.argv[2], _dl_progress)
        print()
    except OSError as exc:
        sys.exit(f"\n  [setup] LOVR download failed: {exc}\n")
