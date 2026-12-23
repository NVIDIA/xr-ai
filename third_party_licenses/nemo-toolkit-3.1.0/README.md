<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NeMo toolkit 3.1.0 source provenance

STT, Magpie TTS, and speaker STT consume the unmodified upstream NeMo Speech
3.1.0 release from PyPI. This release requires Python 3.12+ and includes the
Hydra/Lightning compatibility update from Speech #16504 via #16578.

- Release: https://github.com/NVIDIA-NeMo/Speech/releases/tag/v3.1.0
- Package: https://pypi.org/project/nemo_toolkit/3.1.0/
- Wheel SHA-256: `c8c03558da450d5dd015b2d666cc68a7123139c91ce75eff7b1d7baeee6b290c`
- Source distribution SHA-256: `cf1b895b208e66357215155521bed873cdf712094f14400fc99660f28c1c8495`
- [LICENSE](LICENSE) SHA-256: `81a3f5e40acc803e1d5f6e325b193e3af9276f906ae525162bf99ce8a4b235b0`

The wheel was downloaded from PyPI and its SHA-256 verified against the package
metadata. The license is copied byte for byte from the wheel. NeMo is Apache-2.0;
no local source modifications apply. Default OneLogger registration is disabled
upstream, and Neptune logging is unsupported. Model and checkpoint compatibility
require service qualification.
