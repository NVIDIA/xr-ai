<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Native NeMo-Speech.cpp service

A lightweight Python process supervises an installed NeMo-Speech.cpp v0.3.1
executable, verifies ASR and TTS readiness, and exposes its status to the XR AI
launcher. Set `NEMO_SPEECH_CPP_BIN` to the installed executable when it is not
on PATH. No Python inference stack is installed by this service.

See [NeMo-Speech.cpp setup and sample integration](https://nvidia.github.io/xr-ai/latest/guides/trying-nemo-speech-cpp.html)
for installation, model downloads, launch commands, license boundaries, and
validation limits.
