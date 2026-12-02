# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Estimate received speech SNR from the voice pipeline's existing VAD windows.

Only accepted utterances may establish a baseline or activate a warning. Keep
power summaries, never recordings. Silence and unavailable measurements cannot
be interpreted as zero SNR.
"""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass

from xr_ai_voice import VoiceAudioUtterance, VoiceAudioWindow


@dataclass(frozen=True)
class _Estimate:
    speech_s: float
    ratio: float | None
    received_at: float


class AudioQuality:
    def __init__(self, config, *, clock):
        self.config, self.clock = config, clock
        # Packet timestamps can repeat. Keep one entry per key so eviction
        # cannot turn a known collision back into an apparently unique match.
        self.estimates: OrderedDict[int, _Estimate | None] = OrderedDict()
        self.source = None
        self.crossed_source = False
        self._reset_source()

    def _reset_source(self):
        self.setup_snr_ratio = None
        self.latest_accepted = None
        self.bad_speech_s = 0.0
        self.noise = deque(maxlen=2048)
        for timestamp_us in self.estimates:
            self.estimates[timestamp_us] = None
        self.last_us = None
        self.discard_utterance()

    def discard_utterance(self):
        self.start_us = None
        self.noise_power = None
        self.energy = self.speech_s = 0.0

    def observe(self, window: VoiceAudioWindow):
        if self.last_us is not None and window.timestamp_us < self.last_us:
            return
        if window.source != self.source:
            # An utterance that crossed microphones cannot calibrate either one,
            # even when the second microphone supplied the transcript timestamp.
            self.crossed_source = self.crossed_source or self.start_us is not None
            self._reset_source()
            self.source = window.source
        if window.mixed_source:
            self.crossed_source |= window.speech
            self.last_us = window.timestamp_us
            return
        if not math.isfinite(window.power) or window.power < 0 or not 0 < window.duration_s <= 0.1:
            return
        if self.last_us is not None and window.timestamp_us - self.last_us > 1_000_000:
            self.noise.clear()
            self.discard_utterance()
        self.last_us = window.timestamp_us
        cutoff = window.timestamp_us - int(self.config.audio_noise_window_s * 1e6)
        while self.noise and self.noise[0].timestamp_us < cutoff:
            self.noise.popleft()
        if window.speech:
            if self.start_us is None:
                self.start_us = window.timestamp_us
                # Leave a guard before speech onset to exclude VAD onset uncertainty.
                quiet = [w for w in self.noise if w.timestamp_us < self.start_us - 200_000]
                duration = sum(w.duration_s for w in quiet)
                if duration >= self.config.audio_min_noise_s:
                    self.noise_power = sum(w.power * w.duration_s for w in quiet) / duration
            self.energy += window.power * window.duration_s
            self.speech_s += window.duration_s
        else:
            self.noise.append(window)

    def finish(self, utterance: VoiceAudioUtterance):
        stamp = utterance.timestamp_us
        if stamp is not None:
            if self.crossed_source or stamp in self.estimates:
                self.estimates[stamp] = None
            else:
                self.estimates[stamp] = self._estimate()
            self.estimates.move_to_end(stamp)
            if len(self.estimates) > 64:
                self.estimates.popitem(last=False)
        self.crossed_source = False
        self.discard_utterance()

    def _estimate(self):
        ratio = None
        if (self.speech_s >= self.config.audio_min_speech_s
                and self.noise_power is not None and self.noise_power > 0):
            ratio = self.energy / self.speech_s / self.noise_power - 1
            if ratio <= 0 or not math.isfinite(ratio):
                ratio = None
        return _Estimate(self.speech_s, ratio, self.clock())

    def accept(self, timestamp_us: int, *, setup: bool = False):
        estimate = self.estimates.get(timestamp_us)
        if estimate is not None and self.clock() - estimate.received_at > self.config.audio_max_age_s:
            estimate = None
        if setup:
            self.setup_snr_ratio = estimate.ratio if estimate is not None else None
            self.bad_speech_s = 0.0
        elif estimate is not None and estimate is not self.latest_accepted:
            previous = self.latest_accepted
            if previous is None or self.clock() - previous.received_at > self.config.audio_max_age_s:
                self.bad_speech_s = 0.0
            if (estimate.ratio is not None and self.setup_snr_ratio is not None
                    and self._below_threshold(estimate.ratio)):
                self.bad_speech_s += estimate.speech_s
            else:
                self.bad_speech_s = 0.0
        self.latest_accepted = estimate

    def _below_threshold(self, ratio):
        threshold = self.setup_snr_ratio * self.config.audio_snr_drop_ratio
        # Window energy summation must not move an exact threshold across the boundary.
        return ratio <= threshold or math.isclose(ratio, threshold, rel_tol=1e-12)

    def evaluate(self):
        estimate = self.latest_accepted
        fresh = estimate is not None and self.clock() - estimate.received_at <= self.config.audio_max_age_s
        ratio = estimate.ratio if fresh else None
        if ratio is None:
            self.bad_speech_s = 0.0
        low = (ratio is not None and self.setup_snr_ratio is not None
               and self._below_threshold(ratio)
               and self.bad_speech_s >= self.config.audio_warning_speech_s)
        baseline = self.setup_snr_ratio
        metrics = {
            "audio_snr_db": 10 * math.log10(ratio) if ratio is not None else None,
            "baseline_audio_snr_db": 10 * math.log10(baseline) if baseline is not None else None,
            "audio_snr_drop_db": 10 * math.log10(baseline / ratio) if low else None,
            "audio_snr_drop_percent": 100 * (1 - ratio / baseline) if low else None,
        }
        return low, metrics
