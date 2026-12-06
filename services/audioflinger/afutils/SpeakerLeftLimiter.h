/*
 * Copyright (C) 2026 The LineageOS Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace android {

/**
 * Frequency-dependent left-channel (top speaker) limiter for stereo CPU mixer
 * buffers. Preserves unmodified bit-exact output below the upper-band ceiling,
 * and above it dynamically shapes only channel 0 via two cascaded RBJ
 * high-shelf biquads with click-free 10ms crossfading.
 */
class SpeakerLeftLimiter {
public:
    struct Config {
        float midCapDb = 0.0f;
        float highCapDb = 0.0f;
        float fc1BaseHz = 38.0f;
        float fc2BaseHz = 225.0f;
        float fc2Q = 0.70710678f;
    };

    SpeakerLeftLimiter() = default;

    /**
     * Lock-free control update from MixerThread.
     * sliderAmpl < 0.f disables limiting (bypass for non-speaker outputs,
     * volume at or below ceiling, or when multiband limiting is disabled).
     */
    void setParams(float sliderAmpl, const Config& config);

    /** Clear filter delay history on stream standby / idle. */
    void reset();

    /** Apply frequency-dependent cap to channel 0 of interleaved float PCM. */
    void process(float* buffer, size_t frames, uint32_t channelCount, uint32_t sampleRate);

private:
    struct BiquadStage {
        double b0 = 1.0;
        double b1 = 0.0;
        double b2 = 0.0;
        double a1 = 0.0;
        double a2 = 0.0;
        double x1 = 0.0;
        double x2 = 0.0;
        double y1 = 0.0;
        double y2 = 0.0;

        void resetState();
        void setIdentity();
        void configureHighShelf(double fcHz, double gainDb, double q, double sampleRate);
        double process(double in);
    };

    struct FilterChain {
        static constexpr size_t kNumStages = 2;
        BiquadStage stages[kNumStages];

        void resetState();
        void copyStateFrom(const FilterChain& other);
        double process(double in);
    };

    void reconfigure(float sliderAmpl, float midCapDb, float highCapDb,
                     float fc1BaseHz, float fc2BaseHz, float fc2Q, uint32_t sampleRate);

    // Control plane (written by MixerThread, read lock-free by FastMixer/MixerThread).
    std::atomic<float> mCtrlMidCapDb{0.0f};
    std::atomic<float> mCtrlHighCapDb{0.0f};
    std::atomic<float> mCtrlFc1BaseHz{38.0f};
    std::atomic<float> mCtrlFc2BaseHz{225.0f};
    std::atomic<float> mCtrlFc2Q{0.70710678f};
    std::atomic<float> mCtrlSliderAmpl{-1.0f};
    std::atomic<bool> mResetRequested{false};

    // Audio thread state.
    FilterChain mCurFilter;
    FilterChain mPrevFilter;
    bool mCurBypass = true;
    bool mPrevBypass = true;
    bool mInitialized = false;
    size_t mFadeRemaining = 0;
    size_t mFadeTotal = 1;

    uint32_t mLastSampleRate = 0;
    float mLastSliderAmpl = -1.0f;
    float mLastMidCapDb = 0.0f;
    float mLastHighCapDb = 0.0f;
    float mLastFc1BaseHz = 38.0f;
    float mLastFc2BaseHz = 225.0f;
    float mLastFc2Q = 0.70710678f;
};

} // namespace android
