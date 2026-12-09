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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace android {

/**
 * Stereo speaker output shaper for CPU-mixed float PCM buffers.
 *
 * Combines asymmetric left-channel (top earpiece speaker) high-shelf ceiling
 * protection, configurable 2nd-order Butterworth / 4th-order Linkwitz-Riley (LR4)
 * subsonic filtering, optional dynamic loudness compensation (with low-volume
 * peaking trim), and lookahead per-band/true-peak/10 ms RMS limiters with
 * phase-matched L/R crossover delay alignment. Performs 10 ms click-free
 * crossfading, smooth idle drain, and zero-compute bypass whenever disabled or
 * routed away from AUDIO_DEVICE_OUT_SPEAKER.
 */
class SpeakerShaper {
public:
    struct Config {
        bool multibandCap = false;
        float midCapDb = 0.0f;
        float highCapDb = 0.0f;
        float fc1BaseHz = 38.0f;
        float fc2BaseHz = 225.0f;
        float fc2Q = 0.70710678f;

        bool loudnessEnabled = false;
        float loudnessBassCapDb = 0.0f;
        float loudnessFcHighHz = 145.0f;
        float loudnessFcLowHz = 54.0f;
        float loudnessRefDb = -49.0f;
        float loudnessLowVolDipHz = 0.0f;
        float loudnessLowVolDipDb = 0.0f;
        float loudnessLowVolDipQ = 1.8f;
        float loudnessLowVolDipStartDb = -49.5f;
        float loudnessLowVolDipFullDb = -52.5f;

        float subsonicHz = 0.0f;
        int32_t subsonicOrder = 4;
        float leftSubsonicHz = 0.0f;
        int32_t leftSubsonicOrder = 2;
        float leftBassCeil = 0.0f;
        float leftPeakCeil = 0.0f;
        float bassCeil = 0.0f;
        float bassSplitHz = 160.0f;
        float peakCeil = 0.0f;
        float rmsCeil = 0.0f;
    };

    SpeakerShaper() = default;

    /**
     * Lock-free control update from MixerThread.
     * sliderAmpl < 0.0f signals non-speaker output or muted bypass.
     */
    void setParams(float sliderAmpl, const Config& config);

    /** Clear filter delay history on stream standby or idle. */
    void reset();

    /** Process interleaved float PCM stereo buffer in place. */
    [[gnu::hot]] void process(float* __restrict__ buffer, size_t frames,
                              uint32_t channelCount, uint32_t sampleRate);

    // True when the audio thread needs to keep feeding idle zero buffers to drain
    // active filter/limiter tails or transition cleanly into bypass.
    // Audio-thread only (called by FastMixer or MixerThread when !hasFastMixer()).
    bool needsIdleDrain() const {
        return mHasActiveTail ||
                mFadeRemaining > 0 ||
                mLimiterDrainRemaining > 0 ||
                mPreDeclickRemaining > 0 ||
                mPendingPreDeclick ||
                (!mCurBypassAll && mCtrlFastBypass.load(std::memory_order_relaxed));
    }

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
        void configureHighPass(double fcHz, double q, double sampleRate);
        void configureHighShelf(double fcHz, double gainDb, double q, double sampleRate);
        void configurePeaking(double fcHz, double gainDb, double q, double sampleRate);
        double process(double in);
    };

    struct FilterChain {
        static constexpr size_t kMaxStages = 8;
        BiquadStage stages[kMaxStages];
        size_t numStages = 0;
        double preGain = 1.0;
        bool hasSubsonic = false;
        bool bypass = true;

        void reset();
        void resetState();
        void copyStateFrom(const FilterChain& other);
        size_t configureSubsonic(double fcHz, int32_t order, double sampleRate);
        void configureAnchoredDualShelf(size_t startIdx, double fCornerHz,
                                        double totalDropDb, double stageRatio,
                                        double sampleRate);
        void appendPeaking(double fcHz, double gainDb, double q, double sampleRate);
        double process(double in);
    };

    struct ControlSnapshot {
        float sliderAmpl = -1.0f;
        Config config;
    };

    /**
     * Lookahead envelope guard combining O(1) sliding-minimum lookahead with a
     * cascaded 2x boxcar S-curve smoother for glitch-free limiting.
     */
    static constexpr size_t kCacheLineSize = 64;
    static constexpr size_t kWorkChunk = 256;

    struct ChannelGuard {
        static constexpr size_t kMaxLookahead = 512;
        static constexpr size_t kMaxQueue = 1024;
        static constexpr size_t kQueueMask = kMaxQueue - 1;
        static_assert((kMaxQueue & kQueueMask) == 0 && kMaxQueue > kMaxLookahead + 2,
                      "kMaxQueue must be a power of two larger than kMaxLookahead + 2");
        static constexpr size_t kMaxBoxcar = (kMaxLookahead / 2) + 2;
        static constexpr size_t kMaxRmsWindow = kMaxLookahead * 2;
        std::array<float, kMaxLookahead> ring{};
        std::array<uint32_t, kMaxQueue> qIdx{};
        std::array<double, kMaxQueue> qVal{};
        alignas(kCacheLineSize) std::array<double, kMaxBoxcar> box1{};
        alignas(kCacheLineSize) std::array<double, kMaxBoxcar> box2{};
        alignas(kCacheLineSize) std::array<double, kMaxRmsWindow> rmsBuf{};
        size_t pos = 0;
        uint32_t sampleIdx = 0;
        size_t qHead = 0;
        size_t qTail = 0;
        size_t box1Pos = 0;
        size_t box2Pos = 0;
        size_t rmsPos = 0;
        size_t rmsWin = 1;
        size_t configuredLa = 0;
        size_t activeM2 = 1;
        size_t unityRun = 0;
        double invActiveM2 = 1.0;
        double invRmsWin = 1.0;
        double sum1 = 1.0;
        double sum2 = 1.0;
        double rmsSqSum = 0.0;
        double relEnv = 1.0;
        double h0 = 0.0;
        double h1 = 0.0;
        double h2 = 0.0;

        void reset();
        void resetWindow(size_t m2, size_t rWin);
        void ensureWindow(size_t laFrames, bool truePeak);
        float process(float sample, size_t laFrames, double ceiling,
                      double rmsCeiling, double rmsCeilSq, double relCoef, bool truePeak);
        template <bool kTruePeak, bool kUseRms, bool kUseRel>
        void processBlock(float* __restrict__ channelPtr, size_t frames, size_t stride,
                          size_t laFrames, double ceiling, double rmsCeiling,
                          double rmsCeilSq, double relCoef);
    };

    struct DelayLine {
        std::array<float, ChannelGuard::kMaxLookahead> ring{};
        size_t pos = 0;

        void reset();
        float process(float sample, size_t delayFrames);
        void processBlock(float* __restrict__ channelPtr, size_t frames, size_t stride,
                          size_t delayFrames);
    };

    /**
     * TPT 2nd-order Linkwitz-Riley crossover (-12 dB/oct per band) whose low+high
     * sum forms a unity-magnitude 1st-order all-pass network.
     */
    struct LinkwitzRileySplit {
        double gain = 0.0;
        double s1 = 0.0;
        double s2 = 0.0;

        void resetState();
        void configure(double fcHz, double sampleRate);
        void split(double in, double& lowOut, double& highOut);
    };

    struct ChannelLimiter {
        LinkwitzRileySplit bassSplit;
        ChannelGuard bassGuard;
        DelayLine highDelay;
        ChannelGuard totalGuard;
        DelayLine peakDelay;
        alignas(kCacheLineSize) std::array<float, kWorkChunk> lowScratch{};

        void reset(bool full);
        void configureSplit(double fcHz, double sampleRate);
        void ensureWindows(size_t laFrames);
        float process(float sample, size_t laFrames, double bassCeil, bool alignBass,
                      double peakCeil, double rmsCeil, double rmsCeilSq, bool alignPeak,
                      double bassRelCoef, double guardRelCoef);
        void processBlock(float* __restrict__ channelPtr, size_t frames, size_t stride,
                          size_t laFrames, double bassCeil, bool alignBass,
                          double peakCeil, double rmsCeil, double rmsCeilSq, bool alignPeak,
                          double bassRelCoef, double guardRelCoef);
    };

    [[gnu::cold]] bool tryReadControl(uint32_t& outSeq, ControlSnapshot& outSnap) const;
    [[gnu::cold]] void reconfigure(const ControlSnapshot& ctrl, uint32_t sampleRate);
    [[gnu::cold, gnu::noinline]] void applyReset();
    [[gnu::cold, gnu::noinline]] void processTransition(
            float* __restrict__ buffer, size_t frames, size_t stride, uint32_t sampleRate,
            bool alignBass, bool alignPeak, bool runLimiter, double rmsCeilSq,
            double& outMaxIn, double& outMaxOut);
    double processChannel(double rawSample, double curIn, double prevIn,
                          FilterChain& prevChain, FilterChain& curChain,
                          bool isFading, double alpha);

    // Writer-side shadow copy (accessed only by serialized setParams() callers).
    bool mWriterFastBypass = true;
    ControlSnapshot mWriterCtrl;

    // Control plane written by MixerThread, read lock-free by audio thread via
    // even/odd seqlock mCtrlSeq (even = stable, odd = update in progress).
    // Isolated on its own cache line to avoid false sharing with writer/RT state.
    alignas(kCacheLineSize) std::atomic<uint32_t> mCtrlSeq{0};
    std::atomic<bool> mCtrlFastBypass{true};
    std::atomic<float> mCtrlSliderAmpl{-1.0f};
    std::atomic<bool> mCtrlMultibandCap{false};
    std::atomic<float> mCtrlMidCapDb{0.0f};
    std::atomic<float> mCtrlHighCapDb{0.0f};
    std::atomic<float> mCtrlFc1BaseHz{38.0f};
    std::atomic<float> mCtrlFc2BaseHz{225.0f};
    std::atomic<float> mCtrlFc2Q{0.70710678f};
    std::atomic<bool> mCtrlLoudnessEnabled{false};
    std::atomic<float> mCtrlLoudnessBassCapDb{0.0f};
    std::atomic<float> mCtrlLoudnessFcHighHz{145.0f};
    std::atomic<float> mCtrlLoudnessFcLowHz{54.0f};
    std::atomic<float> mCtrlLoudnessRefDb{-49.0f};
    std::atomic<float> mCtrlLoudnessLowVolDipHz{0.0f};
    std::atomic<float> mCtrlLoudnessLowVolDipDb{0.0f};
    std::atomic<float> mCtrlLoudnessLowVolDipQ{1.8f};
    std::atomic<float> mCtrlLoudnessLowVolDipStartDb{-49.5f};
    std::atomic<float> mCtrlLoudnessLowVolDipFullDb{-52.5f};
    std::atomic<float> mCtrlSubsonicHz{0.0f};
    std::atomic<int32_t> mCtrlSubsonicOrder{4};
    std::atomic<float> mCtrlLeftSubsonicHz{0.0f};
    std::atomic<int32_t> mCtrlLeftSubsonicOrder{2};
    std::atomic<float> mCtrlLeftBassCeil{0.0f};
    std::atomic<float> mCtrlLeftPeakCeil{0.0f};
    std::atomic<float> mCtrlBassCeil{0.0f};
    std::atomic<float> mCtrlBassSplitHz{160.0f};
    std::atomic<float> mCtrlPeakCeil{0.0f};
    std::atomic<float> mCtrlRmsCeil{0.0f};
    std::atomic<bool> mResetRequested{false};

    // Hot RT audio-thread state isolated from control-plane atomics to avoid false sharing.
    alignas(kCacheLineSize) FilterChain mCurLeft;
    FilterChain mCurRight;
    double mCurInvSlider = 1.0;
    double mCurLeftBassCeil = 0.0;
    double mCurLeftPeakCeil = 0.0;
    double mCurBassCeil = 0.0;
    double mCurPeakCeil = 0.0;
    double mCurRmsCeil = 0.0;
    double mBassRelCoef = 1.0;
    double mGuardRelCoef = 1.0;
    double mLastPreLimL = 0.0;
    double mLastPreLimR = 0.0;
    size_t mGuardLaFrames = 0;
    size_t mSilentInputFrames = 0;
    uint32_t mLastAppliedSeq = 0;
    uint32_t mLastSampleRate = 0;
    float mCurSliderAmpl = -1.0f;
    bool mCurBypassAll = true;
    bool mCurUsedNorm = false;
    bool mHasActiveTail = false;
    bool mInitialized = false;

    // Cold RT transition-only state (only touched during brief crossfade / limiter drain).
    double mPrevFadeInvSlider = 1.0;
    double mPreDeclickL = 0.0;
    double mPreDeclickR = 0.0;
    size_t mFadeRemaining = 0;
    size_t mFadeTotal = 1;
    size_t mLimiterDrainRemaining = 0;
    size_t mPreDeclickRemaining = 0;
    size_t mPreDeclickTotal = 1;
    bool mPrevUsedNorm = false;
    bool mPendingPreDeclick = false;
    FilterChain mPrevLeft;
    FilterChain mPrevRight;

    ChannelLimiter mLimiterLeft;
    ChannelLimiter mLimiterRight;
    alignas(kCacheLineSize) double mStereoWork[kWorkChunk][2]{};
};

} // namespace android
