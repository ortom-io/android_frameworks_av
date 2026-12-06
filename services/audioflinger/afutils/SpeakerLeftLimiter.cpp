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

#include "SpeakerLeftLimiter.h"

#include <algorithm>
#include <cmath>

namespace android {

namespace {

constexpr double kButterworthQ = 0.7071067811865475; // 1 / sqrt(2)
constexpr double kPi = 3.14159265358979323846;

bool differs(float a, float b) {
    return std::fabs(a - b) > 1e-4f;
}

} // namespace

void SpeakerLeftLimiter::BiquadStage::setIdentity() {
    b0 = 1.0;
    b1 = 0.0;
    b2 = 0.0;
    a1 = 0.0;
    a2 = 0.0;
}

void SpeakerLeftLimiter::BiquadStage::configureHighShelf(double fcHz, double gainDb,
                                                         double q, double sampleRate) {
    if (gainDb >= -1e-4 || fcHz <= 0.0 || q <= 0.0 || sampleRate <= 0.0) {
        setIdentity();
        return;
    }

    const double clampedFc = std::clamp(fcHz, 5.0, 0.45 * sampleRate);
    const double A = std::pow(10.0, gainDb / 40.0);
    const double w0 = (2.0 * kPi * clampedFc) / sampleRate;
    const double cw = std::cos(w0);
    const double sw = std::sin(w0);
    const double alpha = sw / (2.0 * q);
    const double sa = 2.0 * std::sqrt(A) * alpha;

    const double nb0 = A * ((A + 1.0) + (A - 1.0) * cw + sa);
    const double nb1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw);
    const double nb2 = A * ((A + 1.0) + (A - 1.0) * cw - sa);
    const double a0 = (A + 1.0) - (A - 1.0) * cw + sa;
    const double na1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw);
    const double na2 = (A + 1.0) - (A - 1.0) * cw - sa;

    b0 = nb0 / a0;
    b1 = nb1 / a0;
    b2 = nb2 / a0;
    a1 = na1 / a0;
    a2 = na2 / a0;
}

void SpeakerLeftLimiter::BiquadStage::resetState() {
    x1 = 0.0;
    x2 = 0.0;
    y1 = 0.0;
    y2 = 0.0;
}

double SpeakerLeftLimiter::BiquadStage::process(double in) {
    const double out = b0 * in + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = in;
    y2 = y1;
    y1 = out;
    return out;
}

void SpeakerLeftLimiter::FilterChain::resetState() {
    for (size_t i = 0; i < kNumStages; ++i) {
        stages[i].resetState();
    }
}

void SpeakerLeftLimiter::FilterChain::copyStateFrom(const FilterChain& other) {
    for (size_t i = 0; i < kNumStages; ++i) {
        stages[i].x1 = other.stages[i].x1;
        stages[i].x2 = other.stages[i].x2;
        stages[i].y1 = other.stages[i].y1;
        stages[i].y2 = other.stages[i].y2;
    }
}

double SpeakerLeftLimiter::FilterChain::process(double in) {
    double out = in;
    for (size_t i = 0; i < kNumStages; ++i) {
        out = stages[i].process(out);
    }
    return out;
}

void SpeakerLeftLimiter::setParams(float sliderAmpl, const Config& config) {
    const float clampedHighDb = std::min(std::min(0.0f, config.midCapDb), config.highCapDb);
    if (sliderAmpl < 0.0f || clampedHighDb >= 0.0f) {
        if (mCtrlSliderAmpl.load(std::memory_order_relaxed) >= 0.0f) {
            mCtrlSliderAmpl.store(-1.0f, std::memory_order_release);
        }
        return;
    }
    mCtrlMidCapDb.store(config.midCapDb, std::memory_order_relaxed);
    mCtrlHighCapDb.store(config.highCapDb, std::memory_order_relaxed);
    mCtrlFc1BaseHz.store(config.fc1BaseHz, std::memory_order_relaxed);
    mCtrlFc2BaseHz.store(config.fc2BaseHz, std::memory_order_relaxed);
    mCtrlFc2Q.store(config.fc2Q, std::memory_order_relaxed);
    mCtrlSliderAmpl.store(sliderAmpl, std::memory_order_release);
}

void SpeakerLeftLimiter::reset() {
    mResetRequested.store(true, std::memory_order_release);
}

void SpeakerLeftLimiter::reconfigure(float sliderAmpl, float midCapDb, float highCapDb,
                                       float fc1BaseHz, float fc2BaseHz, float fc2Q,
                                       uint32_t sampleRate) {
    const float clampedMidDb = std::min(0.0f, midCapDb);
    const float clampedHighDb = std::min(clampedMidDb, highCapDb);
    const float clampedAmpl = std::min(1.0f, sliderAmpl);
    const float sliderDb = (clampedAmpl <= 1e-6f) ? -120.0f : (20.0f * std::log10(clampedAmpl));

    const bool nextBypass = (sliderAmpl < 0.0f) || (sliderDb <= clampedHighDb);

    FilterChain nextFilter;
    if (!nextBypass) {
        const float midTargetDb = std::min(sliderDb, clampedMidDb);
        const float highTargetDb = std::min(sliderDb, clampedHighDb);
        const float g1Db = midTargetDb - sliderDb;
        const float g2Db = highTargetDb - midTargetDb;

        // As slider drops below 0 toward midCapDb, shift fc1 upward smoothly so
        // unclipped bass frequencies stay at full slider level.
        const float u1 = (clampedMidDb < -0.1f)
                ? std::clamp(sliderDb / clampedMidDb, 0.0f, 1.0f)
                : 0.0f;
        const double fc1 = static_cast<double>(fc1BaseHz) * std::pow(2.25, u1);

        const float range2 = clampedHighDb - clampedMidDb;
        const float u2 = (range2 < -0.1f)
                ? std::clamp((sliderDb - clampedMidDb) / range2, 0.0f, 1.0f)
                : 0.0f;
        const double fc2 = static_cast<double>(fc2BaseHz) * std::pow(1.25, u2);
        const double q2 = (fc2Q > 0.1f) ? static_cast<double>(fc2Q) : kButterworthQ;

        const double sr = static_cast<double>(sampleRate);
        nextFilter.stages[0].configureHighShelf(fc1, g1Db, kButterworthQ, sr);
        nextFilter.stages[1].configureHighShelf(fc2, g2Db, q2, sr);
    }

    if (mInitialized && sampleRate == mLastSampleRate) {
        mPrevFilter = mCurFilter;
        mPrevBypass = mCurBypass;
        if (!mCurBypass && !nextBypass) {
            nextFilter.copyStateFrom(mCurFilter);
        } else {
            nextFilter.resetState();
        }
        mFadeTotal = std::max<size_t>(1, sampleRate / 100); // 10 ms crossfade
        mFadeRemaining = mFadeTotal;
    } else {
        mPrevFilter.resetState();
        nextFilter.resetState();
        mPrevBypass = nextBypass;
        mFadeRemaining = 0;
        mFadeTotal = 1;
        mInitialized = true;
    }

    mCurFilter = nextFilter;
    mCurBypass = nextBypass;
    mLastSampleRate = sampleRate;
    mLastSliderAmpl = sliderAmpl;
    mLastMidCapDb = midCapDb;
    mLastHighCapDb = highCapDb;
    mLastFc1BaseHz = fc1BaseHz;
    mLastFc2BaseHz = fc2BaseHz;
    mLastFc2Q = fc2Q;
}

void SpeakerLeftLimiter::process(float* buffer, size_t frames,
                                 uint32_t channelCount, uint32_t sampleRate) {
    if (buffer == nullptr || frames == 0 || channelCount < 2 || sampleRate == 0) {
        return;
    }

    const float sliderAmpl = mCtrlSliderAmpl.load(std::memory_order_acquire);
    if (sliderAmpl < 0.0f && mCurBypass && mFadeRemaining == 0) {
        return;
    }

    if (mResetRequested.load(std::memory_order_relaxed) &&
            mResetRequested.exchange(false, std::memory_order_acquire)) {
        mCurFilter.resetState();
        mPrevFilter.resetState();
        mPrevBypass = mCurBypass;
        mFadeRemaining = 0;
    }

    const float midCapDb = mCtrlMidCapDb.load(std::memory_order_relaxed);
    const float highCapDb = mCtrlHighCapDb.load(std::memory_order_relaxed);
    const float fc1BaseHz = mCtrlFc1BaseHz.load(std::memory_order_relaxed);
    const float fc2BaseHz = mCtrlFc2BaseHz.load(std::memory_order_relaxed);
    const float fc2Q = mCtrlFc2Q.load(std::memory_order_relaxed);

    if (!mInitialized || sampleRate != mLastSampleRate ||
            differs(sliderAmpl, mLastSliderAmpl) ||
            differs(midCapDb, mLastMidCapDb) ||
            differs(highCapDb, mLastHighCapDb) ||
            differs(fc1BaseHz, mLastFc1BaseHz) ||
            differs(fc2BaseHz, mLastFc2BaseHz) ||
            differs(fc2Q, mLastFc2Q)) {
        reconfigure(sliderAmpl, midCapDb, highCapDb, fc1BaseHz, fc2BaseHz, fc2Q, sampleRate);
    }

    if (mFadeRemaining == 0 && mCurBypass) {
        return;
    }

    for (size_t i = 0; i < frames; ++i) {
        float* const samplePtr = &buffer[i * channelCount];
        const double in = static_cast<double>(*samplePtr);
        double out = mCurBypass ? in : mCurFilter.process(in);
        if (mFadeRemaining > 0) {
            const double prevOut = mPrevBypass ? in : mPrevFilter.process(in);
            const double alpha =
                    static_cast<double>(mFadeTotal - mFadeRemaining + 1)
                    / static_cast<double>(mFadeTotal);
            out = prevOut + alpha * (out - prevOut);
            --mFadeRemaining;
        }
        *samplePtr = static_cast<float>(out);
    }
}

} // namespace android
