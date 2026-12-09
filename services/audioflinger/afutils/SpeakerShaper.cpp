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

#include "SpeakerShaper.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace android {

namespace {

constexpr double kButterworthQ = 0.7071067811865475; // 1 / sqrt(2)
constexpr double kPi = 3.14159265358979323846;
constexpr double kLeftLoudShelfRatio = 1.30;
constexpr double kRightLoudShelfRatio = 1.40;

bool differs(float a, float b) {
    return std::fabs(a - b) > 1e-4f;
}

double anchoredShelfFc(double fCornerHz, double shelfGainDb) {
    // Shift RBJ midpoint upward so shelf attenuation at fCornerHz stays minimal
    // regardless of total shelf depth.
    if (shelfGainDb >= -0.05) {
        return fCornerHz;
    }
    const double sqrtA = std::pow(10.0, shelfGainDb / 80.0);
    return fCornerHz / std::max(1e-3, sqrtA);
}

[[gnu::always_inline]] inline double fastMax(double a, double b) {
#if defined(__aarch64__)
    return std::fmax(a, b);
#else
    return (a > b) ? a : b;
#endif
}

[[gnu::always_inline]] inline float fastMax(float a, float b) {
#if defined(__aarch64__)
    return std::fmax(a, b);
#else
    return (a > b) ? a : b;
#endif
}

[[gnu::always_inline]] inline double mulAdd(double a, double b, double c) {
#if defined(FP_FAST_FMA) || defined(__FP_FAST_FMA) || defined(__ARM_FEATURE_FMA) || defined(__FMA__)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

[[gnu::always_inline]] inline double sumArray(const double* __restrict__ ptr, size_t n) {
    // 4-way independent accumulators break serial FP add latency and SLP-vectorize on NEON/SSE.
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        s0 += ptr[k + 0];
        s1 += ptr[k + 1];
        s2 += ptr[k + 2];
        s3 += ptr[k + 3];
    }
    double tail = 0.0;
    for (; k < n; ++k) {
        tail += ptr[k];
    }
    return ((s0 + s1) + (s2 + s3)) + tail;
}

[[gnu::always_inline]] inline double cubicTruePeak4x(double y0, double y1, double y2, double y3) {
    const double a = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    const double b = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    const double c = -0.5 * y0 + 0.5 * y2;
    const double v1 = std::fabs(mulAdd(mulAdd(mulAdd(a, 0.25, b), 0.25, c), 0.25, y1));
    const double v2 = std::fabs(mulAdd(mulAdd(mulAdd(a, 0.50, b), 0.50, c), 0.50, y1));
    const double v3 = std::fabs(mulAdd(mulAdd(mulAdd(a, 0.75, b), 0.75, c), 0.75, y1));
    return std::max(std::max(std::fabs(y1), std::fabs(y2)), std::max(v1, std::max(v2, v3)));
}

} // namespace

void SpeakerShaper::BiquadStage::setIdentity() {
    b0 = 1.0;
    b1 = 0.0;
    b2 = 0.0;
    a1 = 0.0;
    a2 = 0.0;
}

void SpeakerShaper::BiquadStage::configureHighPass(double fcHz, double q, double sampleRate) {
    if (fcHz <= 0.0 || q <= 0.0 || sampleRate <= 0.0) {
        setIdentity();
        return;
    }

    const double clampedFc = std::clamp(fcHz, 5.0, 0.45 * sampleRate);
    const double w0 = (2.0 * kPi * clampedFc) / sampleRate;
    const double cw = std::cos(w0);
    const double sw = std::sin(w0);
    const double alpha = sw / (2.0 * q);

    const double nb0 = 0.5 * (1.0 + cw);
    const double nb1 = -(1.0 + cw);
    const double nb2 = 0.5 * (1.0 + cw);
    const double a0 = 1.0 + alpha;
    const double na1 = -2.0 * cw;
    const double na2 = 1.0 - alpha;

    b0 = nb0 / a0;
    b1 = nb1 / a0;
    b2 = nb2 / a0;
    a1 = na1 / a0;
    a2 = na2 / a0;
}

void SpeakerShaper::BiquadStage::configureHighShelf(double fcHz, double gainDb,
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

void SpeakerShaper::BiquadStage::configurePeaking(double fcHz, double gainDb,
                                                  double q, double sampleRate) {
    if (std::fabs(gainDb) < 1e-4 || fcHz <= 0.0 || q <= 0.0 || sampleRate <= 0.0) {
        setIdentity();
        return;
    }

    const double clampedFc = std::clamp(fcHz, 10.0, 0.45 * sampleRate);
    const double A = std::pow(10.0, gainDb / 40.0);
    const double w0 = (2.0 * kPi * clampedFc) / sampleRate;
    const double cw = std::cos(w0);
    const double alpha = std::sin(w0) / (2.0 * q);

    const double nb0 = 1.0 + alpha * A;
    const double nb1 = -2.0 * cw;
    const double nb2 = 1.0 - alpha * A;
    const double a0 = 1.0 + alpha / A;
    const double na1 = -2.0 * cw;
    const double na2 = 1.0 - alpha / A;

    b0 = nb0 / a0;
    b1 = nb1 / a0;
    b2 = nb2 / a0;
    a1 = na1 / a0;
    a2 = na2 / a0;
}

void SpeakerShaper::BiquadStage::resetState() {
    x1 = 0.0;
    x2 = 0.0;
    y1 = 0.0;
    y2 = 0.0;
}

[[gnu::always_inline]] inline double SpeakerShaper::BiquadStage::process(double in) {
    const double out = b0 * in + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = in;
    y2 = y1;
    y1 = out;
    return out;
}

void SpeakerShaper::FilterChain::reset() {
    for (size_t i = 0; i < kMaxStages; ++i) {
        stages[i].setIdentity();
        stages[i].resetState();
    }
    numStages = 0;
    preGain = 1.0;
    hasSubsonic = false;
    bypass = true;
}

void SpeakerShaper::FilterChain::resetState() {
    for (size_t i = 0; i < kMaxStages; ++i) {
        stages[i].resetState();
    }
}

void SpeakerShaper::FilterChain::copyStateFrom(const FilterChain& other) {
    const size_t shared = std::min(numStages, other.numStages);
    for (size_t i = 0; i < shared; ++i) {
        stages[i].x1 = other.stages[i].x1;
        stages[i].x2 = other.stages[i].x2;
        stages[i].y1 = other.stages[i].y1;
        stages[i].y2 = other.stages[i].y2;
    }
    for (size_t i = shared; i < kMaxStages; ++i) {
        stages[i].resetState();
    }
}

size_t SpeakerShaper::FilterChain::configureSubsonic(double fcHz, int32_t order,
                                                     double sampleRate) {
    if (fcHz <= 0.0 || sampleRate <= 0.0) {
        hasSubsonic = false;
        return 0;
    }
    const size_t count = (order >= 4) ? 2 : 1;
    for (size_t i = 0; i < count; ++i) {
        stages[i].configureHighPass(fcHz, kButterworthQ, sampleRate);
    }
    hasSubsonic = true;
    numStages = std::max(numStages, count);
    bypass = false;
    return count;
}

void SpeakerShaper::FilterChain::configureAnchoredDualShelf(size_t startIdx, double fCornerHz,
                                                            double totalDropDb, double stageRatio,
                                                            double sampleRate) {
    if (totalDropDb >= -1e-3 || startIdx + 1 >= kMaxStages) {
        return;
    }
    const double halfDropDb = 0.5 * totalDropDb;
    const double fc = anchoredShelfFc(fCornerHz, halfDropDb);
    stages[startIdx].configureHighShelf(fc, halfDropDb, kButterworthQ, sampleRate);
    stages[startIdx + 1].configureHighShelf(fc * stageRatio, halfDropDb, kButterworthQ, sampleRate);
    numStages = std::max(numStages, startIdx + 2);
}

void SpeakerShaper::FilterChain::appendPeaking(double fcHz, double gainDb,
                                               double q, double sampleRate) {
    if (std::fabs(gainDb) < 1e-4 || numStages >= kMaxStages) {
        return;
    }
    stages[numStages].configurePeaking(fcHz, gainDb, q, sampleRate);
    ++numStages;
    bypass = false;
}

inline double SpeakerShaper::FilterChain::process(double in) {
    double out = in * preGain;
    for (size_t i = 0; i < numStages; ++i) {
        out = stages[i].process(out);
    }
    return out;
}

void SpeakerShaper::ChannelGuard::resetWindow(size_t m2, size_t rWin) {
    activeM2 = std::clamp<size_t>(m2, 1, kMaxBoxcar);
    invActiveM2 = 1.0 / static_cast<double>(activeM2);
    box1.fill(1.0);
    box2.fill(1.0);
    box1Pos = 0;
    box2Pos = 0;
    sum1 = static_cast<double>(activeM2);
    sum2 = static_cast<double>(activeM2);
    rmsWin = std::clamp<size_t>(rWin, 1, kMaxRmsWindow);
    invRmsWin = 1.0 / static_cast<double>(rmsWin);
    rmsBuf.fill(0.0);
    rmsPos = 0;
    rmsSqSum = 0.0;
    sampleIdx = 0;
    qHead = 0;
    qTail = 0;
    relEnv = 1.0;
    // Buffers and deque are already initialized to unity gain.
    unityRun = kMaxLookahead + 3 * activeM2 + 2;
}

void SpeakerShaper::ChannelGuard::ensureWindow(size_t laFrames, bool truePeak) {
    if (laFrames == 0 || laFrames > kMaxLookahead) {
        return;
    }
    const size_t m2 = truePeak ? std::max<size_t>(1, laFrames / 2) : ((laFrames / 2) + 1);
    const size_t rWin = std::clamp<size_t>(laFrames * 2, 1, kMaxRmsWindow);
    if (configuredLa != laFrames || activeM2 != m2 || rmsWin != rWin) {
        resetWindow(m2, rWin);
        configuredLa = laFrames;
    }
}

[[gnu::cold]] void SpeakerShaper::ChannelGuard::reset() {
    ring.fill(0.0f);
    qIdx.fill(0);
    qVal.fill(1.0);
    pos = 0;
    h0 = 0.0;
    h1 = 0.0;
    h2 = 0.0;
    configuredLa = 0;
    resetWindow(1, 1);
}

inline float SpeakerShaper::ChannelGuard::process(float sample, size_t laFrames, double ceiling,
                                                  double rmsCeiling, double rmsCeilSq,
                                                  double relCoef, bool truePeak) {
    const uint32_t m1 = static_cast<uint32_t>(truePeak ? laFrames : (laFrames + 1));

    const double in = static_cast<double>(sample);
    double peakEst = std::fabs(in);
    if (truePeak && laFrames >= 4) {
        const double tp = cubicTruePeak4x(h0, h1, h2, in);
        peakEst = std::max(tp, std::fabs(h2));
        h0 = h1;
        h1 = h2;
        h2 = in;
    }

    double g = (ceiling > 0.0 && peakEst > ceiling) ? (ceiling / peakEst) : 1.0;
    if (rmsCeiling > 0.0) {
        const double sq = in * in;
        const double oldSq = rmsBuf[rmsPos];
        rmsBuf[rmsPos] = sq;
        if (++rmsPos == rmsWin) [[unlikely]] {
            rmsPos = 0;
            double acc = 0.0;
            for (size_t i = 0; i < rmsWin; ++i) {
                acc += rmsBuf[i];
            }
            rmsSqSum = acc;
        } else {
            rmsSqSum = std::max(0.0, rmsSqSum + sq - oldSq);
        }
        const double rmsSq = rmsSqSum * invRmsWin;
        if (rmsSq > rmsCeilSq) [[unlikely]] {
            const double gRms = rmsCeiling / std::sqrt(rmsSq);
            if (gRms < g) {
                g = gRms;
            }
        }
    }
    if (relCoef > 0.0) {
        relEnv = (g < relEnv) ? g : (relCoef * relEnv + (1.0 - relCoef) * g);
        if (relEnv < g) {
            g = relEnv;
        }
    }

    // Evict expired minima before pushing so the circular queue never aliases qHead == qTail.
    while (qHead != qTail && static_cast<uint32_t>(sampleIdx - qIdx[qHead]) >= m1) {
        qHead = (qHead + 1u) & kQueueMask;
    }
    while (qHead != qTail) {
        const size_t back = (qTail - 1u) & kQueueMask;
        if (qVal[back] >= g) {
            qTail = back;
        } else {
            break;
        }
    }
    qIdx[qTail] = sampleIdx;
    qVal[qTail] = g;
    qTail = (qTail + 1u) & kQueueMask;
    const double minGain = qVal[qHead];
    ++sampleIdx;

    // 2x boxcar produces an S-curve transition; periodic recompute avoids FP sum drift.
    const double old1 = box1[box1Pos];
    box1[box1Pos] = minGain;
    if (++box1Pos == activeM2) [[unlikely]] {
        box1Pos = 0;
        double acc = 0.0;
        for (size_t i = 0; i < activeM2; ++i) {
            acc += box1[i];
        }
        sum1 = acc;
    } else {
        sum1 += minGain - old1;
    }
    const double avg1 = sum1 * invActiveM2;

    const double old2 = box2[box2Pos];
    box2[box2Pos] = avg1;
    if (++box2Pos == activeM2) [[unlikely]] {
        box2Pos = 0;
        double acc = 0.0;
        for (size_t i = 0; i < activeM2; ++i) {
            acc += box2[i];
        }
        sum2 = acc;
    } else {
        sum2 += avg1 - old2;
    }
    double gain = std::clamp(sum2 * invActiveM2, 0.0, 1.0);

    const float pop = ring[pos];
    ring[pos] = sample;
    const size_t nextPos = pos + 1;
    pos = (nextPos == laFrames) ? 0 : nextPos;

    const double aPop = std::fabs(static_cast<double>(pop));
    if (ceiling > 0.0 && aPop * gain > ceiling) [[unlikely]] {
        gain = ceiling / aPop;
    }
    // Single-sample path (used only during brief transitions) conservatively clears unity state.
    unityRun = 0;
    return static_cast<float>(static_cast<double>(pop) * gain);
}

template <bool kTruePeak, bool kUseRms, bool kUseRel>
[[gnu::hot]] void SpeakerShaper::ChannelGuard::processBlock(
        float* __restrict__ channelPtr, size_t frames, size_t stride,
        size_t laFrames, double ceiling, double rmsCeiling,
        double rmsCeilSq, double relCoef) {
    // Non-escaping local copies enable SROA (keep hot state in CPU registers across the block).
    const uint32_t m1 = static_cast<uint32_t>(kTruePeak ? laFrames : (laFrames + 1));
    const bool usePeak = (ceiling > 0.0);
    // Catmull-Rom 4x cubic Lebesgue constant is 1.25 (at t=0.5), so if all 4 history
    // samples are <= 0.8 * ceiling, the interpolated true-peak cannot exceed ceiling.
    // Setting threshold to +inf when ceiling <= 0 folds the usePeak check into one compare.
    const double tpSkipThresh = (usePeak && laFrames >= 4)
            ? (0.8 * ceiling)
            : std::numeric_limits<double>::infinity();
    const double peakThresh = usePeak ? ceiling : std::numeric_limits<double>::infinity();
    const double oneMinusRel = 1.0 - relCoef;
    const size_t lActiveM2 = activeM2;
    const double lInvActiveM2 = invActiveM2;
    const size_t lRmsWin = rmsWin;
    const double lInvRmsWin = invRmsWin;
    const double rmsSumCeilSq = rmsCeilSq * static_cast<double>(lRmsWin);
    const size_t unityThreshold = static_cast<size_t>(m1) + 2 * lActiveM2 + 1;

    float* __restrict__ const ringPtr = ring.data();
    uint32_t* __restrict__ const qIdxPtr = qIdx.data();
    double* __restrict__ const qValPtr = qVal.data();
    double* __restrict__ const box1Ptr = box1.data();
    double* __restrict__ const box2Ptr = box2.data();
    double* __restrict__ const rmsBufPtr = rmsBuf.data();

    size_t lPos = pos;
    uint32_t lSampleIdx = sampleIdx;
    size_t lQHead = qHead;
    size_t lQTail = qTail;
    size_t lBox1Pos = box1Pos;
    size_t lBox2Pos = box2Pos;
    size_t lRmsPos = rmsPos;
    size_t lUnityRun = unityRun;
    double lSum1 = sum1;
    double lSum2 = sum2;
    double lRmsSqSum = rmsSqSum;
    double lRelEnv = relEnv;
    double lH0 = h0;
    double lH1 = h1;
    double lH2 = h2;
    double lAbsH0 = std::fabs(lH0);
    double lAbsH1 = std::fabs(lH1);
    double lAbsH2 = std::fabs(lH2);

    float* __restrict__ p = channelPtr;
    for (size_t i = 0; i < frames; ++i, p += stride) {
        const float sample = *p;
        const double in = static_cast<double>(sample);
        const double absIn = std::fabs(in);
        double g = 1.0;

        if constexpr (kTruePeak) {
            const double winMax = fastMax(fastMax(lAbsH0, lAbsH1), fastMax(lAbsH2, absIn));
            if (winMax > tpSkipThresh) [[unlikely]] {
                const double tp = cubicTruePeak4x(lH0, lH1, lH2, in);
                const double peakEst = fastMax(tp, lAbsH2);
                if (peakEst > peakThresh) [[unlikely]] {
                    g = ceiling / peakEst;
                }
            }
            lH0 = lH1;
            lH1 = lH2;
            lH2 = in;
            lAbsH0 = lAbsH1;
            lAbsH1 = lAbsH2;
            lAbsH2 = absIn;
        } else {
            // Avoid ternary if-conversion to unconditional fdiv on ARM64.
            if (absIn > peakThresh) [[unlikely]] {
                g = ceiling / absIn;
            }
        }

        if constexpr (kUseRms) {
            const double sq = in * in;
            const double oldSq = rmsBufPtr[lRmsPos];
            rmsBufPtr[lRmsPos] = sq;
            if (++lRmsPos == lRmsWin) [[unlikely]] {
                lRmsPos = 0;
                lRmsSqSum = sumArray(rmsBufPtr, lRmsWin);
            } else {
                lRmsSqSum = fastMax(0.0, lRmsSqSum + sq - oldSq);
            }
            if (lRmsSqSum > rmsSumCeilSq) [[unlikely]] {
                const double gRms = rmsCeiling / std::sqrt(lRmsSqSum * lInvRmsWin);
                if (gRms < g) {
                    g = gRms;
                }
            }
        }
        if constexpr (kUseRel) {
            if (g < lRelEnv) {
                lRelEnv = g;
            } else if (lRelEnv < 1.0) {
                lRelEnv = mulAdd(relCoef, lRelEnv, oneMinusRel * g);
                if (lRelEnv > 1.0 - 1e-9 && g == 1.0) {
                    lRelEnv = 1.0;
                }
            }
            if (lRelEnv < g) {
                g = lRelEnv;
            }
        }

        if (g >= 1.0) {
            if (lUnityRun >= unityThreshold) [[likely]] {
                // Entire lookahead window and both boxcars are at exact unity gain:
                // pure zero-overhead delay line pass without touching deque or boxcars.
                const float pop = ringPtr[lPos];
                ringPtr[lPos] = sample;
                const size_t nextPos = lPos + 1;
                lPos = (nextPos == laFrames) ? 0 : nextPos;
                *p = pop;
                continue;
            }
            ++lUnityRun;
        } else {
            if (lUnityRun >= unityThreshold) {
                // Re-entering active limiting from unity: all prior deque entries were 1.0 >= g.
                lQHead = 0;
                lQTail = 0;
            }
            lUnityRun = 0;
        }

        while (lQHead != lQTail && static_cast<uint32_t>(lSampleIdx - qIdxPtr[lQHead]) >= m1) {
            lQHead = (lQHead + 1u) & kQueueMask;
        }
        while (lQHead != lQTail) {
            const size_t back = (lQTail - 1u) & kQueueMask;
            if (qValPtr[back] >= g) {
                lQTail = back;
            } else {
                break;
            }
        }
        qIdxPtr[lQTail] = lSampleIdx;
        qValPtr[lQTail] = g;
        lQTail = (lQTail + 1u) & kQueueMask;
        const double minGain = qValPtr[lQHead];
        ++lSampleIdx;

        const double old1 = box1Ptr[lBox1Pos];
        box1Ptr[lBox1Pos] = minGain;
        if (++lBox1Pos == lActiveM2) [[unlikely]] {
            lBox1Pos = 0;
            lSum1 = sumArray(box1Ptr, lActiveM2);
        } else {
            lSum1 += minGain - old1;
        }
        const double avg1 = lSum1 * lInvActiveM2;

        const double old2 = box2Ptr[lBox2Pos];
        box2Ptr[lBox2Pos] = avg1;
        if (++lBox2Pos == lActiveM2) [[unlikely]] {
            lBox2Pos = 0;
            lSum2 = sumArray(box2Ptr, lActiveM2);
        } else {
            lSum2 += avg1 - old2;
        }
        double gain = std::clamp(lSum2 * lInvActiveM2, 0.0, 1.0);

        if (lUnityRun == unityThreshold) [[unlikely]] {
            // Re-canonicalize exact unity sums once upon settling back to unity.
            box1.fill(1.0);
            box2.fill(1.0);
            lSum1 = static_cast<double>(lActiveM2);
            lSum2 = static_cast<double>(lActiveM2);
            lQHead = 0;
            lQTail = 0;
            gain = 1.0;
        }

        const float pop = ringPtr[lPos];
        ringPtr[lPos] = sample;
        const size_t nextPos = lPos + 1;
        lPos = (nextPos == laFrames) ? 0 : nextPos;

        const double aPop = std::fabs(static_cast<double>(pop));
        if (aPop * gain > peakThresh) [[unlikely]] {
            gain = ceiling / aPop;
        }
        *p = static_cast<float>(static_cast<double>(pop) * gain);
    }

    pos = lPos;
    sampleIdx = lSampleIdx;
    qHead = lQHead;
    qTail = lQTail;
    box1Pos = lBox1Pos;
    box2Pos = lBox2Pos;
    rmsPos = lRmsPos;
    unityRun = lUnityRun;
    sum1 = lSum1;
    sum2 = lSum2;
    rmsSqSum = lRmsSqSum;
    relEnv = lRelEnv;
    h0 = lH0;
    h1 = lH1;
    h2 = lH2;
}

void SpeakerShaper::DelayLine::reset() {
    ring.fill(0.0f);
    pos = 0;
}

[[gnu::always_inline]] inline float SpeakerShaper::DelayLine::process(float sample,
                                                                      size_t delayFrames) {
    const float pop = ring[pos];
    ring[pos] = sample;
    const size_t nextPos = pos + 1;
    pos = (nextPos == delayFrames) ? 0 : nextPos;
    return pop;
}

void SpeakerShaper::DelayLine::processBlock(float* __restrict__ channelPtr, size_t frames,
                                            size_t stride, size_t delayFrames) {
    float* __restrict__ const ringPtr = ring.data();
    size_t lPos = pos;
    float* __restrict__ p = channelPtr;
    for (size_t i = 0; i < frames; ++i, p += stride) {
        const float pop = ringPtr[lPos];
        ringPtr[lPos] = *p;
        const size_t nextPos = lPos + 1;
        lPos = (nextPos == delayFrames) ? 0 : nextPos;
        *p = pop;
    }
    pos = lPos;
}

void SpeakerShaper::LinkwitzRileySplit::resetState() {
    s1 = 0.0;
    s2 = 0.0;
}

void SpeakerShaper::LinkwitzRileySplit::configure(double fcHz, double sampleRate) {
    if (fcHz <= 0.0 || sampleRate <= 0.0) {
        gain = 0.0;
        return;
    }
    const double clampedFc = std::clamp(fcHz, 20.0, 0.45 * sampleRate);
    const double t = std::tan((kPi * clampedFc) / sampleRate);
    gain = t / (1.0 + t);
}

[[gnu::always_inline]] inline void SpeakerShaper::LinkwitzRileySplit::split(
        double in, double& lowOut, double& highOut) {
    const double v1 = (in - s1) * gain;
    const double lp1 = v1 + s1;
    s1 = lp1 + v1;
    const double v2 = (lp1 - s2) * gain;
    const double lp2 = v2 + s2;
    s2 = lp2 + v2;
    // Maintain identical all-pass sum (2 * lp1 - in) so L/R channels stay phase-aligned.
    lowOut = lp2;
    highOut = (2.0 * lp1 - in) - lp2;
}

[[gnu::cold]] void SpeakerShaper::ChannelLimiter::reset(bool full) {
    bassSplit.resetState();
    if (full) {
        bassGuard.reset();
        highDelay.reset();
        totalGuard.reset();
        peakDelay.reset();
    }
}

void SpeakerShaper::ChannelLimiter::configureSplit(double fcHz, double sampleRate) {
    bassSplit.configure(fcHz, sampleRate);
}

void SpeakerShaper::ChannelLimiter::ensureWindows(size_t laFrames) {
    bassGuard.ensureWindow(laFrames, false);
    totalGuard.ensureWindow(laFrames, true);
}

inline float SpeakerShaper::ChannelLimiter::process(float sample, size_t laFrames,
                                                    double bassCeil, bool alignBass,
                                                    double peakCeil, double rmsCeil,
                                                    double rmsCeilSq, bool alignPeak,
                                                    double bassRelCoef, double guardRelCoef) {
    float cur = sample;
    if (bassCeil > 0.0) {
        double low = 0.0;
        double high = 0.0;
        bassSplit.split(static_cast<double>(sample), low, high);
        const float guardedLow = bassGuard.process(
                static_cast<float>(low), laFrames, bassCeil, 0.0, 0.0, bassRelCoef, false);
        const float delayedHigh = highDelay.process(static_cast<float>(high), laFrames);
        cur = guardedLow + delayedHigh;
    } else if (alignBass) {
        // Keep the opposite channel phase-matched to the 1st-order all-pass crossover sum.
        double low = 0.0;
        double high = 0.0;
        bassSplit.split(static_cast<double>(sample), low, high);
        cur = highDelay.process(static_cast<float>(low + high), laFrames);
    }

    if (peakCeil > 0.0 || rmsCeil > 0.0) {
        cur = totalGuard.process(cur, laFrames, peakCeil, rmsCeil, rmsCeilSq, guardRelCoef, true);
    } else if (alignPeak) {
        cur = peakDelay.process(cur, laFrames);
    }
    return cur;
}

[[gnu::hot]] void SpeakerShaper::ChannelLimiter::processBlock(
        float* __restrict__ channelPtr, size_t frames, size_t stride,
        size_t laFrames, double bassCeil, bool alignBass,
        double peakCeil, double rmsCeil, double rmsCeilSq, bool alignPeak,
        double bassRelCoef, double guardRelCoef) {
    if (bassCeil > 0.0) {
        // Chunked LR2 split + contiguous bassGuard using pre-allocated member scratch
        // (avoids AOSP -ftrivial-auto-var-init=zero stack memset@PLT and realignment).
        float* __restrict__ const lowBuf = lowScratch.data();
        const double splitGain = bassSplit.gain;
        double s1 = bassSplit.s1;
        double s2 = bassSplit.s2;
        float* __restrict__ const hdRing = highDelay.ring.data();
        size_t hdPos = highDelay.pos;

        size_t offset = 0;
        while (offset < frames) {
            const size_t n = std::min(kWorkChunk, frames - offset);
            float* __restrict__ p = channelPtr + offset * stride;
            for (size_t i = 0; i < n; ++i, p += stride) {
                const double in = static_cast<double>(*p);
                const double v1 = (in - s1) * splitGain;
                const double lp1 = v1 + s1;
                s1 = lp1 + v1;
                const double v2 = (lp1 - s2) * splitGain;
                const double lp2 = v2 + s2;
                s2 = lp2 + v2;
                const double high = (2.0 * lp1 - in) - lp2;

                lowBuf[i] = static_cast<float>(lp2);
                const float delayedHigh = hdRing[hdPos];
                hdRing[hdPos] = static_cast<float>(high);
                const size_t nextHdPos = hdPos + 1;
                hdPos = (nextHdPos == laFrames) ? 0 : nextHdPos;
                *p = delayedHigh;
            }

            // mBassRelCoef is always > 0 when configured.
            bassGuard.processBlock<false, false, true>(
                    lowBuf, n, 1, laFrames, bassCeil, 0.0, 0.0, bassRelCoef);

            p = channelPtr + offset * stride;
            for (size_t i = 0; i < n; ++i, p += stride) {
                *p += lowBuf[i];
            }
            offset += n;
        }
        bassSplit.s1 = s1;
        bassSplit.s2 = s2;
        highDelay.pos = hdPos;
    } else if (alignBass) {
        const double splitGain = bassSplit.gain;
        double s1 = bassSplit.s1;
        double s2 = bassSplit.s2;
        float* __restrict__ const hdRing = highDelay.ring.data();
        size_t hdPos = highDelay.pos;

        float* __restrict__ p = channelPtr;
        for (size_t i = 0; i < frames; ++i, p += stride) {
            const double in = static_cast<double>(*p);
            const double v1 = (in - s1) * splitGain;
            const double lp1 = v1 + s1;
            s1 = lp1 + v1;
            const double v2 = (lp1 - s2) * splitGain;
            const double lp2 = v2 + s2;
            s2 = lp2 + v2;
            const double sum = 2.0 * lp1 - in;

            const float pop = hdRing[hdPos];
            hdRing[hdPos] = static_cast<float>(sum);
            const size_t nextHdPos = hdPos + 1;
            hdPos = (nextHdPos == laFrames) ? 0 : nextHdPos;
            *p = pop;
        }
        bassSplit.s1 = s1;
        bassSplit.s2 = s2;
        highDelay.pos = hdPos;
    }

    if (peakCeil > 0.0 || rmsCeil > 0.0) {
        // When rmsCeil > 0, mGuardRelCoef is always > 0 (reconfigure sets guardRelCoef = bassRelCoef).
        if (rmsCeil > 0.0) {
            totalGuard.processBlock<true, true, true>(
                    channelPtr, frames, stride, laFrames,
                    peakCeil, rmsCeil, rmsCeilSq, guardRelCoef);
        } else if (guardRelCoef > 0.0) {
            totalGuard.processBlock<true, false, true>(
                    channelPtr, frames, stride, laFrames,
                    peakCeil, 0.0, 0.0, guardRelCoef);
        } else {
            totalGuard.processBlock<true, false, false>(
                    channelPtr, frames, stride, laFrames,
                    peakCeil, 0.0, 0.0, 0.0);
        }
    } else if (alignPeak) {
        peakDelay.processBlock(channelPtr, frames, stride, laFrames);
    }
}

void SpeakerShaper::setParams(float sliderAmpl, const Config& config) {
    const float clampedHighDb = std::min(std::min(0.0f, config.midCapDb), config.highCapDb);
    const bool hasCap = config.multibandCap && (clampedHighDb < 0.0f);
    const bool hasSubsonic = (config.subsonicHz > 0.0f) || (config.leftSubsonicHz > 0.0f);
    const int32_t normOrder = (config.subsonicOrder >= 4) ? 4 : 2;
    const int32_t normLeftOrder = (config.leftSubsonicOrder >= 4) ? 4 : 2;
    const float clampedLeftBass =
            (config.leftBassCeil > 0.0f) ? std::min(1.0f, config.leftBassCeil) : 0.0f;
    const float clampedLeftPeak =
            (config.leftPeakCeil > 0.0f) ? std::min(1.0f, config.leftPeakCeil) : 0.0f;
    const float clampedBassCeil = (config.bassCeil > 0.0f) ? std::min(1.0f, config.bassCeil) : 0.0f;
    const float clampedBassSplitHz =
            (config.bassSplitHz > 0.0f) ? std::clamp(config.bassSplitHz, 40.0f, 500.0f) : 160.0f;
    const float clampedCeil = (config.peakCeil > 0.0f) ? std::min(1.0f, config.peakCeil) : 0.0f;
    const float clampedRmsCeil = (config.rmsCeil > 0.0f) ? std::min(1.0f, config.rmsCeil) : 0.0f;
    const float clampedDipDb = std::min(0.0f, config.loudnessLowVolDipDb);
    const float clampedDipQ = (config.loudnessLowVolDipQ > 0.1f) ? config.loudnessLowVolDipQ : 1.8f;
    const bool fastBypass = (sliderAmpl < 0.0f) ||
            (!hasCap && !config.loudnessEnabled && !hasSubsonic &&
             clampedLeftBass <= 0.0f && clampedLeftPeak <= 0.0f &&
             clampedBassCeil <= 0.0f && clampedCeil <= 0.0f && clampedRmsCeil <= 0.0f);

    ControlSnapshot nextCtrl;
    nextCtrl.sliderAmpl = sliderAmpl;
    nextCtrl.config = config;
    nextCtrl.config.multibandCap = hasCap;
    nextCtrl.config.loudnessLowVolDipDb = clampedDipDb;
    nextCtrl.config.loudnessLowVolDipQ = clampedDipQ;
    nextCtrl.config.subsonicHz = std::max(0.0f, config.subsonicHz);
    nextCtrl.config.subsonicOrder = normOrder;
    nextCtrl.config.leftSubsonicHz = std::max(0.0f, config.leftSubsonicHz);
    nextCtrl.config.leftSubsonicOrder = normLeftOrder;
    nextCtrl.config.leftBassCeil = clampedLeftBass;
    nextCtrl.config.leftPeakCeil = clampedLeftPeak;
    nextCtrl.config.bassCeil = clampedBassCeil;
    nextCtrl.config.bassSplitHz = clampedBassSplitHz;
    nextCtrl.config.peakCeil = clampedCeil;
    nextCtrl.config.rmsCeil = clampedRmsCeil;

    if (fastBypass && mWriterFastBypass && !differs(sliderAmpl, mWriterCtrl.sliderAmpl)) {
        return;
    }

    const Config& cur = mWriterCtrl.config;
    const Config& next = nextCtrl.config;
    const bool changed =
            fastBypass != mWriterFastBypass ||
            differs(nextCtrl.sliderAmpl, mWriterCtrl.sliderAmpl) ||
            next.multibandCap != cur.multibandCap ||
            differs(next.midCapDb, cur.midCapDb) ||
            differs(next.highCapDb, cur.highCapDb) ||
            differs(next.fc1BaseHz, cur.fc1BaseHz) ||
            differs(next.fc2BaseHz, cur.fc2BaseHz) ||
            differs(next.fc2Q, cur.fc2Q) ||
            next.loudnessEnabled != cur.loudnessEnabled ||
            differs(next.loudnessBassCapDb, cur.loudnessBassCapDb) ||
            differs(next.loudnessFcHighHz, cur.loudnessFcHighHz) ||
            differs(next.loudnessFcLowHz, cur.loudnessFcLowHz) ||
            differs(next.loudnessRefDb, cur.loudnessRefDb) ||
            differs(next.loudnessLowVolDipHz, cur.loudnessLowVolDipHz) ||
            differs(next.loudnessLowVolDipDb, cur.loudnessLowVolDipDb) ||
            differs(next.loudnessLowVolDipQ, cur.loudnessLowVolDipQ) ||
            differs(next.loudnessLowVolDipStartDb, cur.loudnessLowVolDipStartDb) ||
            differs(next.loudnessLowVolDipFullDb, cur.loudnessLowVolDipFullDb) ||
            differs(next.subsonicHz, cur.subsonicHz) ||
            next.subsonicOrder != cur.subsonicOrder ||
            differs(next.leftSubsonicHz, cur.leftSubsonicHz) ||
            next.leftSubsonicOrder != cur.leftSubsonicOrder ||
            differs(next.leftBassCeil, cur.leftBassCeil) ||
            differs(next.leftPeakCeil, cur.leftPeakCeil) ||
            differs(next.bassCeil, cur.bassCeil) ||
            differs(next.bassSplitHz, cur.bassSplitHz) ||
            differs(next.peakCeil, cur.peakCeil) ||
            differs(next.rmsCeil, cur.rmsCeil);

    if (!changed) {
        return;
    }

    mWriterFastBypass = fastBypass;
    mWriterCtrl = nextCtrl;

    // Seqlock write: odd sequence marks update in progress; release fence prevents
    // payload stores from reordering before the odd marker, final release store commits.
    const uint32_t seq = mCtrlSeq.load(std::memory_order_relaxed);
    mCtrlSeq.store(seq + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    mCtrlFastBypass.store(fastBypass, std::memory_order_relaxed);
    mCtrlSliderAmpl.store(nextCtrl.sliderAmpl, std::memory_order_relaxed);
    mCtrlMultibandCap.store(next.multibandCap, std::memory_order_relaxed);
    mCtrlMidCapDb.store(next.midCapDb, std::memory_order_relaxed);
    mCtrlHighCapDb.store(next.highCapDb, std::memory_order_relaxed);
    mCtrlFc1BaseHz.store(next.fc1BaseHz, std::memory_order_relaxed);
    mCtrlFc2BaseHz.store(next.fc2BaseHz, std::memory_order_relaxed);
    mCtrlFc2Q.store(next.fc2Q, std::memory_order_relaxed);
    mCtrlLoudnessEnabled.store(next.loudnessEnabled, std::memory_order_relaxed);
    mCtrlLoudnessBassCapDb.store(next.loudnessBassCapDb, std::memory_order_relaxed);
    mCtrlLoudnessFcHighHz.store(next.loudnessFcHighHz, std::memory_order_relaxed);
    mCtrlLoudnessFcLowHz.store(next.loudnessFcLowHz, std::memory_order_relaxed);
    mCtrlLoudnessRefDb.store(next.loudnessRefDb, std::memory_order_relaxed);
    mCtrlLoudnessLowVolDipHz.store(next.loudnessLowVolDipHz, std::memory_order_relaxed);
    mCtrlLoudnessLowVolDipDb.store(next.loudnessLowVolDipDb, std::memory_order_relaxed);
    mCtrlLoudnessLowVolDipQ.store(next.loudnessLowVolDipQ, std::memory_order_relaxed);
    mCtrlLoudnessLowVolDipStartDb.store(next.loudnessLowVolDipStartDb, std::memory_order_relaxed);
    mCtrlLoudnessLowVolDipFullDb.store(next.loudnessLowVolDipFullDb, std::memory_order_relaxed);
    mCtrlSubsonicHz.store(next.subsonicHz, std::memory_order_relaxed);
    mCtrlSubsonicOrder.store(next.subsonicOrder, std::memory_order_relaxed);
    mCtrlLeftSubsonicHz.store(next.leftSubsonicHz, std::memory_order_relaxed);
    mCtrlLeftSubsonicOrder.store(next.leftSubsonicOrder, std::memory_order_relaxed);
    mCtrlLeftBassCeil.store(next.leftBassCeil, std::memory_order_relaxed);
    mCtrlLeftPeakCeil.store(next.leftPeakCeil, std::memory_order_relaxed);
    mCtrlBassCeil.store(next.bassCeil, std::memory_order_relaxed);
    mCtrlBassSplitHz.store(next.bassSplitHz, std::memory_order_relaxed);
    mCtrlPeakCeil.store(next.peakCeil, std::memory_order_relaxed);
    mCtrlRmsCeil.store(next.rmsCeil, std::memory_order_relaxed);
    mCtrlSeq.store(seq + 2u, std::memory_order_release);
}

[[gnu::cold]] bool SpeakerShaper::tryReadControl(uint32_t& outSeq,
                                                 ControlSnapshot& outSnap) const {
    // Bounded non-blocking seqlock read: if the writer is preempted mid-update,
    // return false so the RT audio thread keeps its previous consistent snapshot
    // and picks up the new config on the next buffer.
    for (int attempt = 0; attempt < 2; ++attempt) {
        const uint32_t seq1 = mCtrlSeq.load(std::memory_order_acquire);
        if ((seq1 & 1u) != 0u) {
            return false;
        }
        ControlSnapshot snap;
        snap.sliderAmpl = mCtrlSliderAmpl.load(std::memory_order_relaxed);
        snap.config.multibandCap = mCtrlMultibandCap.load(std::memory_order_relaxed);
        snap.config.midCapDb = mCtrlMidCapDb.load(std::memory_order_relaxed);
        snap.config.highCapDb = mCtrlHighCapDb.load(std::memory_order_relaxed);
        snap.config.fc1BaseHz = mCtrlFc1BaseHz.load(std::memory_order_relaxed);
        snap.config.fc2BaseHz = mCtrlFc2BaseHz.load(std::memory_order_relaxed);
        snap.config.fc2Q = mCtrlFc2Q.load(std::memory_order_relaxed);
        snap.config.loudnessEnabled = mCtrlLoudnessEnabled.load(std::memory_order_relaxed);
        snap.config.loudnessBassCapDb = mCtrlLoudnessBassCapDb.load(std::memory_order_relaxed);
        snap.config.loudnessFcHighHz = mCtrlLoudnessFcHighHz.load(std::memory_order_relaxed);
        snap.config.loudnessFcLowHz = mCtrlLoudnessFcLowHz.load(std::memory_order_relaxed);
        snap.config.loudnessRefDb = mCtrlLoudnessRefDb.load(std::memory_order_relaxed);
        snap.config.loudnessLowVolDipHz =
                mCtrlLoudnessLowVolDipHz.load(std::memory_order_relaxed);
        snap.config.loudnessLowVolDipDb =
                mCtrlLoudnessLowVolDipDb.load(std::memory_order_relaxed);
        snap.config.loudnessLowVolDipQ =
                mCtrlLoudnessLowVolDipQ.load(std::memory_order_relaxed);
        snap.config.loudnessLowVolDipStartDb =
                mCtrlLoudnessLowVolDipStartDb.load(std::memory_order_relaxed);
        snap.config.loudnessLowVolDipFullDb =
                mCtrlLoudnessLowVolDipFullDb.load(std::memory_order_relaxed);
        snap.config.subsonicHz = mCtrlSubsonicHz.load(std::memory_order_relaxed);
        snap.config.subsonicOrder = mCtrlSubsonicOrder.load(std::memory_order_relaxed);
        snap.config.leftSubsonicHz = mCtrlLeftSubsonicHz.load(std::memory_order_relaxed);
        snap.config.leftSubsonicOrder = mCtrlLeftSubsonicOrder.load(std::memory_order_relaxed);
        snap.config.leftBassCeil = mCtrlLeftBassCeil.load(std::memory_order_relaxed);
        snap.config.leftPeakCeil = mCtrlLeftPeakCeil.load(std::memory_order_relaxed);
        snap.config.bassCeil = mCtrlBassCeil.load(std::memory_order_relaxed);
        snap.config.bassSplitHz = mCtrlBassSplitHz.load(std::memory_order_relaxed);
        snap.config.peakCeil = mCtrlPeakCeil.load(std::memory_order_relaxed);
        snap.config.rmsCeil = mCtrlRmsCeil.load(std::memory_order_relaxed);

        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t seq2 = mCtrlSeq.load(std::memory_order_relaxed);
        if (seq1 == seq2) {
            outSeq = seq1;
            outSnap = snap;
            return true;
        }
    }
    return false;
}

void SpeakerShaper::reset() {
    mResetRequested.store(true, std::memory_order_release);
}

[[gnu::cold]] void SpeakerShaper::reconfigure(const ControlSnapshot& ctrl, uint32_t sampleRate) {
    const float clampedMidDb = std::min(0.0f, ctrl.config.midCapDb);
    const float clampedHighDb = std::min(clampedMidDb, ctrl.config.highCapDb);
    const float clampedAmpl = std::min(1.0f, ctrl.sliderAmpl);
    const float sliderDb = (clampedAmpl <= 1e-6f) ? -120.0f : (20.0f * std::log10(clampedAmpl));
    const double q2 =
            (ctrl.config.fc2Q > 0.1f) ? static_cast<double>(ctrl.config.fc2Q) : kButterworthQ;
    const double sr = static_cast<double>(sampleRate);

    FilterChain nextLeft;
    FilterChain nextRight;
    nextLeft.reset();
    nextRight.reset();

    bool nextUsedNorm = false;
    double nextInvSlider = 1.0;

    const bool activeStream = (ctrl.sliderAmpl >= 0.0f) && (clampedAmpl > 1e-6f);
    const double subHz = static_cast<double>(ctrl.config.subsonicHz);
    const int32_t subOrder = ctrl.config.subsonicOrder;
    const double leftSubHz = (ctrl.config.leftSubsonicHz > 0.0f)
            ? static_cast<double>(ctrl.config.leftSubsonicHz)
            : subHz;
    const int32_t leftSubOrder = (ctrl.config.leftSubsonicHz > 0.0f)
            ? ctrl.config.leftSubsonicOrder
            : subOrder;

    if (activeStream && ctrl.config.loudnessEnabled) {
        nextUsedNorm = true;
        nextInvSlider = 1.0 / static_cast<double>(clampedAmpl);

        const float bassCapDb = std::min(0.0f, ctrl.config.loudnessBassCapDb);
        const float rightTargetBassDb = std::max(sliderDb, bassCapDb);
        const double rightDropDb = static_cast<double>(sliderDb - rightTargetBassDb);

        const double fcHigh = std::max(20.0, static_cast<double>(ctrl.config.loudnessFcHighHz));
        const double fcLow =
                std::clamp(static_cast<double>(ctrl.config.loudnessFcLowHz), 10.0, fcHigh);
        const double refSpan = std::max(1.0, static_cast<double>(-ctrl.config.loudnessRefDb));
        const double u = std::clamp(static_cast<double>(-sliderDb) / refSpan, 0.0, 1.0);
        const double fCorner = fcHigh * std::pow(fcLow / fcHigh, u);

        auto configureLoud = [&](FilterChain& chain, double sHz, int32_t sOrd) {
            const size_t subCount = chain.configureSubsonic(sHz, sOrd, sr);
            if (rightDropDb < -1e-3) {
                chain.bypass = false;
                chain.preGain = std::pow(10.0, static_cast<double>(rightTargetBassDb) / 20.0);
                chain.configureAnchoredDualShelf(subCount, fCorner, rightDropDb,
                                                 kRightLoudShelfRatio, sr);
            }
        };
        configureLoud(nextRight, subHz, subOrder);

        if (ctrl.config.multibandCap) {
            const size_t leftIdx = nextLeft.configureSubsonic(leftSubHz, leftSubOrder, sr);
            nextLeft.bypass = false;
            nextLeft.preGain = 1.0;
            nextLeft.stages[leftIdx].configureHighShelf(ctrl.config.fc1BaseHz, clampedMidDb,
                                                        kButterworthQ, sr);
            nextLeft.stages[leftIdx + 1].configureHighShelf(ctrl.config.fc2BaseHz,
                                                            clampedHighDb - clampedMidDb, q2, sr);
            nextLeft.numStages = leftIdx + 2;

            const double extraDropDb = std::min(0.0, static_cast<double>(sliderDb - clampedHighDb));
            if (extraDropDb < -1e-3) {
                nextLeft.configureAnchoredDualShelf(leftIdx + 2, fCorner * kLeftLoudShelfRatio,
                                                    extraDropDb, kLeftLoudShelfRatio, sr);
            }
        } else {
            configureLoud(nextLeft, leftSubHz, leftSubOrder);
        }

        // Targeted peaking trim active only below loudnessLowVolDipStartDb (e.g. step 1/15).
        if (ctrl.config.loudnessLowVolDipDb < -1e-3f &&
                ctrl.config.loudnessLowVolDipHz > 0.0f) {
            const double startDb = static_cast<double>(ctrl.config.loudnessLowVolDipStartDb);
            const double fullDb = std::min(
                    startDb - 0.5, static_cast<double>(ctrl.config.loudnessLowVolDipFullDb));
            const double w = std::clamp((startDb - static_cast<double>(sliderDb)) /
                    (startDb - fullDb), 0.0, 1.0);
            const double dipDb = static_cast<double>(ctrl.config.loudnessLowVolDipDb) * w;
            if (dipDb < -1e-3) {
                const double dipHz = static_cast<double>(ctrl.config.loudnessLowVolDipHz);
                const double dipQ = (ctrl.config.loudnessLowVolDipQ > 0.1f)
                        ? static_cast<double>(ctrl.config.loudnessLowVolDipQ) : 1.8;
                nextRight.appendPeaking(dipHz, dipDb, dipQ, sr);
                nextLeft.appendPeaking(dipHz, dipDb, dipQ, sr);
            }
        }
    } else if (activeStream) {
        nextRight.configureSubsonic(subHz, subOrder, sr);
        const size_t leftIdx = nextLeft.configureSubsonic(leftSubHz, leftSubOrder, sr);
        if (ctrl.config.multibandCap && (sliderDb > clampedHighDb)) {
            const float midTargetDb = std::min(sliderDb, clampedMidDb);
            const float highTargetDb = std::min(sliderDb, clampedHighDb);
            const float g1Db = midTargetDb - sliderDb;
            const float g2Db = highTargetDb - midTargetDb;

            const float u1 = (clampedMidDb < -0.1f)
                    ? std::clamp(sliderDb / clampedMidDb, 0.0f, 1.0f)
                    : 0.0f;
            const double fc1 = static_cast<double>(ctrl.config.fc1BaseHz) * std::pow(2.25, u1);

            const float range2 = clampedHighDb - clampedMidDb;
            const float u2 = (range2 < -0.1f)
                    ? std::clamp((sliderDb - clampedMidDb) / range2, 0.0f, 1.0f)
                    : 0.0f;
            const double fc2 = static_cast<double>(ctrl.config.fc2BaseHz) * std::pow(1.25, u2);

            nextLeft.bypass = false;
            nextLeft.preGain = 1.0;
            nextLeft.stages[leftIdx].configureHighShelf(fc1, g1Db, kButterworthQ, sr);
            nextLeft.stages[leftIdx + 1].configureHighShelf(fc2, g2Db, q2, sr);
            nextLeft.numStages = leftIdx + 2;
        }
    }

    const double targetLeftBassCeil = (activeStream && ctrl.config.leftBassCeil > 0.0f)
            ? std::clamp(static_cast<double>(ctrl.config.leftBassCeil), 0.05, 1.0)
            : 0.0;
    const double targetBassCeil = (activeStream && ctrl.config.bassCeil > 0.0f)
            ? std::clamp(static_cast<double>(ctrl.config.bassCeil), 0.05, 1.0)
            : 0.0;
    const double targetPeakCeil = (activeStream && ctrl.config.peakCeil > 0.0f)
            ? std::clamp(static_cast<double>(ctrl.config.peakCeil), 0.05, 1.0)
            : 0.0;
    const double targetLeftPeakCeil = (activeStream && ctrl.config.leftPeakCeil > 0.0f)
            ? std::clamp(static_cast<double>(ctrl.config.leftPeakCeil), 0.05, 1.0)
            : targetPeakCeil;
    const double targetRmsCeil = (activeStream && ctrl.config.rmsCeil > 0.0f)
            ? std::clamp(static_cast<double>(ctrl.config.rmsCeil), 0.03, 1.0)
            : 0.0;
    const bool targetAnyBass = (targetLeftBassCeil > 0.0 || targetBassCeil > 0.0);
    const bool targetAnyPeak = (targetLeftPeakCeil > 0.0 || targetPeakCeil > 0.0 || targetRmsCeil > 0.0);
    const size_t targetLaFrames = (targetAnyBass || targetAnyPeak)
            ? std::clamp<size_t>(sampleRate / 200, 16, ChannelGuard::kMaxLookahead)
            : 0;

    // Drain active limiter delay rings smoothly when turning off instead of snapping to 0.
    const bool drainActiveLimiter = mInitialized && mHasActiveTail &&
            (sampleRate == mLastSampleRate) &&
            (mGuardLaFrames > 0) && (targetLaFrames == 0);
    const double nextLeftBassCeil = drainActiveLimiter ? mCurLeftBassCeil : targetLeftBassCeil;
    const double nextBassCeil = drainActiveLimiter ? mCurBassCeil : targetBassCeil;
    const double nextPeakCeil = drainActiveLimiter ? mCurPeakCeil : targetPeakCeil;
    const double nextLeftPeakCeil = drainActiveLimiter ? mCurLeftPeakCeil : targetLeftPeakCeil;
    const double nextRmsCeil = drainActiveLimiter ? mCurRmsCeil : targetRmsCeil;
    const bool anyBass = (nextLeftBassCeil > 0.0 || nextBassCeil > 0.0);
    const bool anyPeak = (nextLeftPeakCeil > 0.0 || nextPeakCeil > 0.0 || nextRmsCeil > 0.0);
    const size_t nextLaFrames = drainActiveLimiter ? mGuardLaFrames : targetLaFrames;

    const bool prevAnyBass = (mCurLeftBassCeil > 0.0 || mCurBassCeil > 0.0);
    const bool prevAnyPeak = (mCurLeftPeakCeil > 0.0 || mCurPeakCeil > 0.0 || mCurRmsCeil > 0.0);
    const bool guardStateChanged = (nextLaFrames != mGuardLaFrames) ||
            (anyBass != prevAnyBass) || (anyPeak != prevAnyPeak) ||
            (!mInitialized) || (sampleRate != mLastSampleRate);

    if (!drainActiveLimiter) {
        mLimiterLeft.configureSplit(static_cast<double>(ctrl.config.bassSplitHz), sr);
        mLimiterRight.configureSplit(static_cast<double>(ctrl.config.bassSplitHz), sr);
    }
    if (guardStateChanged) {
        mLimiterLeft.reset(true);
        mLimiterRight.reset(true);
    }
    if (nextLaFrames > 0) {
        mLimiterLeft.ensureWindows(nextLaFrames);
        mLimiterRight.ensureWindows(nextLaFrames);
    }

    const bool turningOffSilence = !mCurBypassAll && !mHasActiveTail &&
            nextLeft.bypass && nextRight.bypass && !anyBass && !anyPeak;
    const bool needFade = mInitialized && (sampleRate == mLastSampleRate) &&
            !turningOffSilence &&
            (!mCurBypassAll || !nextLeft.bypass || !nextRight.bypass);
    const bool interruptedFade = needFade && (mFadeRemaining > 0);
    if (interruptedFade) {
        mPendingPreDeclick = true;
    }
    if (needFade) {
        mPrevFadeInvSlider = mCurInvSlider;
        mPrevLeft = mCurLeft;
        mPrevRight = mCurRight;
        mPrevUsedNorm = mCurUsedNorm;

        auto syncDelayLines = [](const FilterChain& prev, bool prevNorm,
                                 FilterChain& next, bool nextNorm) {
            const bool sameDomain = (prevNorm == nextNorm) &&
                    (prev.hasSubsonic == next.hasSubsonic) &&
                    (std::fabs(prev.preGain - next.preGain) < 1e-4);
            if (!prev.bypass && !next.bypass && sameDomain) {
                next.copyStateFrom(prev);
            } else {
                next.resetState();
            }
        };
        syncDelayLines(mPrevLeft, mPrevUsedNorm, nextLeft, nextUsedNorm);
        syncDelayLines(mPrevRight, mPrevUsedNorm, nextRight, nextUsedNorm);

        mFadeTotal = std::max<size_t>(1, sampleRate / 100); // 10 ms crossfade
        mFadeRemaining = mFadeTotal;
    } else {
        mPrevLeft.reset();
        mPrevRight.reset();
        nextLeft.resetState();
        nextRight.resetState();
        mPrevUsedNorm = nextUsedNorm;
        mPrevFadeInvSlider = 1.0;
        mFadeRemaining = 0;
        mFadeTotal = 1;
        mPreDeclickRemaining = 0;
        mPendingPreDeclick = false;
        mLastPreLimL = 0.0;
        mLastPreLimR = 0.0;
        mPreDeclickL = 0.0;
        mPreDeclickR = 0.0;
        mInitialized = true;
    }

    if (drainActiveLimiter) {
        if (mLimiterDrainRemaining == 0) {
            // Drain FilterChain crossfade + limiter lookahead/LR2 tail, then crossfade to dry.
            mLimiterDrainRemaining = 2 * mFadeTotal + 3 * mGuardLaFrames;
        }
    } else {
        mLimiterDrainRemaining = 0;
    }

    const bool nextBypassAll = nextLeft.bypass && nextRight.bypass && !anyBass && !anyPeak &&
            (mFadeRemaining == 0) && (mLimiterDrainRemaining == 0) &&
            (mPreDeclickRemaining == 0) && !mPendingPreDeclick;

    mCurLeft = nextLeft;
    mCurRight = nextRight;
    mCurBypassAll = nextBypassAll;
    mCurUsedNorm = nextUsedNorm;
    mCurSliderAmpl = ctrl.sliderAmpl;
    mCurInvSlider = nextInvSlider;
    mCurLeftBassCeil = nextLeftBassCeil;
    mCurLeftPeakCeil = nextLeftPeakCeil;
    mCurBassCeil = nextBassCeil;
    mCurPeakCeil = nextPeakCeil;
    mCurRmsCeil = nextRmsCeil;
    mGuardLaFrames = nextLaFrames;
    mBassRelCoef = std::exp(-1.0 / (0.006 * sr));
    mGuardRelCoef = (nextRmsCeil > 0.0) ? mBassRelCoef : 0.0;
    mLastSampleRate = sampleRate;
}

inline double SpeakerShaper::processChannel(double rawSample, double curIn, double prevIn,
                                            FilterChain& prevChain, FilterChain& curChain,
                                            bool isFading, double alpha) {
    double curOut = curChain.bypass ? rawSample : curChain.process(curIn);
    if (isFading) {
        const double prevOut = prevChain.bypass ? rawSample : prevChain.process(prevIn);
        curOut = prevOut + alpha * (curOut - prevOut);
    }
    return curOut;
}

[[gnu::cold, gnu::noinline]] void SpeakerShaper::applyReset() {
    mCurLeft.resetState();
    mCurRight.resetState();
    mPrevLeft.resetState();
    mPrevRight.resetState();
    mLimiterLeft.reset(true);
    mLimiterRight.reset(true);
    mFadeRemaining = 0;
    mLimiterDrainRemaining = 0;
    mPreDeclickRemaining = 0;
    mPendingPreDeclick = false;
    mLastPreLimL = 0.0;
    mLastPreLimR = 0.0;
    mPreDeclickL = 0.0;
    mPreDeclickR = 0.0;
    mPrevFadeInvSlider = 1.0;
    mHasActiveTail = false;
    mSilentInputFrames = 0;
    mInitialized = false;
}

[[gnu::cold, gnu::noinline]] void SpeakerShaper::processTransition(
        float* __restrict__ buffer, size_t frames, size_t stride, uint32_t sampleRate,
        bool alignBass, bool alignPeak, bool runLimiter, double rmsCeilSq,
        double& outMaxIn, double& outMaxOut) {
    double prevNormScale = 1.0;
    if (mPrevUsedNorm) {
        if (mCurUsedNorm) {
            prevNormScale = mCurInvSlider;
        } else {
            // Keep previous loudness normalization scale continuous across the crossfade out.
            prevNormScale = (mCurSliderAmpl > 1e-6f)
                    ? (1.0 / static_cast<double>(std::min(1.0f, mCurSliderAmpl)))
                    : mPrevFadeInvSlider;
        }
    }

    double maxInAbs = 0.0;
    double maxOutAbs = 0.0;
    float* __restrict__ framePtr = buffer;
    for (size_t i = 0; i < frames; ++i, framePtr += stride) {
        const bool isFading = (mFadeRemaining > 0);
        const double alpha = isFading
                ? (static_cast<double>(mFadeTotal - mFadeRemaining + 1) /
                   static_cast<double>(mFadeTotal))
                : 1.0;

        const double rawL = static_cast<double>(framePtr[0]);
        const double rawR = static_cast<double>(framePtr[1]);
        maxInAbs = std::fmax(maxInAbs, std::fmax(std::fabs(rawL), std::fabs(rawR)));
        const double curInL = mCurUsedNorm ? (rawL * mCurInvSlider) : rawL;
        const double curInR = mCurUsedNorm ? (rawR * mCurInvSlider) : rawR;
        const double prevInL = mPrevUsedNorm ? (rawL * prevNormScale) : rawL;
        const double prevInR = mPrevUsedNorm ? (rawR * prevNormScale) : rawR;

        float outL = framePtr[0];
        float outR = framePtr[1];
        if (!mCurLeft.bypass || (isFading && !mPrevLeft.bypass)) {
            outL = static_cast<float>(processChannel(
                    rawL, curInL, prevInL, mPrevLeft, mCurLeft, isFading, alpha));
        }
        if (!mCurRight.bypass || (isFading && !mPrevRight.bypass)) {
            outR = static_cast<float>(processChannel(
                    rawR, curInR, prevInR, mPrevRight, mCurRight, isFading, alpha));
        }

        if (mPendingPreDeclick) {
            mPreDeclickL = mLastPreLimL - static_cast<double>(outL);
            mPreDeclickR = mLastPreLimR - static_cast<double>(outR);
            mPreDeclickTotal = std::max<size_t>(1, sampleRate / 100);
            mPreDeclickRemaining = mPreDeclickTotal;
            mPendingPreDeclick = false;
        }
        if (mPreDeclickRemaining > 0) {
            const double w = static_cast<double>(mPreDeclickRemaining - 1) /
                    static_cast<double>(mPreDeclickTotal);
            outL = static_cast<float>(static_cast<double>(outL) + mPreDeclickL * w);
            outR = static_cast<float>(static_cast<double>(outR) + mPreDeclickR * w);
            --mPreDeclickRemaining;
        }
        mLastPreLimL = static_cast<double>(outL);
        mLastPreLimR = static_cast<double>(outR);

        if (runLimiter) {
            const float dryL = outL;
            const float dryR = outR;
            outL = mLimiterLeft.process(outL, mGuardLaFrames, mCurLeftBassCeil, alignBass,
                                        mCurLeftPeakCeil, 0.0, 0.0, alignPeak,
                                        mBassRelCoef, mGuardRelCoef);
            outR = mLimiterRight.process(outR, mGuardLaFrames, mCurBassCeil, alignBass,
                                         mCurPeakCeil, mCurRmsCeil, rmsCeilSq, alignPeak,
                                         mBassRelCoef, mGuardRelCoef);
            if (mLimiterDrainRemaining > 0 && mLimiterDrainRemaining <= mFadeTotal) {
                const double beta =
                        static_cast<double>(mFadeTotal - mLimiterDrainRemaining + 1) /
                        static_cast<double>(mFadeTotal);
                outL = static_cast<float>(outL + beta * (dryL - outL));
                outR = static_cast<float>(outR + beta * (dryR - outR));
            }
        }
        framePtr[0] = outL;
        framePtr[1] = outR;
        maxOutAbs = std::fmax(maxOutAbs,
                              std::fmax(std::fabs(static_cast<double>(outL)),
                                        std::fabs(static_cast<double>(outR))));

        if (isFading) {
            --mFadeRemaining;
            if (mFadeRemaining == 0 && mLimiterDrainRemaining == 0 &&
                    mPreDeclickRemaining == 0 &&
                    mCurLeft.bypass && mCurRight.bypass && !runLimiter) {
                mCurBypassAll = true;
                break;
            }
        }
        if (mLimiterDrainRemaining > 0) {
            --mLimiterDrainRemaining;
            if (mLimiterDrainRemaining == 0) {
                mLimiterLeft.reset(true);
                mLimiterRight.reset(true);
                mCurLeftBassCeil = 0.0;
                mCurLeftPeakCeil = 0.0;
                mCurBassCeil = 0.0;
                mCurPeakCeil = 0.0;
                mCurRmsCeil = 0.0;
                mGuardLaFrames = 0;
                alignBass = false;
                alignPeak = false;
                runLimiter = false;
                if (mCurLeft.bypass && mCurRight.bypass &&
                        mFadeRemaining == 0 && mPreDeclickRemaining == 0) {
                    mCurBypassAll = true;
                    break;
                }
            }
        }
    }
    outMaxIn = maxInAbs;
    outMaxOut = maxOutAbs;
}

void SpeakerShaper::process(float* __restrict__ buffer, size_t frames,
                            uint32_t channelCount, uint32_t sampleRate) {
    if (buffer == nullptr || frames == 0 || channelCount < 2 || sampleRate == 0) [[unlikely]] {
        return;
    }

    const uint32_t seq = mCtrlSeq.load(std::memory_order_acquire);
    if (!mResetRequested.load(std::memory_order_relaxed) &&
            seq == mLastAppliedSeq && mCurBypassAll && mFadeRemaining == 0 &&
            mLimiterDrainRemaining == 0 && mPreDeclickRemaining == 0 && !mPendingPreDeclick) {
        return;
    }

    if (mResetRequested.load(std::memory_order_relaxed) &&
            mResetRequested.exchange(false, std::memory_order_acquire)) [[unlikely]] {
        applyReset();
    }

    if (!mInitialized || seq != mLastAppliedSeq || sampleRate != mLastSampleRate) [[unlikely]] {
        uint32_t snapSeq = 0;
        ControlSnapshot snap;
        if (tryReadControl(snapSeq, snap)) {
            reconfigure(snap, sampleRate);
            mLastAppliedSeq = snapSeq;
        } else if (mLastSampleRate == 0) {
            // Never configured yet and writer is mid-update; wait for next buffer.
            return;
        }
    }

    const bool isTransitioning = (mFadeRemaining > 0) || (mLimiterDrainRemaining > 0) ||
            (mPreDeclickRemaining > 0) || mPendingPreDeclick;
    if (!isTransitioning && mCurBypassAll) [[unlikely]] {
        mHasActiveTail = false;
        mSilentInputFrames = 0;
        return;
    }

    const bool alignBass = (mCurLeftBassCeil > 0.0 || mCurBassCeil > 0.0) && (mGuardLaFrames > 0);
    const bool alignPeak = (mCurLeftPeakCeil > 0.0 || mCurPeakCeil > 0.0 || mCurRmsCeil > 0.0) &&
            (mGuardLaFrames > 0);
    const bool runLimiter = alignBass || alignPeak;
    const double rmsCeilSq = mCurRmsCeil * mCurRmsCeil;
    double maxInAbs = 0.0;
    double maxOutAbs = 0.0;
    const size_t stride = channelCount;

    if (!isTransitioning) [[likely]] {
        // Steady-state hot path:
        // 1) Filter L and R together in one interleaved pass using pre-allocated member
        //    mStereoWork (avoids AOSP stack memset@PLT and realignment) with 4-way float
        //    fmaxnm input peak detection and single-FMA y1 biquad recurrence.
        const double inputScale = mCurUsedNorm ? mCurInvSlider : 1.0;
        const bool runLeftFilter = !mCurLeft.bypass;
        const bool runRightFilter = !mCurRight.bypass;
        if (runLeftFilter && runRightFilter) [[likely]] {
            double (*__restrict__ const work)[2] = mStereoWork;
            const double scaleL = inputScale * mCurLeft.preGain;
            const double scaleR = inputScale * mCurRight.preGain;
            const size_t nL = mCurLeft.numStages;
            const size_t nR = mCurRight.numStages;
            const size_t nShared = std::min(nL, nR);
            double lastL = mLastPreLimL;
            double lastR = mLastPreLimR;
            float maxF0 = 0.0f, maxF1 = 0.0f, maxF2 = 0.0f, maxF3 = 0.0f;

            size_t offset = 0;
            while (offset < frames) {
                const size_t n = std::min(kWorkChunk, frames - offset);
                float* __restrict__ p = buffer + offset * stride;
                if (stride == 2) [[likely]] {
                    size_t i = 0;
                    for (; i + 2 <= n; i += 2) {
                        const float f0 = p[i * 2 + 0];
                        const float f1 = p[i * 2 + 1];
                        const float f2 = p[i * 2 + 2];
                        const float f3 = p[i * 2 + 3];
                        maxF0 = fastMax(maxF0, std::fabs(f0));
                        maxF1 = fastMax(maxF1, std::fabs(f1));
                        maxF2 = fastMax(maxF2, std::fabs(f2));
                        maxF3 = fastMax(maxF3, std::fabs(f3));
                        work[i + 0][0] = static_cast<double>(f0) * scaleL;
                        work[i + 0][1] = static_cast<double>(f1) * scaleR;
                        work[i + 1][0] = static_cast<double>(f2) * scaleL;
                        work[i + 1][1] = static_cast<double>(f3) * scaleR;
                    }
                    for (; i < n; ++i) {
                        const float f0 = p[i * 2 + 0];
                        const float f1 = p[i * 2 + 1];
                        maxF0 = fastMax(maxF0, std::fabs(f0));
                        maxF1 = fastMax(maxF1, std::fabs(f1));
                        work[i][0] = static_cast<double>(f0) * scaleL;
                        work[i][1] = static_cast<double>(f1) * scaleR;
                    }
                } else {
                    for (size_t i = 0; i < n; ++i, p += stride) {
                        const float f0 = p[0];
                        const float f1 = p[1];
                        maxF0 = fastMax(maxF0, std::fabs(f0));
                        maxF1 = fastMax(maxF1, std::fabs(f1));
                        work[i][0] = static_cast<double>(f0) * scaleL;
                        work[i][1] = static_cast<double>(f1) * scaleR;
                    }
                }

                // Pre-negated a1/a2 + FMA break the y1 recurrence down to 1 single fmadd
                // on the critical path (feedforward + na2*y2 executes in parallel with y1).
                for (size_t s = 0; s < nShared; ++s) {
                    BiquadStage& sL = mCurLeft.stages[s];
                    BiquadStage& sR = mCurRight.stages[s];
                    const double b0L = sL.b0, b1L = sL.b1, b2L = sL.b2;
                    const double na1L = -sL.a1, na2L = -sL.a2;
                    const double b0R = sR.b0, b1R = sR.b1, b2R = sR.b2;
                    const double na1R = -sR.a1, na2R = -sR.a2;
                    double x1L = sL.x1, x2L = sL.x2, y1L = sL.y1, y2L = sL.y2;
                    double x1R = sR.x1, x2R = sR.x2, y1R = sR.y1, y2R = sR.y2;
                    for (size_t i = 0; i < n; ++i) {
                        const double inL = work[i][0];
                        const double inR = work[i][1];
                        const double ffL = mulAdd(b0L, inL,
                                mulAdd(b1L, x1L, mulAdd(b2L, x2L, na2L * y2L)));
                        const double ffR = mulAdd(b0R, inR,
                                mulAdd(b1R, x1R, mulAdd(b2R, x2R, na2R * y2R)));
                        const double outL = mulAdd(na1L, y1L, ffL);
                        const double outR = mulAdd(na1R, y1R, ffR);
                        x2L = x1L; x1L = inL; y2L = y1L; y1L = outL;
                        x2R = x1R; x1R = inR; y2R = y1R; y1R = outR;
                        work[i][0] = outL;
                        work[i][1] = outR;
                    }
                    sL.x1 = x1L; sL.x2 = x2L; sL.y1 = y1L; sL.y2 = y2L;
                    sR.x1 = x1R; sR.x2 = x2R; sR.y1 = y1R; sR.y2 = y2R;
                }

                for (size_t s = nShared; s < nL; ++s) {
                    BiquadStage& st = mCurLeft.stages[s];
                    const double b0 = st.b0, b1 = st.b1, b2 = st.b2;
                    const double na1 = -st.a1, na2 = -st.a2;
                    double x1 = st.x1, x2 = st.x2, y1 = st.y1, y2 = st.y2;
                    for (size_t i = 0; i < n; ++i) {
                        const double in = work[i][0];
                        const double ff = mulAdd(b0, in, mulAdd(b1, x1, mulAdd(b2, x2, na2 * y2)));
                        const double out = mulAdd(na1, y1, ff);
                        x2 = x1; x1 = in; y2 = y1; y1 = out;
                        work[i][0] = out;
                    }
                    st.x1 = x1; st.x2 = x2; st.y1 = y1; st.y2 = y2;
                }
                for (size_t s = nShared; s < nR; ++s) {
                    BiquadStage& st = mCurRight.stages[s];
                    const double b0 = st.b0, b1 = st.b1, b2 = st.b2;
                    const double na1 = -st.a1, na2 = -st.a2;
                    double x1 = st.x1, x2 = st.x2, y1 = st.y1, y2 = st.y2;
                    for (size_t i = 0; i < n; ++i) {
                        const double in = work[i][1];
                        const double ff = mulAdd(b0, in, mulAdd(b1, x1, mulAdd(b2, x2, na2 * y2)));
                        const double out = mulAdd(na1, y1, ff);
                        x2 = x1; x1 = in; y2 = y1; y1 = out;
                        work[i][1] = out;
                    }
                    st.x1 = x1; st.x2 = x2; st.y1 = y1; st.y2 = y2;
                }

                p = buffer + offset * stride;
                if (stride == 2) [[likely]] {
                    for (size_t i = 0; i < n; ++i) {
                        p[i * 2 + 0] = static_cast<float>(work[i][0]);
                        p[i * 2 + 1] = static_cast<float>(work[i][1]);
                    }
                } else {
                    for (size_t i = 0; i < n; ++i, p += stride) {
                        p[0] = static_cast<float>(work[i][0]);
                        p[1] = static_cast<float>(work[i][1]);
                    }
                }
                lastL = static_cast<double>(static_cast<float>(work[n - 1][0]));
                lastR = static_cast<double>(static_cast<float>(work[n - 1][1]));
                offset += n;
            }
            maxInAbs = static_cast<double>(fastMax(fastMax(maxF0, maxF1),
                                                   fastMax(maxF2, maxF3)));
            mLastPreLimL = lastL;
            mLastPreLimR = lastR;
        } else {
            double lastL = mLastPreLimL;
            double lastR = mLastPreLimR;
            float* __restrict__ p = buffer;
            for (size_t i = 0; i < frames; ++i, p += stride) {
                const double rawL = static_cast<double>(p[0]);
                const double rawR = static_cast<double>(p[1]);
                maxInAbs = fastMax(maxInAbs, fastMax(std::fabs(rawL), std::fabs(rawR)));
                float outL = p[0];
                float outR = p[1];
                if (runLeftFilter) {
                    outL = static_cast<float>(mCurLeft.process(rawL * inputScale));
                    p[0] = outL;
                }
                if (runRightFilter) {
                    outR = static_cast<float>(mCurRight.process(rawR * inputScale));
                    p[1] = outR;
                }
                lastL = static_cast<double>(outL);
                lastR = static_cast<double>(outR);
            }
            mLastPreLimL = lastL;
            mLastPreLimR = lastR;
        }

        // 2) Run each channel's limiter sequentially so only one ~7-11 KB working set
        //    is hot in L1D at a time with full SROA register promotion.
        if (runLimiter) {
            const size_t laFrames = mGuardLaFrames;
            const double bassRel = mBassRelCoef;
            const double guardRel = mGuardRelCoef;
            mLimiterLeft.processBlock(buffer + 0, frames, stride, laFrames,
                                      mCurLeftBassCeil, alignBass, mCurLeftPeakCeil,
                                      0.0, 0.0, alignPeak, bassRel, guardRel);
            mLimiterRight.processBlock(buffer + 1, frames, stride, laFrames,
                                       mCurBassCeil, alignBass, mCurPeakCeil,
                                       mCurRmsCeil, rmsCeilSq, alignPeak, bassRel, guardRel);
        }

        if (maxInAbs <= 1e-7 && mHasActiveTail) [[unlikely]] {
            float m0 = 0.0f, m1 = 0.0f;
            float* __restrict__ p = buffer;
            for (size_t i = 0; i < frames; ++i, p += stride) {
                m0 = fastMax(m0, std::fabs(p[0]));
                m1 = fastMax(m1, std::fabs(p[1]));
            }
            maxOutAbs = static_cast<double>(fastMax(m0, m1));
        }
    } else [[unlikely]] {
        processTransition(buffer, frames, stride, sampleRate,
                          alignBass, alignPeak, runLimiter, rmsCeilSq,
                          maxInAbs, maxOutAbs);
    }

    if (mCurBypassAll) {
        mHasActiveTail = false;
        mSilentInputFrames = 0;
    } else if (maxInAbs > 1e-7) {
        mSilentInputFrames = 0;
        mHasActiveTail = true;
    } else if (mHasActiveTail) {
        mSilentInputFrames += frames;
        const size_t minDrainFrames =
                2 * mGuardLaFrames + std::max<size_t>(1, sampleRate / 50);
        const size_t maxDrainFrames = std::max<size_t>(minDrainFrames, sampleRate / 4);
        mHasActiveTail = (mSilentInputFrames < minDrainFrames) ||
                (maxOutAbs > 1e-6 && mSilentInputFrames < maxDrainFrames);
    }
}

} // namespace android
