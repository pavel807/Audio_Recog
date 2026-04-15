#pragma once

#include <vector>
#include <string>
#include <complex>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace acoustic_rec {

// ============================================================================
// Mathematical Constants and Utilities
// ============================================================================

constexpr double PI = 3.14159265358979323846;
constexpr double MEL_LOW_FREQ = 0.0;
constexpr double MEL_HIGH_FREQ = 7000.0;
constexpr int NUM_MEL_FILTERS = 13;
constexpr int NUM_MFCC_COEFFS = 12;

// ============================================================================
// Window Functions
// ============================================================================

class WindowFunction {
public:
    static std::vector<double> hamming(int size) {
        std::vector<double> window(size);
        for (int i = 0; i < size; ++i) {
            // Formula: w(n) = 0.54 - 0.46 * cos(2πn/(N-1))
            window[i] = 0.54 - 0.46 * std::cos(2.0 * PI * i / (size - 1));
        }
        return window;
    }

    static std::vector<double> hann(int size) {
        std::vector<double> window(size);
        for (int i = 0; i < size; ++i) {
            window[i] = 0.5 * (1.0 - std::cos(2.0 * PI * i / (size - 1)));
        }
        return window;
    }

    static void apply(std::vector<double>& signal, const std::vector<double>& window) {
        if (signal.size() != window.size()) {
            throw std::invalid_argument("Signal and window sizes must match");
        }
        for (size_t i = 0; i < signal.size(); ++i) {
            signal[i] *= window[i];
        }
    }
};

// ============================================================================
// FFT Implementation (Cooley-Tukey Radix-2)
// ============================================================================

class FFT {
public:
    static void fft(std::vector<std::complex<double>>& data) {
        int n = static_cast<int>(data.size());
        if (n == 0 || (n & (n - 1)) != 0) {
            throw std::invalid_argument("FFT size must be a power of 2");
        }

        // Bit-reversal permutation
        int j = 0;
        for (int i = 0; i < n; ++i) {
            if (i < j) {
                std::swap(data[i], data[j]);
            }
            int k = n >> 1;
            while (k <= j) {
                j -= k;
                k >>= 1;
            }
            j += k;
        }

        // Cooley-Tukey algorithm
        for (int len = 2; len <= n; len <<= 1) {
            double angle = -2.0 * PI / len;
            std::complex<double> wlen(std::cos(angle), std::sin(angle));
            
            for (int i = 0; i < n; i += len) {
                std::complex<double> w(1.0, 0.0);
                for (int k = 0; k < len / 2; ++k) {
                    std::complex<double> u = data[i + k];
                    std::complex<double> t = w * data[i + k + len / 2];
                    data[i + k] = u + t;
                    data[i + k + len / 2] = u - t;
                    w *= wlen;
                }
            }
        }
    }

    static std::vector<double> magnitude(const std::vector<std::complex<double>>& spectrum) {
        std::vector<double> mag(spectrum.size());
        for (size_t i = 0; i < spectrum.size(); ++i) {
            mag[i] = std::abs(spectrum[i]);
        }
        return mag;
    }
};

// ============================================================================
// STFT (Short-Time Fourier Transform)
// ============================================================================

class STFT {
private:
    int frameSize_;
    int hopSize_;
    int fftSize_;
    std::vector<double> window_;

public:
    STFT(int frameSize = 512, int hopSize = 256)
        : frameSize_(frameSize), hopSize_(hopSize) {
        // FFT size must be power of 2 >= frameSize
        fftSize_ = 1;
        while (fftSize_ < frameSize_) {
            fftSize_ <<= 1;
        }
        window_ = WindowFunction::hamming(frameSize_);
    }

    // Process one frame and return magnitude spectrum (only positive frequencies)
    std::vector<double> processFrame(const std::vector<double>& frame) {
        if (static_cast<int>(frame.size()) != frameSize_) {
            throw std::invalid_argument("Frame size mismatch");
        }

        // Apply window
        std::vector<double> windowedFrame = frame;
        WindowFunction::apply(windowedFrame, window_);

        // Zero-pad to FFT size
        std::vector<std::complex<double>> fftData(fftSize_, std::complex<double>(0.0, 0.0));
        for (int i = 0; i < frameSize_; ++i) {
            fftData[i] = std::complex<double>(windowedFrame[i], 0.0);
        }

        // Perform FFT
        FFT::fft(fftData);

        // Get magnitude spectrum (only positive frequencies: 0 to N/2)
        std::vector<double> magnitude(fftSize_ / 2 + 1);
        for (int i = 0; i <= fftSize_ / 2; ++i) {
            magnitude[i] = std::abs(fftData[i]);
        }

        return magnitude;
    }

    int getFrameSize() const { return frameSize_; }
    int getHopSize() const { return hopSize_; }
    int getFFTSize() const { return fftSize_; }
    int getSpectrumSize() const { return fftSize_ / 2 + 1; }
};

// ============================================================================
// Mel Filterbank
// ============================================================================

class MelFilterbank {
private:
    std::vector<std::vector<double>> filters_;
    double sampleRate_;
    int spectrumSize_;

    double freqToMel(double freq) const {
        // Formula: mel(f) = 2595 * log10(1 + f/700)
        return 2595.0 * std::log10(1.0 + freq / 700.0);
    }

    double melToFreq(double mel) const {
        // Formula: f(mel) = 700 * (10^(mel/2595) - 1)
        return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
    }

public:
    MelFilterbank(int spectrumSize, double sampleRate, 
                  int numFilters = NUM_MEL_FILTERS,
                  double lowFreq = MEL_LOW_FREQ, 
                  double highFreq = MEL_HIGH_FREQ)
        : sampleRate_(sampleRate), spectrumSize_(spectrumSize) {
        
        createFilters(numFilters, lowFreq, highFreq);
    }

    void createFilters(int numFilters, double lowFreq, double highFreq) {
        filters_.clear();
        
        double melLow = freqToMel(lowFreq);
        double melHigh = freqToMel(highFreq);
        
        // Create equally spaced points on Mel scale
        std::vector<double> melPoints(numFilters + 2);
        double melStep = (melHigh - melLow) / (numFilters + 1);
        
        for (int i = 0; i < numFilters + 2; ++i) {
            melPoints[i] = melLow + i * melStep;
        }
        
        // Convert back to frequency
        std::vector<double> freqPoints(numFilters + 2);
        for (int i = 0; i < numFilters + 2; ++i) {
            freqPoints[i] = melToFreq(melPoints[i]);
        }
        
        // Convert to FFT bin indices
        int nyquistBin = spectrumSize_ - 1;
        std::vector<int> binPoints(numFilters + 2);
        for (int i = 0; i < numFilters + 2; ++i) {
            binPoints[i] = static_cast<int>(std::round(
                freqPoints[i] / sampleRate_ * 2.0 * nyquistBin));
            binPoints[i] = std::max(0, std::min(binPoints[i], nyquistBin));
        }
        
        // Create triangular filters
        filters_.resize(numFilters);
        for (int i = 0; i < numFilters; ++i) {
            filters_[i].resize(spectrumSize_, 0.0);
            
            int left = binPoints[i];
            int center = binPoints[i + 1];
            int right = binPoints[i + 2];
            
            // Rising edge
            for (int j = left; j < center; ++j) {
                if (center != left) {
                    filters_[i][j] = static_cast<double>(j - left) / (center - left);
                }
            }
            
            // Falling edge
            for (int j = center; j <= right && j < spectrumSize_; ++j) {
                if (right != center) {
                    filters_[i][j] = static_cast<double>(right - j) / (right - center);
                }
            }
        }
    }

    std::vector<double> apply(const std::vector<double>& spectrum) const {
        if (static_cast<int>(spectrum.size()) != spectrumSize_) {
            throw std::invalid_argument("Spectrum size mismatch");
        }

        std::vector<double> melSpectrum(filters_.size(), 0.0);
        
        for (size_t i = 0; i < filters_.size(); ++i) {
            double sum = 0.0;
            for (size_t j = 0; j < spectrum.size(); ++j) {
                sum += spectrum[j] * filters_[i][j];
            }
            melSpectrum[i] = sum;
        }
        
        return melSpectrum;
    }

    int getNumFilters() const { return static_cast<int>(filters_.size()); }
};

// ============================================================================
// MFCC (Mel-Frequency Cepstral Coefficients)
// ============================================================================

class MFCC {
private:
    MelFilterbank filterbank_;
    int numCoeffs_;

public:
    MFCC(int spectrumSize, double sampleRate, 
         int numFilters = NUM_MEL_FILTERS,
         int numCoeffs = NUM_MFCC_COEFFS)
        : filterbank_(spectrumSize, sampleRate, numFilters),
          numCoeffs_(numCoeffs) {}

    std::vector<double> compute(const std::vector<double>& spectrum) {
        // Step 1: Apply Mel filterbank
        std::vector<double> melSpectrum = filterbank_.apply(spectrum);
        
        // Step 2: Logarithm (with small epsilon to avoid log(0))
        constexpr double epsilon = 1e-10;
        for (double& val : melSpectrum) {
            val = std::log(val + epsilon);
        }
        
        // Step 3: DCT-II (Discrete Cosine Transform Type II)
        // Formula: c[n] = sum_{m=0}^{M-1} log_mel[m] * cos(pi*n*(m+0.5)/M)
        int M = static_cast<int>(melSpectrum.size());
        std::vector<double> cepstral(numCoeffs_, 0.0);
        
        for (int n = 0; n < numCoeffs_; ++n) {
            double sum = 0.0;
            for (int m = 0; m < M; ++m) {
                sum += melSpectrum[m] * std::cos(PI * n * (m + 0.5) / M);
            }
            // Normalization factor
            cepstral[n] = sum * std::sqrt(2.0 / M);
        }
        
        return cepstral;
    }

    int getNumCoeffs() const { return numCoeffs_; }
};

// ============================================================================
// DTW (Dynamic Time Warping) - Memory Optimized
// ============================================================================

class DTW {
public:
    // Euclidean distance between two feature vectors
    static double euclideanDistance(const std::vector<double>& a, 
                                    const std::vector<double>& b) {
        if (a.size() != b.size()) {
            throw std::invalid_argument("Feature vector sizes must match");
        }
        
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    /**
     * Memory-optimized DTW using only 2 rows instead of full matrix
     * Time Complexity: O(n*m)
     * Space Complexity: O(min(n,m))
     * 
     * @param sequence1 First sequence (e.g., template)
     * @param sequence2 Second sequence (e.g., input)
     * @param sakoeChibaBand Width of Sakoe-Chiba band for constraint (0 = no constraint)
     * @return DTW distance
     */
    static double compute(const std::vector<std::vector<double>>& sequence1,
                         const std::vector<std::vector<double>>& sequence2,
                         int sakoeChibaBand = 0) {
        
        int n = static_cast<int>(sequence1.size());
        int m = static_cast<int>(sequence2.size());
        
        if (n == 0 || m == 0) {
            return std::numeric_limits<double>::infinity();
        }

        // Ensure we use the smaller dimension for space optimization
        if (n > m) {
            return compute(sequence2, sequence1, sakoeChibaBand);
        }

        // Use only 2 rows: previous and current
        std::vector<double> prev(m + 1, std::numeric_limits<double>::infinity());
        std::vector<double> curr(m + 1, std::numeric_limits<double>::infinity());
        
        // Initialize
        prev[0] = 0.0;

        // Fill DP table row by row
        for (int i = 1; i <= n; ++i) {
            curr[0] = std::numeric_limits<double>::infinity();
            
            // Determine valid range with Sakoe-Chiba band constraint
            int jStart = 1;
            int jEnd = m;
            
            if (sakoeChibaBand > 0) {
                jStart = std::max(1, i - sakoeChibaBand);
                jEnd = std::min(m, i + sakoeChibaBand);
            }
            
            for (int j = 1; j <= m; ++j) {
                // Skip if outside Sakoe-Chiba band
                if (j < jStart || j > jEnd) {
                    curr[j] = std::numeric_limits<double>::infinity();
                    continue;
                }

                // Calculate local distance
                double dist = euclideanDistance(sequence1[i - 1], sequence2[j - 1]);
                
                // DTW recurrence relation:
                // D(i,j) = dist(i,j) + min(D(i-1,j), D(i,j-1), D(i-1,j-1))
                double minPrev = std::min({prev[j],      // insertion
                                          curr[j - 1],   // deletion
                                          prev[j - 1]}); // match
                
                curr[j] = dist + minPrev;
            }
            
            // Swap rows
            std::swap(prev, curr);
        }

        return prev[m];
    }

    /**
     * Compute DTW with full matrix (for debugging/visualization)
     * Returns both distance and the full cost matrix
     */
    static std::pair<double, std::vector<std::vector<double>>> computeWithMatrix(
            const std::vector<std::vector<double>>& sequence1,
            const std::vector<std::vector<double>>& sequence2) {
        
        int n = static_cast<int>(sequence1.size());
        int m = static_cast<int>(sequence2.size());
        
        std::vector<std::vector<double>> dp(n + 1, std::vector<double>(m + 1, 
            std::numeric_limits<double>::infinity()));
        
        dp[0][0] = 0.0;
        
        for (int i = 1; i <= n; ++i) {
            for (int j = 1; j <= m; ++j) {
                double dist = euclideanDistance(sequence1[i - 1], sequence2[j - 1]);
                dp[i][j] = dist + std::min({dp[i-1][j], dp[i][j-1], dp[i-1][j-1]});
            }
        }
        
        return {dp[n][m], dp};
    }
};

// ============================================================================
// Segmentation: Energy and Zero-Crossing Rate
// ============================================================================

class SegmentDetector {
private:
    double energyThreshold_;
    double zcrThreshold_;
    int minFrameCount_;
    int silenceFrameCount_;
    
    std::vector<double> recentEnergy_;
    std::vector<double> recentZCR_;

public:
    SegmentDetector(double energyThreshold = 0.01, 
                   double zcrThreshold = 0.1,
                   int minFrameCount = 10,
                   int silenceFrameCount = 15)
        : energyThreshold_(energyThreshold),
          zcrThreshold_(zcrThreshold),
          minFrameCount_(minFrameCount),
          silenceFrameCount_(silenceFrameCount) {}

    // Calculate frame energy
    static double calculateEnergy(const std::vector<double>& frame) {
        double energy = 0.0;
        for (double sample : frame) {
            energy += sample * sample;
        }
        return energy / frame.size();
    }

    // Calculate Zero-Crossing Rate
    static double calculateZCR(const std::vector<double>& frame) {
        if (frame.empty()) return 0.0;
        
        int zeroCrossings = 0;
        for (size_t i = 1; i < frame.size(); ++i) {
            if ((frame[i] >= 0 && frame[i-1] < 0) || 
                (frame[i] < 0 && frame[i-1] >= 0)) {
                zeroCrossings++;
            }
        }
        return static_cast<double>(zeroCrossings) / frame.size();
    }

    enum class State {
        SILENCE,
        ACTIVE,
        CONFIRMED_START,
        CONFIRMED_END
    };

    struct SegmentResult {
        bool isSegmentComplete = false;
        int startIndex = -1;
        int endIndex = -1;
    };

    SegmentResult processFrame(const std::vector<double>& frame, int frameIndex) {
        SegmentResult result;
        
        double energy = calculateEnergy(frame);
        double zcr = calculateZCR(frame);
        
        // Simple state machine for segmentation
        static State state = State::SILENCE;
        static int activeStartIndex = -1;
        static int silenceCounter = 0;
        
        bool isActive = (energy > energyThreshold_) && (zcr < zcrThreshold_);
        
        switch (state) {
            case State::SILENCE:
                if (isActive) {
                    activeStartIndex = frameIndex;
                    state = State::ACTIVE;
                    silenceCounter = 0;
                }
                break;
                
            case State::ACTIVE:
                if (!isActive) {
                    silenceCounter++;
                    if (silenceCounter >= silenceFrameCount_) {
                        // Confirm end of segment
                        result.isSegmentComplete = true;
                        result.startIndex = activeStartIndex;
                        result.endIndex = frameIndex - silenceFrameCount_;
                        
                        // Check minimum length
                        if (result.endIndex - result.startIndex < minFrameCount_) {
                            result.isSegmentComplete = false;
                        }
                        
                        state = State::SILENCE;
                        activeStartIndex = -1;
                        silenceCounter = 0;
                    }
                } else {
                    silenceCounter = 0;
                }
                break;
                
            default:
                break;
        }
        
        return result;
    }

    void reset() {
        // Reset static state variables by calling with dummy data
        processFrame(std::vector<double>(256, 0.0), 0);
    }
};

} // namespace acoustic_rec
