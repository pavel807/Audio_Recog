#pragma once

#include "acoustic_core.hpp"
#include <vector>
#include <string>
#include <queue>
#include <mutex>
#include <thread>
#include <atomic>
#include <functional>
#include <map>
#include <limits>

namespace acoustic_rec {

// ============================================================================
// Letter Template Structure
// ============================================================================

struct LetterTemplate {
    char letter;
    std::string name;
    std::vector<std::vector<double>> mfccSequence;  // Sequence of MFCC vectors
    
    LetterTemplate() = default;
    
    LetterTemplate(char l, const std::string& n, 
                   std::vector<std::vector<double>> features)
        : letter(l), name(n), mfccSequence(std::move(features)) {}
    
    int getNumFrames() const {
        return static_cast<int>(mfccSequence.size());
    }
};

// ============================================================================
// Recognition Result
// ============================================================================

struct RecognitionResult {
    char recognizedLetter;
    std::string letterName;
    double confidence;      // Lower DTW distance = higher confidence
    double dtwDistance;
    bool isValid;
    
    RecognitionResult()
        : recognizedLetter('\0'), confidence(0.0), 
          dtwDistance(std::numeric_limits<double>::infinity()),
          isValid(false) {}
};

// ============================================================================
// Thread-Safe Audio Buffer
// ============================================================================

template<typename T>
class ThreadSafeBuffer {
private:
    std::queue<T> buffer_;
    mutable std::mutex mutex_;
    size_t maxSize_;

public:
    explicit ThreadSafeBuffer(size_t maxSize = 1000) : maxSize_(maxSize) {}

    void push(const T& item) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (buffer_.size() >= maxSize_) {
            buffer_.pop();  // Remove oldest if buffer is full
        }
        buffer_.push(item);
    }

    bool pop(T& item) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (buffer_.empty()) {
            return false;
        }
        item = buffer_.front();
        buffer_.pop();
        return true;
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return buffer_.empty();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return buffer_.size();
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!buffer_.empty()) {
            buffer_.pop();
        }
    }
};

// ============================================================================
// Audio Analyzer - Main Processing Class
// ============================================================================

class AudioAnalyzer {
private:
    // Configuration
    double sampleRate_;
    int frameSize_;
    int hopSize_;
    int sakoeChibaBand_;
    
    // DSP Components
    STFT stft_;
    MFCC mfcc_;
    SegmentDetector segmentDetector_;
    
    // Templates database
    std::vector<LetterTemplate> templates_;
    std::map<char, size_t> letterToTemplateIndex_;
    
    // Processing state
    std::vector<std::vector<double>> currentSegment_;
    std::atomic<bool> isProcessing_;
    std::atomic<bool> shouldStop_;
    
    // Thread-safe buffers
    ThreadSafeBuffer<std::vector<double>> rawAudioBuffer_;
    ThreadSafeBuffer<std::vector<double>> mfccBuffer_;
    
    // Callbacks
    std::function<void(const RecognitionResult&)> onRecognition_;
    
    // Frame counter for segmentation
    int frameCounter_;

public:
    AudioAnalyzer(double sampleRate = 16000.0,
                 int frameSize = 512,
                 int hopSize = 256,
                 int sakoeChibaBand = 30)
        : sampleRate_(sampleRate),
          frameSize_(frameSize),
          hopSize_(hopSize),
          sakoeChibaBand_(sakoeChibaBand),
          stft_(frameSize, hopSize),
          mfcc_(stft_.getSpectrumSize(), sampleRate),
          segmentDetector_(),
          isProcessing_(false),
          shouldStop_(false),
          frameCounter_(0) {
        
        // Adjust thresholds based on sample rate
        // Energy threshold scaled for normalized audio [-1, 1]
        segmentDetector_ = SegmentDetector(0.001, 0.3, 5, 10);
    }

    ~AudioAnalyzer() {
        stopProcessing();
    }

    // =========================================================================
    // Template Management
    // =========================================================================

    void addTemplate(const LetterTemplate& template_) {
        size_t index = templates_.size();
        templates_.push_back(template_);
        letterToTemplateIndex_[template_.letter] = index;
    }

    void addTemplate(char letter, const std::string& name, 
                    const std::vector<std::vector<double>>& mfccSequence) {
        LetterTemplate tmpl(letter, name, mfccSequence);
        addTemplate(tmpl);
    }

    bool hasTemplate(char letter) const {
        return letterToTemplateIndex_.find(letter) != letterToTemplateIndex_.end();
    }

    size_t getTemplateCount() const {
        return templates_.size();
    }

    void clearTemplates() {
        templates_.clear();
        letterToTemplateIndex_.clear();
    }

    // =========================================================================
    // Audio Processing Pipeline
    // =========================================================================

    /**
     * Process a single audio frame (raw samples)
     * This should be called from the audio capture callback
     */
    void processAudioFrame(const std::vector<double>& audioFrame) {
        if (static_cast<int>(audioFrame.size()) != frameSize_) {
            return;  // Ignore frames with wrong size
        }

        // Step 1: Compute STFT -> Magnitude Spectrum
        std::vector<double> spectrum = stft_.processFrame(audioFrame);

        // Step 2: Compute MFCC
        std::vector<double> mfccFeatures = mfcc_.compute(spectrum);

        // Step 3: Segmentation detection
        SegmentDetector::SegmentResult segResult = 
            segmentDetector_.processFrame(audioFrame, frameCounter_++);

        if (segResult.isSegmentComplete) {
            // A complete gesture segment was detected
            recognizeSegment();
        } else {
            // Add current frame to active segment if we're in active state
            // Note: In a real implementation, you'd track state more carefully
            if (!isProcessing_) {
                currentSegment_.push_back(mfccFeatures);
            }
        }
    }

    /**
     * Push raw audio data to buffer for asynchronous processing
     */
    void pushRawAudio(const std::vector<double>& audioFrame) {
        rawAudioBuffer_.push(audioFrame);
    }

    /**
     * Start background processing thread
     */
    void startProcessing() {
        if (isProcessing_) return;
        
        isProcessing_ = true;
        shouldStop_ = false;
        
        std::thread([this]() {
            processingLoop();
        }).detach();
    }

    /**
     * Stop background processing
     */
    void stopProcessing() {
        shouldStop_ = true;
        isProcessing_ = false;
    }

    // =========================================================================
    // Recognition
    // =========================================================================

    /**
     * Recognize the current segment using DTW
     */
    RecognitionResult recognizeSegment() {
        RecognitionResult result;
        
        if (currentSegment_.empty() || templates_.empty()) {
            return result;
        }

        double minDistance = std::numeric_limits<double>::infinity();
        char bestLetter = '\0';
        std::string bestName;

        // Compare against all templates
        for (const auto& tmpl : templates_) {
            if (tmpl.getNumFrames() == 0) continue;

            // Compute DTW distance with Sakoe-Chiba band constraint
            double distance = DTW::compute(tmpl.mfccSequence, currentSegment_, 
                                          sakoeChibaBand_);

            if (distance < minDistance) {
                minDistance = distance;
                bestLetter = tmpl.letter;
                bestName = tmpl.name;
            }
        }

        if (bestLetter != '\0') {
            result.recognizedLetter = bestLetter;
            result.letterName = bestName;
            result.dtwDistance = minDistance;
            result.isValid = true;
            
            // Calculate confidence (inverse of distance, normalized)
            // This is a simple heuristic - can be improved with training
            result.confidence = 1.0 / (1.0 + minDistance);
        }

        // Invoke callback if set
        if (onRecognition_ && result.isValid) {
            onRecognition_(result);
        }

        // Clear current segment
        currentSegment_.clear();

        return result;
    }

    /**
     * Set recognition callback
     */
    void setRecognitionCallback(std::function<void(const RecognitionResult&)> callback) {
        onRecognition_ = std::move(callback);
    }

    // =========================================================================
    // Getters
    // =========================================================================

    double getSampleRate() const { return sampleRate_; }
    int getFrameSize() const { return frameSize_; }
    int getHopSize() const { return hopSize_; }
    
    const std::vector<LetterTemplate>& getTemplates() const {
        return templates_;
    }

    // =========================================================================
    // Utility Methods
    // =========================================================================

    /**
     * Extract MFCC features from a complete audio recording
     * Useful for creating templates from recorded samples
     */
    std::vector<std::vector<double>> extractMFCCSequence(
            const std::vector<double>& audioData) {
        
        std::vector<std::vector<double>> mfccSequence;
        
        if (static_cast<int>(audioData.size()) < frameSize_) {
            return mfccSequence;
        }

        // Slide window over audio data
        for (size_t i = 0; i + frameSize_ <= audioData.size(); i += hopSize_) {
            std::vector<double> frame(audioData.begin() + i, 
                                     audioData.begin() + i + frameSize_);
            
            std::vector<double> spectrum = stft_.processFrame(frame);
            std::vector<double> mfccFeatures = mfcc_.compute(spectrum);
            
            mfccSequence.push_back(mfccFeatures);
        }

        return mfccSequence;
    }

    /**
     * Normalize audio data to [-1, 1] range
     */
    static std::vector<double> normalizeAudio(const std::vector<double>& audio) {
        if (audio.empty()) return audio;
        
        double maxVal = 0.0;
        for (double sample : audio) {
            maxVal = std::max(maxVal, std::abs(sample));
        }
        
        if (maxVal < 1e-10) return audio;  // Avoid division by zero
        
        std::vector<double> normalized(audio.size());
        for (size_t i = 0; i < audio.size(); ++i) {
            normalized[i] = audio[i] / maxVal;
        }
        
        return normalized;
    }

private:
    /**
     * Background processing loop
     */
    void processingLoop() {
        while (!shouldStop_) {
            std::vector<double> audioFrame;
            
            if (rawAudioBuffer_.pop(audioFrame)) {
                processAudioFrame(audioFrame);
            } else {
                // No data available, sleep briefly
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
};

} // namespace acoustic_rec
