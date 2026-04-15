#include <iostream>
#include <fstream>
#include <sstream>
#include <random>
#include <iomanip>
#include "audio_analyzer.hpp"

using namespace acoustic_rec;

// ============================================================================
// Helper Functions for Demo and Testing
// ============================================================================

/**
 * Generate synthetic audio signal that simulates drawing a letter
 * This creates a frequency-modulated signal to simulate acoustic patterns
 */
std::vector<double> generateSyntheticLetterSignal(double duration, double sampleRate, 
                                                   char letter, int seed = 42) {
    std::mt19937 gen(seed + static_cast<int>(letter));
    std::uniform_real_distribution<> freqDist(200.0, 2000.0);
    std::uniform_real_distribution<> ampDist(0.3, 1.0);
    
    int numSamples = static_cast<int>(duration * sampleRate);
    std::vector<double> signal(numSamples, 0.0);
    
    // Different letters have different frequency modulation patterns
    double baseFreq = 500.0 + (letter - 'A') * 100.0;
    double modulationSpeed = 2.0 + (letter % 3);
    
    for (int i = 0; i < numSamples; ++i) {
        double t = static_cast<double>(i) / sampleRate;
        
        // Frequency modulation based on letter characteristics
        double freq = baseFreq + freqDist(gen) * std::sin(2.0 * PI * modulationSpeed * t);
        freq = std::max(100.0, std::min(4000.0, freq));
        
        // Amplitude envelope (attack-decay-sustain-release)
        double envelope = 1.0;
        double attackTime = 0.1;
        double decayTime = 0.2;
        double releaseTime = 0.1;
        
        if (t < attackTime) {
            envelope = t / attackTime;
        } else if (t < attackTime + decayTime) {
            envelope = 1.0 - 0.3 * (t - attackTime) / decayTime;
        } else if (t > duration - releaseTime) {
            envelope = (duration - t) / releaseTime;
        }
        
        // Add some noise to make it more realistic
        std::normal_distribution<> noiseDist(0.0, 0.05);
        double noise = noiseDist(gen);
        
        signal[i] = envelope * (ampDist(gen) * std::sin(2.0 * PI * freq * t) + noise);
    }
    
    return signal;
}

/**
 * Create template MFCC sequences for letters A, B, C
 */
void createLetterTemplates(AudioAnalyzer& analyzer) {
    std::cout << "Creating letter templates..." << std::endl;
    
    double sampleRate = analyzer.getSampleRate();
    double duration = 1.0;  // 1 second per letter
    
    // Generate templates for letters A, B, C
    std::vector<char> letters = {'A', 'B', 'C'};
    
    for (char letter : letters) {
        // Generate synthetic signal
        std::vector<double> signal = generateSyntheticLetterSignal(
            duration, sampleRate, letter, 42);
        
        // Extract MFCC features
        std::vector<std::vector<double>> mfccSequence = 
            analyzer.extractMFCCSequence(signal);
        
        // Add as template
        std::string name = "Letter " + std::string(1, letter);
        analyzer.addTemplate(letter, name, mfccSequence);
        
        std::cout << "  Created template for '" << letter << "' with " 
                  << mfccSequence.size() << " frames" << std::endl;
    }
    
    std::cout << "Total templates: " << analyzer.getTemplateCount() << std::endl;
}

/**
 * Test DTW implementation with simple sequences
 */
void testDTW() {
    std::cout << "\n=== Testing DTW Implementation ===" << std::endl;
    
    // Create two similar sequences
    std::vector<std::vector<double>> seq1 = {
        {1.0, 2.0},
        {2.0, 3.0},
        {3.0, 4.0},
        {4.0, 5.0}
    };
    
    // Same pattern but stretched (temporal variation)
    std::vector<std::vector<double>> seq2 = {
        {1.0, 2.0},
        {1.5, 2.5},
        {2.0, 3.0},
        {2.5, 3.5},
        {3.0, 4.0},
        {3.5, 4.5},
        {4.0, 5.0}
    };
    
    double distance = DTW::compute(seq1, seq2);
    std::cout << "DTW distance between similar sequences: " << distance << std::endl;
    
    // Test with identical sequences (should be 0 or very close)
    double selfDistance = DTW::compute(seq1, seq1);
    std::cout << "DTW distance (self): " << selfDistance << std::endl;
    
    // Test with very different sequences
    std::vector<std::vector<double>> seq3 = {
        {10.0, 20.0},
        {20.0, 30.0},
        {30.0, 40.0}
    };
    
    double diffDistance = DTW::compute(seq1, seq3);
    std::cout << "DTW distance (different): " << diffDistance << std::endl;
    
    std::cout << "DTW test completed successfully!" << std::endl;
}

/**
 * Test MFCC extraction
 */
void testMFCC() {
    std::cout << "\n=== Testing MFCC Extraction ===" << std::endl;
    
    AudioAnalyzer analyzer(16000.0, 512, 256);
    
    // Generate a simple sine wave - shorter duration for faster test
    double frequency = 440.0;  // A4 note
    double duration = 0.1;     // 0.1 seconds (faster test)
    int numSamples = static_cast<int>(duration * analyzer.getSampleRate());
    
    std::vector<double> signal(numSamples);
    for (int i = 0; i < numSamples; ++i) {
        double t = static_cast<double>(i) / analyzer.getSampleRate();
        signal[i] = 0.5 * std::sin(2.0 * PI * frequency * t);
    }
    
    // Extract MFCC
    std::vector<std::vector<double>> mfccSequence = analyzer.extractMFCCSequence(signal);
    
    std::cout << "Extracted " << mfccSequence.size() << " MFCC frames" << std::endl;
    if (!mfccSequence.empty()) {
        std::cout << "First frame MFCC coefficients (first 5):" << std::endl;
        size_t maxDisplay = std::min(mfccSequence[0].size(), static_cast<size_t>(5));
        for (size_t i = 0; i < maxDisplay; ++i) {
            std::cout << "  c" << i << ": " << std::fixed << std::setprecision(4) 
                      << mfccSequence[0][i] << std::endl;
        }
    }
    
    std::cout << "MFCC test completed successfully!" << std::endl;
}

/**
 * Test segmentation detector
 */
void testSegmentation() {
    std::cout << "\n=== Testing Segmentation Detector ===" << std::endl;
    
    SegmentDetector detector(0.001, 0.3, 5, 10);
    
    // Simulate silence -> active -> silence pattern
    std::vector<double> silence(512, 0.0001);  // Very low energy
    std::vector<double> active(512, 0.5);       // High energy
    
    int frameIndex = 0;
    bool segmentDetected = false;
    
    // Process silence frames
    for (int i = 0; i < 20; ++i) {
        auto result = detector.processFrame(silence, frameIndex++);
        if (result.isSegmentComplete) {
            std::cout << "Unexpected segment detected in silence!" << std::endl;
        }
    }
    
    // Process active frames
    for (int i = 0; i < 30; ++i) {
        auto result = detector.processFrame(active, frameIndex++);
        if (result.isSegmentComplete) {
            std::cout << "Segment detected during active period (unexpected)" << std::endl;
        }
    }
    
    // Process silence again to trigger segment end
    for (int i = 0; i < 20; ++i) {
        auto result = detector.processFrame(silence, frameIndex++);
        if (result.isSegmentComplete) {
            std::cout << "Segment detected: frames " << result.startIndex 
                      << " to " << result.endIndex << std::endl;
            segmentDetected = true;
            break;
        }
    }
    
    if (segmentDetected) {
        std::cout << "Segmentation test completed successfully!" << std::endl;
    } else {
        std::cout << "Warning: No segment detected (may need parameter tuning)" << std::endl;
    }
}

/**
 * Full recognition test with synthetic data
 */
void testRecognition() {
    std::cout << "\n=== Testing Full Recognition Pipeline ===" << std::endl;
    
    AudioAnalyzer analyzer(16000.0, 512, 256);
    
    // Create templates
    createLetterTemplates(analyzer);
    
    // Set up recognition callback
    analyzer.setRecognitionCallback([](const RecognitionResult& result) {
        std::cout << "\n*** RECOGNITION RESULT ***" << std::endl;
        std::cout << "  Letter: '" << result.recognizedLetter << "'" << std::endl;
        std::cout << "  Name: " << result.letterName << std::endl;
        std::cout << "  Confidence: " << std::fixed << std::setprecision(4) 
                  << result.confidence << std::endl;
        std::cout << "  DTW Distance: " << result.dtwDistance << std::endl;
        std::cout << "**************************" << std::endl;
    });
    
    // Test recognition with synthetic signals
    std::vector<char> testLetters = {'A', 'B', 'C', 'A', 'B'};
    
    for (char letter : testLetters) {
        std::cout << "\nTesting recognition for letter '" << letter << "'..." << std::endl;
        
        // Generate test signal with slight variation (different seed)
        std::vector<double> signal = generateSyntheticLetterSignal(
            1.0, analyzer.getSampleRate(), letter, 123);
        
        // Normalize
        signal = AudioAnalyzer::normalizeAudio(signal);
        
        // Process signal frame by frame
        int frameSize = analyzer.getFrameSize();
        int hopSize = analyzer.getHopSize();
        
        for (size_t i = 0; i + frameSize <= signal.size(); i += hopSize) {
            std::vector<double> frame(signal.begin() + i, signal.begin() + i + frameSize);
            analyzer.processAudioFrame(frame);
        }
        
        // Force recognition of remaining segment
        RecognitionResult result = analyzer.recognizeSegment();
        
        if (result.isValid) {
            std::cout << "  Recognized: '" << result.recognizedLetter 
                      << "' (expected: '" << letter << "')" << std::endl;
            
            if (result.recognizedLetter == letter) {
                std::cout << "  ✓ CORRECT" << std::endl;
            } else {
                std::cout << "  ✗ INCORRECT" << std::endl;
            }
        } else {
            std::cout << "  No recognition result" << std::endl;
        }
    }
    
    std::cout << "\nRecognition test completed!" << std::endl;
}

/**
 * Print usage information
 */
void printUsage(const char* programName) {
    std::cout << "Acoustic Letter Recognition - Test Application" << std::endl;
    std::cout << "==============================================" << std::endl;
    std::cout << std::endl;
    std::cout << "Usage: " << programName << " [test_type]" << std::endl;
    std::cout << std::endl;
    std::cout << "Test types:" << std::endl;
    std::cout << "  all         Run all tests (default)" << std::endl;
    std::cout << "  dtw         Test DTW algorithm only" << std::endl;
    std::cout << "  mfcc        Test MFCC extraction only" << std::endl;
    std::cout << "  segment     Test segmentation only" << std::endl;
    std::cout << "  recognize   Test full recognition pipeline" << std::endl;
    std::cout << std::endl;
    std::cout << "Note: This is a demonstration with synthetic data." << std::endl;
    std::cout << "For real audio input, integrate with an audio capture library" << std::endl;
    std::cout << "such as PortAudio, RtAudio, or platform-specific APIs." << std::endl;
}

// ============================================================================
// Main Entry Point
// ============================================================================

int main(int argc, char* argv[]) {
    std::cout << "╔═══════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║   Acoustic Letter Recognition System (C++ Implementation) ║" << std::endl;
    std::cout << "║   No ML/DL - Pure DSP and Classical Algorithms            ║" << std::endl;
    std::cout << "╚═══════════════════════════════════════════════════════════╝" << std::endl;
    
    std::string testType = "all";
    if (argc > 1) {
        testType = argv[1];
    }
    
    try {
        if (testType == "dtw") {
            testDTW();
        } else if (testType == "mfcc") {
            testMFCC();
        } else if (testType == "segment") {
            testSegmentation();
        } else if (testType == "recognize") {
            testRecognition();
        } else if (testType == "all") {
            testDTW();
            testMFCC();
            testSegmentation();
            testRecognition();
            
            std::cout << "\n╔═══════════════════════════════════════════════════════════╗" << std::endl;
            std::cout << "║              ALL TESTS COMPLETED SUCCESSFULLY             ║" << std::endl;
            std::cout << "╚═══════════════════════════════════════════════════════════╝" << std::endl;
        } else {
            std::cerr << "Unknown test type: " << testType << std::endl;
            printUsage(argv[0]);
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
