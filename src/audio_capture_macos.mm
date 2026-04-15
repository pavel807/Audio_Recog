// ============================================================================
// macOS Audio Capture Module using Core Audio (AudioUnit)
// ============================================================================
// This file uses Objective-C++ (.mm extension) to interface with macOS
// Core Audio frameworks for real-time audio capture.
//
// Requirements:
// - macOS 10.0+
// - Xcode Command Line Tools
// - Frameworks: CoreAudio, AudioToolbox, AudioUnit, Foundation
// ============================================================================

#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#import <AudioUnit/AudioUnit.h>
#import <AudioToolbox/AudioToolbox.h>

#include "audio_analyzer.hpp"
#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>

namespace acoustic_rec {

// ============================================================================
// MacOSAudioCapture - Real-time audio capture for macOS
// ============================================================================

class MacOSAudioCapture {
private:
    AudioUnit audioUnit_;
    AudioStreamBasicDescription audioFormat_;
    std::function<void(const std::vector<double>&)> audioCallback_;
    std::atomic<bool> isRunning_;
    std::atomic<bool> isInitialized_;
    
    // Buffer for accumulating samples
    std::vector<double> sampleBuffer_;
    size_t bufferIndex_;
    size_t frameSize_;
    
    // Mutex for thread-safe callback access
    std::mutex callbackMutex_;
    
public:
    MacOSAudioCapture() 
        : audioUnit_(nullptr)
        , isRunning_(false)
        , isInitialized_(false)
        , bufferIndex_(0)
        , frameSize_(512) {
    }
    
    ~MacOSAudioCapture() {
        stopCapture();
        cleanup();
    }
    
    /**
     * Initialize audio capture with specified parameters
     * @param sampleRate Sample rate in Hz (e.g., 16000, 44100)
     * @param frameSize Size of each audio frame for processing
     * @return true if initialization successful
     */
    bool initialize(double sampleRate = 16000.0, int frameSize = 512) {
        if (isInitialized_) {
            std::cerr << "Audio capture already initialized" << std::endl;
            return false;
        }
        
        frameSize_ = static_cast<size_t>(frameSize);
        sampleBuffer_.resize(frameSize_);
        bufferIndex_ = 0;
        
        OSStatus status;
        
        // Create Audio Unit for input (microphone)
        AudioComponentDescription desc;
        desc.componentType = kAudioUnitType_Output;
        desc.componentSubType = kAudioUnitSubType_DefaultOutput;
        desc.componentManufacturer = kAudioUnitManufacturer_Apple;
        desc.componentFlags = 0;
        desc.componentFlagsMask = 0;
        
        AudioComponent component = AudioComponentFindNext(nullptr, &desc);
        if (!component) {
            std::cerr << "Failed to find audio component" << std::endl;
            return false;
        }
        
        status = AudioComponentInstanceNew(component, &audioUnit_);
        if (status != noErr) {
            std::cerr << "Failed to create audio unit: " << status << std::endl;
            return false;
        }
        
        // Set audio format
        audioFormat_.mSampleRate = sampleRate;
        audioFormat_.mFormatID = kAudioFormatLinearPCM;
        audioFormat_.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
        audioFormat_.mFramesPerPacket = 1;
        audioFormat_.mChannelsPerFrame = 1;  // Mono
        audioFormat_.mBitsPerChannel = sizeof(Float32) * 8;
        audioFormat_.mBytesPerPacket = sizeof(Float32);
        audioFormat_.mBytesPerFrame = sizeof(Float32);
        
        // Set the data format on the audio unit
        status = AudioUnitSetProperty(
            audioUnit_,
            kAudioUnitProperty_StreamFormat,
            kAudioUnitScope_Input,
            0,
            &audioFormat_,
            sizeof(audioFormat_)
        );
        
        if (status != noErr) {
            std::cerr << "Failed to set audio format: " << status << std::endl;
            cleanup();
            return false;
        }
        
        // Set up render callback
        AURenderCallbackStruct callbackStruct;
        callbackStruct.inputProc = audioRenderCallback;
        callbackStruct.inputProcRefCon = this;
        
        status = AudioUnitSetProperty(
            audioUnit_,
            kAudioUnitProperty_SetRenderCallback,
            kAudioUnitScope_Global,
            0,
            &callbackStruct,
            sizeof(callbackStruct)
        );
        
        if (status != noErr) {
            std::cerr << "Failed to set render callback: " << status << std::endl;
            cleanup();
            return false;
        }
        
        // Initialize the audio unit
        status = AudioUnitInitialize(audioUnit_);
        if (status != noErr) {
            std::cerr << "Failed to initialize audio unit: " << status << std::endl;
            cleanup();
            return false;
        }
        
        isInitialized_ = true;
        std::cout << "macOS Audio Capture initialized successfully" << std::endl;
        std::cout << "  Sample Rate: " << sampleRate << " Hz" << std::endl;
        std::cout << "  Frame Size: " << frameSize << " samples" << std::endl;
        std::cout << "  Channels: " << audioFormat_.mChannelsPerFrame << " (Mono)" << std::endl;
        
        return true;
    }
    
    /**
     * Start audio capture
     * @return true if started successfully
     */
    bool startCapture() {
        if (!isInitialized_) {
            std::cerr << "Audio capture not initialized" << std::endl;
            return false;
        }
        
        if (isRunning_) {
            std::cerr << "Audio capture already running" << std::endl;
            return false;
        }
        
        OSStatus status = AudioOutputUnitStart(audioUnit_);
        if (status != noErr) {
            std::cerr << "Failed to start audio capture: " << status << std::endl;
            return false;
        }
        
        isRunning_ = true;
        std::cout << "Audio capture started" << std::endl;
        
        return true;
    }
    
    /**
     * Stop audio capture
     */
    void stopCapture() {
        if (!isRunning_) {
            return;
        }
        
        OSStatus status = AudioOutputUnitStop(audioUnit_);
        if (status != noErr) {
            std::cerr << "Failed to stop audio capture: " << status << std::endl;
        }
        
        isRunning_ = false;
        std::cout << "Audio capture stopped" << std::endl;
    }
    
    /**
     * Set callback function to receive audio frames
     * @param callback Function that receives std::vector<double> audio frame
     */
    void setAudioCallback(std::function<void(const std::vector<double>&)> callback) {
        std::lock_guard<std::mutex> lock(callbackMutex_);
        audioCallback_ = std::move(callback);
    }
    
    /**
     * Check if capture is running
     */
    bool isRunning() const {
        return isRunning_.load();
    }
    
    /**
     * Check if initialized
     */
    bool isInitialized() const {
        return isInitialized_.load();
    }
    
    /**
     * Get current sample rate
     */
    double getSampleRate() const {
        return audioFormat_.mSampleRate;
    }
    
    /**
     * Get frame size
     */
    int getFrameSize() const {
        return static_cast<int>(frameSize_);
    }

private:
    /**
     * Static callback function for AudioUnit
     */
    static OSStatus audioRenderCallback(
        void* inRefCon,
        AudioUnitRenderActionFlags* ioActionFlags,
        const AudioTimeStamp* inTimeStamp,
        UInt32 inBusNumber,
        UInt32 inNumberFrames,
        AudioBufferList* ioData) {
        
        MacOSAudioCapture* self = static_cast<MacOSAudioCapture*>(inRefCon);
        if (!self) {
            return noErr;
        }
        
        // Process audio data
        self->processAudioBuffer(ioData, inNumberFrames);
        
        return noErr;
    }
    
    /**
     * Process incoming audio buffer and invoke callback when frame is complete
     */
    void processAudioBuffer(AudioBufferList* ioData, UInt32 numFrames) {
        std::lock_guard<std::mutex> lock(callbackMutex_);
        
        if (!audioCallback_) {
            return;
        }
        
        // Get audio data from buffer
        Float32* samples = static_cast<Float32*>(ioData->mBuffers[0].mData);
        
        for (UInt32 i = 0; i < numFrames; ++i) {
            sampleBuffer_[bufferIndex_++] = static_cast<double>(samples[i]);
            
            // When buffer is full, invoke callback
            if (bufferIndex_ >= frameSize_) {
                std::vector<double> frame(sampleBuffer_);
                audioCallback_(frame);
                bufferIndex_ = 0;
            }
        }
    }
    
    /**
     * Cleanup resources
     */
    void cleanup() {
        if (audioUnit_) {
            AudioComponentInstanceDispose(audioUnit_);
            audioUnit_ = nullptr;
        }
        isInitialized_ = false;
        isRunning_ = false;
    }
};

} // namespace acoustic_rec

// ============================================================================
// C-style interface for easier integration
// ============================================================================

extern "C" {

/**
 * Create a new macOS audio capture instance
 * Returns opaque pointer or nullptr on failure
 */
void* acoustic_create_audio_capture() {
    return new acoustic_rec::MacOSAudioCapture();
}

/**
 * Initialize audio capture
 * @param capture Opaque pointer from acoustic_create_audio_capture
 * @param sampleRate Sample rate in Hz
 * @param frameSize Frame size in samples
 * @return 0 on success, non-zero on failure
 */
int acoustic_init_capture(void* capture, double sampleRate, int frameSize) {
    if (!capture) return -1;
    auto* cap = static_cast<acoustic_rec::MacOSAudioCapture*>(capture);
    return cap->initialize(sampleRate, frameSize) ? 0 : -1;
}

/**
 * Start audio capture
 * @param capture Opaque pointer
 * @return 0 on success, non-zero on failure
 */
int acoustic_start_capture(void* capture) {
    if (!capture) return -1;
    auto* cap = static_cast<acoustic_rec::MacOSAudioCapture*>(capture);
    return cap->startCapture() ? 0 : -1;
}

/**
 * Stop audio capture
 * @param capture Opaque pointer
 */
void acoustic_stop_capture(void* capture) {
    if (!capture) return;
    auto* cap = static_cast<acoustic_rec::MacOSAudioCapture*>(capture);
    cap->stopCapture();
}

/**
 * Destroy audio capture instance
 * @param capture Opaque pointer
 */
void acoustic_destroy_capture(void* capture) {
    if (!capture) return;
    delete static_cast<acoustic_rec::MacOSAudioCapture*>(capture);
}

/**
 * Check if capture is running
 * @param capture Opaque pointer
 * @return 1 if running, 0 otherwise
 */
int acoustic_is_running(void* capture) {
    if (!capture) return 0;
    auto* cap = static_cast<acoustic_rec::MacOSAudioCapture*>(capture);
    return cap->isRunning() ? 1 : 0;
}

} // extern "C"

#endif // __APPLE__
