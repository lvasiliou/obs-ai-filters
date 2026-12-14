#pragma once

#include <memory>
#include <string>

// Streaming speech enhancement (noise and reverb removal) with a
// DeepFilterNet3 streaming ONNX model: mono, 48 kHz, fixed-size frames, all
// recurrent state carried between calls.
class SpeechEnhancer {
public:
	static constexpr int kSampleRate = 48000;

	virtual ~SpeechEnhancer() = default;

	// Samples consumed and produced per process() call.
	virtual int frameSize() const = 0;

	// Samples by which the output lags the input.
	virtual int delaySamples() const = 0;

	// `in` and `out` each hold frameSize() samples. Throws on failure.
	virtual void process(const float *in, float *out) = 0;

	// Forget all history (use after a gap in the audio).
	virtual void reset() = 0;
};

// Throws std::exception if the model cannot be loaded or has the wrong shape.
std::unique_ptr<SpeechEnhancer> createSpeechEnhancer(const std::string &modelPathUtf8);
