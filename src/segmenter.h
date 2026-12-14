#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Everything a backend needs to know. Comparable so the worker can tell
// whether a settings change requires rebuilding the backend.
struct SegmenterConfig {
	enum class Backend { Onnx, Http };
	enum class Device { Auto, DirectML, Cuda, Cpu };
	enum class Norm { ZeroToOne, MinusOneToOne, ImageNet };
	enum class Auth { None, Bearer, XApiKey };

	Backend backend = Backend::Onnx;

	// ONNX Runtime (in-process)
	std::string modelPath;
	Device device = Device::Auto;
	Norm norm = Norm::ZeroToOne;
	int threads = 0;

	// HTTP (local inference server, or a cloud API with a key)
	std::string url;
	std::string fieldName = "file";
	std::string extraFields; // "k=v&k2=v2"
	Auth auth = Auth::None;
	std::string apiKey;
	int minIntervalMs = 250;
	int requestWidth = 512;

	bool operator==(const SegmenterConfig &) const = default;
};

// Tightly packed BGRA, stride = width * 4.
struct Frame {
	std::vector<uint8_t> data;
	uint32_t width = 0;
	uint32_t height = 0;
};

// One byte per pixel, 0 = background, 255 = person.
struct Mask {
	std::vector<uint8_t> data;
	uint32_t width = 0;
	uint32_t height = 0;
};

class Segmenter {
public:
	virtual ~Segmenter() = default;

	// Returns true and fills w/h when the backend needs a fixed input size.
	virtual bool fixedInputSize(uint32_t &w, uint32_t &h) const = 0;

	// Throws std::exception on failure.
	virtual void run(const Frame &frame, Mask &mask) = 0;

	// Abort an in-flight run() from another thread (best effort).
	virtual void cancel() {}

	virtual std::string description() const = 0;
};

std::unique_ptr<Segmenter> createOnnxSegmenter(const SegmenterConfig &cfg);
std::unique_ptr<Segmenter> createHttpSegmenter(const SegmenterConfig &cfg);
