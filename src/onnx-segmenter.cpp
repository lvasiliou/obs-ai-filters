#include "segmenter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <windows.h>

#include <onnxruntime_cxx_api.h>

// Exported by DirectML builds of onnxruntime.dll. Declared here rather than
// pulling in dml_provider_factory.h (which drags in DirectML.h).
extern "C" OrtStatus *ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_DML(OrtSessionOptions *options,
										  int device_id);

namespace {

std::wstring widen(const std::string &utf8)
{
	if (utf8.empty())
		return {};
	int len = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), nullptr, 0);
	std::wstring out(len, L'\0');
	MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), out.data(), len);
	return out;
}

inline float sigmoid(float v)
{
	return 1.0f / (1.0f + std::exp(-v));
}

class OnnxSegmenter final : public Segmenter {
public:
	explicit OnnxSegmenter(const SegmenterConfig &cfg) : env_(ORT_LOGGING_LEVEL_WARNING, "obs-ai-background")
	{
		norm_ = cfg.norm;
		if (cfg.modelPath.empty())
			throw std::runtime_error("no ONNX model selected");

		const std::wstring path = widen(cfg.modelPath);
		using Device = SegmenterConfig::Device;

		std::vector<Device> order;
		switch (cfg.device) {
		case Device::Auto:
			order = {Device::DirectML, Device::Cpu};
			break;
		case Device::DirectML:
			order = {Device::DirectML, Device::Cpu};
			break;
		case Device::Cuda:
			order = {Device::Cuda, Device::DirectML, Device::Cpu};
			break;
		case Device::Cpu:
			order = {Device::Cpu};
			break;
		}

		std::string failures;
		for (Device d : order) {
			try {
				open(path, d, cfg.threads);
				break;
			} catch (const std::exception &e) {
				if (d == Device::Cpu)
					throw;
				failures += std::string(deviceName(d)) + " unavailable (" + e.what() + "); ";
			}
		}
		fallbackNote_ = failures;
		readModelInfo();
	}

	bool fixedInputSize(uint32_t &w, uint32_t &h) const override
	{
		w = (uint32_t)inW_;
		h = (uint32_t)inH_;
		return true;
	}

	std::string description() const override
	{
		std::string d = std::string("ONNX Runtime on ") + provider_ + ", input " + std::to_string(inW_) + "x" +
				std::to_string(inH_);
		if (!fallbackNote_.empty())
			d += " [" + fallbackNote_ + "]";
		return d;
	}

	void run(const Frame &frame, Mask &mask) override
	{
		fillInput(frame);

		const std::array<int64_t, 4> dims = nchw_ ? std::array<int64_t, 4>{1, 3, inH_, inW_}
							  : std::array<int64_t, 4>{1, inH_, inW_, 3};
		Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
		Ort::Value in =
			Ort::Value::CreateTensor<float>(mem, input_.data(), input_.size(), dims.data(), dims.size());

		const char *inNames[] = {inName_.c_str()};
		const char *outNames[] = {outName_.c_str()};
		std::vector<Ort::Value> outs = session_.Run(Ort::RunOptions{nullptr}, inNames, &in, 1, outNames, 1);

		readOutput(outs.at(0), mask);
	}

private:
	static const char *deviceName(SegmenterConfig::Device d)
	{
		switch (d) {
		case SegmenterConfig::Device::DirectML:
			return "GPU (DirectML)";
		case SegmenterConfig::Device::Cuda:
			return "GPU (CUDA)";
		default:
			return "CPU";
		}
	}

	void open(const std::wstring &path, SegmenterConfig::Device d, int threads)
	{
		Ort::SessionOptions so;
		so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
		if (threads > 0)
			so.SetIntraOpNumThreads(threads);

		if (d == SegmenterConfig::Device::DirectML) {
			// Required by the DirectML execution provider.
			so.DisableMemPattern();
			so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
			Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(so, 0));
		} else if (d == SegmenterConfig::Device::Cuda) {
			OrtCUDAProviderOptions cuda;
			so.AppendExecutionProvider_CUDA(cuda);
		}

		session_ = Ort::Session(env_, path.c_str(), so);
		provider_ = deviceName(d);
	}

	void readModelInfo()
	{
		Ort::AllocatorWithDefaultOptions alloc;

		if (session_.GetInputCount() != 1)
			throw std::runtime_error("model has " + std::to_string(session_.GetInputCount()) +
						 " inputs; only single-image-input models are supported");

		inName_ = session_.GetInputNameAllocated(0, alloc).get();
		outName_ = session_.GetOutputNameAllocated(0, alloc).get();

		Ort::TypeInfo ti = session_.GetInputTypeInfo(0);
		auto tsi = ti.GetTensorTypeAndShapeInfo();
		if (tsi.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
			throw std::runtime_error("model input must be float32");

		const std::vector<int64_t> shape = tsi.GetShape();
		if (shape.size() != 4)
			throw std::runtime_error("model input must be 4-D (NCHW or NHWC)");

		if (shape[1] == 3) {
			nchw_ = true;
			inH_ = shape[2];
			inW_ = shape[3];
		} else if (shape[3] == 3) {
			nchw_ = false;
			inH_ = shape[1];
			inW_ = shape[2];
		} else {
			throw std::runtime_error("model input needs 3 colour channels");
		}

		// Dynamic dimensions: pick a size that suits real-time portrait models.
		if (inH_ <= 0)
			inH_ = 256;
		if (inW_ <= 0)
			inW_ = 256;

		input_.resize((size_t)(3 * inH_ * inW_));
	}

	void fillInput(const Frame &frame)
	{
		float scale[3], bias[3]; // per RGB channel: v * scale + bias, v in 0..255
		switch (norm_) {
		case SegmenterConfig::Norm::MinusOneToOne:
			for (int c = 0; c < 3; c++) {
				scale[c] = 1.0f / 127.5f;
				bias[c] = -1.0f;
			}
			break;
		case SegmenterConfig::Norm::ImageNet: {
			const float mean[3] = {0.485f, 0.456f, 0.406f};
			const float stdv[3] = {0.229f, 0.224f, 0.225f};
			for (int c = 0; c < 3; c++) {
				scale[c] = 1.0f / (255.0f * stdv[c]);
				bias[c] = -mean[c] / stdv[c];
			}
			break;
		}
		default:
			for (int c = 0; c < 3; c++) {
				scale[c] = 1.0f / 255.0f;
				bias[c] = 0.0f;
			}
		}

		const size_t W = (size_t)inW_, H = (size_t)inH_, plane = W * H;
		float *dst = input_.data();

		for (size_t y = 0; y < H; y++) {
			const size_t sy = y * frame.height / H;
			const uint8_t *row = frame.data.data() + sy * frame.width * 4;
			for (size_t x = 0; x < W; x++) {
				const uint8_t *px = row + (x * frame.width / W) * 4; // B G R A
				const float r = px[2] * scale[0] + bias[0];
				const float g = px[1] * scale[1] + bias[1];
				const float b = px[0] * scale[2] + bias[2];
				const size_t i = y * W + x;
				if (nchw_) {
					dst[i] = r;
					dst[plane + i] = g;
					dst[2 * plane + i] = b;
				} else {
					dst[i * 3] = r;
					dst[i * 3 + 1] = g;
					dst[i * 3 + 2] = b;
				}
			}
		}
	}

	void readOutput(Ort::Value &out, Mask &mask)
	{
		auto info = out.GetTensorTypeAndShapeInfo();
		if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
			throw std::runtime_error("model output must be float32");

		// Drop size-1 dimensions; what remains is HW, CHW or HWC.
		std::vector<int64_t> r;
		for (int64_t d : info.GetShape())
			if (d != 1)
				r.push_back(d);

		size_t H, W, C;
		bool channelsFirst = true;
		if (r.size() == 2) {
			H = (size_t)r[0];
			W = (size_t)r[1];
			C = 1;
		} else if (r.size() == 3 && r[0] <= 4) {
			C = (size_t)r[0];
			H = (size_t)r[1];
			W = (size_t)r[2];
		} else if (r.size() == 3 && r[2] <= 4) {
			H = (size_t)r[0];
			W = (size_t)r[1];
			C = (size_t)r[2];
			channelsFirst = false;
		} else {
			throw std::runtime_error("unsupported model output shape");
		}
		if (C != 1 && C != 2)
			throw std::runtime_error("model output must have 1 (matte) or 2 (background/person) channels");

		const float *p = out.GetTensorData<float>();
		const size_t plane = H * W;

		auto at = [&](size_t c, size_t i) { return channelsFirst ? p[c * plane + i] : p[i * C + c]; };

		// Decide once per frame whether values are probabilities or logits.
		bool logits = false;
		const size_t probe = C - 1;
		for (size_t i = 0; i < plane; i += 7) {
			const float v = at(probe, i);
			if (v < -0.01f || v > 1.01f) {
				logits = true;
				break;
			}
		}

		mask.width = (uint32_t)W;
		mask.height = (uint32_t)H;
		mask.data.resize(plane);
		for (size_t i = 0; i < plane; i++) {
			float v;
			if (C == 1)
				v = logits ? sigmoid(at(0, i)) : at(0, i);
			else
				v = logits ? sigmoid(at(1, i) - at(0, i)) : at(1, i);
			mask.data[i] = (uint8_t)std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f);
		}
	}

	Ort::Env env_;
	Ort::Session session_{nullptr};
	SegmenterConfig::Norm norm_ = SegmenterConfig::Norm::ZeroToOne;
	std::string inName_, outName_, provider_, fallbackNote_;
	bool nchw_ = false;
	int64_t inH_ = 0, inW_ = 0;
	std::vector<float> input_;
};

} // namespace

std::unique_ptr<Segmenter> createOnnxSegmenter(const SegmenterConfig &cfg)
{
	return std::make_unique<OnnxSegmenter>(cfg);
}
