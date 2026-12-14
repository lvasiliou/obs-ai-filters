#include "speech-enhancer.h"

#include <cstring>
#include <stdexcept>
#include <vector>

#include <windows.h>

#include <onnxruntime_cxx_api.h>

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

void linspace(std::vector<float> &v, float first, float last)
{
	const size_t n = v.size();
	for (size_t i = 0; i < n; i++)
		v[i] = n > 1 ? first + (last - first) * (float)i / (float)(n - 1) : first;
}

// The model is a pure function: (frame, state...) -> (frame, new state...).
// Input 0 is the audio frame; every further input is a state tensor whose
// updated value comes back at the same output index.
class DeepFilterEnhancer final : public SpeechEnhancer {
public:
	explicit DeepFilterEnhancer(const std::string &path) : env_(ORT_LOGGING_LEVEL_WARNING, "obs-ai-studio-filter")
	{
		Ort::SessionOptions so;
		so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
		// One small frame at a time on the audio thread: a GPU round trip
		// or a thread pool would cost more than the model itself.
		so.SetIntraOpNumThreads(1);
		so.SetInterOpNumThreads(1);
		so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
		session_ = Ort::Session(env_, widen(path).c_str(), so);

		Ort::AllocatorWithDefaultOptions alloc;
		const size_t inputs = session_.GetInputCount();
		if (inputs < 2 || session_.GetOutputCount() != inputs)
			throw std::runtime_error("not a streaming DeepFilterNet model (unexpected inputs/outputs)");

		for (size_t i = 0; i < inputs; i++) {
			inNames_.push_back(session_.GetInputNameAllocated(i, alloc).get());
			outNames_.push_back(session_.GetOutputNameAllocated(i, alloc).get());

			Ort::TypeInfo inInfo = session_.GetInputTypeInfo(i);
			Ort::TypeInfo outInfo = session_.GetOutputTypeInfo(i);
			auto in = inInfo.GetTensorTypeAndShapeInfo();
			auto out = outInfo.GetTensorTypeAndShapeInfo();
			if (in.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
			    out.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
				throw std::runtime_error("model tensors must be float32");

			std::vector<int64_t> shape = in.GetShape();
			if (shape != out.GetShape())
				throw std::runtime_error("model state '" + inNames_.back() +
							 "' changes shape between input and output");
			size_t count = 1;
			for (int64_t d : shape) {
				if (d <= 0)
					throw std::runtime_error("model has dynamic dimensions");
				count *= (size_t)d;
			}
			shapes_.push_back(std::move(shape));
			buffers_.emplace_back(count, 0.0f);
		}

		if (shapes_[0].size() != 1)
			throw std::runtime_error("model input 0 must be a 1-D audio frame");
		frame_ = (int)shapes_[0][0];

		for (const std::string &n : inNames_)
			inPtrs_.push_back(n.c_str());
		for (const std::string &n : outNames_)
			outPtrs_.push_back(n.c_str());

		Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
		for (size_t i = 0; i < inputs; i++)
			tensors_.push_back(Ort::Value::CreateTensor<float>(mem, buffers_[i].data(), buffers_[i].size(),
									   shapes_[i].data(), shapes_[i].size()));
		reset();
	}

	int frameSize() const override { return frame_; }

	// One hop of STFT overlap plus two hops of model look-ahead. Confirmed
	// by cross-correlating output against input (1536 samples at hop 512).
	int delaySamples() const override { return frame_ * 3; }

	void reset() override
	{
		for (size_t i = 0; i < buffers_.size(); i++) {
			std::fill(buffers_[i].begin(), buffers_[i].end(), 0.0f);
			// Running-mean normalisers start from the reference
			// implementation's priors rather than zero.
			if (inNames_[i] == "erb_norm_state")
				linspace(buffers_[i], -60.0f, -90.0f);
			else if (inNames_[i] == "band_unit_norm_state")
				linspace(buffers_[i], 0.001f, 0.0001f);
		}
	}

	void process(const float *in, float *out) override
	{
		memcpy(buffers_[0].data(), in, sizeof(float) * (size_t)frame_);

		std::vector<Ort::Value> results = session_.Run(Ort::RunOptions{nullptr}, inPtrs_.data(),
							       tensors_.data(), tensors_.size(), outPtrs_.data(),
							       outPtrs_.size());

		memcpy(out, results[0].GetTensorData<float>(), sizeof(float) * (size_t)frame_);
		for (size_t i = 1; i < results.size(); i++)
			memcpy(buffers_[i].data(), results[i].GetTensorData<float>(),
			       sizeof(float) * buffers_[i].size());
	}

private:
	Ort::Env env_;
	Ort::Session session_{nullptr};
	std::vector<std::string> inNames_, outNames_;
	std::vector<const char *> inPtrs_, outPtrs_;
	std::vector<std::vector<int64_t>> shapes_;
	std::vector<std::vector<float>> buffers_; // [0] = audio frame, rest = state
	std::vector<Ort::Value> tensors_;         // views over buffers_
	int frame_ = 0;
};

} // namespace

std::unique_ptr<SpeechEnhancer> createSpeechEnhancer(const std::string &modelPathUtf8)
{
	return std::make_unique<DeepFilterEnhancer>(modelPathUtf8);
}
