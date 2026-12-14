#include "inference-worker.h"

#include <algorithm>
#include <cstdio>

#include <util/base.h>

#define LOG(level, fmt, ...) blog(level, "[obs-ai-background] " fmt, ##__VA_ARGS__)

InferenceWorker::InferenceWorker()
{
	thread_ = std::thread([this] { threadMain(); });
}

InferenceWorker::~InferenceWorker()
{
	{
		std::lock_guard<std::mutex> lock(mutex_);
		stop_ = true;
		if (active_)
			active_->cancel();
	}
	cv_.notify_all();
	if (thread_.joinable())
		thread_.join();
}

void InferenceWorker::configure(const SegmenterConfig &cfg, float temporalSmoothing)
{
	smoothing_ = (int)(std::clamp(temporalSmoothing, 0.0f, 0.97f) * 256.0f);

	std::lock_guard<std::mutex> lock(mutex_);
	if (cfg == pendingConfig_ && (ready_ || configDirty_))
		return;
	pendingConfig_ = cfg;
	configDirty_ = true;
	ready_ = false;
	cv_.notify_all();
}

bool InferenceWorker::wantsFrame(uint32_t srcW, uint32_t srcH, uint32_t &w, uint32_t &h)
{
	std::lock_guard<std::mutex> lock(mutex_);
	if (!ready_ || busy_ || hasFrame_ || configDirty_ || Clock::now() < nextAllowed_)
		return false;

	if (fixedSize_) {
		w = fixedW_;
		h = fixedH_;
	} else {
		w = std::min<uint32_t>(srcW, (uint32_t)std::max(requestWidth_, 64));
		h = (uint32_t)((uint64_t)w * srcH / srcW);
		w = std::max<uint32_t>(w & ~1u, 16);
		h = std::max<uint32_t>(h & ~1u, 16);
	}
	return true;
}

void InferenceWorker::submit(Frame &&frame)
{
	{
		std::lock_guard<std::mutex> lock(mutex_);
		pendingFrame_ = std::move(frame);
		hasFrame_ = true;
	}
	cv_.notify_all();
}

bool InferenceWorker::takeMask(Mask &out)
{
	std::lock_guard<std::mutex> lock(mutex_);
	if (!hasMask_)
		return false;
	out = latestMask_;
	hasMask_ = false;
	return true;
}

std::string InferenceWorker::status()
{
	std::lock_guard<std::mutex> lock(mutex_);
	return status_;
}

void InferenceWorker::setStatus(const std::string &s)
{
	std::lock_guard<std::mutex> lock(mutex_);
	status_ = s;
}

void InferenceWorker::threadMain()
{
	std::unique_ptr<Segmenter> segmenter;
	SegmenterConfig cfg;
	Mask mask, previous;
	Frame frame;
	int consecutiveErrors = 0;

	for (;;) {
		std::unique_lock<std::mutex> lock(mutex_);
		cv_.wait(lock, [this] { return stop_ || configDirty_ || hasFrame_; });
		if (stop_)
			break;

		if (configDirty_) {
			cfg = pendingConfig_;
			configDirty_ = false;
			hasFrame_ = false;
			active_ = nullptr;
			status_ = "Loading...";
			lock.unlock();

			segmenter.reset();
			previous = Mask{};
			consecutiveErrors = 0;

			std::string status;
			try {
				segmenter = cfg.backend == SegmenterConfig::Backend::Onnx ? createOnnxSegmenter(cfg)
											   : createHttpSegmenter(cfg);
				status = "Ready: " + segmenter->description();
				LOG(LOG_INFO, "%s", status.c_str());
			} catch (const std::exception &e) {
				status = std::string("Error: ") + e.what();
				LOG(LOG_ERROR, "backend failed to start: %s", e.what());
			}

			lock.lock();
			status_ = status;
			active_ = segmenter.get();
			ready_ = segmenter != nullptr;
			fixedSize_ = segmenter && segmenter->fixedInputSize(fixedW_, fixedH_);
			requestWidth_ = cfg.requestWidth;
			nextAllowed_ = Clock::now();
			continue;
		}

		frame = std::move(pendingFrame_);
		hasFrame_ = false;
		busy_ = true;
		// Only the HTTP backend is rate limited; the in-process one paces itself.
		const int interval = cfg.backend == SegmenterConfig::Backend::Http ? std::max(cfg.minIntervalMs, 0) : 0;
		nextAllowed_ = Clock::now() + std::chrono::milliseconds(interval);
		lock.unlock();

		bool ok = false;
		std::string status;
		const auto t0 = Clock::now();
		if (segmenter) {
			try {
				segmenter->run(frame, mask);
				ok = !mask.data.empty();
			} catch (const std::exception &e) {
				status = std::string("Error: ") + e.what();
				if (consecutiveErrors++ == 0)
					LOG(LOG_WARNING, "segmentation failed: %s", e.what());
			}
		}
		const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

		if (ok) {
			consecutiveErrors = 0;

			// Temporal smoothing against the previous mask to calm edge flicker.
			const int keep = smoothing_.load();
			if (keep > 0 && previous.width == mask.width && previous.height == mask.height) {
				for (size_t i = 0; i < mask.data.size(); i++)
					mask.data[i] = (uint8_t)((previous.data[i] * keep +
								  mask.data[i] * (256 - keep) + 128) >>
								 8);
			}
			previous = mask;

			char buf[64];
			snprintf(buf, sizeof(buf), " - %.1f ms per mask", ms);
			status = "Running: " + segmenter->description() + buf;
		}

		lock.lock();
		busy_ = false;
		if (ok) {
			latestMask_ = mask;
			hasMask_ = true;
		} else if (consecutiveErrors > 0) {
			// Back off so a broken (or billing) endpoint isn't hammered.
			nextAllowed_ = Clock::now() + std::chrono::seconds(std::min(consecutiveErrors, 10));
		}
		if (!status.empty())
			status_ = status;
	}

	std::lock_guard<std::mutex> lock(mutex_);
	active_ = nullptr;
	// `segmenter` is destroyed on this thread, after the lock is released.
}
