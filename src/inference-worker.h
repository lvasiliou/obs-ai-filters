#pragma once

#include "segmenter.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

// Runs segmentation off the render thread. The renderer hands over the newest
// frame whenever the worker is idle and picks up the newest mask when one is
// ready, so a slow model or server lowers the mask rate, never the frame rate.
class InferenceWorker {
public:
	InferenceWorker();
	~InferenceWorker();

	InferenceWorker(const InferenceWorker &) = delete;
	InferenceWorker &operator=(const InferenceWorker &) = delete;

	void configure(const SegmenterConfig &cfg, float temporalSmoothing);

	// True when a backend is loaded, idle, and its rate limit has elapsed.
	// Fills the frame size the backend wants for this source size.
	bool wantsFrame(uint32_t srcW, uint32_t srcH, uint32_t &w, uint32_t &h);

	void submit(Frame &&frame);

	// Moves the newest mask into `out`; false if nothing new since last call.
	bool takeMask(Mask &out);

	std::string status();

private:
	using Clock = std::chrono::steady_clock;

	void threadMain();
	void setStatus(const std::string &s);

	std::thread thread_;
	std::mutex mutex_;
	std::condition_variable cv_;

	// Guarded by mutex_
	bool stop_ = false;
	bool configDirty_ = false;
	SegmenterConfig pendingConfig_;
	bool hasFrame_ = false;
	Frame pendingFrame_;
	bool hasMask_ = false;
	Mask latestMask_;
	std::string status_ = "Starting";
	Segmenter *active_ = nullptr; // for cancel() only
	bool ready_ = false;
	bool busy_ = false;
	bool fixedSize_ = false;
	uint32_t fixedW_ = 0, fixedH_ = 0;
	int requestWidth_ = 512;
	Clock::time_point nextAllowed_{};

	std::atomic<int> smoothing_{128}; // 0..250, weight of the previous mask out of 256
};
