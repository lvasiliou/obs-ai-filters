#pragma once

// The "studio" part of the Studio Filter: what a channel strip does to a
// voice after noise removal. Voice EQ (rumble cut, less boxiness, more
// clarity and air), automatic levelling to a target loudness, and a peak
// limiter. Header-only and free of OBS types so it can be tested on its own.

#include <algorithm>
#include <cmath>
#include <cstddef>

class Biquad {
public:
	void setHighPass(double fs, double freq, double q)
	{
		const double w = 2.0 * kPi * freq / fs, c = std::cos(w), alpha = std::sin(w) / (2.0 * q);
		set((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + alpha, -2 * c, 1 - alpha);
	}

	void setPeak(double fs, double freq, double q, double gainDb)
	{
		const double A = std::pow(10.0, gainDb / 40.0);
		const double w = 2.0 * kPi * freq / fs, c = std::cos(w), alpha = std::sin(w) / (2.0 * q);
		set(1 + alpha * A, -2 * c, 1 - alpha * A, 1 + alpha / A, -2 * c, 1 - alpha / A);
	}

	void setHighShelf(double fs, double freq, double gainDb)
	{
		const double A = std::pow(10.0, gainDb / 40.0);
		const double w = 2.0 * kPi * freq / fs, c = std::cos(w);
		const double beta = 2.0 * std::sqrt(A) * (std::sin(w) / 2.0 * std::sqrt(2.0));
		set(A * ((A + 1) + (A - 1) * c + beta), -2 * A * ((A - 1) + (A + 1) * c),
		    A * ((A + 1) + (A - 1) * c - beta), (A + 1) - (A - 1) * c + beta, 2 * ((A - 1) - (A + 1) * c),
		    (A + 1) - (A - 1) * c - beta);
	}

	inline float process(float x)
	{
		const double y = b0_ * x + z1_;
		z1_ = b1_ * x - a1_ * y + z2_;
		z2_ = b2_ * x - a2_ * y;
		return (float)y;
	}

	void reset() { z1_ = z2_ = 0.0; }

private:
	static constexpr double kPi = 3.14159265358979323846;

	void set(double b0, double b1, double b2, double a0, double a1, double a2)
	{
		b0_ = b0 / a0;
		b1_ = b1 / a0;
		b2_ = b2 / a0;
		a1_ = a1 / a0;
		a2_ = a2 / a0;
	}

	double b0_ = 1, b1_ = 0, b2_ = 0, a1_ = 0, a2_ = 0;
	double z1_ = 0, z2_ = 0;
};

class VoiceChain {
public:
	static constexpr size_t kMaxChannels = 8;

	struct Settings {
		float tone = 0.5f;          // 0..1, amount of voice EQ
		bool autoLevel = true;
		float targetDb = -18.0f;    // speech level the auto leveller aims for (dBFS RMS)
		bool operator==(const Settings &) const = default;
	};

	void configure(double sampleRate, const Settings &s)
	{
		fs_ = sampleRate;
		settings_ = s;
		const double t = std::clamp(s.tone, 0.0f, 1.0f);
		for (size_t c = 0; c < kMaxChannels; c++) {
			rumble_[c].setHighPass(fs_, 80.0, 0.707);
			box_[c].setPeak(fs_, 320.0, 0.9, -7.0 * t);      // "boxy" low-mid build-up
			presence_[c].setPeak(fs_, 3800.0, 0.8, 4.0 * t); // consonant clarity
			air_[c].setHighShelf(fs_, 9000.0, 5.0 * t);      // openness the denoiser dulls
		}
	}

	void reset()
	{
		for (size_t c = 0; c < kMaxChannels; c++) {
			rumble_[c].reset();
			box_[c].reset();
			presence_[c].reset();
			air_[c].reset();
		}
		levelDb_ = settings_.targetDb;
		gainDb_ = 0.0f;
		speechSeconds_ = 0.0;
		limiter_ = 1.0f;
	}

	// Gain the auto leveller is applying right now, for display.
	float currentGainDb() const { return gainDb_; }

	// Processes one block in place. `ch` holds `channels` pointers to `n` samples.
	void process(float **ch, size_t channels, size_t n)
	{
		if (!channels || !n)
			return;
		channels = std::min(channels, kMaxChannels);

		// 1. Voice EQ
		for (size_t c = 0; c < channels; c++) {
			float *x = ch[c];
			if (settings_.tone > 0.0f) {
				for (size_t i = 0; i < n; i++)
					x[i] = air_[c].process(presence_[c].process(box_[c].process(rumble_[c].process(x[i]))));
			} else {
				for (size_t i = 0; i < n; i++)
					x[i] = rumble_[c].process(x[i]);
			}
		}

		// 2. Auto level: follow the speech level (ignoring silence) and
		// steer it to the target. Rises are tracked quickly, falls slowly,
		// so pauses and quiet syllables don't pump the gain.
		float targetGainDb = 0.0f;
		if (settings_.autoLevel) {
			double sum = 0.0;
			for (size_t c = 0; c < channels; c++)
				for (size_t i = 0; i < n; i++)
					sum += (double)ch[c][i] * ch[c][i];
			const float blockDb = (float)(10.0 * std::log10(sum / (double)(n * channels) + 1e-12));
			const double dt = (double)n / fs_;

			if (blockDb > kGateDb) {
				double tau = blockDb > levelDb_ ? 0.25 : 2.5;
				if (speechSeconds_ < 1.0)
					tau = 0.15; // converge fast when speech first starts
				levelDb_ += (float)(1.0 - std::exp(-dt / tau)) * (blockDb - levelDb_);
				speechSeconds_ += dt;
			}
			targetGainDb = std::clamp(settings_.targetDb - levelDb_, kMinGainDb, kMaxGainDb);
		}

		const float g0 = dbToLin(gainDb_), g1 = dbToLin(targetGainDb);
		gainDb_ = targetGainDb;

		// 3. Gain ramp + peak limiter (channels linked so the image stays put).
		const float release = (float)std::exp(-1.0 / (0.08 * fs_));
		for (size_t i = 0; i < n; i++) {
			const float g = g0 + (g1 - g0) * (float)(i + 1) / (float)n;
			float peak = 0.0f;
			for (size_t c = 0; c < channels; c++) {
				ch[c][i] *= g;
				peak = std::max(peak, std::fabs(ch[c][i]));
			}
			const float needed = peak > kCeiling ? kCeiling / peak : 1.0f;
			limiter_ = needed < limiter_ ? needed : 1.0f - (1.0f - limiter_) * release;
			if (limiter_ < 0.9999f)
				for (size_t c = 0; c < channels; c++)
					ch[c][i] *= limiter_;
		}
	}

private:
	static constexpr float kGateDb = -55.0f;   // blocks quieter than this aren't speech
	static constexpr float kMinGainDb = -12.0f;
	static constexpr float kMaxGainDb = 30.0f;
	static constexpr float kCeiling = 0.891f;  // -1 dBFS

	static float dbToLin(float db) { return std::pow(10.0f, db / 20.0f); }

	double fs_ = 48000.0;
	Settings settings_;
	Biquad rumble_[kMaxChannels], box_[kMaxChannels], presence_[kMaxChannels], air_[kMaxChannels];
	float levelDb_ = -18.0f;
	float gainDb_ = 0.0f;
	double speechSeconds_ = 0.0;
	float limiter_ = 1.0f;
};
