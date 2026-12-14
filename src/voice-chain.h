#pragma once

// The "studio" part of the Studio Filter: what a channel strip does to a
// voice after noise removal. Voice EQ, slow automatic levelling to a target
// loudness, a compressor, a de-esser (Podcast style) and a peak limiter.
// Header-only and free of OBS types so it can be tested on its own.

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

	enum class Style {
		Natural, // clean and even, light touch
		Podcast, // warm, close and dense: the "radio voice"
	};

	struct Settings {
		Style style = Style::Natural;
		float tone = 0.5f;       // 0..1, how strongly the style's EQ and compression apply
		float room = 0.5f;       // 0..1, how hard quiet tails (room echo) are pushed down
		bool autoLevel = true;
		float targetDb = -18.0f; // speech level the auto leveller aims for (dBFS RMS)
		bool operator==(const Settings &) const = default;
	};

	void configure(double sampleRate, const Settings &s)
	{
		fs_ = sampleRate;
		settings_ = s;
		const double t = std::clamp(s.tone, 0.0f, 1.0f);
		const bool podcast = s.style == Style::Podcast;

		for (size_t c = 0; c < kMaxChannels; c++) {
			if (podcast) {
				rumble_[c].setHighPass(fs_, 70.0, 0.707);
				warmth_[c].setPeak(fs_, 130.0, 0.8, 5.0 * t);    // chest, "close to the mic"
				box_[c].setPeak(fs_, 350.0, 1.0, -8.0 * t);      // boxy low-mids
				presence_[c].setPeak(fs_, 4500.0, 0.8, 5.0 * t); // intelligibility
				air_[c].setHighShelf(fs_, 10000.0, 6.0 * t);
			} else {
				rumble_[c].setHighPass(fs_, 80.0, 0.707);
				warmth_[c].setPeak(fs_, 130.0, 0.8, 0.0);
				box_[c].setPeak(fs_, 320.0, 0.9, -7.0 * t);
				presence_[c].setPeak(fs_, 3800.0, 0.8, 4.0 * t);
				air_[c].setHighShelf(fs_, 9000.0, 5.0 * t);
			}
		}

		// Compressor. The auto leveller has already put average speech at
		// the target, so the threshold is set relative to it. The style
		// amount scales it from barely there to full strength.
		const float tf = (float)t;
		if (podcast) {
			// Dense and forward: fast attack, firm ratio, generous makeup.
			compThresholdDb_ = s.targetDb + lerp(4.0f, -4.0f, tf);
			compRatio_ = lerp(2.0f, 5.0f, tf);
			compMakeupDb_ = lerp(2.5f, 9.0f, tf);
			compAttack_ = coef(0.001);
			compRelease_ = coef(0.100);
		} else {
			compThresholdDb_ = s.targetDb + lerp(8.0f, 3.0f, tf);
			compRatio_ = lerp(1.5f, 3.0f, tf);
			compMakeupDb_ = lerp(0.5f, 2.0f, tf);
			compAttack_ = coef(0.004);
			compRelease_ = coef(0.140);
		}

		// Downward expander: what is left of the room after noise removal
		// sits well below the voice, and compression would lift it back up.
		const float r = std::clamp(s.room, 0.0f, 1.0f);
		expSlope_ = 1.4f * r;
		expMaxDb_ = 30.0f * r;
		expAttack_ = coef(0.002);
		expRelease_ = coef(0.090);

		deEss_ = podcast;
		splitCoef_ = (float)(1.0 - std::exp(-2.0 * 3.14159265358979 * 5500.0 / fs_));
		essAttack_ = coef(0.001);
		essRelease_ = coef(0.060);
		limiterRelease_ = coef(0.150);
	}

	void reset()
	{
		for (size_t c = 0; c < kMaxChannels; c++) {
			rumble_[c].reset();
			warmth_[c].reset();
			box_[c].reset();
			presence_[c].reset();
			air_[c].reset();
			splitLow_[c] = 0.0f;
		}
		levelDb_ = settings_.targetDb;
		gainDb_ = 0.0f;
		speechSeconds_ = 0.0;
		warmupSeconds_ = 0.0;
		lowSeconds_ = 0.0;
		compEnv_ = 0.0f;
		expEnv_ = 0.0f;
		essHigh_ = essFull_ = 0.0f;
		essGain_ = 1.0f;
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
		const bool eq = settings_.tone > 0.0f;
		for (size_t c = 0; c < channels; c++) {
			float *x = ch[c];
			for (size_t i = 0; i < n; i++) {
				float v = rumble_[c].process(x[i]);
				if (eq)
					v = air_[c].process(
						presence_[c].process(box_[c].process(warmth_[c].process(v))));
				x[i] = v;
			}
		}

		// 2. Auto level. Deliberately slow: it sets the overall volume the
		// way a hand on a fader would, and leaves word-to-word evening out
		// to the compressor. Silence is ignored so pauses don't pull it up.
		// The level is tracked even when auto level is off, because the
		// expander needs to know where the voice sits.
		float targetGainDb = 0.0f;
		{
			double sum = 0.0;
			for (size_t c = 0; c < channels; c++)
				for (size_t i = 0; i < n; i++)
					sum += (double)ch[c][i] * ch[c][i];
			const float blockDb = (float)(10.0 * std::log10(sum / (double)(n * channels) + 1e-12));
			const double dt = (double)n / fs_;

			// The noise model needs a moment to settle after a reset and
			// lets room noise through meanwhile; don't mistake it for speech.
			warmupSeconds_ += dt;
			if (blockDb > kGateDb && warmupSeconds_ > 0.6) {
				double tau;
				if (speechSeconds_ == 0.0)
					levelDb_ = blockDb; // start from what is actually there

				// Track how long everything has been well below the level:
				// a few seconds of that means the speaker really got
				// quieter, not that there was a gap between words.
				if (blockDb > levelDb_ - kSpeechWindowDb)
					lowSeconds_ = 0.0;
				else
					lowSeconds_ += dt;

				if (speechSeconds_ < 1.0)
					// Find the level quickly when speech first starts, but
					// lean towards the loud syllables so a trailing quiet
					// one doesn't leave the estimate low.
					tau = blockDb > levelDb_ ? 0.1 : 1.5;
				else if (blockDb > levelDb_ + kJumpDb)
					tau = 0.3; // clearly louder than before (moved closer, raised voice)
				else if (blockDb > levelDb_)
					tau = 4.0;
				else if (blockDb > levelDb_ - kSpeechWindowDb)
					tau = 12.0;
				else if (lowSeconds_ < 3.0)
					tau = 40.0; // word gaps and breaths: barely count, so they
						    // can't drag the level down and cause a dip
				else
					tau = 1.5;
				levelDb_ += (float)(1.0 - std::exp(-dt / tau)) * (blockDb - levelDb_);
				speechSeconds_ += dt;
			}
			if (settings_.autoLevel)
				targetGainDb = std::clamp(settings_.targetDb - levelDb_, kMinGainDb, kMaxGainDb);
		}

		const float g0 = dbToLin(gainDb_), g1 = dbToLin(targetGainDb);
		gainDb_ = targetGainDb;
		const float makeup = dbToLin(compMakeupDb_);

		for (size_t i = 0; i < n; i++) {
			const float g = g0 + (g1 - g0) * (float)(i + 1) / (float)n;
			float peak = 0.0f;
			for (size_t c = 0; c < channels; c++) {
				ch[c][i] *= g;
				peak = std::max(peak, std::fabs(ch[c][i]));
			}

			// 3. Expander: turn down whatever is far below the voice.
			if (expSlope_ > 0.0f && speechSeconds_ > 0.0) {
				expEnv_ += (peak > expEnv_ ? expAttack_ : expRelease_) * (peak - expEnv_);
				const float below = (levelDb_ + targetGainDb - kExpWindowDb) - linToDb(expEnv_);
				if (below > 0.0f) {
					const float e = dbToLin(-std::min(below * expSlope_, expMaxDb_));
					for (size_t c = 0; c < channels; c++)
						ch[c][i] *= e;
					peak *= e;
				}
			}

			// 4. Compressor (soft knee, channels linked).
			compEnv_ += (peak > compEnv_ ? compAttack_ : compRelease_) * (peak - compEnv_);
			const float over = linToDb(compEnv_) - compThresholdDb_;
			float reduceDb = 0.0f;
			if (over >= kKneeDb * 0.5f)
				reduceDb = over * (1.0f - 1.0f / compRatio_);
			else if (over > -kKneeDb * 0.5f)
				reduceDb = (1.0f - 1.0f / compRatio_) * (over + kKneeDb * 0.5f) *
					   (over + kKneeDb * 0.5f) / (2.0f * kKneeDb);
			const float comp = dbToLin(-reduceDb) * makeup;

			// 5. De-esser: when the top band dominates (an "s"), turn
			// just that band down.
			float high = 0.0f, full = 0.0f;
			for (size_t c = 0; c < channels; c++) {
				float v = ch[c][i] * comp;
				if (deEss_) {
					splitLow_[c] += splitCoef_ * (v - splitLow_[c]);
					const float hi = v - splitLow_[c];
					high = std::max(high, std::fabs(hi));
					full = std::max(full, std::fabs(v));
					scratch_[c] = hi;
				}
				ch[c][i] = v;
			}
			if (deEss_) {
				essHigh_ += (high > essHigh_ ? essAttack_ : essRelease_) * (high - essHigh_);
				essFull_ += (full > essFull_ ? essAttack_ : essRelease_) * (full - essFull_);
				float want = 1.0f;
				if (essHigh_ > 0.003f && essHigh_ > kEssRatio * essFull_)
					want = std::max(kEssRatio * essFull_ / essHigh_, kEssFloor);
				essGain_ += 0.02f * (want - essGain_);
				for (size_t c = 0; c < channels; c++)
					ch[c][i] -= scratch_[c] * (1.0f - essGain_);
			}

			// 6. Peak limiter (instant attack, channels linked).
			peak = 0.0f;
			for (size_t c = 0; c < channels; c++)
				peak = std::max(peak, std::fabs(ch[c][i]));
			const float needed = peak * limiter_ > kCeiling ? kCeiling / peak : 1.0f;
			if (needed < limiter_)
				limiter_ = needed;
			else
				limiter_ += limiterRelease_ * (1.0f - limiter_);
			if (limiter_ < 0.9999f)
				for (size_t c = 0; c < channels; c++)
					ch[c][i] *= limiter_;
		}
	}

private:
	static constexpr float kGateDb = -55.0f; // blocks quieter than this aren't speech
	static constexpr float kSpeechWindowDb = 12.0f; // blocks within this of the level are "speech"
	static constexpr float kJumpDb = 7.0f;          // this far above the level is a real change
	static constexpr float kMinGainDb = -12.0f;
	static constexpr float kMaxGainDb = 30.0f;
	static constexpr float kKneeDb = 8.0f;
	static constexpr float kExpWindowDb = 10.0f; // peaks this far below the speech level start being turned down
	static constexpr float kCeiling = 0.891f; // -1 dBFS
	static constexpr float kEssRatio = 0.5f;  // top band above this share of the signal counts as sibilance
	static constexpr float kEssFloor = 0.4f;  // at most 8 dB off the top band

	static float dbToLin(float db) { return std::pow(10.0f, db / 20.0f); }
	static float linToDb(float lin) { return 20.0f * std::log10(lin + 1e-9f); }
	static float lerp(float a, float b, float t) { return a + (b - a) * t; }
	float coef(double seconds) const { return (float)(1.0 - std::exp(-1.0 / (seconds * fs_))); }

	double fs_ = 48000.0;
	Settings settings_;
	Biquad rumble_[kMaxChannels], warmth_[kMaxChannels], box_[kMaxChannels], presence_[kMaxChannels],
		air_[kMaxChannels];

	float levelDb_ = -18.0f;
	float gainDb_ = 0.0f;
	double speechSeconds_ = 0.0;
	double warmupSeconds_ = 0.0;
	double lowSeconds_ = 0.0;

	float compThresholdDb_ = -11.0f, compRatio_ = 2.5f, compMakeupDb_ = 0.0f;
	float compAttack_ = 0.0f, compRelease_ = 0.0f, compEnv_ = 0.0f;

	float expSlope_ = 0.0f, expMaxDb_ = 0.0f, expAttack_ = 0.0f, expRelease_ = 0.0f, expEnv_ = 0.0f;

	bool deEss_ = false;
	float splitCoef_ = 0.0f, splitLow_[kMaxChannels] = {}, scratch_[kMaxChannels] = {};
	float essAttack_ = 0.0f, essRelease_ = 0.0f, essHigh_ = 0.0f, essFull_ = 0.0f, essGain_ = 1.0f;

	float limiterRelease_ = 0.0f, limiter_ = 1.0f;
};
