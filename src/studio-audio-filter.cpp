// "Studio Filter": AI voice clean-up for microphones. Removes background
// noise and room reverb with a streaming DeepFilterNet3 ONNX model.

#include "speech-enhancer.h"
#include "voice-chain.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

#include <obs-module.h>
#include <media-io/audio-io.h>

#define LOG(level, fmt, ...) blog(level, "[obs-ai-studio-filter] " fmt, ##__VA_ARGS__)
#define T(key) obs_module_text(key)

namespace {

enum ChannelMode { CH_MIX = 0, CH_SEPARATE = 1, CH_LEFT = 2, CH_RIGHT = 3 };

constexpr const char *kModelFile = "audio-models/deepfilternet3.onnx";

// Fixed delay so the untouched signal lines up with the model's output when
// the two are mixed.
class DelayLine {
public:
	void resize(size_t samples)
	{
		buf_.assign(samples, 0.0f);
		pos_ = 0;
	}

	float push(float in)
	{
		if (buf_.empty())
			return in;
		const float out = buf_[pos_];
		buf_[pos_] = in;
		pos_ = (pos_ + 1) % buf_.size();
		return out;
	}

private:
	std::vector<float> buf_;
	size_t pos_ = 0;
};

struct PacketInfo {
	uint32_t frames;
	uint64_t timestamp;
};

struct StudioFilter {
	obs_source_t *source = nullptr;

	std::mutex mutex; // update() runs on the UI thread, filter_audio() on the audio thread

	// Settings
	float strength = 1.0f;
	int channelMode = 0; // ChannelMode
	bool separate = false;
	VoiceChain::Settings chainSettings;

	// Voice EQ, auto level and limiter, applied after noise removal
	VoiceChain chain;

	// Smoothed signal power before and after noise removal, for the readout
	double powerIn = 0.0, powerOut = 0.0;

	// Engine
	std::vector<std::unique_ptr<SpeechEnhancer>> engines; // 1 (mono mix) or one per channel
	std::string modelPath;
	std::string status;
	bool failed = false;
	uint32_t sampleRate = 0;
	size_t channels = 0;
	int frame = 0;
	uint64_t delayNs = 0;

	// Streaming state
	std::vector<float> in[MAX_AUDIO_CHANNELS];
	std::vector<float> out[MAX_AUDIO_CHANNELS];
	DelayLine dry[MAX_AUDIO_CHANNELS];
	std::deque<PacketInfo> packets;
	std::vector<float> hop[MAX_AUDIO_CHANNELS], wet[MAX_AUDIO_CHANNELS], mono;
	std::vector<float> outPacket[MAX_AUDIO_CHANNELS];
	struct obs_audio_data outAudio = {};
};

void clearStream(StudioFilter *f)
{
	for (size_t c = 0; c < MAX_AUDIO_CHANNELS; c++) {
		f->in[c].clear();
		f->out[c].clear();
		f->dry[c].resize(f->engines.empty() ? 0 : (size_t)f->engines[0]->delaySamples());
	}
	f->packets.clear();
	for (auto &e : f->engines)
		e->reset();
	f->chain.reset();
	f->powerIn = f->powerOut = 0.0;
}

// Caller holds the mutex.
void rebuildEngines(StudioFilter *f)
{
	audio_t *audio = obs_get_audio();
	f->sampleRate = audio ? audio_output_get_sample_rate(audio) : 0;
	f->channels = audio ? std::min<size_t>(audio_output_get_channels(audio), MAX_AUDIO_CHANNELS) : 0;
	f->engines.clear();
	f->failed = false;

	if (f->sampleRate != (uint32_t)SpeechEnhancer::kSampleRate) {
		f->status = "Inactive: this filter needs OBS audio at 48 kHz (Settings > Audio > Sample Rate). "
			    "Audio is passing through unchanged.";
		LOG(LOG_WARNING, "%s", f->status.c_str());
		clearStream(f);
		return;
	}

	const size_t count = f->separate ? std::max<size_t>(f->channels, 1) : 1;
	try {
		if (f->modelPath.empty())
			throw std::runtime_error("model file audio-models/deepfilternet3.onnx is missing");
		for (size_t i = 0; i < count; i++)
			f->engines.push_back(createSpeechEnhancer(f->modelPath));

		f->frame = f->engines[0]->frameSize();
		f->delayNs = (uint64_t)f->engines[0]->delaySamples() * 1000000000ULL / f->sampleRate;
		f->mono.resize((size_t)f->frame);
		for (size_t c = 0; c < MAX_AUDIO_CHANNELS; c++) {
			f->hop[c].resize((size_t)f->frame);
			f->wet[c].resize((size_t)f->frame);
		}
		f->status = "Running: DeepFilterNet3 on CPU, " + std::to_string(count) +
			    (count == 1 ? " instance" : " instances") + ", " +
			    std::to_string(f->delayNs / 1000000) + " ms delay (compensated)";
		LOG(LOG_INFO, "%s", f->status.c_str());
	} catch (const std::exception &e) {
		f->engines.clear();
		f->failed = true;
		f->status = std::string("Error: ") + e.what() + ". Audio is passing through unchanged.";
		LOG(LOG_ERROR, "%s", f->status.c_str());
	}
	clearStream(f);
}

void processHop(StudioFilter *f, size_t channels)
{
	const size_t n = (size_t)f->frame;

	for (size_t c = 0; c < channels; c++)
		memcpy(f->hop[c].data(), f->in[c].data(), n * sizeof(float));

	if (f->engines.size() > 1) {
		for (size_t c = 0; c < channels; c++)
			f->engines[std::min(c, f->engines.size() - 1)]->process(f->hop[c].data(), f->wet[c].data());
	} else {
		// Clean one mono signal and share it: a microphone carries the
		// same voice on every channel. Summing the capsules of a mic
		// array can dull the top end, so a single channel can be picked.
		if (f->channelMode == CH_LEFT || f->channelMode == CH_RIGHT) {
			const size_t pick = f->channelMode == CH_RIGHT ? std::min<size_t>(1, channels - 1) : 0;
			memcpy(f->mono.data(), f->hop[pick].data(), n * sizeof(float));
		} else {
			std::fill(f->mono.begin(), f->mono.end(), 0.0f);
			for (size_t c = 0; c < channels; c++)
				for (size_t i = 0; i < n; i++)
					f->mono[i] += f->hop[c][i];
			const float scale = 1.0f / (float)channels;
			for (size_t i = 0; i < n; i++)
				f->mono[i] *= scale;
		}

		f->engines[0]->process(f->mono.data(), f->wet[0].data());
		for (size_t c = 1; c < channels; c++)
			memcpy(f->wet[c].data(), f->wet[0].data(), n * sizeof(float));
	}

	const float s = f->strength;
	const bool single = f->channelMode == CH_LEFT || f->channelMode == CH_RIGHT;
	float *block[MAX_AUDIO_CHANNELS] = {};
	double sumIn = 0.0, sumOut = 0.0;
	for (size_t c = 0; c < channels; c++) {
		const size_t old = f->out[c].size();
		f->out[c].resize(old + n);
		float *dst = f->out[c].data() + old;
		for (size_t i = 0; i < n; i++) {
			// In single-channel modes the untouched signal comes from
			// the picked channel too, so every output channel matches.
			const float delayed = f->dry[c].push(single ? f->mono[i] : f->hop[c][i]);
			dst[i] = delayed + (f->wet[c][i] - delayed) * s;
			sumIn += (double)delayed * delayed;
			sumOut += (double)dst[i] * dst[i];
		}
		block[c] = dst;
		f->in[c].erase(f->in[c].begin(), f->in[c].begin() + (ptrdiff_t)n);
	}

	// About one second of averaging.
	const double k = 0.01;
	f->powerIn += k * (sumIn / (double)(n * channels) - f->powerIn);
	f->powerOut += k * (sumOut / (double)(n * channels) - f->powerOut);

	f->chain.process(block, channels, n);
}

struct obs_audio_data *filter_audio(void *data, struct obs_audio_data *audio)
{
	auto *f = static_cast<StudioFilter *>(data);
	std::lock_guard<std::mutex> lock(f->mutex);

	if (f->engines.empty() || !audio->frames)
		return audio;

	size_t channels = 0;
	while (channels < f->channels && audio->data[channels])
		channels++;
	if (!channels)
		return audio;

	f->packets.push_back({audio->frames, audio->timestamp});
	for (size_t c = 0; c < channels; c++) {
		const float *src = reinterpret_cast<const float *>(audio->data[c]);
		f->in[c].insert(f->in[c].end(), src, src + audio->frames);
	}

	try {
		while (f->in[0].size() >= (size_t)f->frame)
			processHop(f, channels);
	} catch (const std::exception &e) {
		f->engines.clear();
		f->failed = true;
		f->status = std::string("Error: ") + e.what() + ". Audio is passing through unchanged.";
		LOG(LOG_ERROR, "%s", f->status.c_str());
		clearStream(f);
		return audio;
	}

	// Hand audio back in the same packet sizes it arrived in.
	const PacketInfo info = f->packets.front();
	if (f->out[0].size() < info.frames)
		return nullptr;
	f->packets.pop_front();

	f->outAudio = {};
	for (size_t c = 0; c < channels; c++) {
		f->outPacket[c].assign(f->out[c].begin(), f->out[c].begin() + info.frames);
		f->out[c].erase(f->out[c].begin(), f->out[c].begin() + info.frames);
		f->outAudio.data[c] = reinterpret_cast<uint8_t *>(f->outPacket[c].data());
	}
	f->outAudio.frames = info.frames;
	// The samples are the model's look-ahead late; shift the timestamp back
	// so the audio stays in sync with video.
	f->outAudio.timestamp = info.timestamp > f->delayNs ? info.timestamp - f->delayNs : 0;
	return &f->outAudio;
}

void filter_update(void *data, obs_data_t *s)
{
	auto *f = static_cast<StudioFilter *>(data);
	std::lock_guard<std::mutex> lock(f->mutex);

	f->strength = std::clamp((float)obs_data_get_double(s, "strength") / 100.0f, 0.0f, 1.0f);

	VoiceChain::Settings chain;
	chain.style = obs_data_get_int(s, "style") == 1 ? VoiceChain::Style::Podcast : VoiceChain::Style::Natural;
	chain.tone = std::clamp((float)obs_data_get_double(s, "tone") / 100.0f, 0.0f, 1.0f);
	chain.room = std::clamp((float)obs_data_get_double(s, "room") / 100.0f, 0.0f, 1.0f);
	chain.autoLevel = obs_data_get_bool(s, "auto_level");
	chain.targetDb = std::clamp((float)obs_data_get_double(s, "target_level"), -36.0f, -6.0f);
	f->chainSettings = chain;
	f->chain.configure(SpeechEnhancer::kSampleRate, chain);

	f->channelMode = (int)std::clamp<long long>(obs_data_get_int(s, "channel_mode"), 0, 3);
	const bool separate = f->channelMode == CH_SEPARATE;
	audio_t *audio = obs_get_audio();
	const uint32_t rate = audio ? audio_output_get_sample_rate(audio) : 0;
	if (separate != f->separate || rate != f->sampleRate || (f->engines.empty() && !f->failed && f->status.empty())) {
		f->separate = separate;
		rebuildEngines(f);
	}
}

void *filter_create(obs_data_t *settings, obs_source_t *source)
{
	auto *f = new StudioFilter();
	f->source = source;

	char *path = obs_module_file(kModelFile);
	if (path)
		f->modelPath = path;
	bfree(path);

	filter_update(f, settings);
	return f;
}

void filter_destroy(void *data)
{
	delete static_cast<StudioFilter *>(data);
}

void filter_defaults(obs_data_t *s)
{
	obs_data_set_default_double(s, "strength", 95.0);
	obs_data_set_default_int(s, "style", 0);
	obs_data_set_default_int(s, "channel_mode", CH_MIX);
	obs_data_set_default_double(s, "tone", 50.0);
	obs_data_set_default_double(s, "room", 50.0);
	obs_data_set_default_bool(s, "auto_level", true);
	obs_data_set_default_double(s, "target_level", -18.0);
}

// Caller holds the mutex. Status plus what the filter is doing right now.
std::string describe(StudioFilter *f)
{
	std::string text = f->status;
	if (f->engines.empty())
		return text;
	if (f->powerIn < 1e-10) {
		text += "\nNo audio is reaching this filter. Is it on the source your microphone is on?";
		return text;
	}
	char buf[160];
	const double reduction = 10.0 * std::log10(f->powerIn / (f->powerOut + 1e-12));
	snprintf(buf, sizeof(buf), "\nLast second: input %.0f dBFS, noise removal took off %.1f dB, auto level %+.1f dB",
		 10.0 * std::log10(f->powerIn), reduction, f->chainSettings.autoLevel ? f->chain.currentGainDb() : 0.0f);
	return text + buf;
}

bool onRefreshStatus(obs_properties_t *props, obs_property_t *, void *data)
{
	auto *f = static_cast<StudioFilter *>(data);
	obs_property_t *status = obs_properties_get(props, "status");
	if (!f || !status)
		return false;
	std::lock_guard<std::mutex> lock(f->mutex);
	obs_property_set_description(status, describe(f).c_str());
	return true;
}

obs_properties_t *filter_properties(void *data)
{
	auto *f = static_cast<StudioFilter *>(data);
	obs_properties_t *props = obs_properties_create();

	obs_property_t *p = obs_properties_add_float_slider(props, "strength", T("Studio.Strength"), 0.0, 100.0, 1.0);
	obs_property_float_set_suffix(p, " %");
	p = obs_properties_add_list(props, "style", T("Studio.Style"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, T("Studio.Style.Natural"), 0);
	obs_property_list_add_int(p, T("Studio.Style.Podcast"), 1);

	p = obs_properties_add_float_slider(props, "tone", T("Studio.Tone"), 0.0, 100.0, 1.0);
	obs_property_float_set_suffix(p, " %");
	p = obs_properties_add_float_slider(props, "room", T("Studio.Room"), 0.0, 100.0, 1.0);
	obs_property_float_set_suffix(p, " %");
	obs_properties_add_bool(props, "auto_level", T("Studio.AutoLevel"));
	p = obs_properties_add_float_slider(props, "target_level", T("Studio.TargetLevel"), -36.0, -6.0, 0.5);
	obs_property_float_set_suffix(p, " dB");

	p = obs_properties_add_list(props, "channel_mode", T("Studio.Channels"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, T("Studio.Channels.Mix"), CH_MIX);
	obs_property_list_add_int(p, T("Studio.Channels.Left"), CH_LEFT);
	obs_property_list_add_int(p, T("Studio.Channels.Right"), CH_RIGHT);
	obs_property_list_add_int(p, T("Studio.Channels.Separate"), CH_SEPARATE);

	std::string status;
	if (f) {
		std::lock_guard<std::mutex> lock(f->mutex);
		status = describe(f);
	}
	obs_properties_add_text(props, "status", status.c_str(), OBS_TEXT_INFO);
	obs_properties_add_button2(props, "refresh_status", T("RefreshStatus"), onRefreshStatus, f);
	return props;
}

const char *filter_name(void *)
{
	return T("Studio.FilterName");
}

} // namespace

void register_studio_audio_filter()
{
	struct obs_source_info info = {};
	info.id = "ai_studio_audio_filter";
	info.type = OBS_SOURCE_TYPE_FILTER;
	info.output_flags = OBS_SOURCE_AUDIO;
	info.get_name = filter_name;
	info.create = filter_create;
	info.destroy = filter_destroy;
	info.update = filter_update;
	info.get_defaults = filter_defaults;
	info.get_properties = filter_properties;
	info.filter_audio = filter_audio;
	obs_register_source(&info);
}
