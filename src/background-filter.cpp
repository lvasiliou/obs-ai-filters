#include "inference-worker.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>

#include <obs-module.h>
#include <graphics/image-file.h>
#include <graphics/vec2.h>
#include <graphics/vec4.h>

#define LOG(level, fmt, ...) blog(level, "[obs-ai-background] " fmt, ##__VA_ARGS__)
#define T(key) obs_module_text(key)

namespace {

enum Mode { MODE_BLUR = 0, MODE_IMAGE = 1, MODE_COLOR = 2, MODE_TRANSPARENT = 3 };

constexpr const char *kCustomModel = "custom";

struct AiBackgroundFilter {
	obs_source_t *source = nullptr;

	gs_effect_t *effect = nullptr;
	gs_eparam_t *pImage = nullptr, *pMask = nullptr, *pMatte = nullptr, *pBlurred = nullptr, *pBackground = nullptr;
	gs_eparam_t *pTapStep = nullptr, *pMaskTexel = nullptr, *pBgScale = nullptr, *pBgOffset = nullptr;
	gs_eparam_t *pBgColor = nullptr, *pEdgeLo = nullptr, *pEdgeHi = nullptr;

	gs_texrender_t *capture = nullptr; // source at full size
	gs_texrender_t *small = nullptr;   // source at model input size
	gs_texrender_t *eroded = nullptr;  // model mask with its edge pulled in
	gs_texrender_t *matte = nullptr;   // mask refined against the picture, half size
	gs_texrender_t *blurA = nullptr, *blurB = nullptr;
	gs_texrender_t *output = nullptr;
	gs_stagesurf_t *stage = nullptr;
	uint32_t stageW = 0, stageH = 0;

	gs_texture_t *activeMask = nullptr; // what the refine pass reads: maskTex or the eroded copy
	gs_texture_t *maskTex = nullptr;
	uint32_t maskW = 0, maskH = 0;
	Mask scratchMask;

	gs_image_file_ex_t bgImage = {};
	std::string bgPath;

	// Settings (touched on the video thread only)
	int mode = MODE_BLUR;
	float blurAmount = 10.0f;
	float shrink = 0.5f; // edge shrink, in mask texels
	float edgeLo = 0.4f, edgeHi = 0.6f;
	struct vec4 bgColor = {};

	// One composite per frame even if several views render the source.
	bool frameDirty = true;
	bool outputValid = false;
	bool rendering = false;

	InferenceWorker worker;
};

// ---------------------------------------------------------------- settings

std::filesystem::path fromUtf8(const std::string &s)
{
	return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

std::string toUtf8(const std::filesystem::path &p)
{
	const std::u8string u = p.u8string();
	return std::string(u.begin(), u.end());
}

std::string modelsDir()
{
	char *dir = obs_module_file("models");
	std::string out = dir ? dir : "";
	bfree(dir);
	return out;
}

std::vector<std::string> bundledModels()
{
	std::vector<std::string> names;
	const std::string dir = modelsDir();
	if (dir.empty())
		return names;
	std::error_code ec;
	for (const auto &entry : std::filesystem::directory_iterator(fromUtf8(dir), ec)) {
		if (entry.is_regular_file(ec) && entry.path().extension() == ".onnx")
			names.push_back(toUtf8(entry.path().filename()));
	}
	std::sort(names.begin(), names.end());
	return names;
}

SegmenterConfig readConfig(obs_data_t *s)
{
	SegmenterConfig cfg;
	cfg.backend = strcmp(obs_data_get_string(s, "backend"), "http") == 0 ? SegmenterConfig::Backend::Http
									       : SegmenterConfig::Backend::Onnx;

	const std::string model = obs_data_get_string(s, "model");
	if (model == kCustomModel) {
		cfg.modelPath = obs_data_get_string(s, "custom_model");
	} else if (!model.empty()) {
		// Bundled models are addressed by bare file name only.
		const std::string name = toUtf8(fromUtf8(model).filename());
		cfg.modelPath = modelsDir() + "/" + name;
	}
	cfg.device = (SegmenterConfig::Device)std::clamp<long long>(obs_data_get_int(s, "device"), 0, 3);
	cfg.norm = (SegmenterConfig::Norm)std::clamp<long long>(obs_data_get_int(s, "norm"), 0, 2);
	cfg.threads = (int)obs_data_get_int(s, "threads");

	cfg.url = obs_data_get_string(s, "http_url");
	cfg.fieldName = obs_data_get_string(s, "http_field");
	cfg.extraFields = obs_data_get_string(s, "http_extra");
	cfg.auth = (SegmenterConfig::Auth)std::clamp<long long>(obs_data_get_int(s, "http_auth"), 0, 2);
	cfg.apiKey = obs_data_get_string(s, "http_key");
	cfg.minIntervalMs = (int)obs_data_get_int(s, "http_interval");
	cfg.requestWidth = (int)obs_data_get_int(s, "http_width");
	return cfg;
}

void loadBackground(AiBackgroundFilter *f, const std::string &path)
{
	if (path == f->bgPath)
		return;
	f->bgPath = path;

	obs_enter_graphics();
	gs_image_file_ex_free(&f->bgImage);
	obs_leave_graphics();
	f->bgImage = {};

	if (path.empty())
		return;

	gs_image_file_ex_init(&f->bgImage, path.c_str(), GS_IMAGE_ALPHA_PREMULTIPLY);
	obs_enter_graphics();
	gs_image_file_ex_init_texture(&f->bgImage);
	obs_leave_graphics();

	if (!f->bgImage.loaded)
		LOG(LOG_WARNING, "could not load background image '%s'", path.c_str());
}

void filter_update(void *data, obs_data_t *s)
{
	auto *f = static_cast<AiBackgroundFilter *>(data);

	f->mode = (int)obs_data_get_int(s, "mode");
	f->blurAmount = (float)obs_data_get_double(s, "blur_amount");
	f->shrink = std::clamp((float)obs_data_get_double(s, "shrink") / 100.0f, 0.0f, 1.0f) * 2.0f;

	const float threshold = (float)obs_data_get_double(s, "threshold");
	const float softness = std::max((float)obs_data_get_double(s, "softness"), 0.02f);
	f->edgeLo = std::clamp(threshold - softness * 0.5f, 0.0f, 0.98f);
	f->edgeHi = std::clamp(threshold + softness * 0.5f, f->edgeLo + 0.01f, 1.0f);

	vec4_from_rgba(&f->bgColor, (uint32_t)obs_data_get_int(s, "bg_color"));

	loadBackground(f, f->mode == MODE_IMAGE ? obs_data_get_string(s, "bg_image") : "");

	f->worker.configure(readConfig(s), (float)obs_data_get_double(s, "smoothing"));
}

void filter_defaults(obs_data_t *s)
{
	obs_data_set_default_int(s, "mode", MODE_BLUR);
	obs_data_set_default_double(s, "blur_amount", 10.0);
	obs_data_set_default_int(s, "bg_color", 0xFF202020);
	obs_data_set_default_double(s, "threshold", 0.6);
	obs_data_set_default_double(s, "shrink", 30.0);
	obs_data_set_default_double(s, "softness", 0.15);
	obs_data_set_default_double(s, "smoothing", 0.3);

	obs_data_set_default_string(s, "backend", "onnx");
	const std::vector<std::string> models = bundledModels();
	obs_data_set_default_string(s, "model", models.empty() ? kCustomModel : models.front().c_str());
	obs_data_set_default_int(s, "device", 0);
	obs_data_set_default_int(s, "norm", 0);
	obs_data_set_default_int(s, "threads", 0);

	obs_data_set_default_string(s, "http_url", "http://localhost:7000/api/remove");
	obs_data_set_default_string(s, "http_field", "file");
	obs_data_set_default_int(s, "http_auth", 0);
	obs_data_set_default_int(s, "http_interval", 250);
	obs_data_set_default_int(s, "http_width", 512);
}

// -------------------------------------------------------------- properties

void setVisible(obs_properties_t *props, const char *name, bool visible)
{
	if (obs_property_t *p = obs_properties_get(props, name))
		obs_property_set_visible(p, visible);
}

bool onSettingsChanged(obs_properties_t *props, obs_property_t *, obs_data_t *s)
{
	const int mode = (int)obs_data_get_int(s, "mode");
	setVisible(props, "blur_amount", mode == MODE_BLUR);
	setVisible(props, "bg_image", mode == MODE_IMAGE);
	setVisible(props, "bg_color", mode == MODE_COLOR);

	const bool http = strcmp(obs_data_get_string(s, "backend"), "http") == 0;
	const bool custom = strcmp(obs_data_get_string(s, "model"), kCustomModel) == 0;
	const bool key = obs_data_get_int(s, "http_auth") != 0;

	setVisible(props, "model", !http);
	setVisible(props, "custom_model", !http && custom);
	setVisible(props, "device", !http);
	setVisible(props, "norm", !http);
	setVisible(props, "threads", !http);

	for (const char *name : {"preset_rembg", "preset_removebg", "http_url", "http_field", "http_extra",
				 "http_auth", "http_interval", "http_width", "http_note"})
		setVisible(props, name, http);
	setVisible(props, "http_key", http && key);
	return true;
}

bool applyPreset(void *data, const char *url, const char *field, const char *extra, int auth, int interval)
{
	auto *f = static_cast<AiBackgroundFilter *>(data);
	if (!f)
		return false;
	obs_data_t *s = obs_source_get_settings(f->source);
	obs_data_set_string(s, "http_url", url);
	obs_data_set_string(s, "http_field", field);
	obs_data_set_string(s, "http_extra", extra);
	obs_data_set_int(s, "http_auth", auth);
	obs_data_set_int(s, "http_interval", interval);
	obs_data_release(s);
	obs_source_update(f->source, nullptr);
	return true;
}

bool onPresetRembg(obs_properties_t *, obs_property_t *, void *data)
{
	return applyPreset(data, "http://localhost:7000/api/remove", "file", "", 0, 100);
}

bool onPresetRemoveBg(obs_properties_t *, obs_property_t *, void *data)
{
	return applyPreset(data, "https://api.remove.bg/v1.0/removebg", "image_file", "size=preview", 2, 2000);
}

bool onRefreshStatus(obs_properties_t *props, obs_property_t *, void *data)
{
	auto *f = static_cast<AiBackgroundFilter *>(data);
	obs_property_t *status = obs_properties_get(props, "status");
	if (!f || !status)
		return false;
	obs_property_set_description(status, f->worker.status().c_str());
	return true;
}

obs_properties_t *filter_properties(void *data)
{
	auto *f = static_cast<AiBackgroundFilter *>(data);
	obs_properties_t *props = obs_properties_create();
	obs_property_t *p;

	// Background
	p = obs_properties_add_list(props, "mode", T("Mode"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, T("Mode.Blur"), MODE_BLUR);
	obs_property_list_add_int(p, T("Mode.Image"), MODE_IMAGE);
	obs_property_list_add_int(p, T("Mode.Color"), MODE_COLOR);
	obs_property_list_add_int(p, T("Mode.Transparent"), MODE_TRANSPARENT);
	obs_property_set_modified_callback(p, onSettingsChanged);

	obs_properties_add_float_slider(props, "blur_amount", T("BlurAmount"), 1.0, 30.0, 0.5);
	obs_properties_add_path(props, "bg_image", T("BackgroundImage"), OBS_PATH_FILE,
				"Images (*.png *.jpg *.jpeg *.bmp *.tga *.gif *.webp);;All files (*.*)", nullptr);
	obs_properties_add_color(props, "bg_color", T("BackgroundColor"));

	// Mask
	obs_properties_add_float_slider(props, "threshold", T("Threshold"), 0.05, 0.95, 0.01);
	obs_properties_add_float_slider(props, "softness", T("Softness"), 0.02, 1.0, 0.01);
	obs_properties_add_float_slider(props, "shrink", T("Shrink"), 0.0, 100.0, 1.0);
	obs_properties_add_float_slider(props, "smoothing", T("Smoothing"), 0.0, 0.95, 0.01);

	// Engine
	p = obs_properties_add_list(props, "backend", T("Backend"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(p, T("Backend.Onnx"), "onnx");
	obs_property_list_add_string(p, T("Backend.Http"), "http");
	obs_property_set_modified_callback(p, onSettingsChanged);

	p = obs_properties_add_list(props, "model", T("Model"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	for (const std::string &name : bundledModels())
		obs_property_list_add_string(p, name.c_str(), name.c_str());
	obs_property_list_add_string(p, T("Model.Custom"), kCustomModel);
	obs_property_set_modified_callback(p, onSettingsChanged);

	obs_properties_add_path(props, "custom_model", T("CustomModel"), OBS_PATH_FILE,
				"ONNX models (*.onnx);;All files (*.*)", nullptr);

	p = obs_properties_add_list(props, "device", T("Device"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, T("Device.Auto"), (int)SegmenterConfig::Device::Auto);
	obs_property_list_add_int(p, T("Device.DirectML"), (int)SegmenterConfig::Device::DirectML);
	obs_property_list_add_int(p, T("Device.Cuda"), (int)SegmenterConfig::Device::Cuda);
	obs_property_list_add_int(p, T("Device.Cpu"), (int)SegmenterConfig::Device::Cpu);

	p = obs_properties_add_list(props, "norm", T("Norm"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, T("Norm.ZeroToOne"), (int)SegmenterConfig::Norm::ZeroToOne);
	obs_property_list_add_int(p, T("Norm.MinusOneToOne"), (int)SegmenterConfig::Norm::MinusOneToOne);
	obs_property_list_add_int(p, T("Norm.ImageNet"), (int)SegmenterConfig::Norm::ImageNet);

	obs_properties_add_int(props, "threads", T("Threads"), 0, 32, 1);

	obs_properties_add_button2(props, "preset_rembg", T("PresetRembg"), onPresetRembg, f);
	obs_properties_add_button2(props, "preset_removebg", T("PresetRemoveBg"), onPresetRemoveBg, f);
	obs_properties_add_text(props, "http_url", T("Url"), OBS_TEXT_DEFAULT);
	obs_properties_add_text(props, "http_field", T("FieldName"), OBS_TEXT_DEFAULT);
	obs_properties_add_text(props, "http_extra", T("ExtraFields"), OBS_TEXT_DEFAULT);

	p = obs_properties_add_list(props, "http_auth", T("Auth"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, T("Auth.None"), (int)SegmenterConfig::Auth::None);
	obs_property_list_add_int(p, T("Auth.Bearer"), (int)SegmenterConfig::Auth::Bearer);
	obs_property_list_add_int(p, T("Auth.XApiKey"), (int)SegmenterConfig::Auth::XApiKey);
	obs_property_set_modified_callback(p, onSettingsChanged);

	obs_properties_add_text(props, "http_key", T("ApiKey"), OBS_TEXT_PASSWORD);
	obs_properties_add_int(props, "http_interval", T("Interval"), 0, 60000, 50);
	obs_properties_add_int(props, "http_width", T("RequestWidth"), 128, 1920, 16);
	obs_properties_add_text(props, "http_note", T("HttpNote"), OBS_TEXT_INFO);

	// Status
	obs_properties_add_text(props, "status", f ? f->worker.status().c_str() : "", OBS_TEXT_INFO);
	obs_properties_add_button2(props, "refresh_status", T("RefreshStatus"), onRefreshStatus, f);

	return props;
}

// --------------------------------------------------------------- rendering

bool beginPass(gs_texrender_t *target, uint32_t w, uint32_t h)
{
	gs_texrender_reset(target);
	if (!gs_texrender_begin(target, w, h))
		return false;
	struct vec4 clear;
	vec4_zero(&clear);
	gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	return true;
}

void endPass(gs_texrender_t *target)
{
	gs_blend_state_pop();
	gs_texrender_end(target);
}

// Draws `tex` through one of our techniques into `target`.
bool runPass(AiBackgroundFilter *f, gs_texrender_t *target, uint32_t w, uint32_t h, gs_texture_t *tex,
	     const char *technique)
{
	if (!beginPass(target, w, h))
		return false;
	gs_effect_set_texture(f->pImage, tex);

	// libobs clears every effect parameter when a technique ends, so the
	// mask parameters have to be supplied again for each pass.
	struct vec2 texel;
	vec2_set(&texel, 1.0f / (float)f->maskW, 1.0f / (float)f->maskH);
	gs_effect_set_texture(f->pMask, f->activeMask);
	if (target != f->matte && target != f->eroded)
		gs_effect_set_texture(f->pMatte, gs_texrender_get_texture(f->matte));
	gs_effect_set_vec2(f->pMaskTexel, &texel);
	gs_effect_set_float(f->pEdgeLo, f->edgeLo);
	gs_effect_set_float(f->pEdgeHi, f->edgeHi);

	while (gs_effect_loop(f->effect, technique))
		gs_draw_sprite(tex, 0, w, h);
	endPass(target);
	return true;
}

bool captureSource(AiBackgroundFilter *f, obs_source_t *target, obs_source_t *parent, uint32_t w, uint32_t h)
{
	gs_texrender_reset(f->capture);
	if (!gs_texrender_begin_with_color_space(f->capture, w, h, GS_CS_SRGB))
		return false;

	struct vec4 clear;
	vec4_zero(&clear);
	gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

	const uint32_t flags = obs_source_get_output_flags(target);
	const bool custom = (flags & OBS_SOURCE_CUSTOM_DRAW) != 0;
	const bool async = (flags & OBS_SOURCE_ASYNC) != 0;
	if (target == parent && !custom && !async)
		obs_source_default_render(target);
	else
		obs_source_video_render(target);

	gs_blend_state_pop();
	gs_texrender_end(f->capture);
	return true;
}

// Downscale the captured frame to the size the backend wants, read it back
// and hand it to the worker.
void feedWorker(AiBackgroundFilter *f, gs_texture_t *captured, uint32_t w, uint32_t h)
{
	uint32_t iw = 0, ih = 0;
	if (!f->worker.wantsFrame(w, h, iw, ih) || !iw || !ih)
		return;

	gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	if (!beginPass(f->small, iw, ih))
		return;
	gs_effect_set_texture(gs_effect_get_param_by_name(def, "image"), captured);
	while (gs_effect_loop(def, "Draw"))
		gs_draw_sprite(captured, 0, iw, ih);
	endPass(f->small);

	if (!f->stage || f->stageW != iw || f->stageH != ih) {
		gs_stagesurface_destroy(f->stage);
		f->stage = gs_stagesurface_create(iw, ih, GS_BGRA);
		f->stageW = iw;
		f->stageH = ih;
	}
	if (!f->stage)
		return;

	gs_stage_texture(f->stage, gs_texrender_get_texture(f->small));

	uint8_t *ptr = nullptr;
	uint32_t linesize = 0;
	if (!gs_stagesurface_map(f->stage, &ptr, &linesize))
		return;

	Frame frame;
	frame.width = iw;
	frame.height = ih;
	frame.data.resize((size_t)iw * ih * 4);
	for (uint32_t y = 0; y < ih; y++)
		memcpy(frame.data.data() + (size_t)y * iw * 4, ptr + (size_t)y * linesize, (size_t)iw * 4);
	gs_stagesurface_unmap(f->stage);

	f->worker.submit(std::move(frame));
}

void uploadMask(AiBackgroundFilter *f)
{
	if (!f->worker.takeMask(f->scratchMask))
		return;
	const Mask &m = f->scratchMask;
	if (!m.width || !m.height)
		return;

	if (!f->maskTex || f->maskW != m.width || f->maskH != m.height) {
		gs_texture_destroy(f->maskTex);
		f->maskTex = gs_texture_create(m.width, m.height, GS_R8, 1, nullptr, GS_DYNAMIC);
		f->maskW = m.width;
		f->maskH = m.height;
	}
	if (f->maskTex)
		gs_texture_set_image(f->maskTex, m.data.data(), m.width, false);
}

bool composite(AiBackgroundFilter *f, gs_texture_t *captured, uint32_t w, uint32_t h)
{
	struct vec2 v;

	// The model's mask tends to sit a little outside the person (ears, hair);
	// pull it in before refining.
	f->activeMask = f->maskTex;
	if (f->shrink > 0.01f) {
		vec2_set(&v, f->shrink / (float)f->maskW, f->shrink / (float)f->maskH);
		gs_effect_set_vec2(f->pTapStep, &v);
		if (runPass(f, f->eroded, f->maskW, f->maskH, f->maskTex, "ErodeMask"))
			f->activeMask = gs_texrender_get_texture(f->eroded);
	}

	if (!runPass(f, f->matte, std::max<uint32_t>(w / 2, 8), std::max<uint32_t>(h / 2, 8), captured, "RefineMask"))
		return false;

	int mode = f->mode;
	if (mode == MODE_IMAGE && !(f->bgImage.loaded && f->bgImage.texture))
		mode = MODE_COLOR;

	if (mode == MODE_BLUR) {
		// Pick a downscale so the Gaussian taps stay close enough together.
		const float sigma = f->blurAmount * 2.0f * (float)h / 1080.0f;
		uint32_t ds = 2;
		float spacing = sigma / ((float)ds * 2.17f);
		while (spacing > 1.75f && ds < 16) {
			ds *= 2;
			spacing = sigma / ((float)ds * 2.17f);
		}
		const uint32_t bw = std::max<uint32_t>(w / ds, 8), bh = std::max<uint32_t>(h / ds, 8);

		vec2_set(&v, 0.25f * (float)ds / (float)w, 0.25f * (float)ds / (float)h);
		gs_effect_set_vec2(f->pTapStep, &v);
		if (!runPass(f, f->blurA, bw, bh, captured, "Prefilter"))
			return false;

		for (int i = 0; i < 2; i++) {
			const float s = i == 0 ? spacing : spacing * 0.5f;

			vec2_set(&v, s / (float)bw, 0.0f);
			gs_effect_set_vec2(f->pTapStep, &v);
			if (!runPass(f, f->blurB, bw, bh, gs_texrender_get_texture(f->blurA), "Blur"))
				return false;

			vec2_set(&v, 0.0f, s / (float)bh);
			gs_effect_set_vec2(f->pTapStep, &v);
			if (!runPass(f, f->blurA, bw, bh, gs_texrender_get_texture(f->blurB), "Blur"))
				return false;
		}

		gs_effect_set_texture(f->pBlurred, gs_texrender_get_texture(f->blurA));
		return runPass(f, f->output, w, h, captured, "CompositeBlur");
	}

	if (mode == MODE_IMAGE) {
		// "Cover" fit: fill the frame, crop the overflow.
		const float imgAspect = (float)f->bgImage.cx / (float)std::max<uint32_t>(f->bgImage.cy, 1);
		const float frameAspect = (float)w / (float)h;
		struct vec2 scale, offset;
		if (imgAspect > frameAspect)
			vec2_set(&scale, frameAspect / imgAspect, 1.0f);
		else
			vec2_set(&scale, 1.0f, imgAspect / frameAspect);
		vec2_set(&offset, (1.0f - scale.x) * 0.5f, (1.0f - scale.y) * 0.5f);
		gs_effect_set_vec2(f->pBgScale, &scale);
		gs_effect_set_vec2(f->pBgOffset, &offset);
		gs_effect_set_texture(f->pBackground, f->bgImage.texture);
		return runPass(f, f->output, w, h, captured, "CompositeImage");
	}

	if (mode == MODE_COLOR) {
		gs_effect_set_vec4(f->pBgColor, &f->bgColor);
		return runPass(f, f->output, w, h, captured, "CompositeColor");
	}

	return runPass(f, f->output, w, h, captured, "CompositeAlpha");
}

void drawResult(gs_texture_t *tex, uint32_t w, uint32_t h)
{
	gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_eparam_t *image = gs_effect_get_param_by_name(def, "image");

	const bool linear = gs_get_linear_srgb();
	const bool previous = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(linear);
	if (linear)
		gs_effect_set_texture_srgb(image, tex);
	else
		gs_effect_set_texture(image, tex);

	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
	while (gs_effect_loop(def, "Draw"))
		gs_draw_sprite(tex, 0, w, h);
	gs_blend_state_pop();

	gs_enable_framebuffer_srgb(previous);
}

void filter_render(void *data, gs_effect_t *)
{
	auto *f = static_cast<AiBackgroundFilter *>(data);

	obs_source_t *target = obs_filter_get_target(f->source);
	obs_source_t *parent = obs_filter_get_parent(f->source);
	const uint32_t w = target ? obs_source_get_base_width(target) : 0;
	const uint32_t h = target ? obs_source_get_base_height(target) : 0;

	if (!target || !parent || !w || !h || !f->effect || f->rendering) {
		obs_source_skip_video_filter(f->source);
		return;
	}

	if (f->frameDirty) {
		f->rendering = true;
		const bool captured = captureSource(f, target, parent, w, h);
		f->rendering = false;
		if (!captured) {
			obs_source_skip_video_filter(f->source);
			return;
		}
		f->frameDirty = false;
		f->outputValid = false;

		gs_texture_t *tex = gs_texrender_get_texture(f->capture);

		// Intermediate passes store sRGB-encoded values untouched.
		const bool previous = gs_framebuffer_srgb_enabled();
		gs_enable_framebuffer_srgb(false);

		feedWorker(f, tex, w, h);
		uploadMask(f);
		if (f->maskTex)
			f->outputValid = composite(f, tex, w, h);

		gs_enable_framebuffer_srgb(previous);
	}

	// Until the first mask arrives the source passes through untouched.
	gs_texture_t *result = gs_texrender_get_texture(f->outputValid ? f->output : f->capture);
	if (!result) {
		obs_source_skip_video_filter(f->source);
		return;
	}
	drawResult(result, w, h);
}

void filter_tick(void *data, float)
{
	static_cast<AiBackgroundFilter *>(data)->frameDirty = true;
}

// --------------------------------------------------------------- lifecycle

void filter_destroy(void *data)
{
	auto *f = static_cast<AiBackgroundFilter *>(data);

	obs_enter_graphics();
	gs_texrender_destroy(f->capture);
	gs_texrender_destroy(f->small);
	gs_texrender_destroy(f->eroded);
	gs_texrender_destroy(f->matte);
	gs_texrender_destroy(f->blurA);
	gs_texrender_destroy(f->blurB);
	gs_texrender_destroy(f->output);
	gs_stagesurface_destroy(f->stage);
	gs_texture_destroy(f->maskTex);
	gs_image_file_ex_free(&f->bgImage);
	gs_effect_destroy(f->effect);
	obs_leave_graphics();

	delete f; // joins the worker thread
}

void *filter_create(obs_data_t *settings, obs_source_t *source)
{
	auto *f = new AiBackgroundFilter();
	f->source = source;

	char *path = obs_module_file("effects/ai-background.effect");
	obs_enter_graphics();
	if (path) {
		char *error = nullptr;
		f->effect = gs_effect_create_from_file(path, &error);
		if (!f->effect)
			LOG(LOG_ERROR, "failed to load effect: %s", error ? error : "(unknown)");
		bfree(error);
	} else {
		LOG(LOG_ERROR, "effects/ai-background.effect not found in the plugin data folder");
	}

	if (f->effect) {
		f->pImage = gs_effect_get_param_by_name(f->effect, "image");
		f->pMask = gs_effect_get_param_by_name(f->effect, "mask");
		f->pMatte = gs_effect_get_param_by_name(f->effect, "matte");
		f->pBlurred = gs_effect_get_param_by_name(f->effect, "blurred");
		f->pBackground = gs_effect_get_param_by_name(f->effect, "background");
		f->pTapStep = gs_effect_get_param_by_name(f->effect, "tap_step");
		f->pMaskTexel = gs_effect_get_param_by_name(f->effect, "mask_texel");
		f->pBgScale = gs_effect_get_param_by_name(f->effect, "bg_scale");
		f->pBgOffset = gs_effect_get_param_by_name(f->effect, "bg_offset");
		f->pBgColor = gs_effect_get_param_by_name(f->effect, "bg_color");
		f->pEdgeLo = gs_effect_get_param_by_name(f->effect, "edge_lo");
		f->pEdgeHi = gs_effect_get_param_by_name(f->effect, "edge_hi");
	}

	f->capture = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->small = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	f->eroded = gs_texrender_create(GS_R8, GS_ZS_NONE);
	f->matte = gs_texrender_create(GS_R8, GS_ZS_NONE);
	f->blurA = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	f->blurB = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	f->output = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
	obs_leave_graphics();
	bfree(path);

	filter_update(f, settings);
	return f;
}

const char *filter_name(void *)
{
	return T("FilterName");
}

uint32_t filter_width(void *data)
{
	obs_source_t *target = obs_filter_get_target(static_cast<AiBackgroundFilter *>(data)->source);
	return target ? obs_source_get_base_width(target) : 0;
}

uint32_t filter_height(void *data)
{
	obs_source_t *target = obs_filter_get_target(static_cast<AiBackgroundFilter *>(data)->source);
	return target ? obs_source_get_base_height(target) : 0;
}

enum gs_color_space filter_color_space(void *, size_t, const enum gs_color_space *)
{
	return GS_CS_SRGB;
}

} // namespace

void register_ai_background_filter()
{
	struct obs_source_info info = {};
	info.id = "ai_background_filter";
	info.type = OBS_SOURCE_TYPE_FILTER;
	info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_SRGB;
	info.get_name = filter_name;
	info.create = filter_create;
	info.destroy = filter_destroy;
	info.update = filter_update;
	info.get_defaults = filter_defaults;
	info.get_properties = filter_properties;
	info.video_render = filter_render;
	info.video_tick = filter_tick;
	info.get_width = filter_width;
	info.get_height = filter_height;
	info.video_get_color_space = filter_color_space;
	obs_register_source(&info);
}
