#include <obs-module.h>

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-ai-background", "en-US")

void register_ai_background_filter();
void register_studio_audio_filter();

MODULE_EXPORT const char *obs_module_name(void)
{
	return "AI Background";
}

MODULE_EXPORT const char *obs_module_description(void)
{
	return "AI background blur/replacement for video and AI voice clean-up for audio, using ONNX Runtime";
}

bool obs_module_load(void)
{
	register_ai_background_filter();
	register_studio_audio_filter();
	blog(LOG_INFO, "[obs-ai-background] loaded, version %s", PLUGIN_VERSION);
	return true;
}
