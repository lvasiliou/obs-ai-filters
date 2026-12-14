// HTTP segmentation backend.
//
// Each frame is JPEG-encoded and POSTed as multipart/form-data. The response
// must be an image (PNG/JPEG/WebP...) of the cut-out or of the mask itself:
// if it carries an alpha channel the alpha becomes the mask, otherwise its
// luminance does. That contract matches `rembg s`, remove.bg and most
// "background removal" endpoints, local or hosted.

#include "segmenter.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>

#include <windows.h>
#include <winhttp.h>
#include <objbase.h>
#include <wincodec.h>
#include <shlwapi.h>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;

namespace {

constexpr size_t kMaxResponseBytes = 32u * 1024u * 1024u;
constexpr UINT kMaxImageDim = 4096;

std::wstring widen(const std::string &utf8)
{
	if (utf8.empty())
		return {};
	int len = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), nullptr, 0);
	std::wstring out(len, L'\0');
	MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), out.data(), len);
	return out;
}

void check(HRESULT hr, const char *what)
{
	if (FAILED(hr))
		throw std::runtime_error(std::string(what) + " failed (HRESULT " + std::to_string((unsigned long)hr) +
					 ")");
}

[[noreturn]] void throwWinHttp(const char *what)
{
	throw std::runtime_error(std::string(what) + " failed (WinHTTP error " + std::to_string(GetLastError()) + ")");
}

bool isLoopback(const std::wstring &host)
{
	return _wcsicmp(host.c_str(), L"localhost") == 0 || host == L"127.0.0.1" || host == L"::1" ||
	       host == L"[::1]";
}

struct ComInit {
	bool owned;
	ComInit() : owned(SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) {}
	~ComInit()
	{
		if (owned)
			CoUninitialize();
	}
};

class HttpSegmenter final : public Segmenter {
public:
	explicit HttpSegmenter(const SegmenterConfig &cfg) : cfg_(cfg)
	{
		if (cfg.url.empty())
			throw std::runtime_error("no server URL configured");

		const std::wstring url = widen(cfg.url);
		wchar_t host[256] = {}, path[2048] = {}, extra[2048] = {};
		URL_COMPONENTS uc = {};
		uc.dwStructSize = sizeof(uc);
		uc.lpszHostName = host;
		uc.dwHostNameLength = ARRAYSIZE(host);
		uc.lpszUrlPath = path;
		uc.dwUrlPathLength = ARRAYSIZE(path);
		uc.lpszExtraInfo = extra;
		uc.dwExtraInfoLength = ARRAYSIZE(extra);
		if (!WinHttpCrackUrl(url.c_str(), 0, 0, &uc))
			throw std::runtime_error("invalid URL: " + cfg.url);

		secure_ = uc.nScheme == INTERNET_SCHEME_HTTPS;
		host_ = host;
		path_ = std::wstring(path) + extra;
		if (path_.empty())
			path_ = L"/";

		hasKey_ = cfg.auth != SegmenterConfig::Auth::None && !cfg.apiKey.empty();
		if (hasKey_ && !secure_ && !isLoopback(host_))
			throw std::runtime_error(
				"refusing to send an API key over unencrypted http:// to a non-local host; use https://");

		session_ = WinHttpOpen(L"obs-ai-background/" PLUGIN_VERSION, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
				       WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
		if (!session_)
			throwWinHttp("WinHttpOpen");
		WinHttpSetTimeouts(session_, 3000, 3000, 8000, 10000);

		connect_ = WinHttpConnect(session_, host_.c_str(), uc.nPort, 0);
		if (!connect_) {
			WinHttpCloseHandle(session_);
			throwWinHttp("WinHttpConnect");
		}

		check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic_)),
		      "creating the WIC factory");
	}

	~HttpSegmenter() override
	{
		cancel();
		wic_.Reset();
		if (connect_)
			WinHttpCloseHandle(connect_);
		if (session_)
			WinHttpCloseHandle(session_);
	}

	bool fixedInputSize(uint32_t &, uint32_t &) const override { return false; }

	std::string description() const override
	{
		std::string d = "HTTP " + cfg_.url;
		if (hasKey_)
			d += " (API key set)";
		return d;
	}

	void cancel() override
	{
		std::lock_guard<std::mutex> lock(reqMutex_);
		cancelled_ = true;
		if (request_) {
			WinHttpCloseHandle(request_);
			request_ = nullptr;
		}
	}

	void run(const Frame &frame, Mask &mask) override
	{
		std::vector<uint8_t> jpeg = encodeJpeg(frame);
		std::vector<uint8_t> response = post(jpeg);
		decodeMask(response, mask);
	}

private:
	std::vector<uint8_t> encodeJpeg(const Frame &frame)
	{
		// WIC's JPEG encoder wants 24bpp BGR.
		const UINT w = frame.width, h = frame.height;
		const UINT stride = (w * 3 + 3) & ~3u;
		std::vector<uint8_t> bgr((size_t)stride * h);
		for (UINT y = 0; y < h; y++) {
			const uint8_t *src = frame.data.data() + (size_t)y * w * 4;
			uint8_t *dst = bgr.data() + (size_t)y * stride;
			for (UINT x = 0; x < w; x++) {
				dst[x * 3] = src[x * 4];
				dst[x * 3 + 1] = src[x * 4 + 1];
				dst[x * 3 + 2] = src[x * 4 + 2];
			}
		}

		ComPtr<IStream> stream;
		check(CreateStreamOnHGlobal(nullptr, TRUE, &stream), "CreateStreamOnHGlobal");

		ComPtr<IWICBitmapEncoder> encoder;
		check(wic_->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &encoder), "creating the JPEG encoder");
		check(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache), "initialising the JPEG encoder");

		ComPtr<IWICBitmapFrameEncode> out;
		ComPtr<IPropertyBag2> props;
		check(encoder->CreateNewFrame(&out, &props), "creating the JPEG frame");

		PROPBAG2 option = {};
		option.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
		VARIANT quality;
		VariantInit(&quality);
		quality.vt = VT_R4;
		quality.fltVal = 0.85f;
		props->Write(1, &option, &quality);

		check(out->Initialize(props.Get()), "initialising the JPEG frame");
		check(out->SetSize(w, h), "setting the JPEG size");
		WICPixelFormatGUID format = GUID_WICPixelFormat24bppBGR;
		check(out->SetPixelFormat(&format), "setting the JPEG pixel format");
		if (!IsEqualGUID(format, GUID_WICPixelFormat24bppBGR))
			throw std::runtime_error("JPEG encoder rejected 24bpp BGR");
		check(out->WritePixels(h, stride, (UINT)bgr.size(), bgr.data()), "writing JPEG pixels");
		check(out->Commit(), "committing the JPEG frame");
		check(encoder->Commit(), "committing the JPEG");

		STATSTG stat = {};
		check(stream->Stat(&stat, STATFLAG_NONAME), "reading the JPEG stream size");
		HGLOBAL global = nullptr;
		check(GetHGlobalFromStream(stream.Get(), &global), "GetHGlobalFromStream");

		std::vector<uint8_t> jpeg((size_t)stat.cbSize.QuadPart);
		if (void *p = GlobalLock(global)) {
			memcpy(jpeg.data(), p, jpeg.size());
			GlobalUnlock(global);
		}
		return jpeg;
	}

	std::vector<uint8_t> buildBody(const std::vector<uint8_t> &jpeg, const std::string &boundary)
	{
		std::string head;

		// Optional extra form fields, "k=v&k2=v2".
		size_t pos = 0;
		const std::string &extra = cfg_.extraFields;
		while (pos < extra.size()) {
			size_t end = extra.find('&', pos);
			if (end == std::string::npos)
				end = extra.size();
			const std::string pair = extra.substr(pos, end - pos);
			const size_t eq = pair.find('=');
			if (eq != std::string::npos && eq > 0) {
				head += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" +
					pair.substr(0, eq) + "\"\r\n\r\n" + pair.substr(eq + 1) + "\r\n";
			}
			pos = end + 1;
		}

		const std::string field = cfg_.fieldName.empty() ? "file" : cfg_.fieldName;
		head += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + field +
			"\"; filename=\"frame.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n";
		const std::string tail = "\r\n--" + boundary + "--\r\n";

		std::vector<uint8_t> body;
		body.reserve(head.size() + jpeg.size() + tail.size());
		body.insert(body.end(), head.begin(), head.end());
		body.insert(body.end(), jpeg.begin(), jpeg.end());
		body.insert(body.end(), tail.begin(), tail.end());
		return body;
	}

	std::vector<uint8_t> post(const std::vector<uint8_t> &jpeg)
	{
		const std::string boundary = "----obsaibg" + std::to_string(GetTickCount64());
		const std::vector<uint8_t> body = buildBody(jpeg, boundary);

		HINTERNET req = WinHttpOpenRequest(connect_, L"POST", path_.c_str(), nullptr, WINHTTP_NO_REFERER,
						   WINHTTP_DEFAULT_ACCEPT_TYPES, secure_ ? WINHTTP_FLAG_SECURE : 0);
		if (!req)
			throwWinHttp("WinHttpOpenRequest");

		{
			std::lock_guard<std::mutex> lock(reqMutex_);
			if (cancelled_) {
				WinHttpCloseHandle(req);
				throw std::runtime_error("cancelled");
			}
			request_ = req;
		}

		// Closes the request unless cancel() already did.
		struct Finish {
			HttpSegmenter *self;
			~Finish()
			{
				std::lock_guard<std::mutex> lock(self->reqMutex_);
				if (self->request_) {
					WinHttpCloseHandle(self->request_);
					self->request_ = nullptr;
				}
			}
		} finish{this};

		std::wstring headers = L"Content-Type: multipart/form-data; boundary=" + widen(boundary) + L"\r\n";
		if (hasKey_) {
			// Never let a redirect carry the key to another host.
			DWORD policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
			WinHttpSetOption(req, WINHTTP_OPTION_REDIRECT_POLICY, &policy, sizeof(policy));

			if (cfg_.auth == SegmenterConfig::Auth::Bearer)
				headers += L"Authorization: Bearer " + widen(cfg_.apiKey) + L"\r\n";
			else
				headers += L"X-Api-Key: " + widen(cfg_.apiKey) + L"\r\n";
		}
		if (!WinHttpAddRequestHeaders(req, headers.c_str(), (DWORD)-1, WINHTTP_ADDREQ_FLAG_ADD))
			throwWinHttp("WinHttpAddRequestHeaders");

		if (!WinHttpSendRequest(req, WINHTTP_NO_ADDITIONAL_HEADERS, 0, (LPVOID)body.data(), (DWORD)body.size(),
					(DWORD)body.size(), 0))
			throwWinHttp("sending the request");
		if (!WinHttpReceiveResponse(req, nullptr))
			throwWinHttp("receiving the response");

		DWORD status = 0, size = sizeof(status);
		WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
				    WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX);

		std::vector<uint8_t> response;
		for (;;) {
			DWORD available = 0;
			if (!WinHttpQueryDataAvailable(req, &available))
				throwWinHttp("reading the response");
			if (!available)
				break;
			if (response.size() + available > kMaxResponseBytes)
				throw std::runtime_error("response too large");
			const size_t old = response.size();
			response.resize(old + available);
			DWORD read = 0;
			if (!WinHttpReadData(req, response.data() + old, available, &read))
				throwWinHttp("reading the response");
			response.resize(old + read);
		}

		if (status != 200) {
			std::string snippet(response.begin(), response.begin() + std::min<size_t>(response.size(), 200));
			for (char &c : snippet)
				if ((unsigned char)c < 0x20)
					c = ' ';
			throw std::runtime_error("server returned HTTP " + std::to_string(status) + ": " + snippet);
		}
		return response;
	}

	void decodeMask(const std::vector<uint8_t> &bytes, Mask &mask)
	{
		ComPtr<IStream> stream;
		stream.Attach(SHCreateMemStream(bytes.data(), (UINT)bytes.size()));
		if (!stream)
			throw std::runtime_error("out of memory decoding the response");

		ComPtr<IWICBitmapDecoder> decoder;
		if (FAILED(wic_->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand,
							 &decoder)))
			throw std::runtime_error("response is not an image this PC can decode");

		ComPtr<IWICBitmapFrameDecode> frame;
		check(decoder->GetFrame(0, &frame), "decoding the response image");

		ComPtr<IWICFormatConverter> converter;
		check(wic_->CreateFormatConverter(&converter), "creating the format converter");
		check(converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr,
					    0.0, WICBitmapPaletteTypeCustom),
		      "converting the response image");

		UINT w = 0, h = 0;
		check(converter->GetSize(&w, &h), "reading the response image size");
		if (!w || !h || w > kMaxImageDim || h > kMaxImageDim)
			throw std::runtime_error("response image has an unsupported size");

		pixels_.resize((size_t)w * h * 4);
		check(converter->CopyPixels(nullptr, w * 4, (UINT)pixels_.size(), pixels_.data()),
		      "copying the response pixels");

		const size_t count = (size_t)w * h;
		bool hasAlpha = false;
		for (size_t i = 0; i < count; i++) {
			if (pixels_[i * 4 + 3] != 255) {
				hasAlpha = true;
				break;
			}
		}

		mask.width = w;
		mask.height = h;
		mask.data.resize(count);
		for (size_t i = 0; i < count; i++) {
			const uint8_t *px = &pixels_[i * 4];
			mask.data[i] = hasAlpha ? px[3] : (uint8_t)((px[0] * 29 + px[1] * 150 + px[2] * 77) >> 8);
		}
	}

	SegmenterConfig cfg_;
	ComInit com_;
	ComPtr<IWICImagingFactory> wic_;
	HINTERNET session_ = nullptr;
	HINTERNET connect_ = nullptr;
	std::wstring host_, path_;
	bool secure_ = false;
	bool hasKey_ = false;

	std::mutex reqMutex_;
	HINTERNET request_ = nullptr;
	bool cancelled_ = false;

	std::vector<uint8_t> pixels_;
};

} // namespace

std::unique_ptr<Segmenter> createHttpSegmenter(const SegmenterConfig &cfg)
{
	return std::make_unique<HttpSegmenter>(cfg);
}
