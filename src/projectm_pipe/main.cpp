#include <SDL2/SDL.h>
#include <SDL2/SDL_opengl.h>
#include <libprojectM/projectM.hpp>
#include <libprojectM/PCM.hpp>

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct WavData {
    int sample_rate = 48000;
    int channels = 2;
    int bits_per_sample = 16;
    std::vector<int16_t> samples_i16;
};

static bool load_wav_pcm16(const std::string& path, WavData& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    char riff[4];
    uint32_t chunk_size = 0;
    char wave[4];
    f.read(riff, 4);
    f.read(reinterpret_cast<char*>(&chunk_size), 4);
    f.read(wave, 4);
    if (f.gcount() != 4 || std::strncmp(riff, "RIFF", 4) != 0 || std::strncmp(wave, "WAVE", 4) != 0) {
        return false;
    }

    bool fmt_ok = false;
    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;

    while (f) {
        char sub_id[4];
        uint32_t sub_size = 0;
        f.read(sub_id, 4);
        f.read(reinterpret_cast<char*>(&sub_size), 4);
        if (f.gcount() != 4) break;

        if (std::strncmp(sub_id, "fmt ", 4) == 0) {
            std::vector<char> fmt_buf(sub_size);
            f.read(fmt_buf.data(), static_cast<std::streamsize>(sub_size));
            if (sub_size >= 16) {
                std::memcpy(&audio_format, fmt_buf.data() + 0, 2);
                std::memcpy(&num_channels, fmt_buf.data() + 2, 2);
                std::memcpy(&sample_rate, fmt_buf.data() + 4, 4);
                std::memcpy(&bits_per_sample, fmt_buf.data() + 14, 2);
                if (audio_format == 65534 && sub_size >= 26) {
                    uint16_t sub_fmt = 0;
                    std::memcpy(&sub_fmt, fmt_buf.data() + 24, 2);
                    audio_format = sub_fmt;
                }
                fmt_ok = true;
            }
        } else if (std::strncmp(sub_id, "data", 4) == 0) {
            if (!fmt_ok || audio_format != 1 || num_channels == 0) {
                return false;
            }
            if (bits_per_sample == 16) {
                size_t count = sub_size / sizeof(int16_t);
                out.samples_i16.resize(count);
                f.read(reinterpret_cast<char*>(out.samples_i16.data()), count * sizeof(int16_t));
            } else if (bits_per_sample == 24) {
                size_t count = sub_size / 3;
                std::vector<uint8_t> raw24(count * 3);
                f.read(reinterpret_cast<char*>(raw24.data()), static_cast<std::streamsize>(raw24.size()));
                out.samples_i16.resize(count);
                for (size_t i = 0; i < count; ++i) {
                    int32_t s24 = static_cast<int32_t>(raw24[i * 3]) |
                                  (static_cast<int32_t>(raw24[i * 3 + 1]) << 8) |
                                  (static_cast<int32_t>(raw24[i * 3 + 2]) << 16);
                    if (s24 & 0x00800000) {
                        s24 |= ~0x00FFFFFF;
                    }
                    out.samples_i16[i] = static_cast<int16_t>(s24 >> 8);
                }
            } else {
                return false;
            }
            out.sample_rate = static_cast<int>(sample_rate);
            out.channels = static_cast<int>(num_channels);
            out.bits_per_sample = static_cast<int>(bits_per_sample);
            return true;
        } else {
            f.seekg(sub_size, std::ios::cur);
        }
    }
    return false;
}

static bool write_all_stdout(const uint8_t* data, size_t bytes) {
    size_t written = 0;
    while (written < bytes) {
        size_t n = std::fwrite(data + written, 1, bytes - written, stdout);
        if (n == 0) {
            if (std::ferror(stdout)) {
                std::clearerr(stdout);
            }
            return false;
        }
        written += n;
    }
    return true;
}

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    int width = 1920;
    int height = 1080;
    int fps = 60;
    int mesh_x = 48;
    int mesh_y = 36;
    int tex_size = 1024;
    double duration = 0.0;
    double preset_cycle = 15.0;
    double smooth_dur = 2.0;
    uint32_t seed = 42;
    bool shuffle = true;
    std::string audio_path;
    std::string preset_dir = "/home/cyrano/data/cloud.local.lan/Code/apps/synapsMIX/assets/projectm/presets-cream-of-the-crop";
    std::string texture_dir = "/home/cyrano/data/cloud.local.lan/Code/apps/synapsMIX/assets/projectm/presets-milkdrop-texture-pack";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Fehlender Wert fuer " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--width") width = std::max(64, std::stoi(next_val(arg)));
        else if (arg == "--height") height = std::max(64, std::stoi(next_val(arg)));
        else if (arg == "--fps") fps = std::max(1, std::stoi(next_val(arg)));
        else if (arg == "--mesh-x") mesh_x = std::max(4, std::stoi(next_val(arg)));
        else if (arg == "--mesh-y") mesh_y = std::max(4, std::stoi(next_val(arg)));
        else if (arg == "--tex-size") tex_size = std::max(128, std::stoi(next_val(arg)));
        else if (arg == "--duration") duration = std::max(0.0, std::stod(next_val(arg)));
        else if (arg == "--preset-cycle") preset_cycle = std::max(1.0, std::stod(next_val(arg)));
        else if (arg == "--smooth-dur") smooth_dur = std::max(0.0, std::stod(next_val(arg)));
        else if (arg == "--seed") seed = static_cast<uint32_t>(std::stoul(next_val(arg)));
        else if (arg == "--no-shuffle") shuffle = false;
        else if (arg == "--audio") audio_path = next_val(arg);
        else if (arg == "--preset-dir") preset_dir = next_val(arg);
        else if (arg == "--texture-dir") texture_dir = next_val(arg);
        else if (arg == "-h" || arg == "--help") {
            std::cout
                << "Usage: projectm_pipe [--width W] [--height H] [--fps FPS] [--duration SEC] "
                << "[--preset-cycle SEC] [--smooth-dur SEC] [--seed N] [--no-shuffle] "
                << "[--mesh-x X] [--mesh-y Y] [--tex-size PX] [--audio WAV] [--preset-dir DIR] [--texture-dir DIR]\n";
            return 0;
        }
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::cerr << "SDL_Init fehlgeschlagen: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    SDL_Window* win = SDL_CreateWindow(
        "projectm_pipe",
        SDL_WINDOWPOS_UNDEFINED,
        SDL_WINDOWPOS_UNDEFINED,
        width,
        height,
        SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN
    );
    if (!win) {
        std::cerr << "SDL_CreateWindow fehlgeschlagen: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    SDL_GLContext gl_ctx = SDL_GL_CreateContext(win);
    if (!gl_ctx) {
        std::cerr << "SDL_GL_CreateContext fehlgeschlagen: " << SDL_GetError() << "\n";
        SDL_DestroyWindow(win);
        SDL_Quit();
        return 1;
    }
    SDL_GL_MakeCurrent(win, gl_ctx);

    WavData wav;
    bool has_wav = false;
    if (!audio_path.empty()) {
        has_wav = load_wav_pcm16(audio_path, wav);
        if (!has_wav) {
            std::cerr << "Hinweis: WAV nicht als PCM16 lesbar (" << audio_path << "), nutze synthetisches Audio-Signal.\n";
        }
    }

    std::string resolved_preset_dir = fs::exists(preset_dir) ? preset_dir : std::string("/usr/share/projectM/presets");
    std::string resolved_data_dir = fs::exists(texture_dir)
        ? texture_dir
        : (fs::exists("/usr/share/projectM") ? std::string("/usr/share/projectM") : resolved_preset_dir);

    projectM::Settings settings;
    settings.datadir = resolved_data_dir;
    settings.meshX = mesh_x;
    settings.meshY = mesh_y;
    settings.fps = fps;
    settings.textureSize = tex_size;
    settings.windowWidth = width;
    settings.windowHeight = height;
    settings.presetURL = resolved_preset_dir;
    settings.titleFontURL = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf";
    settings.menuFontURL = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf";
    settings.smoothPresetDuration = smooth_dur;
    settings.presetDuration = preset_cycle;
    settings.beatSensitivity = 1.0;
    settings.aspectCorrection = true;
    settings.easterEgg = 0.0;
    settings.shuffleEnabled = shuffle;

    projectM pm(settings, projectM::FLAG_NONE);
    pm.projectM_resetGL(width, height);

    unsigned int p_count = pm.getPlaylistSize();
    std::vector<unsigned int> order(p_count);
    for (unsigned int i = 0; i < p_count; ++i) order[i] = i;
    if (shuffle && p_count > 1) {
        std::mt19937 rng(seed);
        std::shuffle(order.begin(), order.end(), rng);
    }

    std::cerr << "projectM initialisiert (" << width << "x" << height << "@" << fps << "fps), "
              << "Preset-Dir=" << resolved_preset_dir << ", Presets=" << p_count
              << ", Tex-Dir=" << texture_dir << ", Seed=" << seed << "\n";

    size_t pos_idx = 0;
    if (p_count > 0) {
        pm.selectPreset(order[pos_idx], true);
    }

    int total_frames = duration > 0.0 ? static_cast<int>(std::ceil(duration * fps)) : fps * 30;
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4);
    std::vector<uint8_t> row_buf(static_cast<size_t>(width) * 4);

    int pcm_rate = has_wav ? wav.sample_rate : 48000;
    int pcm_ch = has_wav ? wav.channels : 2;
    size_t samples_per_frame = static_cast<size_t>(std::max(1, pcm_rate / fps));
    std::vector<short> pcm_chunk(samples_per_frame * static_cast<size_t>(std::max(1, pcm_ch)));

    double last_switch = 0.0;

    for (int f = 0; f < total_frames; ++f) {
        double t = static_cast<double>(f) / static_cast<double>(fps);
        if (p_count > 1 && (t - last_switch) >= preset_cycle) {
            last_switch = t;
            pos_idx = (pos_idx + 1) % order.size();
            pm.selectPreset(order[pos_idx], false);
        }

        if (has_wav && !wav.samples_i16.empty()) {
            size_t start_sample = static_cast<size_t>(t * pcm_rate) * static_cast<size_t>(pcm_ch);
            for (size_t i = 0; i < pcm_chunk.size(); ++i) {
                size_t idx = (start_sample + i) % wav.samples_i16.size();
                pcm_chunk[i] = static_cast<short>(wav.samples_i16[idx]);
            }
            pm.pcm()->addPCM16Data(pcm_chunk.data(), static_cast<int>(samples_per_frame));
        } else {
            double beat = std::pow(0.5 + 0.5 * std::sin(2.0 * M_PI * 2.05 * t), 8.0);
            double amp = 9000.0 + 18000.0 * beat;
            for (size_t s = 0; s < samples_per_frame; ++s) {
                double st = t + static_cast<double>(s) / static_cast<double>(pcm_rate);
                int16_t val = static_cast<int16_t>(amp * std::sin(2.0 * M_PI * 62.0 * st) + 4000.0 * std::sin(2.0 * M_PI * 440.0 * st));
                for (int c = 0; c < pcm_ch; ++c) {
                    pcm_chunk[s * static_cast<size_t>(pcm_ch) + static_cast<size_t>(c)] = static_cast<short>(val);
                }
            }
            pm.pcm()->addPCM16Data(pcm_chunk.data(), static_cast<int>(samples_per_frame));
        }

        pm.renderFrame();
        glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());

        for (int y = 0; y < height / 2; ++y) {
            uint8_t* top = rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 4;
            uint8_t* bot = rgba.data() + static_cast<size_t>(height - 1 - y) * static_cast<size_t>(width) * 4;
            std::memcpy(row_buf.data(), top, static_cast<size_t>(width) * 4);
            std::memcpy(top, bot, static_cast<size_t>(width) * 4);
            std::memcpy(bot, row_buf.data(), static_cast<size_t>(width) * 4);
        }

        if (!write_all_stdout(rgba.data(), rgba.size())) {
            std::cerr << "stdout-Pipe geschlossen/fehlerhaft bei Frame " << f << ", breche Render ab.\n";
            break;
        }
    }

    std::fflush(stdout);
    SDL_GL_DeleteContext(gl_ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
