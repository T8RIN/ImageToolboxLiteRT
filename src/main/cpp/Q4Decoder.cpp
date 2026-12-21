#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <jni.h>
#include "LiteRt.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {
constexpr int block = 32;
constexpr int threads = 4;
constexpr int customOp = 32;

struct Workers {
    std::mutex lock;
    std::condition_variable next, complete;
    std::atomic<int> cursor{0};
    std::atomic<bool> cancelled{false};
    int ready = 0, version = 0, count = 0;
    void *args = nullptr;
    void (*job)(void *, int) = nullptr;
    std::array<std::thread, threads - 1> workers;

    void run() {
        for (int i = cursor.fetch_add(1); i < count && !cancelled.load(); i = cursor.fetch_add(1))
            job(args, i);
    }

    void join() {
        {
            std::lock_guard guard(lock);
            version = -1;
        }
        next.notify_all();
        for (auto &worker : workers) if (worker.joinable()) worker.join();
    }

    Workers() {
        try {
            for (auto &worker : workers) {
                worker = std::thread([this] {
                    int current = 0;
                    while (true) {
                        std::unique_lock guard(lock);
                        next.wait(guard, [&] { return current != version; });
                        if (version < 0) return;
                        current = version;
                        guard.unlock();
                        run();
                        guard.lock();
                        if (++ready == threads - 1) complete.notify_one();
                    }
                });
            }
        } catch (...) {
            join();
            throw;
        }
    }

    ~Workers() { join(); }

    template<class F> void parallel(int n, F task) {
        {
            std::lock_guard guard(lock);
            count = n;
            ready = cursor = 0;
            args = &task;
            job = [](void *p, int i) { (*static_cast<F *>(p))(i); };
            ++version;
        }
        next.notify_all();
        run();
        std::unique_lock guard(lock);
        complete.wait(guard, [&] { return ready == threads - 1; });
    }
};

struct Quant {
    float scale;
    int8_t values[block];
};

void quantize(const float *input, int blocks, Quant *out) {
    for (int j = 0; j < blocks; ++j, input += block) {
        float hi = 0;
        for (int k = 0; k < block; k++) hi = std::max(hi, std::abs(input[k]));
        out[j].scale = hi / 127.f;
        const float factor = hi > 0 ? 127.f / hi : 0;
        for (int k = 0; k < block; k++) {
            out[j].values[(k & 1) * 16 + k / 2] = int8_t(std::nearbyint(input[k] * factor));
        }
    }
}

using Dot = float (*)(const Quant *, const uint8_t *, const float *, int);
float scalar(const Quant *in, const uint8_t *w, const float *scales, int blocks) {
    float acc = 0;
    for (int j = 0; j < blocks; j++, w += 16) {
        int sum = 0;
        for (int k = 0; k < 16; k++) {
            sum += in[j].values[k] * ((w[k] & 15) - 8);
            sum += in[j].values[k + 16] * ((w[k] >> 4) - 8);
        }
        acc += sum * (in[j].scale * scales[j]);
    }
    return acc;
}
#if defined(__aarch64__)
__attribute__((target("dotprod")))
float dotProduct(const Quant *in, const uint8_t *w, const float *scales, int blocks) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int j = 0; j < blocks; j++, w += 16) {
        const auto packed = vld1q_u8(w);
        const auto lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(packed, vdupq_n_u8(15)), vdupq_n_u8(8)));
        const auto hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(packed, 4), vdupq_n_u8(8)));
        const auto part = vdotq_s32(vdupq_n_s32(0), vld1q_s8(in[j].values), lo);
        const auto sum = vdotq_s32(part, vld1q_s8(in[j].values + 16), hi);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(sum), in[j].scale * scales[j]);
    }
    return vaddvq_f32(acc);
}
const Dot dot = getauxval(AT_HWCAP) & HWCAP_ASIMDDP ? dotProduct : scalar;
#else
const Dot dot = scalar;
#endif

struct Matrix {
    const uint8_t *w;
    const float *scale;
    int blocks;

    void multiply(const Quant *x, float *y, int offset, int rows) const {
        for (int i = 0; i < rows; ++i) {
            const size_t j = size_t(offset + i) * blocks;
            y[i] = dot(x, w + j * 16, scale + j, blocks);
        }
    }
};

struct Node {
    TfLiteOpaqueContext *ctx;
    TfLiteOpaqueNode *node;
    static void require(bool value) {
        if (!value) throw std::invalid_argument("Invalid tensor");
    }
    void check(int count) const {
        require(TfLiteOpaqueNodeNumberOfInputs(node) == count &&
                TfLiteOpaqueNodeNumberOfOutputs(node) == 1);
    }
    const TfLiteOpaqueTensor *input(int i) const {
        return TfLiteOpaqueNodeGetInput(ctx, node, i);
    }
    template<class T = float> const T *data(int i) const {
        return static_cast<const T *>(TfLiteOpaqueTensorData(input(i)));
    }
    float *output() const {
        return static_cast<float *>(TfLiteOpaqueTensorData(TfLiteOpaqueNodeGetOutput(ctx, node, 0)));
    }
    int dim(int i, int axis) const {
        auto tensor = input(i);
        require(axis < TfLiteOpaqueTensorNumDims(tensor));
        auto size = TfLiteOpaqueTensorDim(tensor, axis);
        require(size > 0);
        return size;
    }
    int rows() const { return dim(0, 0); }
    void bytes(int i, size_t size) const {
        auto tensor = i < 0 ? TfLiteOpaqueNodeGetOutput(ctx, node, 0) : input(i);
        require(TfLiteOpaqueTensorByteSize(tensor) == size);
    }
    Matrix matrix(int i, int width, size_t count) const {
        require(width % block == 0);
        bytes(i, count * width / 2);
        bytes(i + 1, count * (width / block) * sizeof(float));
        return {data<uint8_t>(i), data(i + 1), width / block};
    }
};

struct State {
    Workers pool;
    struct Cache {
        static constexpr int pageSize = 256;
        std::vector<std::unique_ptr<float[]>> pages;
        int width = 0;
        int length = 0;

        void append(int count, int channels) {
            Node::require(!width || width == channels);
            width = channels;
            length += count;
            while (int(pages.size()) * pageSize < length)
                pages.emplace_back(new float[size_t(pageSize) * width * 2]);
        }

        float *key(int position) const {
            return pages[position / pageSize].get() + (position % pageSize) * width * 2;
        }
    };
    std::vector<Cache> layers;
    bool outOfMemory = false;

    void embed(Node n) {
        n.check(3);
        n.bytes(0, sizeof(int));
        const int hidden = 2 * n.dim(1, 1);
        n.bytes(-1, hidden * sizeof(float));
        n.matrix(1, hidden, n.dim(1, 0));
        int id = *n.data<int>(0);
        Node::require(id >= 0 && id < n.dim(1, 0));
        const auto *w = n.data<uint8_t>(1) + id * hidden / 2;
        const float *scale = n.data(2) + id * hidden / block;
        auto y = n.output();
        for (int i = 0; i < hidden; ++i) {
            const int q = (w[i / 2] >> ((i % 2) * 4)) & 15;
            y[i] = (q - 8) * scale[i / block];
        }
    }

    void linear(Node n) {
        n.check(3);
        const int rows = n.rows();
        const int width = n.dim(0, 1);
        const int size = n.dim(1, 0);
        n.bytes(0, size_t(rows) * width * sizeof(float));
        n.bytes(-1, size_t(rows) * size * sizeof(float));
        const Matrix weights = n.matrix(1, width, size);
        std::vector<Quant> quant(rows * weights.blocks);
        quantize(n.data(0), rows * weights.blocks, quant.data());
        auto y = n.output();
        constexpr int tile = 64;
        const int chunks = (size + tile - 1) / tile;
        pool.parallel(rows * chunks, [&](int i) {
            int row = i / chunks, start = i % chunks * tile;
            weights.multiply(quant.data() + row * weights.blocks, y + row * size + start,
                             start, std::min(tile, size - start));
        });
    }

    void experts(Node n) {
        n.check(7);
        const int rows = n.rows(), hidden = n.dim(0, 1);
        const int selected = n.dim(1, 1), count = n.dim(3, 0);
        const int expertWidth = n.dim(3, 1) / 2;
        n.bytes(0, size_t(rows) * hidden * sizeof(float));
        n.bytes(1, size_t(rows) * selected * sizeof(float));
        n.bytes(2, size_t(rows) * selected * sizeof(int));
        n.bytes(-1, size_t(rows) * hidden * sizeof(float));
        const auto *x = n.data(0), *gates = n.data(1);
        const auto *ids = n.data<int>(2);
        for (int i = 0; i < rows * selected; ++i)
            Node::require(ids[i] >= 0 && ids[i] < count);
        const Matrix first = n.matrix(3, hidden, size_t(count) * expertWidth * 2);
        const Matrix second = n.matrix(5, expertWidth, size_t(count) * hidden);
        auto y = n.output();
        std::vector<Quant> tokens(rows * first.blocks);
        quantize(x, rows * first.blocks, tokens.data());
        std::vector<float> routed(rows * selected * hidden);
        pool.parallel(rows * selected, [&](int i) {
            const int id = ids[i];
            thread_local std::vector<float> activation;
            activation.resize(2 * expertWidth);
            first.multiply(tokens.data() + i / selected * first.blocks, activation.data(),
                           id * 2 * expertWidth, 2 * expertWidth);
            for (int j = 0; j < expertWidth; ++j) {
                const float gate = activation[2 * j];
                activation[j] = gate / (1 + std::exp(-gate)) * activation[2 * j + 1];
            }
            thread_local std::vector<Quant> input;
            input.resize(second.blocks);
            quantize(activation.data(), second.blocks, input.data());
            second.multiply(input.data(), routed.data() + i * hidden, id * hidden, hidden);
        });
        for (int i = 0; i < rows; ++i) {
            std::fill_n(y, hidden, 0.f);
            for (int j = 0; j < selected; ++j) {
                int index = i * selected + j;
                for (int k = 0; k < hidden; ++k)
                    y[k] += gates[index] * routed[index * hidden + k];
            }
            y += hidden;
        }
    }

    void attend(Node n) {
        n.check(4);
        n.bytes(3, sizeof(int));
        const int layer = *n.data<int>(3);
        Node::require(layer >= 0 && layer <= int(layers.size()));
        if (layer == int(layers.size())) layers.emplace_back();
        auto &cache = layers[layer];
        const int past = cache.length, rows = n.rows();
        const int hidden = n.dim(0, 1) / 3, headSize = n.dim(1, 1) * 2;
        Node::require(hidden > 0 && hidden % headSize == 0);
        const int heads = hidden / headSize;
        Node::require(past <= n.dim(1, 0) - rows);
        n.bytes(0, size_t(rows) * hidden * 3 * sizeof(float));
        n.bytes(1, size_t(n.dim(1, 0)) * headSize / 2 * sizeof(float));
        n.bytes(2, size_t(n.dim(1, 0)) * headSize / 2 * sizeof(float));
        n.bytes(-1, size_t(rows) * hidden * sizeof(float));
        cache.append(rows, hidden);
        const float scale = 1.f / std::sqrt(float(headSize));
        const auto *qkv = n.data(0), *cosine = n.data(1), *sine = n.data(2);
        auto y = n.output();
        std::vector<float> q(rows * hidden);
        for (int i = 0; i < rows; ++i) {
            const int pos = i + past;
            const auto *row = qkv + i * hidden * 3;
            std::copy_n(row + hidden * 2, hidden, cache.key(pos) + hidden);
            const int half = headSize / 2;
            for (int h = 0; h < heads; ++h) {
                for (int kind = 0; kind < 2; ++kind) {
                    const auto *src = row + kind * hidden + h * headSize;
                    auto dst = (kind ? cache.key(pos) : q.data() + i * hidden)
                               + h * headSize;
                    for (int k = 0; k < half; ++k) {
                        float c = cosine[pos * half + k], s = sine[pos * half + k];
                        dst[k] = src[k] * c - src[k + half] * s;
                        dst[k + half] = src[k + half] * c + src[k] * s;
                    }
                }
            }
        }
        pool.parallel(rows * heads, [&](int i) {
            const int last = i / heads + past;
            const auto *query = q.data() + i * headSize;
            const int offset = i % heads * headSize;
            std::vector<float> score(last + 1);
            float top = std::numeric_limits<float>::lowest();
            for (int j = 0; j <= last; ++j) {
                const auto *key = cache.key(j) + offset;
                float sum = 0;
                for (int k = 0; k < headSize; ++k) sum += query[k] * key[k];
                score[j] = sum * scale;
                top = std::max(top, score[j]);
            }
            auto out = y + i * headSize;
            std::fill_n(out, headSize, 0.f);
            float total = 0;
            for (int j = 0; j <= last; ++j) {
                float w = std::exp(score[j] - top);
                total += w;
                const auto *value = cache.key(j) + hidden + offset;
                for (int k = 0; k < headSize; ++k) out[k] += w * value[k];
            }
            for (int k = 0; k < headSize; ++k) out[k] /= total;
        });
    }

    template<void (State::*method)(Node)>
    static int invoke(void *opaque, TfLiteOpaqueContext *ctx, TfLiteOpaqueNode *node) {
        auto &state = *static_cast<State *>(opaque);
        if (state.pool.cancelled.load()) return 1;
        try {
            (state.*method)({ctx, node});
        } catch (const std::bad_alloc &) {
            state.outOfMemory = true;
            return 1;
        } catch (...) {
            return 1;
        }
        return state.pool.cancelled.load() ? 1 : 0;
    }
};

struct Decoder {
    State state;
    TfLiteModel *model = nullptr;
    TfLiteInterpreterOptions *options = nullptr;
    TfLiteInterpreter *interpreter = nullptr;
    std::array<TfLiteOperator *, 4> operators{};
    TfLiteSignatureRunner *prefill = nullptr, *decode = nullptr;
    int id = -1;

    bool load(const char *file) {
        model = TfLiteModelCreateFromFile(file);
        if (!model) return false;
        options = TfLiteInterpreterOptionsCreate();
        if (!options) return false;
        TfLiteInterpreterOptionsSetNumThreads(options, threads);
        const char *names[] = {"BlockEmbedding4", "BlockLinear4", "SparseExperts4", "CachedAttention"};
        Callback callbacks[] = {State::invoke<&State::embed>, State::invoke<&State::linear>,
                                State::invoke<&State::experts>, State::invoke<&State::attend>};
        for (size_t i = 0; i < operators.size(); ++i) {
            auto op = TfLiteOperatorCreate(customOp, names[i], 1, &state);
            operators[i] = op;
            if (!op || TfLiteOperatorSetInvokeWithData(op, callbacks[i])) return false;
            TfLiteInterpreterOptionsAddOperator(options, op);
        }
        interpreter = TfLiteInterpreterCreate(model, options);
        if (!interpreter) return false;
        prefill = TfLiteInterpreterGetSignatureRunner(interpreter, "prefill");
        decode = TfLiteInterpreterGetSignatureRunner(interpreter, "decode");
        return prefill && decode && !TfLiteSignatureRunnerAllocateTensors(prefill) &&
               !TfLiteSignatureRunnerAllocateTensors(decode);
    }

    int step(const float *image, size_t bytes) {
        if (state.pool.cancelled.load() || bool(image) != (id == -1)) return -1;
        auto runner = image ? prefill : decode;
        auto input = TfLiteSignatureRunnerGetInputTensor(runner, image ? "image" : "id");
        if (!input || (image && bytes != TfLiteTensorByteSize(input))) return -1;
        if (image ? TfLiteTensorCopyFromBuffer(input, image, bytes)
                  : TfLiteTensorCopyFromBuffer(input, &id, sizeof(id))) return -1;
        if (TfLiteSignatureRunnerInvoke(runner)) return -1;
        auto output = TfLiteSignatureRunnerGetOutputTensor(runner, "token");
        if (!output || TfLiteTensorCopyToBuffer(output, &id, sizeof(id))) return -1;
        return id;
    }

    ~Decoder() {
        if (decode) TfLiteSignatureRunnerDelete(decode);
        if (prefill) TfLiteSignatureRunnerDelete(prefill);
        if (interpreter) TfLiteInterpreterDelete(interpreter);
        if (options) TfLiteInterpreterOptionsDelete(options);
        for (auto op : operators) if (op) TfLiteOperatorDelete(op);
        if (model) TfLiteModelDelete(model);
    }
};
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_t8rin_litert_Q4Decoder_open(JNIEnv *env, jobject, jstring path) {
    auto file = env->GetStringUTFChars(path, nullptr);
    if (!file) return 0;
    jlong handle = 0;
    try {
        auto decoder = std::make_unique<Decoder>();
        if (decoder->load(file)) handle = reinterpret_cast<jlong>(decoder.release());
    } catch (const std::bad_alloc &) {
        env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "Cannot allocate decoder");
    } catch (const std::exception &error) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
    }
    env->ReleaseStringUTFChars(path, file);
    return handle;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_t8rin_litert_Q4Decoder_nextToken(JNIEnv *env, jobject, jlong handle, jobject input) {
    auto decoder = reinterpret_cast<Decoder *>(handle);
    const auto *data = input ? static_cast<const float *>(env->GetDirectBufferAddress(input)) : nullptr;
    if (input && !data) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Expected a direct buffer");
        return -1;
    }
    const size_t size = input ? env->GetDirectBufferCapacity(input) * sizeof(float) : 0;
    const auto id = decoder->step(data, size);
    if (decoder->state.outOfMemory)
        env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "Cannot allocate decoder state");
    return id;
}

extern "C" JNIEXPORT void JNICALL
Java_com_t8rin_litert_Q4Decoder_cancel(JNIEnv *, jobject, jlong handle) {
    reinterpret_cast<Decoder *>(handle)->state.pool.cancelled = true;
}

extern "C" JNIEXPORT void JNICALL
Java_com_t8rin_litert_Q4Decoder_release(JNIEnv *, jobject, jlong handle) {
    delete reinterpret_cast<Decoder *>(handle);
}