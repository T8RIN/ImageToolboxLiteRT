#include <array>
#include <memory>
#include <jni.h>
#include "LiteRt.h"

TfLiteOperator *createRifeWarp();

namespace {
using Shape = std::array<int, 4>;
constexpr int float32 = 1;

struct FloatModel {
    TfLiteModel *model = nullptr;
    TfLiteOperator *warp = nullptr;
    TfLiteDelegate *delegate = nullptr;
    TfLiteInterpreter *interpreter = nullptr;
    Shape shape{};

    bool load(const char *file, int threads) {
        model = TfLiteModelCreateFromFile(file);
        if (!model || threads < 1) return false;

        auto config = TfLiteXNNPackDelegateOptionsDefault();
        config.num_threads = threads;
        delegate = TfLiteXNNPackDelegateCreate(&config);
        if (!delegate) return false;
        warp = createRifeWarp();
        if (!warp) return false;
        auto options = TfLiteInterpreterOptionsCreate();
        if (!options) return false;
        TfLiteInterpreterOptionsSetNumThreads(options, threads);
        TfLiteInterpreterOptionsAddOperator(options, warp);
        TfLiteInterpreterOptionsAddDelegate(options, delegate);
        if (TfLiteInterpreterOptionsEnableCancellation(options, true) == 0) {
            interpreter = TfLiteInterpreterCreate(model, options);
        }
        TfLiteInterpreterOptionsDelete(options);
        return interpreter && TfLiteInterpreterGetOutputTensorCount(interpreter) == 1;
    }

    bool resize(const Shape &dims) {
        for (auto dim : dims) if (dim <= 0) return false;
        if (dims == shape) return true;
        shape = {};
        if (TfLiteInterpreterResizeInputTensor(interpreter, 0, dims.data(), dims.size()) ||
            TfLiteInterpreterAllocateTensors(interpreter)) return false;
        shape = dims;
        return true;
    }

    bool write(JNIEnv *env, int index, jfloatArray values) const {
        auto tensor = TfLiteInterpreterGetInputTensor(interpreter, index);
        if (!values || !tensor || TfLiteTensorType(tensor) != float32) return false;
        auto size = env->GetArrayLength(values);
        auto data = static_cast<float *>(TfLiteTensorData(tensor));
        if (!data || size * sizeof(float) != TfLiteTensorByteSize(tensor)) return false;
        env->GetFloatArrayRegion(values, 0, size, data);
        return !env->ExceptionCheck();
    }

    jfloatArray read(JNIEnv *env, const Shape &expected) const {
        auto tensor = TfLiteInterpreterGetOutputTensor(interpreter, 0);
        if (!tensor || TfLiteTensorType(tensor) != float32 || TfLiteTensorNumDims(tensor) != 4) {
            return nullptr;
        }
        for (int i = 0; i < 4; ++i) {
            if (TfLiteTensorDim(tensor, i) != expected[i]) return nullptr;
        }
        auto data = static_cast<float *>(TfLiteTensorData(tensor));
        auto size = TfLiteTensorByteSize(tensor) / sizeof(float);
        if (!data || size > INT32_MAX) return nullptr;
        auto output = env->NewFloatArray(size);
        if (output) env->SetFloatArrayRegion(output, 0, size, data);
        return output;
    }

    ~FloatModel() {
        if (interpreter) TfLiteInterpreterDelete(interpreter);
        if (delegate) TfLiteXNNPackDelegateDelete(delegate);
        if (warp) TfLiteOperatorDelete(warp);
        if (model) TfLiteModelDelete(model);
    }
};
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_t8rin_litert_FloatModel_open(JNIEnv *env, jobject, jstring path, jint threads) {
    auto file = env->GetStringUTFChars(path, nullptr);
    if (!file) return 0;
    jlong handle = 0;
    try {
        auto model = std::make_unique<FloatModel>();
        if (model->load(file, threads)) handle = reinterpret_cast<jlong>(model.release());
    } catch (const std::bad_alloc &) {
        env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "Cannot allocate model");
    }
    env->ReleaseStringUTFChars(path, file);
    return handle;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_t8rin_litert_FloatModel_inputCount(JNIEnv *, jobject, jlong handle) {
    return TfLiteInterpreterGetInputTensorCount(reinterpret_cast<FloatModel *>(handle)->interpreter);
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_t8rin_litert_FloatModel_invoke(JNIEnv *env, jobject, jlong handle, jfloatArray input,
                                       jintArray shape, jintArray outputShape, jobjectArray conditions) {
    auto model = reinterpret_cast<FloatModel *>(handle);
    auto count = env->GetArrayLength(conditions);
    if (TfLiteInterpreterGetInputTensorCount(model->interpreter) != count + 1) return nullptr;
    Shape dims, expected;
    env->GetIntArrayRegion(shape, 0, 4, dims.data());
    env->GetIntArrayRegion(outputShape, 0, 4, expected.data());
    if (!model->resize(dims) || !model->write(env, 0, input)) return nullptr;
    for (int i = 0; i < count; ++i) {
        auto data = static_cast<jfloatArray>(env->GetObjectArrayElement(conditions, i));
        if (!model->write(env, i + 1, data)) return nullptr;
        env->DeleteLocalRef(data);
    }
    if (TfLiteInterpreterInvoke(model->interpreter)) return nullptr;
    return model->read(env, expected);
}

extern "C" JNIEXPORT void JNICALL
Java_com_t8rin_litert_FloatModel_cancel(JNIEnv *, jobject, jlong handle) {
    TfLiteInterpreterCancel(reinterpret_cast<FloatModel *>(handle)->interpreter);
}

extern "C" JNIEXPORT void JNICALL
Java_com_t8rin_litert_FloatModel_release(JNIEnv *, jobject, jlong handle) {
    delete reinterpret_cast<FloatModel *>(handle);
}