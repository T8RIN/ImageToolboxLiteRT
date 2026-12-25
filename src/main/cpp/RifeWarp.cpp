#include "LiteRt.h"
#include <cstring>

namespace {
constexpr int customOp = 32;
constexpr int float32 = 1;
using Float4 = float __attribute__((ext_vector_type(4)));
using Int4 = int __attribute__((ext_vector_type(4)));

int prepareWarp(void *, TfLiteOpaqueContext *context, TfLiteOpaqueNode *node) {
    if (TfLiteOpaqueNodeNumberOfInputs(node) != 4 || TfLiteOpaqueNodeNumberOfOutputs(node) != 2) return 1;
    const auto *image = TfLiteOpaqueNodeGetInput(context, node, 0);
    if (!image || TfLiteOpaqueTensorNumDims(image) != 4) return 1;
    const int height = TfLiteOpaqueTensorDim(image, 1);
    const int width = TfLiteOpaqueTensorDim(image, 2);
    if (height < 2 || width < 2 || width % 2 || height > INT32_MAX / width / 4) return 1;

    const int channels[] = {3, 4, 2, 2};
    for (int i = 0; i < 4; ++i) {
        const auto *input = TfLiteOpaqueNodeGetInput(context, node, i);
        if (!input || TfLiteOpaqueTensorType(input) != float32 ||
            TfLiteOpaqueTensorNumDims(input) != 4 ||
            TfLiteOpaqueTensorDim(input, 0) != 1 ||
            TfLiteOpaqueTensorDim(input, 1) != height ||
            TfLiteOpaqueTensorDim(input, 2) != width ||
            TfLiteOpaqueTensorDim(input, 3) != channels[i]) return 1;
        if (i >= 2) continue;
        auto *output = TfLiteOpaqueNodeGetOutput(context, node, i);
        if (!output || TfLiteOpaqueTensorType(output) != float32) return 1;
        auto *shape = TfLiteIntArrayCreate(4);
        if (!shape) return 1;
        for (int axis = 0; axis < 4; ++axis) shape->data[axis] = TfLiteOpaqueTensorDim(input, axis);
        if (TfLiteOpaqueContextResizeTensor(context, output, shape)) return 1;
    }
    return 0;
}

template<int channels>
void sample(const float *src, float *dst, int left, int right, int row, float dx, float dy) {
    auto read = [src](int pixel) {
        Float4 v{};
        std::memcpy(&v, src + channels * pixel, channels * sizeof(float));
        return v;
    };
    auto horizontal = [&](int offset) {
        const auto a = read(offset + left);
        return a + (read(offset + right) - a) * dx;
    };
    const auto top = horizontal(0);
    const auto value = top + (horizontal(row) - top) * dy;
    std::memcpy(dst, &value, channels * sizeof(float));
}

int warp(void *, TfLiteOpaqueContext *context, TfLiteOpaqueNode *node) {
    auto input = [&](int i) {
        auto tensor = TfLiteOpaqueNodeGetInput(context, node, i);
        return static_cast<const float *>(TfLiteOpaqueTensorData(tensor));
    };
    auto output = [&](int i) {
        return static_cast<float *>(TfLiteOpaqueTensorData(TfLiteOpaqueNodeGetOutput(context, node, i)));
    };
    auto image = TfLiteOpaqueNodeGetInput(context, node, 0);
    const int h = TfLiteOpaqueTensorDim(image, 1);
    const int w = TfLiteOpaqueTensorDim(image, 2);
    const auto rgb = input(0), features = input(1), flow = input(2), grid = input(3);
    auto warped = output(0), warpedFeatures = output(1);
    const Float4 last = {w - 1.f, h - 1.f, w - 1.f, h - 1.f};
    const Float4 scale = last * 0.5f;

    for (int i = 0; i < h * w; i += 2) {
        Float4 base, delta;
        std::memcpy(&base, grid + 2 * i, sizeof(base));
        std::memcpy(&delta, flow + 2 * i, sizeof(delta));
        Float4 xy = (base + delta / scale + 1.f) * scale;
        xy = __builtin_elementwise_min(__builtin_elementwise_max(xy, Float4{}), last);
        const auto pos = __builtin_convertvector(xy, Int4);
        const auto frac = xy - __builtin_convertvector(pos, Float4);
        for (int j = 0; j < 2; ++j) {
            const int x = pos[2 * j], y = pos[2 * j + 1];
            const int left = y * w + x;
            const int right = x < w - 1 ? left + 1 : left;
            const int row = y < h - 1 ? w : 0;
            const float dx = frac[2 * j], dy = frac[2 * j + 1];
            sample<3>(rgb, warped + 3 * (i + j), left, right, row, dx, dy);
            sample<4>(features, warpedFeatures + 4 * (i + j), left, right, row, dx, dy);
        }
    }
    return 0;
}
}

TfLiteOperator *createRifeWarp() {
    auto op = TfLiteOperatorCreate(customOp, "RifeWarp", 1, nullptr);
    if (!op) return nullptr;
    if (TfLiteOperatorSetPrepareWithData(op, prepareWarp) || TfLiteOperatorSetInvokeWithData(op, warp)) {
        TfLiteOperatorDelete(op);
        return nullptr;
    }
    return op;
}