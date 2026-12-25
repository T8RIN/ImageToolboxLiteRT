#pragma once

#include <cstddef>
#include <cstdint>

// The LiteRT Android AAR exports the C API without its headers.
extern "C" {
struct TfLiteIntArray {
    int size;
    int data[];
};
TfLiteIntArray *TfLiteIntArrayCreate(int);
struct TfLiteModel;
struct TfLiteInterpreter;
struct TfLiteInterpreterOptions;
struct TfLiteOperator;
struct TfLiteOpaqueContext;
struct TfLiteOpaqueNode;
struct TfLiteOpaqueTensor;
struct TfLiteSignatureRunner;
struct TfLiteTensor;
using Callback = int (*)(void *, TfLiteOpaqueContext *, TfLiteOpaqueNode *);
TfLiteModel *TfLiteModelCreateFromFile(const char *);
void TfLiteModelDelete(TfLiteModel *);
TfLiteInterpreterOptions *TfLiteInterpreterOptionsCreate();
void TfLiteInterpreterOptionsDelete(TfLiteInterpreterOptions *);
void TfLiteInterpreterOptionsSetNumThreads(TfLiteInterpreterOptions *, int);
void TfLiteInterpreterOptionsAddOperator(TfLiteInterpreterOptions *, TfLiteOperator *);
TfLiteInterpreter *TfLiteInterpreterCreate(const TfLiteModel *, const TfLiteInterpreterOptions *);
void TfLiteInterpreterDelete(TfLiteInterpreter *);
TfLiteOperator *TfLiteOperatorCreate(int, const char *, int, void *);
void TfLiteOperatorDelete(TfLiteOperator *);
int TfLiteOperatorSetPrepareWithData(TfLiteOperator *, Callback);
int TfLiteOpaqueContextResizeTensor(TfLiteOpaqueContext *, TfLiteOpaqueTensor *, TfLiteIntArray *);
int TfLiteOpaqueTensorType(const TfLiteOpaqueTensor *);
int TfLiteOperatorSetInvokeWithData(TfLiteOperator *, Callback);
const TfLiteOpaqueTensor *TfLiteOpaqueNodeGetInput(const TfLiteOpaqueContext *, const TfLiteOpaqueNode *, int);
TfLiteOpaqueTensor *TfLiteOpaqueNodeGetOutput(TfLiteOpaqueContext *, const TfLiteOpaqueNode *, int);
void *TfLiteOpaqueTensorData(const TfLiteOpaqueTensor *);
int TfLiteOpaqueNodeNumberOfInputs(const TfLiteOpaqueNode *);
int TfLiteOpaqueNodeNumberOfOutputs(const TfLiteOpaqueNode *);
int TfLiteOpaqueTensorNumDims(const TfLiteOpaqueTensor *);
size_t TfLiteOpaqueTensorByteSize(const TfLiteOpaqueTensor *);
size_t TfLiteTensorByteSize(const TfLiteTensor *);
int TfLiteOpaqueTensorDim(const TfLiteOpaqueTensor *, int);
TfLiteSignatureRunner *TfLiteInterpreterGetSignatureRunner(TfLiteInterpreter *, const char *);
void TfLiteSignatureRunnerDelete(TfLiteSignatureRunner *);
int TfLiteSignatureRunnerAllocateTensors(TfLiteSignatureRunner *);
int TfLiteSignatureRunnerInvoke(TfLiteSignatureRunner *);
TfLiteTensor *TfLiteSignatureRunnerGetInputTensor(TfLiteSignatureRunner *, const char *);
const TfLiteTensor *TfLiteSignatureRunnerGetOutputTensor(const TfLiteSignatureRunner *, const char *);
int TfLiteTensorCopyFromBuffer(TfLiteTensor *, const void *, size_t);
int TfLiteTensorCopyToBuffer(const TfLiteTensor *, void *, size_t);

struct TfLiteDelegate;
// tflite/delegates/xnnpack/xnnpack_delegate.h, LiteRT 2.5.0
struct TfLiteXNNPackDelegateOptions {
    int32_t num_threads;
    uint32_t runtime_flags;
    uint32_t flags;
    void *weights_cache;
    bool handle_variable_ops;
    const char *weight_cache_file_path;
    int weight_cache_file_descriptor;
    void *weight_cache_provider;
    bool weight_cache_lock_memory;
};
TfLiteXNNPackDelegateOptions TfLiteXNNPackDelegateOptionsDefault();
TfLiteDelegate *TfLiteXNNPackDelegateCreate(const TfLiteXNNPackDelegateOptions *);
void TfLiteXNNPackDelegateDelete(TfLiteDelegate *);
void TfLiteInterpreterOptionsAddDelegate(TfLiteInterpreterOptions *, TfLiteDelegate *);
int TfLiteInterpreterResizeInputTensor(TfLiteInterpreter *, int, const int*, int);
TfLiteTensor *TfLiteInterpreterGetInputTensor(const TfLiteInterpreter *, int);
const TfLiteTensor *TfLiteInterpreterGetOutputTensor(const TfLiteInterpreter *, int);
int TfLiteInterpreterAllocateTensors(TfLiteInterpreter *);
int TfLiteInterpreterInvoke(TfLiteInterpreter *);

int TfLiteInterpreterOptionsEnableCancellation(TfLiteInterpreterOptions *, bool);
int TfLiteInterpreterCancel(const TfLiteInterpreter *);
int TfLiteInterpreterGetInputTensorCount(const TfLiteInterpreter *);
int TfLiteInterpreterGetOutputTensorCount(const TfLiteInterpreter *);
int TfLiteTensorType(const TfLiteTensor *);
int TfLiteTensorNumDims(const TfLiteTensor *);
int TfLiteTensorDim(const TfLiteTensor *, int);
void *TfLiteTensorData(const TfLiteTensor *);
}