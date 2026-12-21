#pragma once

#include <cstddef>

// The LiteRT Android AAR exports the C API without its headers.
extern "C" {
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
}