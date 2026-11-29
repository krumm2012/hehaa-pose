#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <stdint.h>
#include <string.h>

enum { MaxOutputRank = 8 };

@interface TennisCoreMLModel : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, copy) NSString *inputName;
@property(nonatomic, copy) NSString *outputName;
@property(nonatomic, copy) NSArray<NSNumber *> *outputShape;
@property(nonatomic) size_t width;
@property(nonatomic) size_t height;
@property(nonatomic) size_t outputCount;
@end

@implementation TennisCoreMLModel
@end

static void describe_error(char *buffer, size_t capacity, NSString *message) {
    if (buffer && capacity) {
        snprintf(buffer, capacity, "%s", message.UTF8String ?: "Unknown Core ML error");
    }
}

void *tennis_coreml_open(const char *compiled_path, const char *units, char *error, size_t error_cap) {
    @autoreleasepool {
        MLModelConfiguration *config = [MLModelConfiguration new];
        if (units && strcmp(units, "CPU_AND_NE") == 0) {
            config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        } else if (units && strcmp(units, "ALL") == 0) {
            config.computeUnits = MLComputeUnitsAll;
        } else {
            describe_error(error, error_cap, @"Unsupported Core ML compute units");
            return NULL;
        }
        NSString *path = compiled_path ? @(compiled_path) : nil;
        if (![path.pathExtension isEqualToString:@"mlmodelc"]) {
            describe_error(error, error_cap, @"Expected a compiled Core ML model");
            return NULL;
        }
        NSError *loadError = nil;
        NSURL *url = [NSURL fileURLWithPath:path isDirectory:YES];
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&loadError];
        if (!model) {
            describe_error(error, error_cap, loadError.localizedDescription);
            return NULL;
        }

        NSDictionary *inputs = model.modelDescription.inputDescriptionsByName;
        NSDictionary *outputs = model.modelDescription.outputDescriptionsByName;
        if (inputs.count != 1 || outputs.count != 1) {
            describe_error(error, error_cap, @"Expected one image input and one multiarray output");
            return NULL;
        }
        MLFeatureDescription *input = inputs.allValues.firstObject;
        MLFeatureDescription *output = outputs.allValues.firstObject;
        MLImageConstraint *image = input.imageConstraint;
        MLMultiArrayConstraint *array = output.multiArrayConstraint;
        if (input.type != MLFeatureTypeImage || image.pixelFormatType != kCVPixelFormatType_32BGRA ||
            image.pixelsWide <= 0 || image.pixelsHigh <= 0 ||
            output.type != MLFeatureTypeMultiArray || array.dataType != MLMultiArrayDataTypeFloat32 ||
            array.shape.count == 0 || array.shape.count > MaxOutputRank) {
            describe_error(error, error_cap, @"Unsupported Core ML image or multiarray signature");
            return NULL;
        }
        size_t outputCount = 1;
        for (NSNumber *dimension in array.shape) {
            NSInteger extent = dimension.integerValue;
            if (extent <= 0 || outputCount > SIZE_MAX / (size_t)extent) {
                describe_error(error, error_cap, @"Invalid Core ML output shape");
                return NULL;
            }
            outputCount *= (size_t)extent;
        }
        TennisCoreMLModel *state = [TennisCoreMLModel new];
        state.model = model;
        state.inputName = input.name;
        state.outputName = output.name;
        state.outputShape = array.shape;
        state.width = (size_t)image.pixelsWide;
        state.height = (size_t)image.pixelsHigh;
        state.outputCount = outputCount;
        return (__bridge_retained void *)state;
    }
}

int tennis_coreml_describe(void *model, char *json, size_t json_cap, char *error, size_t error_cap) {
    @autoreleasepool {
        if (!model || !json) {
            describe_error(error, error_cap, @"Missing Core ML model or description buffer");
            return 0;
        }
        TennisCoreMLModel *state = (__bridge TennisCoreMLModel *)model;
        NSDictionary *description = @{
            @"input": @{@"name": state.inputName, @"width": @(state.width), @"height": @(state.height)},
            @"output": @{@"name": state.outputName, @"shape": state.outputShape},
        };
        NSError *jsonError = nil;
        NSData *data = [NSJSONSerialization dataWithJSONObject:description options:0 error:&jsonError];
        if (!data || data.length >= json_cap) {
            describe_error(error, error_cap, jsonError.localizedDescription ?: @"Core ML description buffer is too small");
            return 0;
        }
        memcpy(json, data.bytes, data.length);
        json[data.length] = '\0';
        return 1;
    }
}

typedef struct {
    size_t dims[MaxOutputRank];
    size_t strides[MaxOutputRank];
} OutputLayout;

static BOOL copy_output(MLMultiArray *array, NSArray<NSNumber *> *shape, float *output, size_t count) {
    if (!array || array.dataType != MLMultiArrayDataTypeFloat32 || ![array.shape isEqualToArray:shape] ||
        array.strides.count != shape.count || count > SIZE_MAX / sizeof(float)) {
        return NO;
    }
    size_t rank = shape.count;
    NSArray<NSNumber *> *strides = array.strides;
    OutputLayout layout = {0};
    size_t lastIndex = 0;
    for (size_t axis = 0; axis < rank; ++axis) {
        layout.dims[axis] = shape[axis].unsignedLongLongValue;
        NSInteger stride = strides[axis].integerValue;
        if (stride <= 0 || layout.dims[axis] - 1 > (SIZE_MAX - lastIndex) / (size_t)stride) {
            return NO;
        }
        layout.strides[axis] = (size_t)stride;
        lastIndex += (layout.dims[axis] - 1) * (size_t)stride;
    }
    __block BOOL copied = NO;
    [array getBytesWithHandler:^(const void *bytes, NSInteger size) {
        if (!bytes || size < 0 || lastIndex >= (size_t)size / sizeof(float)) {
            return;
        }
        const float *source = bytes;
        size_t innerCount = layout.dims[rank - 1];
        size_t innerStride = layout.strides[rank - 1];
        for (size_t row = 0; row < count / innerCount; ++row) {
            size_t remaining = row;
            size_t offset = 0;
            for (size_t axis = rank - 1; axis > 0; --axis) {
                offset += (remaining % layout.dims[axis - 1]) * layout.strides[axis - 1];
                remaining /= layout.dims[axis - 1];
            }
            float *rowOutput = output + row * innerCount;
            if (innerStride == 1) {
                memcpy(rowOutput, source + offset, innerCount * sizeof(float));
            } else {
                for (size_t col = 0; col < innerCount; ++col) {
                    rowOutput[col] = source[offset + col * innerStride];
                }
            }
        }
        copied = YES;
    }];
    return copied;
}

int tennis_coreml_predict(void *model, const uint8_t *rgb, size_t byte_count,
                          float *output, size_t output_count, char *error, size_t error_cap) {
    @autoreleasepool {
        TennisCoreMLModel *state = (__bridge TennisCoreMLModel *)model;
        if (!state || !rgb || !output || output_count != state.outputCount ||
            state.width > SIZE_MAX / 3 / state.height ||
            byte_count != state.width * state.height * 3) {
            describe_error(error, error_cap, @"Core ML input or output buffer has an unexpected size");
            return 0;
        }
        CVPixelBufferRef pixel = NULL;
        if (CVPixelBufferCreate(kCFAllocatorDefault, state.width, state.height,
                                kCVPixelFormatType_32BGRA, NULL, &pixel) != kCVReturnSuccess) {
            describe_error(error, error_cap, @"Could not create Core ML input pixel buffer");
            return 0;
        }
        if (CVPixelBufferLockBaseAddress(pixel, 0) != kCVReturnSuccess) {
            CVPixelBufferRelease(pixel);
            describe_error(error, error_cap, @"Could not access Core ML input pixel buffer");
            return 0;
        }
        uint8_t *pixels = CVPixelBufferGetBaseAddress(pixel);
        size_t rowBytes = CVPixelBufferGetBytesPerRow(pixel);
        for (size_t y = 0; y < state.height; ++y) {
            uint8_t *dest = pixels + y * rowBytes;
            for (size_t x = 0; x < state.width; ++x) {
                dest[4*x + 0] = rgb[3*x + 2];
                dest[4*x + 1] = rgb[3*x + 1];
                dest[4*x + 2] = rgb[3*x + 0];
                dest[4*x + 3] = 255;
            }
            rgb += state.width * 3;
        }
        CVPixelBufferUnlockBaseAddress(pixel, 0);
        MLFeatureValue *image = [MLFeatureValue featureValueWithPixelBuffer:pixel];
        CVPixelBufferRelease(pixel);
        NSError *predictError = nil;
        id<MLFeatureProvider> input = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{state.inputName: image} error:&predictError];
        if (!input) {
            describe_error(error, error_cap, predictError.localizedDescription);
            return 0;
        }
        @synchronized(state) {
            id<MLFeatureProvider> result = [state.model predictionFromFeatures:input error:&predictError];
            if (!result) {
                describe_error(error, error_cap, predictError.localizedDescription);
                return 0;
            }
            MLMultiArray *array = [result featureValueForName:state.outputName].multiArrayValue;
            if (!copy_output(array, state.outputShape, output, output_count)) {
                describe_error(error, error_cap, @"Core ML output layout differs from the model description");
                return 0;
            }
        }
        return 1;
    }
}

void tennis_coreml_close(void *model) {
    @autoreleasepool {
        id released = (__bridge_transfer id)model;
        (void)released;
    }
}
