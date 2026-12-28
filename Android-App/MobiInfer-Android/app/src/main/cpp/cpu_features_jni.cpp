#include <jni.h>

#if __has_include("common/arm64_cpu_features.h")
#include "common/arm64_cpu_features.h"
#elif __has_include("../../../../../../common/arm64_cpu_features.h")
#include "../../../../../../common/arm64_cpu_features.h"
#else
#error "arm64_cpu_features.h is required"
#endif

extern "C" JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_CpuFeatures_nativeArm64FeatureMask(JNIEnv *, jclass) {
    return static_cast<jlong>(mobiinfer::probe_arm64_cpu_feature_mask());
}
