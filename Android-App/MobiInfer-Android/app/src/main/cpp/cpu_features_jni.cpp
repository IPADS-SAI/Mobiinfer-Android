#include <jni.h>

#include "android_backend_policy.h"
#include "jni_guard.h"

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

extern "C" JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_DeviceCapabilityProbeNative_nativeRestrictBackends(JNIEnv *, jclass, jint requested) {
    return jni_guard::jni_catch_all_with_fallback(
        [requested] { return static_cast<jint>(mobiinfer::android_restrict_backends(requested)); },
        [] { return jint{-1}; },
        [](const char *) {});
}
