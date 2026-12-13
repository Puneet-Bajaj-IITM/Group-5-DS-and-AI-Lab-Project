plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "in.serpentguard.serpentguard"
    // permission_handler_android needs API 37 (installed as "android-37.0").
    compileSdk {
        version = release(37) { minorApiLevel = 0 }
    }
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // TODO: Specify your own unique Application ID (https://developer.android.com/studio/build/application-id.html).
        applicationId = "in.serpentguard.serpentguard"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        // flutter_gemma (LiteRT-LM) needs API 24.
        minSdk = maxOf(flutter.minSdkVersion, 24)
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    // The photo path's pixel work in C (libsg_pixels.so), called from Dart through
    // dart:ffi: src/main/cpp/sg_pixels.c. Built for the ABIs Flutter targets.
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        release {
            // TODO: Add your own signing config for the release build.
            // Signing with the debug keys for now, so `flutter run --release` works.
            signingConfig = signingConfigs.getByName("debug")
            // Keep rules for libraries reached from native code (ONNX Runtime).
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    // flutter_gemma brings MediaPipe, embedding, RAG and image-generation libraries. The chat only runs a
    // .litertlm model, which flutter_gemma sends to the LiteRT-LM engine (liblitertlm_jni.so), so the rest
    // (about 116 MB on arm64) is left out of the APK.
    packaging {
        jniLibs {
            excludes += listOf(
                "**/libllm_inference_engine_jni.so",
                "**/libgecko_embedding_model_jni.so",
                "**/libgemma_embedding_model_jni.so",
                "**/libmediapipe_tasks_vision_jni.so",
                "**/libmediapipe_tasks_vision_image_generator_jni.so",
                "**/libimagegenerator_gpu.so",
                "**/libtext_chunker_jni.so",
                "**/libsqlite_vector_store_jni.so",
            )
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}

dependencies {
    implementation("androidx.exifinterface:exifinterface:1.4.1")
    // The live camera's own model lanes (LiveModels.kt). Same version as
    // flutter_onnxruntime 1.9.0 uses, so both paths run the same runtime.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.28.0")
}
