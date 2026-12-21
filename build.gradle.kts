plugins {
    id("com.android.library") version "9.5.3"
    id("org.jetbrains.kotlin.android") version "2.5.0" apply false
    id("maven-publish")
}

val liteRtNative = configurations.create("liteRtNative") {
    isCanBeConsumed = false
    isTransitive = false
}

val liteRtDirectory = layout.buildDirectory.dir("litert")
val extractLiteRt = tasks.register<Sync>("extractLiteRt") {
    from(zipTree(liteRtNative.elements.map { it.single().asFile }))
    include("jni/*/libLiteRt.so")
    into(liteRtDirectory)
}

tasks.configureEach {
    if (name.startsWith("configureCMake") || name.startsWith("buildCMake")) {
        dependsOn(extractLiteRt)
    }
}

android {
    namespace = "com.t8rin.litert"
    compileSdk = 37
    ndkVersion = "28.1.13356709"

    defaultConfig {
        minSdk = 24
        ndk.abiFilters += setOf("armeabi-v7a", "arm64-v8a", "x86_64")
        externalNativeBuild {
            cmake {
                arguments += "-DLITERT_DIR=${liteRtDirectory.get().asFile.absolutePath}"
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    publishing {
        singleVariant("release")
    }
}

dependencies {
    val liteRt = "com.google.ai.edge.litert:litert-ynnpack:2.5.0"
    liteRtNative(liteRt)
    api(liteRt)
    api("com.google.ai.edge.litertlm:litertlm-android:0.21.0")
}

afterEvaluate {
    publishing {
        publications {
            create<MavenPublication>("release") {
                from(components["release"])
            }
        }
    }
}