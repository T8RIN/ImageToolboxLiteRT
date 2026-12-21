plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.android) apply false
    `maven-publish`
}

version = libs.versions.libVersion.get()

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
    compileSdk = libs.versions.androidCompileSdk.get().toInt()
    ndkVersion = libs.versions.androidNdk.get()

    defaultConfig {
        minSdk = libs.versions.androidMinSdk.get().toInt()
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
            version = libs.versions.androidCmake.get()
        }
    }

    compileOptions {
        val javaVersion = JavaVersion.toVersion(libs.versions.jvmTarget.get())
        sourceCompatibility = javaVersion
        targetCompatibility = javaVersion
    }

    publishing {
        singleVariant("release")
    }
}

dependencies {
    liteRtNative(libs.litert.ynnpack)

    api(libs.litert.ynnpack)
    api(libs.litert.lm)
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