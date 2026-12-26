pluginManagement {
    repositories {
        if (!System.getenv("CI").equals("true", ignoreCase = true)) {
            // China mirrors first (Aliyun) for local dev to avoid SSL peer reset on direct mavenCentral/google.
            // Skip on CI (e.g. GitHub Actions overseas runners) where Aliyun 502s abort Gradle without fallback.
            maven { url = uri("https://maven.aliyun.com/repository/google") }
            maven { url = uri("https://maven.aliyun.com/repository/public") }
            maven { url = uri("https://maven.aliyun.com/repository/gradle-plugin") }
        }
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}
plugins {
    id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0"
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        if (!System.getenv("CI").equals("true", ignoreCase = true)) {
            // China mirrors first for local dev; skip on CI to avoid overseas 502 failures.
            maven { url = uri("https://maven.aliyun.com/repository/google") }
            maven { url = uri("https://maven.aliyun.com/repository/public") }
        }
        google()
        mavenCentral()
    }
}

rootProject.name = "MobiInfer-Android"
include(":app")
