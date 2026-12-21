package com.t8rin.litert

import java.io.File
import java.nio.FloatBuffer

class Q4Decoder(model: File) : AutoCloseable {

    private val lock = Any()
    private var handle = open(model.absolutePath).also {
        check(it != 0L) { "Cannot open ${model.name}" }
    }

    @Synchronized
    fun next(embeddings: FloatBuffer? = null): Int {
        check(handle != 0L)
        return nextToken(handle, embeddings)
    }

    fun cancel() {
        synchronized(lock) {
            if (handle != 0L) cancel(handle)
        }
    }

    @Synchronized
    override fun close() {
        synchronized(lock) {
            if (handle == 0L) return
            release(handle)
            handle = 0
        }
    }

    private external fun open(path: String): Long
    private external fun nextToken(handle: Long, embeddings: FloatBuffer?): Int
    private external fun cancel(handle: Long)
    private external fun release(handle: Long)

    private companion object {
        init {
            System.loadLibrary("litert_ops")
        }
    }
}