package com.t8rin.litert

import java.io.File

class FloatModel(
    file: File,
    threads: Int
) : AutoCloseable {

    private val lock = Any()
    private var handle = open(file.absolutePath, threads).also {
        check(it != 0L) { "Cannot open ${file.name}" }
    }

    val inputCount = inputCount(handle)

    @Synchronized
    fun run(
        input: FloatArray,
        shape: IntArray,
        outputShape: IntArray,
        vararg conditions: FloatArray
    ): FloatArray {
        check(handle != 0L)
        require(shape.size == 4 && outputShape.size == 4)
        return checkNotNull(invoke(handle, input, shape, outputShape, conditions)) {
            "LiteRT inference failed for ${shape.contentToString()}"
        }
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

    private external fun open(path: String, threads: Int): Long
    private external fun inputCount(handle: Long): Int

    private external fun invoke(
        handle: Long,
        input: FloatArray,
        shape: IntArray,
        outputShape: IntArray,
        conditions: Array<out FloatArray>
    ): FloatArray?

    private external fun cancel(handle: Long)
    private external fun release(handle: Long)

    private companion object {
        init {
            System.loadLibrary("litert_ops")
        }
    }
}