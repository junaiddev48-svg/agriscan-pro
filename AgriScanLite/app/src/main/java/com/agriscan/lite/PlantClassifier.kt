package com.agriscan.lite

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

data class Prediction(val label: String, val confidence: Float, val top3: String)

/**
 * Loads model.tflite + labels.txt + preprocess.txt from assets and runs
 * inference on-device. preprocess.txt tells us how the model was trained:
 *   "imagenet" -> MobileNetV2 preprocess_input, maps [0,255] to [-1,1]
 *   "rescale"  -> divide by 255, maps to [0,1]
 * This MUST match training, or predictions are garbage.
 */
class PlantClassifier(context: Context) {

    private val interpreter: Interpreter
    private val labels: List<String>
    private val mode: String
    private val inputSize = 224

    init {
        interpreter = Interpreter(loadModelFile(context, "model.tflite"))
        labels = context.assets.open("labels.txt").bufferedReader().readLines()
            .map { it.trim() }.filter { it.isNotEmpty() }
        mode = try {
            context.assets.open("preprocess.txt").bufferedReader().readText().trim()
        } catch (e: Exception) { "rescale" }
    }

    private fun loadModelFile(context: Context, name: String): MappedByteBuffer {
        val fd = context.assets.openFd(name)
        FileInputStream(fd.fileDescriptor).use { input ->
            val channel = input.channel
            return channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

    fun classify(bitmap: Bitmap): Prediction {
        val resized = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
        val input = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
        input.order(ByteOrder.nativeOrder())

        val pixels = IntArray(inputSize * inputSize)
        resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        for (p in pixels) {
            val r = (p shr 16 and 0xFF).toFloat()
            val g = (p shr 8 and 0xFF).toFloat()
            val b = (p and 0xFF).toFloat()
            if (mode == "imagenet") {           // [-1, 1]
                input.putFloat(r / 127.5f - 1f)
                input.putFloat(g / 127.5f - 1f)
                input.putFloat(b / 127.5f - 1f)
            } else {                             // [0, 1]
                input.putFloat(r / 255f)
                input.putFloat(g / 255f)
                input.putFloat(b / 255f)
            }
        }

        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(input, output)
        val probs = output[0]

        val best = probs.indices.maxByOrNull { probs[it] } ?: 0
        val order = probs.indices.sortedByDescending { probs[it] }
        val top3 = order.take(3).joinToString(", ") {
            "${pretty(labels[it])} (${(probs[it] * 100).toInt()}%)"
        }
        return Prediction(labels[best], probs[best] * 100f, top3)
    }

    private fun pretty(label: String) =
        label.replace("___", " - ").replace("_", " ")

    fun close() = interpreter.close()
}
