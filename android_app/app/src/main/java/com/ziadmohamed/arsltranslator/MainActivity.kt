package com.ziadmohamed.arsltranslator

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class MainActivity : AppCompatActivity() {

    // ── Views ────────────────────────────────────────────────
    private lateinit var viewFinder: PreviewView
    private lateinit var handOverlay: HandOverlayView
    private lateinit var wordText: TextView
    private lateinit var debugText: TextView
    private lateinit var clearButton: Button
    private lateinit var debugToggle: Button

    // ── ML ───────────────────────────────────────────────────
    private lateinit var handLandmarker: HandLandmarker
    private lateinit var classifier: Interpreter

    private val arabicLetters = arrayOf(
        "ا", "ال", "ب", "ة", "ت", "ث", "ج", "ح", "خ", "د",
        "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع",
        "غ", "ف", "ق", "ك", "ل", "لا", "م", "ن", "ه", "و", "ي"
    )

    // ── Word-building state ─────────────────────────────────
    private lateinit var sentenceText: TextView
    private lateinit var spaceButton: Button

    private val STABLE_FRAMES = 10
    private val COOLDOWN_FRAMES = 7
    private val NO_HAND_FRAMES_FOR_WORD_BREAK = 20
    private val predictionBuffer = ArrayDeque<String>()
    private var cooldownCounter = 0
    private val currentWord = StringBuilder()
    private val sentence = StringBuilder()
    private var lastCommitted: String? = null
    private var noHandFrameCount = 0
    private var lastInferenceStartTime = 0L

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else debugText.text = "Camera permission denied"
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        handOverlay = findViewById(R.id.handOverlay)
        wordText = findViewById(R.id.wordText)
        debugText = findViewById(R.id.debugText)
        clearButton = findViewById(R.id.clearButton)
        debugToggle = findViewById(R.id.debugToggle)

        sentenceText = findViewById(R.id.sentenceText)
        spaceButton = findViewById(R.id.spaceButton)

        spaceButton.setOnClickListener {
            commitWordToSentence()
            refreshTextViews()
        }

        clearButton.setOnClickListener {
            currentWord.clear()
            sentence.clear()
            lastCommitted = null
            predictionBuffer.clear()
            noHandFrameCount = 0
            refreshTextViews()
        }

        debugToggle.setOnClickListener {
            debugText.visibility =
                if (debugText.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        }

        setupHandLandmarker()
        setupClassifier()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun commitWordToSentence() {
        if (currentWord.isNotEmpty()) {
            if (sentence.isNotEmpty()) sentence.append(" ")
            sentence.append(currentWord)
            currentWord.clear()
        }
        lastCommitted = null
        predictionBuffer.clear()
        noHandFrameCount = 0
    }

    private fun refreshTextViews() {
        sentenceText.text = if (sentence.isEmpty()) "..." else sentence.toString()
        wordText.text = currentWord.toString()
    }

    private fun setupHandLandmarker() {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("hand_landmarker.task")
            .build()

        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumHands(1)
            .setResultListener(::onHandResult)
            .setErrorListener { e -> debugText.text = "Landmarker error: ${e.message}" }
            .build()

        handLandmarker = HandLandmarker.createFromOptions(this, options)
    }

    private fun setupClassifier() {
        val assetFileDescriptor = assets.openFd("hand_classifier.tflite")
        val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val modelBuffer: MappedByteBuffer = fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            assetFileDescriptor.startOffset,
            assetFileDescriptor.declaredLength
        )
        classifier = Interpreter(modelBuffer)
        debugText.text = "Models ready, starting camera..."
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxLogit = logits.max()
        val exps = logits.map { kotlin.math.exp((it - maxLogit).toDouble()) }
        val sumExps = exps.sum()
        return exps.map { (it / sumExps).toFloat() }.toFloatArray()
    }

    private fun onHandResult(
        result: HandLandmarkerResult,
        input: com.google.mediapipe.framework.image.MPImage
    ) {
        val landmarkLatencyMs = System.currentTimeMillis() - lastInferenceStartTime

        if (result.landmarks().isEmpty()) {
            predictionBuffer.clear()
            lastCommitted = null
            noHandFrameCount++

            if (noHandFrameCount == NO_HAND_FRAMES_FOR_WORD_BREAK) {
                commitWordToSentence()
            }

            runOnUiThread {
                handOverlay.setResults(emptyList(), input.width, input.height)
                refreshTextViews()
                debugText.text = "No hand detected\nLandmark latency: ${landmarkLatencyMs}ms"
            }
            return
        }

        noHandFrameCount = 0

        val landmarks = result.landmarks()[0]

        runOnUiThread {
            handOverlay.setResults(landmarks, input.width, input.height)
        }

        // ── Normalize landmarks exactly like the training pipeline ──
        // Step 1: subtract wrist (landmark 0) so wrist becomes origin
        val raw = Array(21) { i ->
            floatArrayOf(landmarks[i].x(), landmarks[i].y(), landmarks[i].z())
        }
        val wrist = raw[0]
        val centered = raw.map {
            floatArrayOf(it[0] - wrist[0], it[1] - wrist[1], it[2] - wrist[2])
        }

        // Step 2: normalize by distance from wrist to middle-finger MCP (landmark 9)
        val mcp9 = centered[9]
        val scale = kotlin.math.sqrt(mcp9[0] * mcp9[0] + mcp9[1] * mcp9[1] + mcp9[2] * mcp9[2])

        val inputArray = FloatArray(63)
        if (scale > 0f) {
            centered.forEachIndexed { i, coord ->
                inputArray[i * 3] = coord[0] / scale
                inputArray[i * 3 + 1] = coord[1] / scale
                inputArray[i * 3 + 2] = coord[2] / scale
            }
        } else {
            centered.forEachIndexed { i, coord ->
                inputArray[i * 3] = coord[0]
                inputArray[i * 3 + 1] = coord[1]
                inputArray[i * 3 + 2] = coord[2]
            }
        }

        // ── Classify ─────────────────────────────────────────
        val classifyStart = System.currentTimeMillis()

        val inputBuffer = arrayOf(inputArray)
        val outputBuffer = Array(1) { FloatArray(31) }
        classifier.run(inputBuffer, outputBuffer)

        val classifyLatencyMs = System.currentTimeMillis() - classifyStart

        val rawScores = outputBuffer[0]
        val scores = softmax(rawScores)

        var maxIdx = 0
        for (i in scores.indices) if (scores[i] > scores[maxIdx]) maxIdx = i
        val letter = arabicLetters[maxIdx]
        val confidenceFraction = scores[maxIdx]
        val confidence = (confidenceFraction * 100).toInt()

        val top3 = scores.indices.sortedByDescending { scores[it] }.take(3)
            .joinToString(" | ") { "${arabicLetters[it]}:${(scores[it] * 100).toInt()}%" }

        // ── Word-building logic (ported from the Python prototype) ──
        predictionBuffer.addLast(letter)
        if (predictionBuffer.size > STABLE_FRAMES) predictionBuffer.removeFirst()

        val status: String
        if (cooldownCounter > 0) {
            cooldownCounter--
            status = "..."
        } else if (
            predictionBuffer.size == STABLE_FRAMES &&
            predictionBuffer.toSet().size == 1 &&
            confidenceFraction > 0.8f
        ) {
            if (letter != lastCommitted) {
                currentWord.append(letter)
                lastCommitted = letter
                cooldownCounter = COOLDOWN_FRAMES
                predictionBuffer.clear()
            }
            status = "✓ $letter"
        } else {
            status = "$letter ($confidence%)"
        }

        val wristLandmark = landmarks[0]
        val indexTip = landmarks[8]

        runOnUiThread {
            refreshTextViews()
            debugText.text = buildString {
                append("Status: $status\n")
                append("Top3: $top3\n")
                append("Landmark: ${landmarkLatencyMs}ms | Classify: ${classifyLatencyMs}ms\n")
                append("Wrist: (%.2f, %.2f, %.2f)\n".format(wristLandmark.x(), wristLandmark.y(), wristLandmark.z()))
                append("IndexTip: (%.2f, %.2f, %.2f)".format(indexTip.x(), indexTip.y(), indexTip.z()))
            }
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            imageAnalysis.setAnalyzer(ContextCompat.getMainExecutor(this)) { imageProxy ->
                val rotationDegrees = imageProxy.imageInfo.rotationDegrees
                var bitmap = imageProxy.toBitmap()

                val matrix = android.graphics.Matrix()
                matrix.postRotate(rotationDegrees.toFloat())
                matrix.postScale(-1f, 1f) // mirror for front camera

                bitmap = android.graphics.Bitmap.createBitmap(
                    bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
                )

                val mpImage = BitmapImageBuilder(bitmap).build()
                lastInferenceStartTime = System.currentTimeMillis()
                handLandmarker.detectAsync(mpImage, imageProxy.imageInfo.timestamp)
                imageProxy.close()
            }

            val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis)

        }, ContextCompat.getMainExecutor(this))
    }
}