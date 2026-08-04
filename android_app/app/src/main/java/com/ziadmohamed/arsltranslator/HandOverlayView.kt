package com.ziadmohamed.arsltranslator

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark

class HandOverlayView(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    private var landmarks: List<NormalizedLandmark> = emptyList()
    private var imageWidth = 1
    private var imageHeight = 1

    private val pointPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.FILL
        strokeWidth = 8f
    }

    private val linePaint = Paint().apply {
        color = Color.YELLOW
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }

    // Hand connections (MediaPipe's 21-point skeleton)
    private val connections = listOf(
        0 to 1, 1 to 2, 2 to 3, 3 to 4,        // thumb
        0 to 5, 5 to 6, 6 to 7, 7 to 8,        // index
        5 to 9, 9 to 10, 10 to 11, 11 to 12,   // middle
        9 to 13, 13 to 14, 14 to 15, 15 to 16, // ring
        13 to 17, 17 to 18, 18 to 19, 19 to 20,// pinky
        0 to 17                                 // palm base
    )

    fun setResults(newLandmarks: List<NormalizedLandmark>, width: Int, height: Int) {
        landmarks = newLandmarks
        imageWidth = width
        imageHeight = height
        invalidate() // triggers redraw
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (landmarks.isEmpty()) return

        val scaleX = this.width.toFloat() / imageWidth
        val scaleY = this.height.toFloat() / imageHeight

        // Draw connections first (so points sit on top)
        for ((startIdx, endIdx) in connections) {
            val start = landmarks[startIdx]
            val end = landmarks[endIdx]
            canvas.drawLine(
                start.x() * imageWidth * scaleX,
                start.y() * imageHeight * scaleY,
                end.x() * imageWidth * scaleX,
                end.y() * imageHeight * scaleY,
                linePaint
            )
        }

        // Draw points
        for (lm in landmarks) {
            canvas.drawCircle(
                lm.x() * imageWidth * scaleX,
                lm.y() * imageHeight * scaleY,
                8f,
                pointPaint
            )
        }
    }
}