package com.spatialvision.app

import android.opengl.Matrix
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.TrackingState
import kotlin.math.min

/**
 * Distance WITHOUT the ARCore Depth API (for phones like the Galaxy A14 that support ARCore but not Depth).
 *
 * ARCore motion tracking still finds real 3-D points in metres (corners, edges, texture) and detects
 * vertical planes (walls, doors, cupboard fronts). Both are projected onto the screen and the nearest
 * one in each walking direction (LEFT / AHEAD / RIGHT) is used. Sparser than a depth image, but real
 * metres and very fast on any ARCore phone.
 */
class PointAnalyzer {
    class P(val sx: Float, val sy: Float, val m: Float)

    companion object {
        const val MIN_CONF = 0.2f
        const val MIN_POINTS = 3
        const val PERCENTILE = 0.15f
    }

    @Volatile var points: List<P> = emptyList()
        private set
    @Volatile var lastCount = 0
        private set

    private val view = FloatArray(16)
    private val proj = FloatArray(16)
    private val w4 = FloatArray(4)
    private val c4 = FloatArray(4)
    private val k4 = FloatArray(4)

    /** screen point (0..1) of a camera-space point, or null if outside the screen */
    private fun project(cx: Float, cy: Float, cz: Float): Pair<Float, Float>? {
        c4[0] = cx; c4[1] = cy; c4[2] = cz; c4[3] = 1f
        Matrix.multiplyMV(k4, 0, proj, 0, c4, 0)
        if (k4[3] <= 0f) return null
        val nx = k4[0] / k4[3]
        val ny = k4[1] / k4[3]
        if (nx < -1f || nx > 1f || ny < -1f || ny > 1f) return null
        return Pair((nx + 1f) / 2f, (1f - ny) / 2f)
    }

    fun process(frame: Frame, viewW: Int, viewH: Int): Sectors? {
        val cam = frame.camera
        if (cam.trackingState != TrackingState.TRACKING) return null
        cam.getViewMatrix(view, 0)
        cam.getProjectionMatrix(proj, 0, 0.05f, 20f)
        val list = ArrayList<P>()

        // 1) feature points of this frame
        val pc = frame.acquirePointCloud()
        try {
            val buf = pc.points
            val n = buf.remaining() / 4
            for (i in 0 until n) {
                if (buf.get(i * 4 + 3) < MIN_CONF) continue
                w4[0] = buf.get(i * 4); w4[1] = buf.get(i * 4 + 1); w4[2] = buf.get(i * 4 + 2); w4[3] = 1f
                Matrix.multiplyMV(c4, 0, view, 0, w4, 0)       // world -> camera (camera looks along -Z)
                val d = -c4[2]
                if (d < 0.05f || d > 8f) continue
                val s = project(c4[0], c4[1], c4[2]) ?: continue
                list.add(P(s.first, s.second, d))
            }
        } finally {
            pc.close()
        }

        // 2) walls / doors: vertical planes under a small grid of screen points
        if (viewW > 0 && viewH > 0) {
            for (gx in floatArrayOf(1f / 6, 0.5f, 5f / 6)) for (gy in floatArrayOf(0.25f, 0.4f, 0.55f)) {
                val hits = try { frame.hitTest(gx * viewW, gy * viewH) } catch (e: Exception) { continue }
                for (h in hits) {
                    val t = h.trackable
                    if (t is Plane && t.type == Plane.Type.VERTICAL && t.trackingState == TrackingState.TRACKING &&
                        t.isPoseInPolygon(h.hitPose)) {
                        // count a wall hit as several points so one wall is enough evidence
                        repeat(MIN_POINTS) { list.add(P(gx, gy, h.distance)) }
                        break
                    }
                }
            }
        }
        points = list
        lastCount = list.size

        val bySector = Array(3) { ArrayList<Float>() }
        for (p in list) {
            if (p.sy < DepthAnalyzer.BAND_TOP || p.sy > DepthAnalyzer.BAND_BOTTOM) continue
            bySector[min(2, (p.sx * 3).toInt().coerceAtLeast(0))].add(p.m)
        }
        fun near(i: Int): Float {
            val a = bySector[i]
            if (a.size < MIN_POINTS) return Float.NaN
            a.sort()
            return a[(a.size * PERCENTILE).toInt()]
        }
        return Sectors(near(0), near(1), near(2))
    }

    /** distance of a named object: median of the AR points inside its screen box */
    fun metersIn(x1: Float, y1: Float, x2: Float, y2: Float): Float {
        val inside = points.filter { it.sx in x1..x2 && it.sy in y1..y2 }.map { it.m }.sorted()
        return if (inside.size >= 2) inside[inside.size / 2] else Float.NaN
    }
}
