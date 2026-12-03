package com.spatialvision.app

import android.opengl.Matrix
import android.os.SystemClock
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import kotlin.math.min

/**
 * Distance WITHOUT the ARCore Depth API (phones like the Galaxy A14 support ARCore but not Depth).
 *
 * Uses three things ARCore gives on every supported phone, all in real metres:
 *  1. 3-D feature points (corners, edges, texture). Remembered for 2 s, so a few points per frame add up.
 *  2. The FLOOR (lowest horizontal plane). Points close to the floor are ignored (the floor is not an
 *     obstacle), points between 15 cm and 2 m above it are obstacles - a bed, a cupboard, a person.
 *  3. Planes under a grid of screen points: walls/doors/cupboard fronts (vertical planes) and raised
 *     flat surfaces such as a bed or a table top (horizontal planes above the floor).
 * The nearest obstacle in each walking direction (LEFT / AHEAD / RIGHT) is reported.
 */
class PointAnalyzer {
    class P(val sx: Float, val sy: Float, val m: Float)
    private class WP(val x: Float, val y: Float, val z: Float, val t: Long)

    companion object {
        const val MIN_CONF = 0.15f
        const val MIN_POINTS = 2
        const val PERCENTILE = 0.10f
        const val MEMORY_MS = 2000L
        const val MAX_MEMORY = 4000
        const val MIN_HEIGHT = 0.15f   // m above the floor: lower = floor itself
        const val MAX_HEIGHT = 2.0f    // m above the floor: higher = ceiling / above the head
        const val DEFAULT_PHONE_HEIGHT = 1.3f
        val GRID_X = floatArrayOf(0.1f, 0.3f, 0.5f, 0.7f, 0.9f)
        val GRID_Y = floatArrayOf(0.2f, 0.4f, 0.6f, 0.8f)
    }

    @Volatile var points: List<P> = emptyList()
        private set
    @Volatile var lastCount = 0
        private set
    @Volatile var floorKnown = false
        private set

    private val memory = ArrayDeque<WP>()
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

    /** height of the floor in world coordinates: lowest upward plane well below the phone, else a guess */
    private fun floorY(session: Session, camY: Float): Float {
        var best = Float.NaN
        try {
            for (p in session.getAllTrackables(Plane::class.java)) {
                if (p.trackingState != TrackingState.TRACKING || p.subsumedBy != null) continue
                if (p.type != Plane.Type.HORIZONTAL_UPWARD_FACING) continue
                val y = p.centerPose.ty()
                if (y < camY - 0.6f && (best.isNaN() || y < best)) best = y
            }
        } catch (e: Exception) {
        }
        floorKnown = !best.isNaN()
        return if (best.isNaN()) camY - DEFAULT_PHONE_HEIGHT else best
    }

    fun process(frame: Frame, session: Session, viewW: Int, viewH: Int): Sectors? {
        val cam = frame.camera
        if (cam.trackingState != TrackingState.TRACKING) return null
        cam.getViewMatrix(view, 0)
        cam.getProjectionMatrix(proj, 0, 0.05f, 20f)
        val now = SystemClock.uptimeMillis()
        val floor = floorY(session, cam.pose.ty())

        // 1) remember this frame's feature points for a short time
        val pc = frame.acquirePointCloud()
        try {
            val buf = pc.points
            val n = buf.remaining() / 4
            for (i in 0 until n) {
                if (buf.get(i * 4 + 3) < MIN_CONF) continue
                memory.addLast(WP(buf.get(i * 4), buf.get(i * 4 + 1), buf.get(i * 4 + 2), now))
            }
        } finally {
            pc.close()
        }
        while (memory.isNotEmpty() && (now - memory.first().t > MEMORY_MS || memory.size > MAX_MEMORY)) memory.removeFirst()

        // obstacle points (not floor, not ceiling) -> screen position + forward distance
        val list = ArrayList<P>()
        for (p in memory) {
            val h = p.y - floor
            if (h < MIN_HEIGHT || h > MAX_HEIGHT) continue
            w4[0] = p.x; w4[1] = p.y; w4[2] = p.z; w4[3] = 1f
            Matrix.multiplyMV(c4, 0, view, 0, w4, 0)   // world -> camera (camera looks along -Z)
            val d = -c4[2]
            if (d < 0.1f || d > 8f) continue
            val s = project(c4[0], c4[1], c4[2]) ?: continue
            list.add(P(s.first, s.second, d))
        }

        // 2) planes under a grid of screen points: walls/doors, and raised surfaces like a bed or table
        if (viewW > 0 && viewH > 0) {
            for (gx in GRID_X) for (gy in GRID_Y) {
                val hits = try { frame.hitTest(gx * viewW, gy * viewH) } catch (e: Exception) { continue }
                for (hit in hits) {
                    val t = hit.trackable
                    if (t !is Plane || t.trackingState != TrackingState.TRACKING || !t.isPoseInPolygon(hit.hitPose)) continue
                    val raised = hit.hitPose.ty() - floor
                    val obstacle = t.type == Plane.Type.VERTICAL ||
                        (t.type == Plane.Type.HORIZONTAL_UPWARD_FACING && raised in MIN_HEIGHT..MAX_HEIGHT)
                    if (obstacle) repeat(MIN_POINTS) { list.add(P(gx, gy, hit.distance)) }
                    break   // first plane hit is the visible one
                }
            }
        }
        points = list
        lastCount = list.size

        val bySector = Array(3) { ArrayList<Float>() }
        for (p in list) bySector[min(2, (p.sx * 3).toInt().coerceAtLeast(0))].add(p.m)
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
