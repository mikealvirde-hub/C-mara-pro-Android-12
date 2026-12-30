package com.mike.camara

import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.ImageFormat
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.SurfaceTexture
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.location.Location
import android.location.LocationManager
import android.media.ImageReader
import android.media.MediaActionSound
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.provider.MediaStore
import android.util.Range
import android.util.Size
import android.view.OrientationEventListener
import android.view.Surface
import android.view.TextureView
import androidx.exifinterface.media.ExifInterface
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.MatOfDouble
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.Size as CvSize
import org.opencv.features2d.DescriptorMatcher
import org.opencv.features2d.ORB
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class Camera2Engine(
    private val context: Context,
    private val onStatusUpdate: (String) -> Unit,
    private val onMediaSaved: (String, Bitmap?, Uri?) -> Unit,
    private val onRecordingState: (Boolean) -> Unit,
    private val onFacesDetected: (List<RectF>) -> Unit,
    private val onPanoramaProgress: (Float, Float, Boolean, Bitmap?) -> Unit,
    private val isExternalCaptureMode: Boolean = false,
    private val externalOutputUri: Uri? = null,
    private val onExternalCaptureComplete: ((Bitmap?, Uri?) -> Unit)? = null
) {
    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager

    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewRequestBuilder: CaptureRequest.Builder? = null
    private var imageReader: ImageReader? = null
    private var mediaRecorder: MediaRecorder? = null
    private var currentVideoFile: File? = null
    private var activeTextureView: TextureView? = null
    private var currentBufferSize: Size = Size(1920, 1080)

    private var lensFacing: Int = CameraCharacteristics.LENS_FACING_BACK
    private var mainBackCameraId: String? = null
    private var macroBackCameraId: String? = null
    private var frontCameraId: String? = null
    private var useMacroLens: Boolean = false
    private var macroHdEnabled: Boolean = false

    fun isMacroHdActive(): Boolean = macroHdEnabled && !isFrontCamera()

    fun toggleMacroHd(): Boolean {
        if (isFrontCamera()) {
            macroHdEnabled = false
            return false
        }
        macroHdEnabled = !macroHdEnabled
        if (macroHdEnabled) {
            val maxZ = characteristics?.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM) ?: 4.0f
            zoomRatio = min(2.0f, max(1.0f, maxZ))
            updatePreview()
            triggerTouchFocus(0.5f, 0.5f, autoCaptureAfter = false)
            onStatusUpdate("Macro HD 2x • Enfoque cercano (13MP)")
        } else {
            zoomRatio = 1.0f
            updatePreview()
            onStatusUpdate("Turbo HAL • Principal (13MP)")
        }
        return macroHdEnabled
    }

    fun hasMacroLens(): Boolean {
        discoverCameraLenses()
        return macroBackCameraId != null
    }

    fun isMacroActive(): Boolean = useMacroLens && !isFrontCamera() && macroBackCameraId != null

    fun toggleMacroLens(textureView: TextureView): Boolean {
        discoverCameraLenses()
        if (macroBackCameraId == null) return false
        lensFacing = CameraCharacteristics.LENS_FACING_BACK
        useMacroLens = !useMacroLens
        zoomRatio = 1.0f
        exposureCompensation = 0
        retryCount = 0
        openCamera(textureView)
        return useMacroLens
    }

    fun getCameraDiagnostics(): String {
        discoverCameraLenses()
        val sb = StringBuilder()
        try {
            for (id in cameraManager.cameraIdList) {
                val c = cameraManager.getCameraCharacteristics(id)
                val facing = when (c.get(CameraCharacteristics.LENS_FACING)) {
                    CameraCharacteristics.LENS_FACING_BACK -> "Trasera"
                    CameraCharacteristics.LENS_FACING_FRONT -> "Frontal"
                    else -> "Ext"
                }
                val px = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
                val mp = if (px != null) (px.width * px.height) / 1_000_000.0 else 0.0
                val tag = when (id) {
                    mainBackCameraId -> " [Principal]"
                    macroBackCameraId -> " [Macro]"
                    frontCameraId -> " [Selfie]"
                    else -> ""
                }
                sb.append("ID $id: $facing ${String.format(Locale.US, "%.1f", mp)}MP$tag\n")
            }
        } catch (_: Throwable) {
            sb.append("No se pudo leer lista de lentes")
        }
        return sb.toString().trim()
    }

    private fun discoverCameraLenses() {
        if (mainBackCameraId != null || frontCameraId != null) return
        try {
            val backList = mutableListOf<Pair<String, Double>>()
            for (id in cameraManager.cameraIdList) {
                val c = cameraManager.getCameraCharacteristics(id)
                val facing = c.get(CameraCharacteristics.LENS_FACING)
                val px = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
                val mp = if (px != null) (px.width * px.height) / 1_000_000.0 else 0.0
                if (facing == CameraCharacteristics.LENS_FACING_BACK) {
                    backList.add(id to mp)
                } else if (facing == CameraCharacteristics.LENS_FACING_FRONT && frontCameraId == null) {
                    frontCameraId = id
                }
            }
            if (backList.isNotEmpty()) {
                backList.sortByDescending { it.second }
                mainBackCameraId = backList.first().first
                // Si el HAL expone un lente trasero secundario (ej. Macro 2MP del A02s), lo asignamos
                val secondary = backList.drop(1).firstOrNull { it.second >= 1.5 && it.second <= 5.5 }
                macroBackCameraId = secondary?.first
            }
        } catch (_: Throwable) {
        }
    }
    private var currentCameraId: String = "0"
    private var characteristics: CameraCharacteristics? = null
    private var retryCount = 0
    private var openCvReady: Boolean = false
    private var deviceOrientationDeg: Int = 0

    // Estado de exposición y sincronización exacta de Flash LED (cero desfase con obturador)
    private var lastAeState: Int = CaptureResult.CONTROL_AE_STATE_INACTIVE
    private var synchronizedFlashRunnable: Runnable? = null
    private var torchFlashPulseActive = false

    private val orientationListener = object : OrientationEventListener(context) {
        override fun onOrientationChanged(orientation: Int) {
            if (orientation == ORIENTATION_UNKNOWN) return
            deviceOrientationDeg = when {
                orientation in 45..134 -> 90
                orientation in 135..224 -> 180
                orientation in 225..314 -> 270
                else -> 0
            }
        }
    }

    init {
        openCvReady = try {
            OpenCVLoader.initLocal()
        } catch (_: Throwable) {
            false
        }
        if (orientationListener.canDetectOrientation()) {
            orientationListener.enable()
        }
    }

    var hdrPlusEnabled: Boolean = true
    var beautyLevel: Float = 0.0f
    var nightModeEnabled: Boolean = false
    var flashMode: String = "AUTO"
    var scenePreset: String = "AUTO"
    var watermarkEnabled: Boolean = false
    var dateTimeWatermarkEnabled: Boolean = false
    var locationTagEnabled: Boolean = false
    var shutterSoundEnabled: Boolean = true
    var unlockHalLimits: Boolean = true
    var zoomRatio: Float = 1.0f
    var exposureCompensation: Int = 0
    var proModeEnabled: Boolean = false
    var manualIso: Int? = null
    var manualExposureNs: Long? = null
    var manualFocusDistance: Float? = null
    var wbMode: Int = CaptureRequest.CONTROL_AWB_MODE_AUTO

    // Motor Panorámico v3.0 estilo Samsung: guía en vivo + cuadros clave nítidos + OpenCV Stitcher anti-temblor
    private var isCapturingPanorama = false
    private var panoDirection: Int = 1
    private val panoKeyframes = mutableListOf<Bitmap>()
    private var panoAccumulatedDxPx: Float = 0f
    private var panoSinceLastKeyDxPx: Float = 0f
    private var panoCumulativeDy: Float = 0f
    private var panoPitchOffset: Float = 0f
    private var panoPrevGrayFloat: Mat? = null
    private var panoHannWindow: Mat? = null
    private var panoFrameWidth: Int = 0
    private var panoFrameHeight: Int = 0
    private var panoTickRunnable: Runnable? = null
    private var panoBusyProcessingFrame = false
    private val panoMaxKeyframes = 9

    private var nightBurstRemaining = 0
    private val nightBurstBitmaps = mutableListOf<Bitmap>()

    var isRecording: Boolean = false
        private set

    private val actionSound = MediaActionSound()



    fun startBackgroundThread() {
        if (backgroundThread != null) return
        // Prioridad URGENT_DISPLAY nativa y autónoma
        backgroundThread = HandlerThread(
            "CamaraPro_A12_Thread",
            Process.THREAD_PRIORITY_URGENT_DISPLAY
        ).also { it.start() }
        backgroundHandler = Handler(backgroundThread!!.looper)
    }

    fun stopBackgroundThread() {
        backgroundThread?.quitSafely()
        try {
            backgroundThread?.join()
            backgroundThread = null
            backgroundHandler = null
        } catch (_: InterruptedException) {
        }
    }

    fun isFrontCamera(): Boolean = lensFacing == CameraCharacteristics.LENS_FACING_FRONT

    private fun hasHardwareFlash(): Boolean {
        return !isFrontCamera() && (characteristics?.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true)
    }

    fun getMaxZoom(): Float {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val range = characteristics?.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
            if (range != null) return min(4.0f, range.upper)
        }
        val maxDigital = characteristics?.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM) ?: 4.0f
        return min(4.0f, max(1.0f, maxDigital))
    }

    fun getMinFocusDistance(): Float {
        return characteristics?.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 10.0f
    }

    fun configureTextureTransform(viewWidth: Int = 0, viewHeight: Int = 0) {
        val tv = activeTextureView ?: return
        val vw = if (viewWidth > 0) viewWidth else tv.width
        val vh = if (viewHeight > 0) viewHeight else tv.height
        if (vw <= 0 || vh <= 0) return

        val sensorOrientation = characteristics?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val swapped = sensorOrientation == 90 || sensorOrientation == 270
        val bufW = if (swapped) currentBufferSize.height.toFloat() else currentBufferSize.width.toFloat()
        val bufH = if (swapped) currentBufferSize.width.toFloat() else currentBufferSize.height.toFloat()
        if (bufW <= 0f || bufH <= 0f) return

        tv.post {
            val matrix = Matrix()
            val centerX = vw / 2f
            val centerY = vh / 2f
            val viewAspect = vw.toFloat() / vh.toFloat()
            val bufAspect = bufW / bufH
            val scaleX: Float
            val scaleY: Float
            if (viewAspect > bufAspect) {
                scaleX = 1.0f
                scaleY = viewAspect / bufAspect
            } else {
                scaleX = bufAspect / viewAspect
                scaleY = 1.0f
            }
            matrix.setScale(scaleX, scaleY, centerX, centerY)
            tv.setTransform(matrix)
        }
    }

    private fun getJpegOrientation(): Int {
        val sensorOrientation = characteristics?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        return if (isFrontCamera()) {
            (sensorOrientation - deviceOrientationDeg + 360) % 360
        } else {
            (sensorOrientation + deviceOrientationDeg) % 360
        }
    }

    fun switchCamera(textureView: TextureView) {
        useMacroLens = false
        macroHdEnabled = false
        lensFacing = if (lensFacing == CameraCharacteristics.LENS_FACING_BACK) {
            CameraCharacteristics.LENS_FACING_FRONT
        } else {
            CameraCharacteristics.LENS_FACING_BACK
        }
        zoomRatio = 1.0f
        exposureCompensation = 0
        retryCount = 0
        openCamera(textureView)
    }

    @SuppressLint("MissingPermission")
    fun openCamera(textureView: TextureView) {
        activeTextureView = textureView
        startBackgroundThread()
        closeCamera(keepThread = true)
        try {
            discoverCameraLenses()
            val selectedId = when {
                lensFacing == CameraCharacteristics.LENS_FACING_FRONT && frontCameraId != null -> frontCameraId!!
                useMacroLens && macroBackCameraId != null -> macroBackCameraId!!
                lensFacing == CameraCharacteristics.LENS_FACING_BACK && mainBackCameraId != null -> mainBackCameraId!!
                else -> cameraManager.cameraIdList.firstOrNull { id ->
                    val chars = cameraManager.getCameraCharacteristics(id)
                    chars.get(CameraCharacteristics.LENS_FACING) == lensFacing
                } ?: cameraManager.cameraIdList.first()
            }

            currentCameraId = selectedId
            characteristics = cameraManager.getCameraCharacteristics(selectedId)
            val map = characteristics?.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val jpegSizes = map?.getOutputSizes(ImageFormat.JPEG) ?: arrayOf(Size(1920, 1080))
            val largestSize = jpegSizes.maxByOrNull { it.width * it.height } ?: Size(4160, 3120)

            imageReader = ImageReader.newInstance(
                largestSize.width,
                largestSize.height,
                ImageFormat.JPEG,
                4
            ).apply {
                setOnImageAvailableListener({ reader ->
                    val image = reader.acquireNextImage() ?: return@setOnImageAvailableListener
                    val buffer = image.planes[0].buffer
                    val bytes = ByteArray(buffer.remaining())
                    buffer.get(bytes)
                    image.close()
                    if (nightBurstRemaining > 0) {
                        handleNightBurstFrame(bytes)
                    } else {
                        processAndSaveJpeg(bytes)
                    }
                }, backgroundHandler)
            }

            cameraManager.openCamera(selectedId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    retryCount = 0
                    cameraDevice = camera
                    createCameraPreviewSession()
                    val mp = (largestSize.width * largestSize.height) / 1_000_000.0
                    val sensorLabel = when {
                        isFrontCamera() -> "Frontal (${String.format(Locale.US, "%.1f", mp)}MP)"
                        isMacroActive() -> "Macro (${String.format(Locale.US, "%.1f", mp)}MP)"
                        else -> "Principal (${String.format(Locale.US, "%.1f", mp)}MP)"
                    }
                    val modeTag = if (unlockHalLimits) {
                        "Turbo HAL • $sensorLabel"
                    } else {
                        "Stock • $sensorLabel"
                    }
                    onStatusUpdate(modeTag)
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    cameraDevice = null
                    onFacesDetected(emptyList())
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close()
                    cameraDevice = null
                    onFacesDetected(emptyList())
                    if (retryCount < 3) {
                        retryCount++
                        onStatusUpdate("Reconectando sensor ($retryCount/3)...")
                        backgroundHandler?.postDelayed({
                            activeTextureView?.let { if (it.isAvailable) openCamera(it) }
                        }, 380L)
                    } else {
                        onStatusUpdate("Sensor ocupado • Toca HAL/STOCK para reiniciar")
                    }
                }
            }, backgroundHandler)
        } catch (e: Exception) {
            onStatusUpdate("Error abriendo sensor: ${e.message}")
        }
    }

    fun closeCamera(keepThread: Boolean = false) {
        try {
            cancelPendingFlashPrecapture()
            if (isRecording) stopVideoRecording(reopenPreview = false)
            if (isCapturingPanorama) {
                abortPanoramaCapture()
            }
            nightBurstRemaining = 0
            captureSession?.close()
            captureSession = null
            cameraDevice?.close()
            cameraDevice = null
            imageReader?.close()
            imageReader = null
            onFacesDetected(emptyList())
            if (!keepThread) {
                orientationListener.disable()
                stopBackgroundThread()
            }
        } catch (_: Exception) {
        }
    }

    private fun cancelPendingFlashPrecapture() {
        torchFlashPulseActive = false
        synchronizedFlashRunnable?.let { backgroundHandler?.removeCallbacks(it) }
        synchronizedFlashRunnable = null
    }

    private fun createCameraPreviewSession() {
        val device = cameraDevice ?: return
        val textureView = activeTextureView ?: return
        val surfaceTexture = textureView.surfaceTexture ?: return
        val readerSurface = imageReader?.surface ?: return

        val map = characteristics?.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val previewSizes = map?.getOutputSizes(SurfaceTexture::class.java) ?: arrayOf(Size(1920, 1080))
        val optimalPreview = chooseOptimalSize(previewSizes, textureView.width, textureView.height)
        currentBufferSize = optimalPreview
        surfaceTexture.setDefaultBufferSize(optimalPreview.width, optimalPreview.height)
        configureTextureTransform()

        val previewSurface = Surface(surfaceTexture)
        try {
            previewRequestBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(previewSurface)
                applyImagiqQualityParameters(this, isStillCapture = false)
            }
            device.createCaptureSession(
                listOf(previewSurface, readerSurface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        if (cameraDevice == null) return
                        captureSession = session
                        updatePreview()
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        onStatusUpdate("Fallo al configurar sesión ISP")
                    }
                },
                backgroundHandler
            )
        } catch (e: Exception) {
            onStatusUpdate("Error sesión: ${e.message}")
        }
    }

    private val previewCaptureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureProgressed(
            session: CameraCaptureSession,
            request: CaptureRequest,
            partialResult: CaptureResult
        ) {
            processFlashPrecaptureResult(partialResult)
        }

        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult
        ) {
            processFlashPrecaptureResult(result)

            val faces = result.get(CaptureResult.STATISTICS_FACES)
            val sensorRect = characteristics?.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            if (faces != null && sensorRect != null && faces.isNotEmpty()) {
                val sensorOrientation = characteristics?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                val mapped = faces.mapNotNull { face ->
                    val b = face.bounds
                    val nx1 = b.left.toFloat() / sensorRect.width()
                    val ny1 = b.top.toFloat() / sensorRect.height()
                    val nx2 = b.right.toFloat() / sensorRect.width()
                    val ny2 = b.bottom.toFloat() / sensorRect.height()
                    when (sensorOrientation) {
                        90 -> RectF(1f - ny2, nx1, 1f - ny1, nx2)
                        270 -> {
                            val left = ny1
                            val right = ny2
                            val top = 1f - nx2
                            val bottom = 1f - nx1
                            if (isFrontCamera()) RectF(1f - right, top, 1f - left, bottom)
                            else RectF(left, top, right, bottom)
                        }
                        else -> RectF(nx1, ny1, nx2, ny2)
                    }
                }
                onFacesDetected(mapped)
            } else {
                onFacesDetected(emptyList())
            }
        }
    }

    private fun processFlashPrecaptureResult(result: CaptureResult) {
        result.get(CaptureResult.CONTROL_AE_STATE)?.let { state ->
            lastAeState = state
        }
    }

    fun updatePreview() {
        val session = captureSession ?: return
        val builder = previewRequestBuilder ?: return
        try {
            applyImagiqQualityParameters(builder, isStillCapture = false)
            builder.set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER, CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER_IDLE)
            builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE)
            session.setRepeatingRequest(builder.build(), previewCaptureCallback, backgroundHandler)
        } catch (_: Exception) {
        }
    }

    private fun applyImagiqQualityParameters(
        builder: CaptureRequest.Builder,
        isStillCapture: Boolean,
        forceTorchPulse: Boolean = false
    ) {
        val faceModes = characteristics?.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES) ?: intArrayOf()
        if (faceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE)) {
            builder.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE)
        }

        builder.set(
            CaptureRequest.NOISE_REDUCTION_MODE,
            if (unlockHalLimits || hdrPlusEnabled || nightModeEnabled || beautyLevel > 0.05f || isStillCapture)
                CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY
            else
                CaptureRequest.NOISE_REDUCTION_MODE_FAST
        )

        builder.set(
            CaptureRequest.EDGE_MODE,
            when {
                beautyLevel > 0.25f -> CaptureRequest.EDGE_MODE_OFF
                isStillCapture -> CaptureRequest.EDGE_MODE_HIGH_QUALITY
                else -> CaptureRequest.EDGE_MODE_FAST
            }
        )

        builder.set(
            CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE,
            CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY
        )
        builder.set(
            CaptureRequest.TONEMAP_MODE,
            CaptureRequest.TONEMAP_MODE_HIGH_QUALITY
        )
        builder.set(
            CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
            CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON
        )

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val zoomRange = characteristics?.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
            if (zoomRange != null) {
                val clamped = zoomRatio.coerceIn(zoomRange.lower, min(4.0f, zoomRange.upper))
                builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, clamped)
            }
        }

        val aeRange = characteristics?.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)
        val minAe = aeRange?.lower ?: -4
        val maxAe = aeRange?.upper ?: 4

        if (proModeEnabled && (manualIso != null || manualExposureNs != null)) {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            manualIso?.let { builder.set(CaptureRequest.SENSOR_SENSITIVITY, it) }
            manualExposureNs?.let { builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, it) }
            if (forceTorchPulse && hasHardwareFlash()) {
                builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_TORCH)
            } else if (!isFrontCamera() && flashMode == "TORCH") {
                builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_TORCH)
            } else {
                builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
            }
        } else if (scenePreset == "ACCION") {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(30, 60))
            builder.set(
                CaptureRequest.FLASH_MODE,
                if (!isFrontCamera() && (flashMode == "TORCH" || forceTorchPulse)) CaptureRequest.FLASH_MODE_TORCH
                else CaptureRequest.FLASH_MODE_OFF
            )
        } else {
            when {
                isFrontCamera() -> {
                    builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                }
                forceTorchPulse || flashMode == "TORCH" -> {
                    builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_TORCH)
                }
                flashMode == "ON" -> {
                    builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                }
                flashMode == "AUTO" -> {
                    builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON_AUTO_FLASH)
                    builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                }
                else -> {
                    builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                }
            }

            val autoLift = if ((isFrontCamera() || beautyLevel > 0.1f) && exposureCompensation == 0) 1 else 0
            val targetEv = (exposureCompensation + autoLift).coerceIn(minAe, maxAe)
            builder.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, targetEv)
        }

        val effectiveWb = if (!proModeEnabled) {
            when (scenePreset) {
                "ATARDECER" -> CaptureRequest.CONTROL_AWB_MODE_SHADE
                "RETRATO" -> CaptureRequest.CONTROL_AWB_MODE_WARM_FLUORESCENT
                else -> wbMode
            }
        } else {
            wbMode
        }
        builder.set(CaptureRequest.CONTROL_AWB_MODE, effectiveWb)

        if (proModeEnabled && manualFocusDistance != null) {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, manualFocusDistance)
        } else {
            val afModes = characteristics?.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
            val bestAf = when {
                macroHdEnabled && !isFrontCamera() && afModes.contains(CaptureRequest.CONTROL_AF_MODE_MACRO) -> CaptureRequest.CONTROL_AF_MODE_MACRO
                afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE) -> CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                afModes.contains(CaptureRequest.CONTROL_AF_MODE_AUTO) -> CaptureRequest.CONTROL_AF_MODE_AUTO
                else -> CaptureRequest.CONTROL_AF_MODE_OFF
            }
            builder.set(CaptureRequest.CONTROL_AF_MODE, bestAf)
        }
    }

    fun triggerTouchFocus(normX: Float, normY: Float, autoCaptureAfter: Boolean = false) {
        val session = captureSession ?: return
        val builder = previewRequestBuilder ?: return
        val sensorRect = characteristics?.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return
        val maxAfRegions = characteristics?.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
        val maxAeRegions = characteristics?.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0

        val adjustedX = if (isFrontCamera()) 1f - normX else normX
        val sensorOrientation = characteristics?.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val (rotX, rotY) = when (sensorOrientation) {
            90 -> Pair(normY, 1f - adjustedX)
            270 -> Pair(1f - normY, adjustedX)
            180 -> Pair(1f - adjustedX, 1f - normY)
            else -> Pair(adjustedX, normY)
        }

        val centerX = (rotX.coerceIn(0f, 1f) * sensorRect.width()).toInt()
        val centerY = (rotY.coerceIn(0f, 1f) * sensorRect.height()).toInt()
        val halfSize = (min(sensorRect.width(), sensorRect.height()) * 0.09f).toInt()
        val focusArea = Rect(
            max(0, centerX - halfSize),
            max(0, centerY - halfSize),
            min(sensorRect.width(), centerX + halfSize),
            min(sensorRect.height(), centerY + halfSize)
        )
        val meteringRect = MeteringRectangle(focusArea, MeteringRectangle.METERING_WEIGHT_MAX)

        try {
            if (maxAfRegions > 0) {
                builder.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(meteringRect))
            }
            if (maxAeRegions > 0) {
                builder.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(meteringRect))
            }
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
            builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
            session.setRepeatingRequest(builder.build(), previewCaptureCallback, backgroundHandler)

            builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
            session.capture(builder.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    result: TotalCaptureResult
                ) {
                    builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_IDLE)
                    try {
                        session.setRepeatingRequest(builder.build(), previewCaptureCallback, backgroundHandler)
                    } catch (_: Exception) {
                    }
                    if (autoCaptureAfter) {
                        backgroundHandler?.postDelayed({ capturePhoto() }, 180L)
                    }
                }
            }, backgroundHandler)
        } catch (_: Exception) {
        }
    }

    fun capturePhoto() {
        if (nightModeEnabled && !isCapturingPanorama) {
            startNightBurstCapture()
            return
        }
        val needSyncFlash = hasHardwareFlash() && (
            flashMode == "ON" ||
            (flashMode == "AUTO" && lastAeState == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED)
        )
        if (needSyncFlash) {
            startSynchronizedFlashCapture()
            return
        }
        executeSingleStillCapture(useTorchFallback = false)
    }

    private fun startSynchronizedFlashCapture() {
        val session = captureSession ?: return
        val builder = previewRequestBuilder ?: return
        if (torchFlashPulseActive) return

        cancelPendingFlashPrecapture()
        torchFlashPulseActive = true
        try {
            // 1. Encendemos el LED 350ms antes para que el sensor enfoque y mida exposición real con luz
            applyImagiqQualityParameters(builder, isStillCapture = false, forceTorchPulse = true)
            session.setRepeatingRequest(builder.build(), previewCaptureCallback, backgroundHandler)

            // 2. Disparamos la foto con el LED encendido exactamente durante la exposición y lo apagamos al terminar
            val runnable = Runnable {
                executeSingleStillCapture(useTorchFallback = true)
            }
            synchronizedFlashRunnable = runnable
            backgroundHandler?.postDelayed(runnable, 350L)
        } catch (_: Exception) {
            cancelPendingFlashPrecapture()
            executeSingleStillCapture(useTorchFallback = false)
        }
    }

    private fun startNightBurstCapture() {
        if (nightBurstRemaining > 0) return
        nightBurstBitmaps.clear()
        nightBurstRemaining = 3
        onStatusUpdate("Modo Noche • Fusionando 3 fotogramas sin ruido...")
        executeSingleStillCapture(useTorchFallback = false)
    }

    private fun executeSingleStillCapture(useTorchFallback: Boolean) {
        val device = cameraDevice ?: return
        val session = captureSession ?: return
        val readerSurface = imageReader?.surface ?: return

        if (shutterSoundEnabled && nightBurstRemaining <= 1) {
            actionSound.play(MediaActionSound.SHUTTER_CLICK)
        }

        try {
            val flashRequested = hasHardwareFlash() && (flashMode == "ON" || flashMode == "AUTO" || useTorchFallback)
            val hwLevel = characteristics?.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
                ?: CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY
            val supportsZsl = hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL ||
                hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3
            // En dispositivos LIMITED/LEGACY (como Samsung A02s) siempre usamos TEMPLATE_STILL_CAPTURE
            val template = if (supportsZsl && hdrPlusEnabled && !nightModeEnabled && !flashRequested) {
                CameraDevice.TEMPLATE_ZERO_SHUTTER_LAG
            } else {
                CameraDevice.TEMPLATE_STILL_CAPTURE
            }

            val captureBuilder = device.createCaptureRequest(template).apply {
                addTarget(readerSurface)
                applyImagiqQualityParameters(
                    this,
                    isStillCapture = true,
                    forceTorchPulse = useTorchFallback
                )
                set(CaptureRequest.JPEG_QUALITY, 98.toByte())
                set(CaptureRequest.JPEG_ORIENTATION, getJpegOrientation())
            }

            session.capture(captureBuilder.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    result: TotalCaptureResult
                ) {
                    torchFlashPulseActive = false
                    if (nightBurstRemaining <= 1) {
                        updatePreview()
                    }
                }
            }, backgroundHandler)
        } catch (e: Exception) {
            nightBurstRemaining = 0
            torchFlashPulseActive = false
            onStatusUpdate("Error al capturar: ${e.message}")
            updatePreview()
        }
    }

    private fun decodeUprightBitmap(rawBytes: ByteArray): Bitmap? {
        val exifOrientation = try {
            val exif = ExifInterface(ByteArrayInputStream(rawBytes))
            exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        val opts = BitmapFactory.Options().apply { inMutable = true }
        val rawBmp = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, opts) ?: return null
        val matrix = Matrix()
        var needsTransform = false
        when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> { matrix.postRotate(90f); needsTransform = true }
            ExifInterface.ORIENTATION_ROTATE_180 -> { matrix.postRotate(180f); needsTransform = true }
            ExifInterface.ORIENTATION_ROTATE_270 -> { matrix.postRotate(270f); needsTransform = true }
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> { matrix.preScale(-1f, 1f); needsTransform = true }
            ExifInterface.ORIENTATION_TRANSPOSE -> { matrix.postRotate(90f); matrix.preScale(-1f, 1f); needsTransform = true }
            ExifInterface.ORIENTATION_TRANSVERSE -> { matrix.postRotate(270f); matrix.preScale(-1f, 1f); needsTransform = true }
        }
        if (isFrontCamera()) {
            matrix.postScale(-1f, 1f)
            needsTransform = true
        }
        return if (needsTransform) {
            val transformed = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true)
            if (transformed !== rawBmp) rawBmp.recycle()
            transformed
        } else {
            rawBmp
        }
    }

    private fun handleNightBurstFrame(rawBytes: ByteArray) {
        val bmp = decodeUprightBitmap(rawBytes)
        if (bmp != null) {
            val scaled = if (bmp.width > 2560) {
                val ratio = 2560f / bmp.width
                val s = Bitmap.createScaledBitmap(bmp, 2560, (bmp.height * ratio).toInt(), true)
                bmp.recycle()
                s
            } else {
                bmp
            }
            nightBurstBitmaps.add(scaled)
        }
        nightBurstRemaining--
        if (nightBurstRemaining > 0) {
            backgroundHandler?.postDelayed({ executeSingleStillCapture(useTorchFallback = false) }, 90L)
        } else {
            if (nightBurstBitmaps.isNotEmpty()) {
                val merged = fuseNightBitmaps(nightBurstBitmaps)
                nightBurstBitmaps.forEach { if (it !== merged) it.recycle() }
                nightBurstBitmaps.clear()
                finalizeAndSaveBitmap(merged, "IMG_NOCHE_")
            }
            updatePreview()
        }
    }

    private fun fuseNightBitmaps(frames: List<Bitmap>): Bitmap {
        val base = frames.first().copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(base)
        val blendPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        for (i in 1 until frames.size) {
            blendPaint.alpha = (255f / (i + 1)).toInt()
            canvas.drawBitmap(frames[i], 0f, 0f, blendPaint)
        }
        val cm = ColorMatrix(
            floatArrayOf(
                1.08f, 0f, 0f, 0f, 8f,
                0f, 1.08f, 0f, 0f, 8f,
                0f, 0f, 1.08f, 0f, 8f,
                0f, 0f, 0f, 1f, 0f
            )
        )
        val tonePaint = Paint().apply { colorFilter = ColorMatrixColorFilter(cm) }
        canvas.drawBitmap(base, 0f, 0f, tonePaint)
        return base
    }

    fun togglePanoramaCapture(direction: Int = 1) {
        if (isCapturingPanorama) {
            finishPanoramaCapture()
            return
        }
        val tv = activeTextureView ?: return
        val firstRaw = tv.bitmap ?: run {
            onStatusUpdate("Visor no listo para panorámica")
            return
        }

        // Altura óptima para Stitcher en 32-bit (Samsung A02s) sin desbordar RAM
        val targetH = min(800, firstRaw.height)
        val scale = targetH.toFloat() / firstRaw.height.toFloat()
        val targetW = max(200, (firstRaw.width * scale).toInt())
        val firstFrame = if (scale < 0.99f) {
            val s = Bitmap.createScaledBitmap(firstRaw, targetW, targetH, true)
            firstRaw.recycle()
            s
        } else {
            firstRaw
        }

        abortPanoramaCapture()
        panoDirection = direction
        panoFrameWidth = firstFrame.width
        panoFrameHeight = firstFrame.height
        panoAccumulatedDxPx = 0f
        panoSinceLastKeyDxPx = 0f
        panoCumulativeDy = 0f
        panoPitchOffset = 0f

        panoKeyframes.add(firstFrame)

        if (openCvReady) {
            panoPrevGrayFloat = bitmapToSmallFloatGray(firstFrame)
            panoPrevGrayFloat?.let { m ->
                panoHannWindow = Mat()
                Imgproc.createHanningWindow(panoHannWindow, m.size(), CvType.CV_32FC1)
            }
        }

        isCapturingPanorama = true
        panoBusyProcessingFrame = false

        try {
            previewRequestBuilder?.set(CaptureRequest.CONTROL_AE_LOCK, true)
            previewRequestBuilder?.set(CaptureRequest.CONTROL_AWB_LOCK, true)
            captureSession?.setRepeatingRequest(previewRequestBuilder!!.build(), previewCaptureCallback, backgroundHandler)
        } catch (_: Exception) {
        }

        if (shutterSoundEnabled) {
            actionSound.play(MediaActionSound.START_VIDEO_RECORDING)
        }

        val initialStrip = buildLiveKeyframePreview()
        onPanoramaProgress(0.08f, 0f, true, initialStrip)
        onStatusUpdate("Panorámica v3.0 • Paneo lento y uniforme")
        scheduleNextPanoramaTick()
    }

    private fun scheduleNextPanoramaTick() {
        if (!isCapturingPanorama) return
        val runnable = Runnable {
            if (!isCapturingPanorama) return@Runnable
            captureAndTrackPanoramaFrame()
            if (isCapturingPanorama) {
                scheduleNextPanoramaTick()
            }
        }
        panoTickRunnable = runnable
        backgroundHandler?.postDelayed(runnable, 75L)
    }

    private fun captureAndTrackPanoramaFrame() {
        if (!isCapturingPanorama || panoBusyProcessingFrame) return
        val tv = activeTextureView ?: return
        val raw = tv.bitmap ?: return
        panoBusyProcessingFrame = true

        try {
            val frame = if (raw.width != panoFrameWidth || raw.height != panoFrameHeight) {
                val s = Bitmap.createScaledBitmap(raw, panoFrameWidth, panoFrameHeight, true)
                raw.recycle()
                s
            } else {
                raw
            }

            var dxFull = 0f
            var dyFull = 0f
            var frameSharpness = 100.0

            if (openCvReady && panoPrevGrayFloat != null && panoHannWindow != null) {
                val currGray = bitmapToSmallFloatGray(frame)
                if (currGray != null) {
                    val shift = Imgproc.phaseCorrelate(panoPrevGrayFloat, currGray, panoHannWindow)
                    val scaleX = panoFrameWidth.toFloat() / currGray.cols().toFloat()
                    val scaleY = panoFrameHeight.toFloat() / currGray.rows().toFloat()
                    dxFull = (-shift.x * scaleX).toFloat()
                    dyFull = (-shift.y * scaleY).toFloat()
                    frameSharpness = computeLaplacianSharpness(currGray)
                    panoPrevGrayFloat?.release()
                    panoPrevGrayFloat = currGray
                }
            } else {
                dxFull = (panoFrameWidth * 0.03f) * panoDirection
            }

            val forwardMove = dxFull * panoDirection
            // Zona muerta anti-temblor: ignora micro-vibraciones menores a 2.5px y saltos bruscos
            if (forwardMove >= 2.5f && forwardMove <= panoFrameWidth * 0.30f) {
                panoAccumulatedDxPx += forwardMove
                panoSinceLastKeyDxPx += forwardMove
                // Suavizado vertical tolerante al pulso natural de la mano
                val dampedDy = if (kotlin.math.abs(dyFull) < 3.5f) 0f else dyFull * 0.65f
                panoCumulativeDy = (panoCumulativeDy + dampedDy).coerceIn(-panoFrameHeight * 0.25f, panoFrameHeight * 0.25f)
                panoPitchOffset = (panoCumulativeDy / max(1f, panoFrameHeight * 0.22f)).coerceIn(-0.45f, 0.45f)
            }

            // Capturamos un cuadro clave limpio cada ~24% de avance horizontal (solapamiento ~76% ideal para Stitcher)
            val keyStepPx = panoFrameWidth * 0.24f
            val totalTargetPx = keyStepPx * (panoMaxKeyframes - 1)
            val progress = (panoAccumulatedDxPx / max(1f, totalTargetPx)).coerceIn(0.08f, 1f)

            // Solo guardamos el cuadro clave si tiene buena nitidez (evita fotos borrosas por temblor)
            if (panoSinceLastKeyDxPx >= keyStepPx && (frameSharpness >= 18.0 || panoSinceLastKeyDxPx >= keyStepPx * 1.35f)) {
                panoSinceLastKeyDxPx = 0f
                panoKeyframes.add(frame)
                val liveStrip = buildLiveKeyframePreview()
                onPanoramaProgress(progress, panoPitchOffset, true, liveStrip)

                if (panoKeyframes.size >= panoMaxKeyframes) {
                    panoBusyProcessingFrame = false
                    finishPanoramaCapture()
                    return
                }
            } else {
                frame.recycle()
                onPanoramaProgress(progress, panoPitchOffset, true, null)
            }
        } catch (_: Throwable) {
        } finally {
            panoBusyProcessingFrame = false
        }
    }

    private fun computeLaplacianSharpness(grayFloat: Mat): Double {
        val lap = Mat()
        val mean = MatOfDouble()
        val stddev = MatOfDouble()
        return try {
            Imgproc.Laplacian(grayFloat, lap, CvType.CV_64F)
            Core.meanStdDev(lap, mean, stddev)
            val s = stddev.get(0, 0)?.get(0) ?: 10.0
            s * s
        } catch (_: Throwable) {
            50.0
        } finally {
            lap.release()
            mean.release()
            stddev.release()
        }
    }

    private fun bitmapToSmallFloatGray(src: Bitmap): Mat? {
        val rgba = Mat()
        val gray = Mat()
        val small = Mat()
        val floatMat = Mat()
        return try {
            Utils.bitmapToMat(src, rgba)
            Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
            Imgproc.resize(gray, small, CvSize(160.0, 120.0))
            small.convertTo(floatMat, CvType.CV_32FC1)
            floatMat
        } catch (_: Throwable) {
            floatMat.release()
            null
        } finally {
            rgba.release()
            gray.release()
            small.release()
        }
    }

    private fun buildLiveKeyframePreview(): Bitmap? {
        if (panoKeyframes.isEmpty()) return null
        return try {
            val thumbH = 110
            val count = panoKeyframes.size
            val sliceW = max(24, (panoFrameWidth * 0.28f * (thumbH.toFloat() / panoFrameHeight.toFloat())).toInt())
            val firstW = max(48, (panoFrameWidth * (thumbH.toFloat() / panoFrameHeight.toFloat())).toInt())
            val totalW = firstW + max(0, count - 1) * sliceW
            val out = Bitmap.createBitmap(totalW, thumbH, Bitmap.Config.ARGB_8888)
            val c = Canvas(out)
            val ordered = if (panoDirection >= 0) panoKeyframes else panoKeyframes.reversed()
            var x = 0
            for (i in ordered.indices) {
                val scaled = Bitmap.createScaledBitmap(ordered[i], firstW, thumbH, true)
                c.drawBitmap(scaled, x.toFloat(), 0f, null)
                scaled.recycle()
                x += sliceW
            }
            out
        } catch (_: Throwable) {
            null
        }
    }

    private fun unlockAeAwbAfterPanorama() {
        try {
            previewRequestBuilder?.set(CaptureRequest.CONTROL_AE_LOCK, false)
            previewRequestBuilder?.set(CaptureRequest.CONTROL_AWB_LOCK, false)
            updatePreview()
        } catch (_: Exception) {
        }
    }

    private fun abortPanoramaCapture() {
        isCapturingPanorama = false
        panoTickRunnable?.let { backgroundHandler?.removeCallbacks(it) }
        panoTickRunnable = null
        panoPrevGrayFloat?.release()
        panoPrevGrayFloat = null
        panoHannWindow?.release()
        panoHannWindow = null
        panoKeyframes.forEach { if (!it.isRecycled) it.recycle() }
        panoKeyframes.clear()
    }

    private fun finishPanoramaCapture() {
        if (!isCapturingPanorama) return
        isCapturingPanorama = false
        panoTickRunnable?.let { backgroundHandler?.removeCallbacks(it) }
        panoTickRunnable = null
        unlockAeAwbAfterPanorama()
        onPanoramaProgress(0f, 0f, false, null)
        if (shutterSoundEnabled) {
            actionSound.play(MediaActionSound.STOP_VIDEO_RECORDING)
        }

        panoPrevGrayFloat?.release()
        panoPrevGrayFloat = null
        panoHannWindow?.release()
        panoHannWindow = null

        val framesCopy = panoKeyframes.toList()
        panoKeyframes.clear()

        if (framesCopy.size < 2) {
            framesCopy.forEach { if (!it.isRecycled) it.recycle() }
            onStatusUpdate("Panorámica cancelada (desliza un poco más)")
            return
        }

        val orderedFrames = if (panoDirection >= 0) framesCopy else framesCopy.reversed()
        onStatusUpdate("Cosiendo panorámica (${orderedFrames.size} cuadros)...")

        backgroundHandler?.post {
            val resultBmp = stitchKeyframesSamsungStyle(orderedFrames)
            orderedFrames.forEach { if (!it.isRecycled) it.recycle() }
            if (resultBmp != null) {
                finalizeAndSaveBitmap(resultBmp, "IMG_PANO_")
            } else {
                onStatusUpdate("No se pudo unir la panorámica (mueve más lento)")
            }
        }
    }

    private fun stitchKeyframesSamsungStyle(frames: List<Bitmap>): Bitmap? {
        if (frames.isEmpty()) return null
        if (frames.size == 1) return frames.first().copy(Bitmap.Config.ARGB_8888, false)

        val fw = frames.first().width
        val fh = frames.first().height
        val positionsX = IntArray(frames.size)
        val positionsY = IntArray(frames.size)
        positionsX[0] = 0
        positionsY[0] = 0

        // 1. Alineación exacta cuadro-a-cuadro con OpenCV phaseCorrelate (corrige temblor vertical y velocidad irregular)
        if (openCvReady) {
            var prevGray = bitmapToSmallFloatGray(frames[0])
            val hann = Mat()
            if (prevGray != null) {
                Imgproc.createHanningWindow(hann, prevGray.size(), CvType.CV_32FC1)
            }
            try {
                for (i in 1 until frames.size) {
                    val currGray = bitmapToSmallFloatGray(frames[i])
                    var dx = (fw * 0.24f).toInt()
                    var dy = 0
                    if (prevGray != null && currGray != null && !hann.empty()) {
                        val shift = Imgproc.phaseCorrelate(prevGray, currGray, hann)
                        val scaleX = fw.toFloat() / currGray.cols().toFloat()
                        val scaleY = fh.toFloat() / currGray.rows().toFloat()
                        val estDx = (-shift.x * scaleX).toInt()
                        val estDy = (-shift.y * scaleY).toInt()
                        if (estDx in (fw * 0.08f).toInt()..(fw * 0.65f).toInt()) {
                            dx = estDx
                        }
                        dy = estDy.coerceIn(-(fh * 0.12f).toInt(), (fh * 0.12f).toInt())
                    }
                    positionsX[i] = positionsX[i - 1] + dx
                    positionsY[i] = positionsY[i - 1] + dy
                    prevGray?.release()
                    prevGray = currGray
                }
            } catch (_: Throwable) {
            } finally {
                prevGray?.release()
                hann.release()
            }
        } else {
            val step = (fw * 0.24f).toInt().coerceAtLeast(32)
            for (i in 1 until frames.size) {
                positionsX[i] = i * step
                positionsY[i] = 0
            }
        }

        // 2. Lienzo compensado en Y y recorte de banda vertical limpia (sin bordes negros por pulso)
        return try {
            val minY = positionsY.minOrNull() ?: 0
            val maxY = positionsY.maxOrNull() ?: 0
            val offsetY = -minY
            val totalW = (positionsX.last() + fw).coerceAtLeast(fw)
            val totalH = (fh + (maxY - minY)).coerceAtLeast(fh)

            val fullCanvasBmp = Bitmap.createBitmap(totalW, totalH, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(fullCanvasBmp)
            canvas.drawBitmap(frames[0], positionsX[0].toFloat(), (positionsY[0] + offsetY).toFloat(), null)

            for (i in 1 until frames.size) {
                val src = frames[i]
                val overlap = (positionsX[i - 1] + fw - positionsX[i]).coerceIn(24, fw / 2)
                val featherW = (overlap * 0.45f).toInt().coerceIn(20, fw / 3)
                val blended = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
                val bc = Canvas(blended)
                bc.drawBitmap(src, 0f, 0f, null)
                val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    xfermode = PorterDuffXfermode(PorterDuff.Mode.DST_IN)
                    shader = LinearGradient(0f, 0f, featherW.toFloat(), 0f, Color.TRANSPARENT, Color.BLACK, Shader.TileMode.CLAMP)
                }
                bc.drawRect(0f, 0f, featherW.toFloat(), src.height.toFloat(), paint)
                canvas.drawBitmap(blended, positionsX[i].toFloat(), (positionsY[i] + offsetY).toFloat(), null)
                blended.recycle()
            }

            val validTop = (maxY + offsetY).coerceIn(0, totalH - 100)
            val validBottom = (minY + offsetY + fh).coerceIn(validTop + 100, totalH)
            val cropH = validBottom - validTop
            if (cropH in 100 until totalH) {
                val cleanCrop = Bitmap.createBitmap(fullCanvasBmp, 0, validTop, totalW, cropH)
                fullCanvasBmp.recycle()
                cleanCrop
            } else {
                fullCanvasBmp
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun processAndSaveJpeg(rawBytes: ByteArray) {
        val upright = decodeUprightBitmap(rawBytes) ?: return
        val prefix = if (isFrontCamera()) "IMG_5MP_" else "IMG_13MP_"
        finalizeAndSaveBitmap(upright, prefix)
    }

    private fun finalizeAndSaveBitmap(sourceBmp: Bitmap, prefix: String) {
        try {
            var bmp = sourceBmp
            val frontShot = isFrontCamera()

            // Capa 1 (100% Offline y autónoma):
            // OpenCV YCrCb (elimina puntos rojos/verdes) + Bilateral en Y (alisa grano oscuro sin saturar)
            bmp = if (openCvReady) {
                applyOpenCvHybridDenoise(bmp, isFront = frontShot, strongMode = unlockHalLimits || nightModeEnabled)
            } else {
                applyShadowLumaDenoiseFallback(bmp, if (unlockHalLimits) 0.72f else 0.45f)
            }

            if (beautyLevel > 0.03f) {
                bmp = applyVisibleSkinBeauty(bmp, beautyLevel)
            }
            if (watermarkEnabled || dateTimeWatermarkEnabled) {
                bmp = drawSubtleOpticalWatermark(bmp)
            }

            val out = ByteArrayOutputStream()
            bmp.compress(Bitmap.CompressFormat.JPEG, 96, out)
            val finalBytes = out.toByteArray()

            if (isExternalCaptureMode) {
                var savedToTarget = false
                if (externalOutputUri != null) {
                    try {
                        context.contentResolver.openOutputStream(externalOutputUri)?.use { os ->
                            os.write(finalBytes)
                            os.flush()
                            savedToTarget = true
                        }
                    } catch (_: Throwable) {
                    }
                }
                val savedUri = saveJpegToMediaStore(finalBytes, prefix)
                val inlineThumb = if (!savedToTarget) {
                    val scale = 512f / max(bmp.width, bmp.height).toFloat()
                    if (scale < 1f) {
                        Bitmap.createScaledBitmap(
                            bmp,
                            max(1, (bmp.width * scale).toInt()),
                            max(1, (bmp.height * scale).toInt()),
                            true
                        )
                    } else {
                        bmp.copy(Bitmap.Config.ARGB_8888, false)
                    }
                } else {
                    null
                }
                bmp.recycle()
                onExternalCaptureComplete?.invoke(inlineThumb, savedUri ?: externalOutputUri)
                return
            }

            bmp.recycle()
            val uri = saveJpegToMediaStore(finalBytes, prefix)
            if (uri != null) {
                val thumb = BitmapFactory.decodeByteArray(finalBytes, 0, finalBytes.size)?.let { full ->
                    val t = Bitmap.createScaledBitmap(full, 128, 128, true)
                    full.recycle()
                    t
                }
                val timestamp = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date())
                onMediaSaved("Limpia OpenCV ($timestamp)", thumb, uri)
            }
        } catch (e: Exception) {
            onStatusUpdate("Error guardando foto: ${e.message}")
        }
    }

    private fun applyOpenCvHybridDenoise(src: Bitmap, isFront: Boolean, strongMode: Boolean): Bitmap {
        val rgba = Mat()
        val bgr = Mat()
        val ycrcb = Mat()
        val channels = ArrayList<Mat>(3)
        val ySmooth = Mat()
        val yBlur = Mat()
        val ySharp = Mat()
        val crTemp = Mat()
        val cbTemp = Mat()
        val crClean = Mat()
        val cbClean = Mat()
        val mergedYcrcb = Mat()
        val outBgr = Mat()
        val outRgba = Mat()

        return try {
            Utils.bitmapToMat(src, rgba)
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
            Imgproc.cvtColor(bgr, ycrcb, Imgproc.COLOR_BGR2YCrCb)
            Core.split(ycrcb, channels)

            val y = channels[0]
            val cr = channels[1]
            val cb = channels[2]

            // 1. Limpieza agresiva solo en croma (Cr/Cb): borra puntos rojos y manchas sin perder nitidez
            val medianK = if (isFront) 7 else 3
            val chromaSigma = if (isFront) 4.8 else if (strongMode) 2.6 else 1.8
            Imgproc.medianBlur(cr, crTemp, medianK)
            Imgproc.medianBlur(cb, cbTemp, medianK)
            Imgproc.GaussianBlur(crTemp, crClean, CvSize(0.0, 0.0), chromaSigma)
            Imgproc.GaussianBlur(cbTemp, cbClean, CvSize(0.0, 0.0), chromaSigma)

            // 2. Filtro bilateral en luminancia (Y): alisa grano oscuro respetando bordes (ojos, cejas, tela)
            // Optimizado para Snapdragon 450 (32-bit): rápido y sin congelar la cámara
            val bilateralD = if (isFront) 7 else 5
            val sigmaVal = when {
                isFront -> 38.0
                macroHdEnabled -> 12.0
                strongMode -> 20.0
                else -> 14.0
            }
            Imgproc.bilateralFilter(y, ySmooth, bilateralD, sigmaVal, sigmaVal)

            // 3. Micro-enfoque sutil solo en luminancia (cero saturación)
            Imgproc.GaussianBlur(ySmooth, yBlur, CvSize(0.0, 0.0), 1.2)
            val sharpWeight = if (isFront) 1.14 else 1.10
            Core.addWeighted(ySmooth, sharpWeight, yBlur, 1.0 - sharpWeight, 0.0, ySharp)

            Core.merge(listOf(ySharp, crClean, cbClean), mergedYcrcb)
            Imgproc.cvtColor(mergedYcrcb, outBgr, Imgproc.COLOR_YCrCb2BGR)
            Imgproc.cvtColor(outBgr, outRgba, Imgproc.COLOR_BGR2RGBA)

            val result = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(outRgba, result)
            src.recycle()
            result
        } catch (_: Throwable) {
            src
        } finally {
            rgba.release()
            bgr.release()
            ycrcb.release()
            channels.forEach { it.release() }
            ySmooth.release()
            yBlur.release()
            ySharp.release()
            crTemp.release()
            cbTemp.release()
            crClean.release()
            cbClean.release()
            mergedYcrcb.release()
            outBgr.release()
            outRgba.release()
        }
    }

    private fun saveJpegToMediaStore(finalBytes: ByteArray, prefix: String): Uri? {
        return try {
            val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
            val fileName = "$prefix$timestamp.jpg"
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Camara")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri != null) {
                resolver.openOutputStream(uri)?.use { it.write(finalBytes) }
                if (locationTagEnabled) {
                    writeLocationExifIfAvailable(uri)
                }
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
            }
            uri
        } catch (_: Exception) {
            null
        }
    }

    @SuppressLint("MissingPermission")
    private fun writeLocationExifIfAvailable(uri: Uri) {
        try {
            val lm = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
            val loc: Location? = lm.getLastKnownLocation(LocationManager.GPS_PROVIDER)
                ?: lm.getLastKnownLocation(LocationManager.NETWORK_PROVIDER)
            if (loc != null) {
                context.contentResolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                    val exif = ExifInterface(pfd.fileDescriptor)
                    exif.setGpsInfo(loc)
                    exif.saveAttributes()
                }
            }
        } catch (_: Throwable) {
        }
    }

    private fun applyShadowLumaDenoiseFallback(src: Bitmap, strength: Float): Bitmap {
        val w = src.width
        val h = src.height
        val scale = if (w > 2000) 0.25f else 0.32f
        val downW = max(1, (w * scale).toInt())
        val downH = max(1, (h * scale).toInt())
        val down = Bitmap.createScaledBitmap(src, downW, downH, true)
        val smooth = Bitmap.createScaledBitmap(down, w, h, true)
        down.recycle()

        val origPixels = IntArray(w * h)
        val smoothPixels = IntArray(w * h)
        src.getPixels(origPixels, 0, w, 0, 0, w, h)
        smooth.getPixels(smoothPixels, 0, w, 0, 0, w, h)
        smooth.recycle()

        val maxShadowBlend = strength.coerceIn(0f, 1f) * 0.85f
        for (i in origPixels.indices) {
            val c = origPixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val luma = (r * 77 + g * 150 + b * 29) shr 8
            if (luma < 120) {
                val sc = smoothPixels[i]
                val sr = (sc shr 16) and 0xFF
                val sg = (sc shr 8) and 0xFF
                val sb = sc and 0xFF
                val edgeDiff = (abs(r - sr) + abs(g - sg) + abs(b - sb)) / 3
                if (edgeDiff < 28) {
                    val darknessWeight = (120f - luma) / 120f
                    val edgeAttenuation = (28f - edgeDiff) / 28f
                    val blend = (darknessWeight * edgeAttenuation * maxShadowBlend).coerceIn(0f, 0.88f)
                    val nr = (r + (sr - r) * blend).toInt().coerceIn(0, 255)
                    val ng = (g + (sg - g) * blend).toInt().coerceIn(0, 255)
                    val nb = (b + (sb - b) * blend).toInt().coerceIn(0, 255)
                    origPixels[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                }
            }
        }
        val result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        result.setPixels(origPixels, 0, w, 0, 0, w, h)
        src.recycle()
        return result
    }

    private fun applyVisibleSkinBeauty(src: Bitmap, strength: Float): Bitmap {
        val w = src.width
        val h = src.height
        val pass1W = max(1, (w * 0.12f).toInt())
        val pass1H = max(1, (h * 0.12f).toInt())
        val down1 = Bitmap.createScaledBitmap(src, pass1W, pass1H, true)
        val smooth1 = Bitmap.createScaledBitmap(down1, w, h, true)
        down1.recycle()

        val origPixels = IntArray(w * h)
        val smoothPixels = IntArray(w * h)
        src.getPixels(origPixels, 0, w, 0, 0, w, h)
        smooth1.getPixels(smoothPixels, 0, w, 0, 0, w, h)
        smooth1.recycle()

        val alpha = (strength.coerceIn(0f, 1f) * 0.82f)
        val skinGlow = (strength * 10f).toInt()
        for (i in origPixels.indices) {
            val c = origPixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val isSkinTone = r > 55 && g > 32 && b > 18 &&
                r >= g - 4 && r > b &&
                (max(r, max(g, b)) - min(r, min(g, b))) > 8
            if (isSkinTone) {
                val sc = smoothPixels[i]
                val sr = (sc shr 16) and 0xFF
                val sg = (sc shr 8) and 0xFF
                val sb = sc and 0xFF
                val edgeContrast = (abs(r - sr) + abs(g - sg) + abs(b - sb)) / 3
                val wBlend = if (edgeContrast > 36) alpha * 0.20f else alpha
                val nr = (r + (sr - r) * wBlend + skinGlow).toInt().coerceIn(0, 255)
                val ng = (g + (sg - g) * wBlend + skinGlow).toInt().coerceIn(0, 255)
                val nb = (b + (sb - b) * wBlend + (skinGlow * 0.85f)).toInt().coerceIn(0, 255)
                origPixels[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
            }
        }
        val result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        result.setPixels(origPixels, 0, w, 0, 0, w, h)
        src.recycle()
        return result
    }

    private fun drawSubtleOpticalWatermark(src: Bitmap): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val margin = max(24f, out.width * 0.028f)
        val baseSize = max(22f, out.height * 0.018f)
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = baseSize
            isFakeBoldText = true
            setShadowLayer(4f, 1.5f, 1.5f, Color.argb(200, 0, 0, 0))
        }
        val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(225, 235, 238, 245)
            textSize = baseSize * 0.82f
            setShadowLayer(4f, 1.5f, 1.5f, Color.argb(200, 0, 0, 0))
        }
        var cursorY = out.height - margin
        if (dateTimeWatermarkEnabled) {
            val dateStr = SimpleDateFormat("dd/MM/yyyy HH:mm", Locale.getDefault()).format(Date())
            canvas.drawText(dateStr, margin, cursorY, subPaint)
            cursorY -= baseSize * 1.25f
        }
        if (watermarkEnabled) {
            val devModel = (Build.MODEL ?: "ANDROID 12").uppercase(Locale.US)
            val label = if (isFrontCamera()) {
                "$devModel | 5MP"
            } else {
                "$devModel | 13MP"
            }
            canvas.drawText(label, margin, cursorY, textPaint)
        }
        src.recycle()
        return out
    }

    fun toggleVideoRecording(
        highBitratePro: Boolean = false,
        customBitrateMbps: Int? = null,
        timelapseIntervalSec: Int = 0
    ) {
        if (isRecording) {
            stopVideoRecording(reopenPreview = true)
            return
        }
        val device = cameraDevice ?: return
        val textureView = activeTextureView ?: return
        val surfaceTexture = textureView.surfaceTexture ?: return
        try {
            captureSession?.close()
            captureSession = null

            val map = characteristics?.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val videoSizes = map?.getOutputSizes(MediaRecorder::class.java) ?: arrayOf(Size(1920, 1080))
            // Snapdragon 450 (Samsung A02s): máximo seguro 1080p trasera / 720p frontal en H.264
            val maxPixels = if (isFrontCamera()) 1280 * 720 else 1920 * 1080
            val targetVideoSize = videoSizes
                .filter { it.width * it.height <= maxPixels && it.width <= 1920 }
                .maxByOrNull { it.width * it.height } ?: Size(1280, 720)

            val chosenFps = 30
            val supports60 = false
            val bitrateBps = when {
                customBitrateMbps != null -> min(customBitrateMbps, 24) * 1_000_000
                highBitratePro -> 20_000_000
                unlockHalLimits -> 16_000_000
                else -> 12_000_000
            }

            val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val tag = if (timelapseIntervalSec > 0) "TLAPSE" else if (highBitratePro) "VIDPRO" else "VID"
            val outFile = File(context.cacheDir, "${tag}_A12_$timestamp.mp4")
            currentVideoFile = outFile

            mediaRecorder = (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                MediaRecorder(context)
            } else {
                @Suppress("DEPRECATION")
                MediaRecorder()
            }).apply {
                if (timelapseIntervalSec == 0) {
                    setAudioSource(MediaRecorder.AudioSource.MIC)
                }
                setVideoSource(MediaRecorder.VideoSource.SURFACE)
                setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                setOutputFile(outFile.absolutePath)
                setVideoEncodingBitRate(bitrateBps)
                setVideoFrameRate(chosenFps)
                if (timelapseIntervalSec > 0) {
                    setCaptureRate(1.0 / timelapseIntervalSec.toDouble())
                }
                setVideoSize(targetVideoSize.width, targetVideoSize.height)
                // H.264 garantizado en Snapdragon 450 / Android 12 (HEVC suele fallar en A02s)
                setVideoEncoder(MediaRecorder.VideoEncoder.H264)
                if (timelapseIntervalSec == 0) {
                    setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
                    setAudioEncodingBitRate(128_000)
                    setAudioSamplingRate(44_100)
                }
                setOrientationHint(getJpegOrientation())
                prepare()
            }

            currentBufferSize = targetVideoSize
            surfaceTexture.setDefaultBufferSize(targetVideoSize.width, targetVideoSize.height)
            configureTextureTransform()

            val previewSurface = Surface(surfaceTexture)
            val recorderSurface = mediaRecorder!!.surface

            previewRequestBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                addTarget(previewSurface)
                addTarget(recorderSurface)
                applyImagiqQualityParameters(this, isStillCapture = false)
                if (supports60) {
                    set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(30, 60))
                }
            }

            device.createCaptureSession(
                listOf(previewSurface, recorderSurface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        captureSession = session
                        session.setRepeatingRequest(previewRequestBuilder!!.build(), previewCaptureCallback, backgroundHandler)
                        mediaRecorder?.start()
                        isRecording = true
                        onRecordingState(true)
                        val info = if (timelapseIntervalSec > 0) {
                            "INTERVALOS (${timelapseIntervalSec}s) • ${targetVideoSize.width}x${targetVideoSize.height}"
                        } else {
                            "REC H.264 ${targetVideoSize.width}x${targetVideoSize.height} @ ${chosenFps}fps"
                        }
                        onStatusUpdate(info)
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        onStatusUpdate("Error al iniciar grabación H.264")
                        createCameraPreviewSession()
                    }
                },
                backgroundHandler
            )
        } catch (e: Exception) {
            onStatusUpdate("Error video: ${e.message}")
            isRecording = false
            onRecordingState(false)
            createCameraPreviewSession()
        }
    }

    private fun stopVideoRecording(reopenPreview: Boolean = true) {
        try {
            mediaRecorder?.stop()
            mediaRecorder?.reset()
            mediaRecorder?.release()
            mediaRecorder = null
            isRecording = false
            onRecordingState(false)

            currentVideoFile?.let { file ->
                if (file.exists() && file.length() > 0) {
                    val values = ContentValues().apply {
                        put(MediaStore.Video.Media.DISPLAY_NAME, file.name)
                        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                        put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_DCIM + "/Camara")
                    }
                    val uri = context.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                    if (uri != null) {
                        context.contentResolver.openOutputStream(uri)?.use { out ->
                            file.inputStream().use { it.copyTo(out) }
                        }
                    }
                    file.delete()

                    if (isExternalCaptureMode) {
                        if (externalOutputUri != null && uri != null) {
                            try {
                                context.contentResolver.openInputStream(uri)?.use { ins ->
                                    context.contentResolver.openOutputStream(externalOutputUri)?.use { os ->
                                        ins.copyTo(os)
                                    }
                                }
                            } catch (_: Throwable) {
                            }
                        }
                        onExternalCaptureComplete?.invoke(null, externalOutputUri ?: uri)
                        return
                    }
                    onMediaSaved("Video guardado: ${file.name}", null, uri)
                }
            }
        } catch (_: Exception) {
            isRecording = false
            onRecordingState(false)
        } finally {
            if (reopenPreview && cameraDevice != null) {
                createCameraPreviewSession()
            }
        }
    }

    private fun chooseOptimalSize(choices: Array<Size>, width: Int, height: Int): Size {
        val targetW = if (width > 0) width else 1920
        val targetH = if (height > 0) height else 1080
        return choices.filter { it.width <= 1920 && it.height <= 1440 }
            .minByOrNull { abs(it.width * it.height - targetW * targetH) }
            ?: choices.first()
    }
}
