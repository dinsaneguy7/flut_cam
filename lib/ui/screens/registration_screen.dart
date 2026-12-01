import 'dart:async';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:uuid/uuid.dart';

import '../../core/image_processing/face_aligner.dart';
import '../../core/ml/face_detector_service.dart';
import '../../core/ml/tflite_recognition_engine.dart';
import '../../data/database/local_db_service.dart';
import '../../data/models/registered_person.dart';
import '../widgets/face_guide_painter.dart';

class RegistrationScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  final TfliteRecognitionEngine engine;

  const RegistrationScreen({
    super.key,
    required this.cameras,
    required this.engine,
  });

  @override
  State<RegistrationScreen> createState() => _RegistrationScreenState();
}

class _RegistrationScreenState extends State<RegistrationScreen> {
  CameraController? _cameraController;
  final FaceDetectorService _detectorService = FaceDetectorService();
  final TextEditingController _nameController = TextEditingController();

  bool _isCameraActive = false;
  bool _isProcessingFrame = false;
  bool _isFrontLocked = false;
  bool _isRegistered = false;
  String _statusText = 'Tap to activate camera near top lens';

  DetectedFaceInfo? _currentFace;
  DateTime? _firstLockTime;
  Timer? _fallbackTimer;

  final List<List<double>> _capturedFullFaceVectors = [];
  final List<List<double>> _capturedPeriocularVectors = [];

  @override
  void dispose() {
    _fallbackTimer?.cancel();
    _cameraController?.dispose();
    _detectorService.dispose();
    _nameController.dispose();
    super.dispose();
  }

  Future<void> _activateCamera() async {
    if (widget.cameras.isEmpty) {
      setState(() => _statusText = 'No cameras available on this device');
      return;
    }

    // Strictly prioritize FRONT camera for 100% warm-white softbox illumination
    final frontCam = widget.cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.front,
      orElse: () => widget.cameras.first,
    );

    _cameraController = CameraController(
      frontCam,
      ResolutionPreset.low, // Keep low (240p/480p) for 1.5GB RAM & 2FPS stability
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );

    await _cameraController!.initialize();
    if (!mounted) return;

    setState(() {
      _isCameraActive = true;
      _statusText = 'Align face inside oval guide facing front';
    });

    // Start 10-second auto-fallback timer (in case eyes are not detected)
    _fallbackTimer = Timer(const Duration(seconds: 10), () {
      if (mounted && !_isRegistered && _capturedFullFaceVectors.isNotEmpty) {
        _finishRegistration();
      }
    });

    _startBurstCaptureLoop();
  }

  void _startBurstCaptureLoop() {
    // 2 FPS Throttle: Every 500ms
    Timer.periodic(const Duration(milliseconds: 500), (timer) async {
      if (!mounted || !_isCameraActive || _isRegistered) {
        timer.cancel();
        return;
      }
      if (_isProcessingFrame || _cameraController == null || !_cameraController!.value.isInitialized) {
        return;
      }

      _isProcessingFrame = true;
      try {
        final xFile = await _cameraController!.takePicture();
        final bytes = await xFile.readAsBytes();

        final inputImage = InputImage.fromFilePath(xFile.path);
        final faces = await _detectorService.processImage(inputImage);

        if (faces.isNotEmpty && mounted) {
          final face = faces.first;
          setState(() {
            _currentFace = face;
          });

          // Check if face is level and front-facing (±15°)
          if (face.isFrontFacing) {
            final now = DateTime.now();
            _firstLockTime ??= now;

            // 1.5 seconds front-lock check (3 baseline frames)
            if (now.difference(_firstLockTime!).inMilliseconds >= 1500) {
              if (!_isFrontLocked) {
                setState(() {
                  _isFrontLocked = true;
                  _statusText = 'Hold still... capturing profile';
                });
              }

              // Run Isolate cropping via compute() to keep UI silky smooth
              final cropReq = FaceCropRequest(
                imageBytes: bytes,
                width: 480,
                height: 640,
                faceX: face.boundingBox.left,
                faceY: face.boundingBox.top,
                faceW: face.boundingBox.width,
                faceH: face.boundingBox.height,
                leftEyeX: face.leftEye?.x.toDouble(),
                leftEyeY: face.leftEye?.y.toDouble(),
                rightEyeX: face.rightEye?.x.toDouble(),
                rightEyeY: face.rightEye?.y.toDouble(),
              );

              final dualCrops = await compute(FaceAligner.isolateProcessFace, cropReq);

              final ffVec = widget.engine.extractEmbedding(dualCrops.fullFaceFloat112);
              final periVec = widget.engine.extractEmbedding(dualCrops.periocularFloat112);

              _capturedFullFaceVectors.add(ffVec);
              _capturedPeriocularVectors.add(periVec);

              // Finish after 5 valid frames or fallback
              if (_capturedFullFaceVectors.length >= 5) {
                _finishRegistration();
              }
            }
          }
        }
      } catch (e) {
        debugPrint('[Registration] Frame error: $e');
      } finally {
        _isProcessingFrame = false;
      }
    });
  }

  Future<void> _finishRegistration() async {
    if (_isRegistered || _capturedFullFaceVectors.isEmpty) return;
    _isRegistered = true;
    _fallbackTimer?.cancel();

    final avgFullFace = TfliteRecognitionEngine.averageVectors(_capturedFullFaceVectors);
    final avgPeriocular = TfliteRecognitionEngine.averageVectors(_capturedPeriocularVectors);

    final inputName = _nameController.text.trim();
    final personName = inputName.isNotEmpty ? inputName : 'Guest_${const Uuid().v4().substring(0, 6)}';

    final person = RegisteredPerson(
      id: const Uuid().v4(),
      name: personName,
      fullFaceEmbedding: avgFullFace,
      periocularEmbedding: avgPeriocular,
      registeredAt: DateTime.now().millisecondsSinceEpoch,
      updatedAt: DateTime.now().millisecondsSinceEpoch,
    );

    await LocalDbService().insertPerson(person);

    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Successfully registered $personName!'),
          backgroundColor: const Color(0xFF00E676),
        ),
      );
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context) {
    // 100% warm-white softbox background (#FFFDF0) for candle/low-light boost
    return Scaffold(
      backgroundColor: const Color(0xFFFFFDF0),
      body: SafeArea(
        child: Stack(
          children: [
            // Camera Preview (Centered)
            if (_isCameraActive && _cameraController != null && _cameraController!.value.isInitialized)
              Positioned.fill(
                child: AspectRatio(
                  aspectRatio: _cameraController!.value.aspectRatio,
                  child: CameraPreview(_cameraController!),
                ),
              ),

            // Oval Guide & Eye Indicators
            if (_isCameraActive)
              Positioned.fill(
                child: CustomPaint(
                  painter: FaceGuidePainter(
                    faceRect: _currentFace?.boundingBox,
                    faceInfo: _currentFace,
                    isLocked: _isFrontLocked,
                    isFrontCamera: true,
                    imageSize: _cameraController != null && _cameraController!.value.isInitialized
                        ? _cameraController!.value.previewSize ?? const Size(480, 640)
                        : const Size(480, 640),
                  ),
                ),
              ),

            // Top Camera Lens Activation Button
            Positioned(
              top: 16,
              left: 20,
              right: 20,
              child: Column(
                children: [
                  if (!_isCameraActive)
                    ElevatedButton.icon(
                      style: ElevatedButton.styleFrom(
                        backgroundColor: const Color(0xFF2979FF),
                        foregroundColor: Colors.white,
                        padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 14),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(30)),
                      ),
                      onPressed: _activateCamera,
                      icon: const Icon(Icons.videocam_rounded),
                      label: const Text('Start Camera (Tap Here)', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                    ),
                  const SizedBox(height: 8),
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                    decoration: BoxDecoration(
                      color: Colors.black.withOpacity(0.65),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Text(
                      _statusText,
                      style: const TextStyle(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w500),
                    ),
                  ),
                ],
              ),
            ),

            // Bottom Name Input & Manual Complete Action
            Positioned(
              bottom: 20,
              left: 20,
              right: 20,
              child: Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: Colors.white.withOpacity(0.95),
                  borderRadius: BorderRadius.circular(16),
                  boxShadow: const [BoxShadow(color: Colors.black26, blurRadius: 10)],
                ),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    TextField(
                      controller: _nameController,
                      decoration: const InputDecoration(
                        labelText: 'Attendee Name / ID (Optional)',
                        hintText: 'e.g. John Doe (Auto-generates if empty)',
                        border: OutlineInputBorder(),
                        isDense: true,
                      ),
                    ),
                    const SizedBox(height: 10),
                    Row(
                      children: [
                        Expanded(
                          child: Text(
                            'Captured: ${_capturedFullFaceVectors.length}/5 frames',
                            style: const TextStyle(fontSize: 12, fontWeight: FontWeight.bold),
                          ),
                        ),
                        if (_capturedFullFaceVectors.isNotEmpty)
                          ElevatedButton(
                            style: ElevatedButton.styleFrom(backgroundColor: const Color(0xFF00E676)),
                            onPressed: _finishRegistration,
                            child: const Text('Save Profile', style: TextStyle(color: Colors.black, fontWeight: FontWeight.bold)),
                          ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
