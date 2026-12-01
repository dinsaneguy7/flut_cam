import 'dart:async';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import '../../core/image_processing/face_aligner.dart';
import '../../core/ml/face_detector_service.dart';
import '../../core/ml/tflite_recognition_engine.dart';
import '../../data/database/local_db_service.dart';
import '../../data/models/registered_person.dart';
import '../widgets/floating_face_tag.dart';

class RecognitionTestScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  final TfliteRecognitionEngine engine;

  const RecognitionTestScreen({
    super.key,
    required this.cameras,
    required this.engine,
  });

  @override
  State<RecognitionTestScreen> createState() => _RecognitionTestScreenState();
}

class _RecognitionTestScreenState extends State<RecognitionTestScreen> {
  CameraController? _cameraController;
  final FaceDetectorService _detectorService = FaceDetectorService();
  final LocalDbService _dbService = LocalDbService();

  // Mode A: Tap-to-Scan (Front camera ONLY with 100% warm-white softbox)
  // Mode B: Continuous Monitoring (Continuous with Front/Rear switch)
  bool _isModeContinuous = false;
  int _selectedCameraIndex = 0;
  bool _isProcessing = false;
  List<RegisteredPerson> _cachedGallery = [];

  // Active Recognition State for Floating HUD
  MatchResult? _latestMatch;
  int _lastInferenceMs = 0;
  String _modeStatus = 'Ready to scan';

  @override
  void initState() {
    super.initState();
    _loadGallery();
    _initSelectedCamera();
  }

  Future<void> _loadGallery() async {
    _cachedGallery = await _dbService.getAllPersons();
    if (mounted) setState(() {});
  }

  Future<void> _initSelectedCamera() async {
    if (widget.cameras.isEmpty) return;

    await _cameraController?.dispose();

    // Mode A strictly locks to front camera
    if (!_isModeContinuous) {
      final frontIdx = widget.cameras.indexWhere((c) => c.lensDirection == CameraLensDirection.front);
      _selectedCameraIndex = frontIdx != -1 ? frontIdx : 0;
    }

    final cam = widget.cameras[_selectedCameraIndex];
    _cameraController = CameraController(
      cam,
      ResolutionPreset.low,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );

    await _cameraController!.initialize();
    if (mounted) setState(() {});

    if (_isModeContinuous) {
      _startContinuousLoop();
    }
  }

  void _switchCamera() {
    if (!_isModeContinuous || widget.cameras.length < 2) return;
    _selectedCameraIndex = (_selectedCameraIndex + 1) % widget.cameras.length;
    _initSelectedCamera();
  }

  void _startContinuousLoop() {
    Timer.periodic(const Duration(milliseconds: 500), (timer) async {
      if (!mounted || !_isModeContinuous) {
        timer.cancel();
        return;
      }
      await _runRecognitionCycle();
    });
  }

  Future<void> _runRecognitionCycle() async {
    if (_isProcessing || _cameraController == null || !_cameraController!.value.isInitialized) return;
    _isProcessing = true;

    final stopwatch = Stopwatch()..start();

    try {
      final xFile = await _cameraController!.takePicture();
      final bytes = await xFile.readAsBytes();

      final inputImage = InputImage.fromFilePath(xFile.path);
      final faces = await _detectorService.processImage(inputImage);

      if (faces.isNotEmpty && mounted) {
        final face = faces.first;

        // Isolate processing via compute()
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

        final match = _dbService.findBestMatch(
          queryFullFace: ffVec,
          queryPeriocular: periVec,
          cachedGallery: _cachedGallery,
        );

        stopwatch.stop();

        setState(() {
          _latestMatch = match;
          _lastInferenceMs = stopwatch.elapsedMilliseconds;
          _modeStatus = match != null ? 'Identified: ${match.person.name}' : 'Unknown person';
        });
      } else {
        setState(() {
          _latestMatch = null;
        });
      }
    } catch (e) {
      debugPrint('[Recognition] Cycle error: $e');
    } finally {
      _isProcessing = false;
    }
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _detectorService.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    // Mode A uses warm-white (#FFFDF0) softbox; Mode B uses dark theme
    final bgColor = _isModeContinuous ? Colors.black : const Color(0xFFFFFDF0);

    return Scaffold(
      backgroundColor: bgColor,
      appBar: AppBar(
        title: const Text('Recognition Benchmark', style: TextStyle(fontSize: 16)),
        backgroundColor: Colors.black87,
        foregroundColor: Colors.white,
        actions: [
          // Rear/Front Switch: Only visible & enabled in Mode B (Continuous Monitoring)
          if (_isModeContinuous && widget.cameras.length > 1)
            IconButton(
              icon: const Icon(Icons.flip_camera_android_rounded),
              tooltip: 'Switch Camera',
              onPressed: _switchCamera,
            ),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            // Mode Toggle Header
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
              color: Colors.black87,
              child: Row(
                children: [
                  const Text('Mode:', style: TextStyle(color: Colors.white70, fontWeight: FontWeight.bold)),
                  const SizedBox(width: 8),
                  ChoiceChip(
                    label: const Text('Mode A: Tap-to-Scan'),
                    selected: !_isModeContinuous,
                    onSelected: (val) {
                      if (val) {
                        setState(() => _isModeContinuous = false);
                        _initSelectedCamera();
                      }
                    },
                  ),
                  const SizedBox(width: 8),
                  ChoiceChip(
                    label: const Text('Mode B: Continuous'),
                    selected: _isModeContinuous,
                    onSelected: (val) {
                      if (val) {
                        setState(() => _isModeContinuous = true);
                        _initSelectedCamera();
                      }
                    },
                  ),
                ],
              ),
            ),

            // Live Camera View with Floating Name Tag
            Expanded(
              child: Stack(
                children: [
                  if (_cameraController != null && _cameraController!.value.isInitialized)
                    Positioned.fill(
                      child: AspectRatio(
                        aspectRatio: _cameraController!.value.aspectRatio,
                        child: CameraPreview(_cameraController!),
                      ),
                    ),

                  // Floating Name Tag pinned above detected person's head
                  if (_latestMatch != null)
                    Positioned(
                      top: 40,
                      left: 20,
                      right: 20,
                      child: Center(
                        child: FloatingFaceTag(
                          name: _latestMatch!.person.name,
                          similarityScore: _latestMatch!.score,
                          latencyMs: _lastInferenceMs,
                          isAmbiguousTwin: _latestMatch!.isAmbiguousTwin,
                          marginGap: _latestMatch!.marginGap,
                        ),
                      ),
                    ),

                  // Mode A Tap-To-Scan Action Button
                  if (!_isModeContinuous)
                    Positioned(
                      bottom: 24,
                      left: 40,
                      right: 40,
                      child: ElevatedButton.icon(
                        style: ElevatedButton.styleFrom(
                          backgroundColor: const Color(0xFF00E676),
                          foregroundColor: Colors.black,
                          padding: const EdgeInsets.symmetric(vertical: 16),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(30)),
                        ),
                        onPressed: _isProcessing ? null : _runRecognitionCycle,
                        icon: const Icon(Icons.flash_on_rounded),
                        label: Text(
                          _isProcessing ? 'Scanning (<2s)...' : 'Tap to Scan Person',
                          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                        ),
                      ),
                    ),
                ],
              ),
            ),

            // Bottom Status & Stats Bar
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
              color: Colors.black87,
              child: Row(
                children: [
                  Expanded(
                    child: Text(
                      _modeStatus,
                      style: const TextStyle(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w500),
                    ),
                  ),
                  Text(
                    'Gallery: ${_cachedGallery.length} registered',
                    style: const TextStyle(color: Colors.white70, fontSize: 12),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
