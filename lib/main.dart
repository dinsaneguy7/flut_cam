import 'dart:io';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;
import 'package:uuid/uuid.dart';

import 'core/image_processing/face_aligner.dart';
import 'core/ml/face_detector_service.dart';
import 'core/ml/tflite_recognition_engine.dart';
import 'data/database/local_db_service.dart';
import 'data/models/registered_person.dart';
import 'ui/widgets/floating_face_tag.dart';

List<CameraDescription> _availableCameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    _availableCameras = await availableCameras();
  } catch (e) {
    debugPrint('[Main] Camera discovery error: $e');
  }
  runApp(const FaceRecognitionApp());
}

class FaceRecognitionApp extends StatelessWidget {
  const FaceRecognitionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Face Pass',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF2979FF)),
        useMaterial3: true,
      ),
      home: FacePassHomeScreen(cameras: _availableCameras),
    );
  }
}

class FacePassHomeScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  const FacePassHomeScreen({super.key, required this.cameras});

  @override
  State<FacePassHomeScreen> createState() => _FacePassHomeScreenState();
}

class _FacePassHomeScreenState extends State<FacePassHomeScreen> {
  final TfliteRecognitionEngine _engine = TfliteRecognitionEngine();
  final FaceDetectorService _detector = FaceDetectorService();
  final LocalDbService _db = LocalDbService();

  CameraController? _cameraController;
  int _cameraIndex = 0;
  bool _isCameraActive = false;
  bool _isScanning = false;

  List<RegisteredPerson> _gallery = [];
  MatchResult? _lastMatch;
  int _lastLatencyMs = 0;
  String _statusText = 'Tap below to activate camera';

  @override
  void initState() {
    super.initState();
    _initApp();
  }

  Future<void> _initApp() async {
    await _engine.initialize();
    await _refreshGallery();
    // Default to front camera if available
    final frontIdx = widget.cameras.indexWhere(
      (c) => c.lensDirection == CameraLensDirection.front,
    );
    if (frontIdx != -1) {
      _cameraIndex = frontIdx;
    }
  }

  Future<void> _refreshGallery() async {
    final list = await _db.getAllPersons();
    if (mounted) {
      setState(() => _gallery = list);
    }
  }

  Future<void> _activateCamera() async {
    if (widget.cameras.isEmpty) {
      setState(() => _statusText = 'No cameras found on device');
      return;
    }

    await _cameraController?.dispose();
    final cam = widget.cameras[_cameraIndex];
    _cameraController = CameraController(
      cam,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );

    try {
      await _cameraController!.initialize();
      if (!mounted) return;
      setState(() {
        _isCameraActive = true;
        _lastMatch = null;
        _statusText = 'Point at face and tap Scan Face';
      });
    } catch (e) {
      if (mounted) {
        setState(() => _statusText = 'Camera error: $e');
      }
    }
  }

  Future<void> _switchCamera() async {
    if (widget.cameras.length < 2) return;
    _cameraIndex = (_cameraIndex + 1) % widget.cameras.length;
    await _activateCamera();
  }

  Future<void> _scanFace() async {
    if (_isScanning ||
        _cameraController == null ||
        !_cameraController!.value.isInitialized) {
      return;
    }

    setState(() {
      _isScanning = true;
      _lastMatch = null;
      _statusText = 'Scanning...';
    });

    final stopwatch = Stopwatch()..start();

    try {
      final xFile = await _cameraController!.takePicture();
      final rawBytes = await xFile.readAsBytes();

      // Bake EXIF orientation so ML Kit always sees an upright face
      final decoded = img.decodeImage(rawBytes);
      Uint8List bytes = rawBytes;
      String detectPath = xFile.path;
      int imgW = 480;
      int imgH = 640;
      if (decoded != null) {
        final upright = img.bakeOrientation(decoded);
        imgW = upright.width;
        imgH = upright.height;
        bytes = Uint8List.fromList(img.encodeJpg(upright, quality: 90));
        final bakedFile = File('${xFile.path}_upright.jpg');
        await bakedFile.writeAsBytes(bytes);
        detectPath = bakedFile.path;
      }

      final inputImage = InputImage.fromFilePath(detectPath);
      final faces = await _detector.processImage(inputImage);

      if (faces.isEmpty) {
        if (mounted) {
          setState(() => _statusText = 'No face detected. Try again.');
        }
        return;
      }

      final face = faces.first;

      final cropReq = FaceCropRequest(
        imageBytes: bytes,
        width: imgW,
        height: imgH,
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
      final ffVec = _engine.extractEmbedding(dualCrops.fullFaceFloat112);
      final periVec = _engine.extractEmbedding(dualCrops.periocularFloat112);

      final match = _db.findBestMatch(
        queryFullFace: ffVec,
        queryPeriocular: periVec,
        cachedGallery: _gallery,
      );

      stopwatch.stop();

      if (!mounted) return;

      if (match != null) {
        setState(() {
          _lastMatch = match;
          _lastLatencyMs = stopwatch.elapsedMilliseconds;
          _statusText = 'Identified: ${match.person.name}';
        });
      } else {
        setState(() {
          _lastMatch = null;
          _lastLatencyMs = stopwatch.elapsedMilliseconds;
          _statusText = 'New face detected! Enter name to register.';
        });
        await _showRegisterDialog(ffVec, periVec);
      }
    } catch (e) {
      if (mounted) {
        setState(() => _statusText = 'Scan failed: $e');
      }
    } finally {
      if (mounted) {
        setState(() => _isScanning = false);
      }
    }
  }

  Future<void> _showRegisterDialog(
    List<double> fullFaceVec,
    List<double> periocularVec,
  ) async {
    final nameController = TextEditingController();
    final savedName = await showDialog<String>(
      context: context,
      barrierDismissible: false,
      builder: (ctx) => AlertDialog(
        title: const Text('New Face Detected'),
        content: TextField(
          controller: nameController,
          autofocus: true,
          decoration: const InputDecoration(
            labelText: 'Name',
            hintText: 'Enter person name',
            border: OutlineInputBorder(),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(null),
            child: const Text('Cancel'),
          ),
          ElevatedButton(
            onPressed: () {
              final text = nameController.text.trim();
              Navigator.of(ctx).pop(
                text.isNotEmpty
                    ? text
                    : 'Guest_${const Uuid().v4().substring(0, 6)}',
              );
            },
            child: const Text('Register'),
          ),
        ],
      ),
    );

    nameController.dispose();

    if (savedName == null) {
      if (mounted) setState(() => _statusText = 'Registration cancelled');
      return;
    }

    final now = DateTime.now().millisecondsSinceEpoch;
    final person = RegisteredPerson(
      id: const Uuid().v4(),
      name: savedName,
      fullFaceEmbedding: fullFaceVec,
      periocularEmbedding: periocularVec,
      registeredAt: now,
      updatedAt: now,
    );

    await _db.insertPerson(person);
    await _refreshGallery();

    if (mounted) {
      setState(() => _statusText = 'Registered: $savedName');
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Registered $savedName!'),
          backgroundColor: const Color(0xFF00E676),
        ),
      );
    }
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _detector.dispose();
    _engine.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFFFFFDF0),
      appBar: AppBar(
        title: const Text('Concert Face Pass'),
        backgroundColor: const Color(0xFF1E1E2C),
        foregroundColor: Colors.white,
        actions: [
          if (_isCameraActive && widget.cameras.length > 1)
            IconButton(
              icon: const Icon(Icons.flip_camera_android_rounded),
              tooltip: 'Switch Camera',
              onPressed: _switchCamera,
            ),
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: Center(
              child: Text(
                '${_gallery.length} saved',
                style: const TextStyle(fontSize: 13, color: Colors.white70),
              ),
            ),
          ),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            Expanded(
              child: Stack(
                children: [
                  if (_isCameraActive &&
                      _cameraController != null &&
                      _cameraController!.value.isInitialized)
                    Positioned.fill(
                      child: Center(
                        child: AspectRatio(
                          aspectRatio: _cameraController!.value.aspectRatio,
                          child: CameraPreview(_cameraController!),
                        ),
                      ),
                    )
                  else
                    Center(
                      child: ElevatedButton.icon(
                        style: ElevatedButton.styleFrom(
                          backgroundColor: const Color(0xFF2979FF),
                          foregroundColor: Colors.white,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 28,
                            vertical: 16,
                          ),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(30),
                          ),
                        ),
                        onPressed: _activateCamera,
                        icon: const Icon(Icons.videocam_rounded, size: 26),
                        label: const Text(
                          'Tap to Activate Camera',
                          style: TextStyle(
                            fontSize: 16,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ),
                    ),

                  if (_lastMatch != null)
                    Positioned(
                      top: 24,
                      left: 20,
                      right: 20,
                      child: Center(
                        child: FloatingFaceTag(
                          name: _lastMatch!.person.name,
                          similarityScore: _lastMatch!.score,
                          latencyMs: _lastLatencyMs,
                          isAmbiguousTwin: _lastMatch!.isAmbiguousTwin,
                          marginGap: _lastMatch!.marginGap,
                        ),
                      ),
                    ),
                ],
              ),
            ),
            Container(
              padding: const EdgeInsets.all(16),
              color: const Color(0xFF1E1E2C),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    _statusText,
                    textAlign: TextAlign.center,
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 14,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                  if (_isCameraActive) ...[
                    const SizedBox(height: 12),
                    ElevatedButton.icon(
                      style: ElevatedButton.styleFrom(
                        backgroundColor: const Color(0xFF00E676),
                        foregroundColor: Colors.black,
                        padding: const EdgeInsets.symmetric(vertical: 15),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(30),
                        ),
                      ),
                      onPressed: _isScanning ? null : _scanFace,
                      icon: const Icon(Icons.face_retouching_natural_rounded),
                      label: Text(
                        _isScanning ? 'Scanning...' : 'Scan Face',
                        style: const TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
