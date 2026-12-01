import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import 'core/ml/tflite_recognition_engine.dart';
import 'data/database/local_db_service.dart';
import 'ui/screens/recognition_test_screen.dart';
import 'ui/screens/registration_screen.dart';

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
      home: HomeScreen(cameras: _availableCameras),
    );
  }
}

class HomeScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  const HomeScreen({super.key, required this.cameras});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final TfliteRecognitionEngine _engine = TfliteRecognitionEngine();
  int _registeredCount = 0;

  @override
  void initState() {
    super.initState();
    _initEngineAndStats();
  }

  Future<void> _initEngineAndStats() async {
    await _engine.initialize();
    _refreshCount();
  }

  Future<void> _refreshCount() async {
    final cnt = await LocalDbService().getPersonCount();
    if (mounted) setState(() => _registeredCount = cnt);
  }

  @override
  void dispose() {
    _engine.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Concert Face Pass'),
        backgroundColor: const Color(0xFF1E1E2C),
        foregroundColor: Colors.white,
      ),
      backgroundColor: const Color(0xFF12121A),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(20.0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Event / Status Banner
              Container(
                padding: const EdgeInsets.all(18),
                decoration: BoxDecoration(
                  gradient: const LinearGradient(
                    colors: [Color(0xFF2979FF), Color(0xFF1565C0)],
                  ),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Offline Event Access Engine',
                      style: TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.bold),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'Optimized for low-light & low-end devices (1.5GB RAM)',
                      style: TextStyle(color: Colors.white.withOpacity(0.85), fontSize: 13),
                    ),
                    const Divider(color: Colors.white24, height: 20),
                    Row(
                      children: [
                        const Icon(Icons.people_outline, color: Colors.white, size: 20),
                        const SizedBox(width: 8),
                        Text(
                          '$_registeredCount Registered Attendees',
                          style: const TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 14),
                        ),
                      ],
                    ),
                  ],
                ),
              ),

              const Spacer(),

              // Action 1: Register Attendee
              ElevatedButton.icon(
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF00E676),
                  foregroundColor: Colors.black,
                  padding: const EdgeInsets.symmetric(vertical: 18),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                ),
                onPressed: () async {
                  await Navigator.of(context).push(
                    MaterialPageRoute(
                      builder: (_) => RegistrationScreen(
                        cameras: widget.cameras,
                        engine: _engine,
                      ),
                    ),
                  );
                  _refreshCount();
                },
                icon: const Icon(Icons.person_add_alt_1_rounded, size: 26),
                label: const Text(
                  'Register Attendee (5–15s)',
                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                ),
              ),

              const SizedBox(height: 16),

              // Action 2: Recognition & Benchmark Mode
              ElevatedButton.icon(
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF2979FF),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(vertical: 18),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                ),
                onPressed: () {
                  Navigator.of(context).push(
                    MaterialPageRoute(
                      builder: (_) => RecognitionTestScreen(
                        cameras: widget.cameras,
                        engine: _engine,
                      ),
                    ),
                  );
                },
                icon: const Icon(Icons.camera_alt_rounded, size: 26),
                label: const Text(
                  'Recognition & Test Mode',
                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                ),
              ),

              const Spacer(),

              const Center(
                child: Text(
                  'Dual-Vector (Face + Eye-Zone) | CLAHE | Offline SQLite',
                  style: TextStyle(color: Colors.white38, fontSize: 11),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
