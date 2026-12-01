import 'dart:math';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

class DetectedFaceInfo {
  final Rect boundingBox;
  final double headEulerAngleY; // Left / Right turn (yaw)
  final double headEulerAngleZ; // Tilt (roll)
  final Point<int>? leftEye;
  final Point<int>? rightEye;
  final double? leftEyeOpenProbability;
  final double? rightEyeOpenProbability;

  DetectedFaceInfo({
    required this.boundingBox,
    required this.headEulerAngleY,
    required this.headEulerAngleZ,
    this.leftEye,
    this.rightEye,
    this.leftEyeOpenProbability,
    this.rightEyeOpenProbability,
  });

  bool get areEyesOpen =>
      (leftEyeOpenProbability == null || leftEyeOpenProbability! > 0.40) &&
      (rightEyeOpenProbability == null || rightEyeOpenProbability! > 0.40);

  bool get isFrontFacing =>
      headEulerAngleY.abs() <= 15.0 && headEulerAngleZ.abs() <= 15.0;
}

class FaceDetectorService {
  late final FaceDetector _detector;

  FaceDetectorService() {
    _detector = FaceDetector(
      options: FaceDetectorOptions(
        enableLandmarks: true,
        enableClassification: true,
        performanceMode: FaceDetectorMode.fast, // Critical for low-end 1.5GB RAM tablets
        minFaceSize: 0.15,
      ),
    );
  }

  Future<List<DetectedFaceInfo>> processImage(InputImage inputImage) async {
    try {
      final faces = await _detector.processImage(inputImage);
      return faces.map((f) {
        final leftEyeLandmark = f.landmarks[FaceLandmarkType.leftEye];
        final rightEyeLandmark = f.landmarks[FaceLandmarkType.rightEye];

        return DetectedFaceInfo(
          boundingBox: f.boundingBox,
          headEulerAngleY: f.headEulerAngleY ?? 0.0,
          headEulerAngleZ: f.headEulerAngleZ ?? 0.0,
          leftEye: leftEyeLandmark?.position,
          rightEye: rightEyeLandmark?.position,
          leftEyeOpenProbability: f.leftEyeOpenProbability,
          rightEyeOpenProbability: f.rightEyeOpenProbability,
        );
      }).toList();
    } catch (e) {
      debugPrint('[FaceDetectorService] detection error: $e');
      return [];
    }
  }

  void dispose() {
    _detector.close();
  }
}
