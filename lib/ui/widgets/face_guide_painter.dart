import 'dart:math';
import 'package:flutter/material.dart';
import '../../core/ml/face_detector_service.dart';

class FaceGuidePainter extends CustomPainter {
  final Rect? faceRect;
  final DetectedFaceInfo? faceInfo;
  final bool isLocked;
  final bool isFrontCamera;
  final Size imageSize;

  FaceGuidePainter({
    required this.faceRect,
    required this.faceInfo,
    required this.isLocked,
    required this.isFrontCamera,
    required this.imageSize,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final center = Offset(size.width / 2, size.height * 0.38);
    final ovalWidth = size.width * 0.68;
    final ovalHeight = size.height * 0.44;
    final guideRect = Rect.fromCenter(
      center: center,
      width: ovalWidth,
      height: ovalHeight,
    );

    // 1. Darkened outer background with cut-out oval
    final bgPaint = Paint()..color = Colors.black.withOpacity(0.45);
    final path = Path()
      ..addRect(Rect.fromLTWH(0, 0, size.width, size.height))
      ..addOval(guideRect)
      ..fillType = PathFillType.evenOdd;
    canvas.drawPath(path, bgPaint);

    // 2. Oval border (Transitions to vibrant green on 1.5s lock)
    final borderPaint = Paint()
      ..color = isLocked ? const Color(0xFF00E676) : Colors.white.withOpacity(0.85)
      ..style = PaintingStyle.stroke
      ..strokeWidth = isLocked ? 4.0 : 2.5;
    canvas.drawOval(guideRect, borderPaint);

    // 3. Eye indicator boxes when detected
    if (faceInfo != null && faceInfo!.leftEye != null && faceInfo!.rightEye != null) {
      final eyePaint = Paint()
        ..color = const Color(0xFF00E5FF)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.0;

      final scaleX = size.width / (imageSize.width > 0 ? imageSize.width : size.width);
      final scaleY = size.height / (imageSize.height > 0 ? imageSize.height : size.height);

      Offset mapPoint(Point<int> p) {
        double px = p.x * scaleX;
        if (isFrontCamera) {
          px = size.width - px; // Mirror front camera coords
        }
        double py = p.y * scaleY;
        return Offset(px, py);
      }

      final le = mapPoint(faceInfo!.leftEye!);
      final re = mapPoint(faceInfo!.rightEye!);

      const eyeBoxSize = 24.0;
      canvas.drawRect(
        Rect.fromCenter(center: le, width: eyeBoxSize, height: eyeBoxSize),
        eyePaint,
      );
      canvas.drawRect(
        Rect.fromCenter(center: re, width: eyeBoxSize, height: eyeBoxSize),
        eyePaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant FaceGuidePainter oldDelegate) {
    return oldDelegate.faceRect != faceRect ||
        oldDelegate.isLocked != isLocked ||
        oldDelegate.faceInfo != faceInfo;
  }
}
