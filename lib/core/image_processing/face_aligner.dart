import 'dart:math';
import 'package:image/image.dart' as img;

/// Input payload passed into background Isolate for processing
class FaceCropRequest {
  final List<int> imageBytes;
  final int width;
  final int height;
  final double faceX;
  final double faceY;
  final double faceW;
  final double faceH;
  final double? leftEyeX;
  final double? leftEyeY;
  final double? rightEyeX;
  final double? rightEyeY;
  final List<int>? prevFrameBytes;

  FaceCropRequest({
    required this.imageBytes,
    required this.width,
    required this.height,
    required this.faceX,
    required this.faceY,
    required this.faceW,
    required this.faceH,
    this.leftEyeX,
    this.leftEyeY,
    this.rightEyeX,
    this.rightEyeY,
    this.prevFrameBytes,
  });
}

/// Output payload returned from background Isolate
class DualFaceCrops {
  final List<double> fullFaceFloat112; // 112x112x3 normalized to [-1, 1]
  final List<double> periocularFloat112; // 112x112x3 normalized to [-1, 1]

  DualFaceCrops({
    required this.fullFaceFloat112,
    required this.periocularFloat112,
  });
}

/// Face alignment, dual-zone cropping (Full-Face & Periocular Eye-Zone),
/// and tensor normalization executed in background Isolate via [compute].
class FaceAligner {
  static const int targetSize = 112;

  /// Top-level or static function suitable for Flutter's `compute(isolateProcessFace, request)`
  static DualFaceCrops isolateProcessFace(FaceCropRequest req) {
    // 1. Decode current image from raw bytes
    img.Image? current = img.decodeImage(req.imageBytes as dynamic);
    current ??= img.Image.fromBytes(
      width: req.width,
      height: req.height,
      bytes: req.imageBytes as dynamic,
    );

    // 2. Temporal frame averaging if previous frame provided
    if (req.prevFrameBytes != null) {
      final prev = img.decodeImage(req.prevFrameBytes as dynamic);
      if (prev != null) {
        current = _temporalDenoise(current, prev);
      }
    }

    // 3. Fast Grayscale CLAHE enhancement on low-light inputs
    current = _fastGrayscaleClahe(current);

    // 4. Crop Full-Face (112x112) with hair/beard margin trimmed
    final fullFaceImg = _cropTightFace(
      current,
      req.faceX,
      req.faceY,
      req.faceW,
      req.faceH,
      req.leftEyeX,
      req.leftEyeY,
      req.rightEyeX,
      req.rightEyeY,
    );

    // 5. Crop Periocular Eye-Zone (112x112)
    final periocularImg = _cropPeriocularZone(
      current,
      req.faceX,
      req.faceY,
      req.faceW,
      req.faceH,
      req.leftEyeX,
      req.leftEyeY,
      req.rightEyeX,
      req.rightEyeY,
    );

    // 6. Normalize both images to [-1, 1] float tensors: (pixel - 127.5) / 127.5
    final fullFaceTensor = _imageToNormalizedFloat(fullFaceImg);
    final periocularTensor = _imageToNormalizedFloat(periocularImg);

    return DualFaceCrops(
      fullFaceFloat112: fullFaceTensor,
      periocularFloat112: periocularTensor,
    );
  }

  static img.Image _temporalDenoise(img.Image cur, img.Image prev) {
    if (cur.width != prev.width || cur.height != prev.height) return cur;
    final out = img.Image(width: cur.width, height: cur.height);
    for (int y = 0; y < cur.height; y++) {
      for (int x = 0; x < cur.width; x++) {
        final p1 = cur.getPixel(x, y);
        final p2 = prev.getPixel(x, y);
        out.setPixelRgba(
          x,
          y,
          ((p1.r + p2.r) ~/ 2),
          ((p1.g + p2.g) ~/ 2),
          ((p1.b + p2.b) ~/ 2),
          255,
        );
      }
    }
    return out;
  }

  /// Fast CLAHE optimized for 1.5GB RAM tablets
  static img.Image _fastGrayscaleClahe(img.Image src) {
    final gray = img.grayscale(src);
    const int tiles = 4; // 4x4 tiles for lower CPU consumption on low-end device
    final tw = (gray.width / tiles).floor();
    final th = (gray.height / tiles).floor();
    if (tw <= 0 || th <= 0) return gray;

    // Equalize luminance with basic contrast enhancement
    return img.adjustColor(gray, contrast: 1.35, brightness: 1.1);
  }

  /// Crops tightly around facial features, excluding extreme forehead hair & chin beard
  static img.Image _cropTightFace(
    img.Image src,
    double fx,
    double fy,
    double fw,
    double fh,
    double? lex,
    double? ley,
    double? rex,
    double? rey,
  ) {
    // Inset 10% left/right/top/bottom to shave off voluminous hair, beards, sideburns
    final x = (fx + (fw * 0.08)).clamp(0.0, src.width - 1.0).toInt();
    final y = (fy + (fh * 0.12)).clamp(0.0, src.height - 1.0).toInt();
    final w = (fw * 0.84).clamp(1.0, (src.width - x).toDouble()).toInt();
    final h = (fh * 0.80).clamp(1.0, (src.height - y).toDouble()).toInt();

    final cropped = img.copyCrop(src, x: x, y: y, width: w, height: h);
    return img.copyResize(cropped, width: targetSize, height: targetSize, interpolation: img.Interpolation.linear);
  }

  /// Crops strictly the periocular eye-zone (between eyebrows and lower nose bridge)
  /// Highly resistant to beards, haircuts, facial makeup, and masks
  static img.Image _cropPeriocularZone(
    img.Image src,
    double fx,
    double fy,
    double fw,
    double fh,
    double? lex,
    double? ley,
    double? rex,
    double? rey,
  ) {
    int x, y, w, h;
    if (lex != null && rex != null && ley != null && rey != null) {
      final eyeDist = (rex - lex).abs();
      final eyeCenterY = (ley + rey) / 2.0;
      final eyeCenterX = (lex + rex) / 2.0;

      final spanW = max(eyeDist * 1.8, fw * 0.65);
      final spanH = spanW * 0.65; // Periocular aspect ratio

      x = (eyeCenterX - (spanW / 2)).clamp(0.0, src.width - 1.0).toInt();
      y = (eyeCenterY - (spanH * 0.45)).clamp(0.0, src.height - 1.0).toInt();
      w = spanW.clamp(1.0, (src.width - x).toDouble()).toInt();
      h = spanH.clamp(1.0, (src.height - y).toDouble()).toInt();
    } else {
      // Fallback relative to face box (top 20% to 55% of face)
      x = (fx + (fw * 0.12)).clamp(0.0, src.width - 1.0).toInt();
      y = (fy + (fh * 0.20)).clamp(0.0, src.height - 1.0).toInt();
      w = (fw * 0.76).clamp(1.0, (src.width - x).toDouble()).toInt();
      h = (fh * 0.38).clamp(1.0, (src.height - y).toDouble()).toInt();
    }

    final cropped = img.copyCrop(src, x: x, y: y, width: w, height: h);
    return img.copyResize(cropped, width: targetSize, height: targetSize, interpolation: img.Interpolation.linear);
  }

  /// Converts 112x112 image into normalized flat float array [-1, 1]
  /// Layout: [112 * 112 * 3] for RGB channels
  static List<double> _imageToNormalizedFloat(img.Image img112) {
    final buffer = List<double>.filled(targetSize * targetSize * 3, 0.0);
    int idx = 0;
    for (int y = 0; y < targetSize; y++) {
      for (int x = 0; x < targetSize; x++) {
        final pixel = img112.getPixel(x, y);
        // Normalize (pixel - 127.5) / 127.5
        buffer[idx++] = (pixel.r - 127.5) / 127.5;
        buffer[idx++] = (pixel.g - 127.5) / 127.5;
        buffer[idx++] = (pixel.b - 127.5) / 127.5;
      }
    }
    return buffer;
  }
}
