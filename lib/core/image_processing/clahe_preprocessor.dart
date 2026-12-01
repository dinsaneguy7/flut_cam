import 'package:image/image.dart' as img;

/// Grayscale Contrast-Limited Adaptive Histogram Equalization (CLAHE)
/// and 2-frame temporal pixel averaging designed to run inside background Isolates.
class ClahePreprocessor {
  /// Temporal frame averaging: blends current grayscale frame with previous frame (50/50)
  /// to eliminate sensor noise / salt-and-pepper artifacts on 2MP low-grade cameras.
  static img.Image temporalDenoise(img.Image current, img.Image? previous) {
    if (previous == null ||
        current.width != previous.width ||
        current.height != previous.height) {
      return current;
    }

    final out = img.Image(width: current.width, height: current.height);
    for (int y = 0; y < current.height; y++) {
      for (int x = 0; x < current.width; x++) {
        final pCur = current.getPixel(x, y);
        final pPrev = previous.getPixel(x, y);

        final r = ((pCur.r + pPrev.r) / 2).round();
        final g = ((pCur.g + pPrev.g) / 2).round();
        final b = ((pCur.b + pPrev.b) / 2).round();

        out.setPixelRgba(x, y, r, g, b, 255);
      }
    }
    return out;
  }

  /// Applies Grayscale CLAHE with 8x8 contextual tiles and clip limit 2.5
  static img.Image applyGrayscaleClahe(
    img.Image src, {
    int tilesX = 8,
    int tilesY = 8,
    double clipLimit = 2.5,
  }) {
    // 1. Convert to grayscale luminance
    final gray = img.grayscale(src);
    final width = gray.width;
    final height = gray.height;

    final tileW = width / tilesX;
    final tileH = height / tilesY;

    // 2. Compute histogram for each contextual tile
    final List<List<List<int>>> histograms = List.generate(
      tilesY,
      (_) => List.generate(tilesX, (_) => List.filled(256, 0)),
    );

    for (int y = 0; y < height; y++) {
      final ty = (y / tileH).floor().clamp(0, tilesY - 1);
      for (int x = 0; x < width; x++) {
        final tx = (x / tileW).floor().clamp(0, tilesX - 1);
        final lum = gray.getPixel(x, y).r.toInt().clamp(0, 255);
        histograms[ty][tx][lum]++;
      }
    }

    // 3. Clip histograms and compute CDF (Cumulative Distribution Function)
    final List<List<List<double>>> cdfs = List.generate(
      tilesY,
      (_) => List.generate(tilesX, (_) => List.filled(256, 0.0)),
    );

    final numPixelsPerTile = (tileW * tileH).round();
    final clipValue = (clipLimit * (numPixelsPerTile / 256.0)).round().clamp(1, numPixelsPerTile);

    for (int ty = 0; ty < tilesY; ty++) {
      for (int tx = 0; tx < tilesX; tx++) {
        final hist = histograms[ty][tx];
        int excess = 0;
        for (int i = 0; i < 256; i++) {
          if (hist[i] > clipValue) {
            excess += (hist[i] - clipValue);
            hist[i] = clipValue;
          }
        }

        // Redistribute excess evenly
        final bonus = excess ~/ 256;
        final remainder = excess % 256;
        for (int i = 0; i < 256; i++) {
          hist[i] += bonus;
          if (i < remainder) hist[i]++;
        }

        // Compute normalized CDF
        int sum = 0;
        for (int i = 0; i < 256; i++) {
          sum += hist[i];
          cdfs[ty][tx][i] = (sum / numPixelsPerTile).clamp(0.0, 1.0) * 255.0;
        }
      }
    }

    // 4. Bilinear interpolation across tile centers
    final result = img.Image(width: width, height: height);

    for (int y = 0; y < height; y++) {
      final normY = (y - (tileH / 2)) / tileH;
      final ty1 = normY.floor().clamp(0, tilesY - 1);
      final ty2 = (ty1 + 1).clamp(0, tilesY - 1);
      final dy = (normY - normY.floor()).clamp(0.0, 1.0);

      for (int x = 0; x < width; x++) {
        final normX = (x - (tileW / 2)) / tileW;
        final tx1 = normX.floor().clamp(0, tilesX - 1);
        final tx2 = (tx1 + 1).clamp(0, tilesX - 1);
        final dx = (normX - normX.floor()).clamp(0.0, 1.0);

        final lum = gray.getPixel(x, y).r.toInt().clamp(0, 255);

        // Bilinear blend of 4 adjacent CDFs
        final cdfTop = (1 - dx) * cdfs[ty1][tx1][lum] + dx * cdfs[ty1][tx2][lum];
        final cdfBottom = (1 - dx) * cdfs[ty2][tx1][lum] + dx * cdfs[ty2][tx2][lum];
        final val = ((1 - dy) * cdfTop + dy * cdfBottom).round().clamp(0, 255);

        result.setPixelRgba(x, y, val, val, val, 255);
      }
    }

    return result;
  }
}
