import 'package:flutter/material.dart';

/// Floating HUD tag drawn above a detected person's head during recognition testing
class FloatingFaceTag extends StatelessWidget {
  final String name;
  final double similarityScore; // 0.0 - 1.0
  final int latencyMs;
  final bool isAmbiguousTwin;
  final double marginGap;

  const FloatingFaceTag({
    super.key,
    required this.name,
    required this.similarityScore,
    required this.latencyMs,
    this.isAmbiguousTwin = false,
    this.marginGap = 1.0,
  });

  @override
  Widget build(BuildContext context) {
    final isMatch = similarityScore >= 0.60;
    final cardColor = isAmbiguousTwin
        ? const Color(0xFFFF9100).withOpacity(0.92) // Amber warning for twins
        : isMatch
            ? const Color(0xFF00E676).withOpacity(0.92) // Green for match
            : Colors.black87;

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: cardColor,
        borderRadius: BorderRadius.circular(8),
        boxShadow: const [
          BoxShadow(
            color: Colors.black45,
            blurRadius: 6,
            offset: Offset(0, 2),
          ),
        ],
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                isAmbiguousTwin
                    ? Icons.warning_amber_rounded
                    : isMatch
                        ? Icons.check_circle_rounded
                        : Icons.person_outline,
                size: 16,
                color: Colors.black,
              ),
              const SizedBox(width: 4),
              Text(
                name,
                style: const TextStyle(
                  color: Colors.black,
                  fontSize: 13,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ],
          ),
          const SizedBox(height: 2),
          Text(
            'Match: ${(similarityScore * 100).toStringAsFixed(1)}% | ${latencyMs}ms${isAmbiguousTwin ? ' | Twin Alert (Gap: ${(marginGap * 100).toStringAsFixed(1)}%)' : ''}',
            style: const TextStyle(
              color: Colors.black87,
              fontSize: 10,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }
}
